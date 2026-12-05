"""evaluate: choose the alert threshold on validation, measure on test, compare with the baselines.

Writes eval/evaluation.json (every figure the report shows), eval/data_summary.json,
eval/examples.json and the raw detections used, so every number can be recomputed.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import baseline as bl
from .config import class_list, load_config
from .detector import ProjectDetector, pick_device
from .ingest import load_clips, load_manifest
from .labels import load_labels
from .metrics import (FrameEval, apply_matching, event_detected_by_model, false_alarm_events, frame_has_false_alarm, iou_matrix,
                      per_class_metrics, per_hour, pooled_detections, recall_at, select_threshold)
from .project import Project, SitetuneError, read_json, write_json
from .train import make_frame_evals


def eligible_test_clips(clips: list[dict], manifest: list[dict], labels: dict) -> tuple[set[str], list[dict]]:
    """Test clips whose kept frames are all labelled (false alarms per hour is only exact on those)."""
    kept: dict[str, list[str]] = {}
    for f in manifest:
        kept.setdefault(f["clip_id"], []).append(f["frame_id"])
    eligible, excluded = set(), []
    for c in clips:
        if c["split"] != "test":
            continue
        ids = kept.get(c["clip_id"], [])
        n_lab = sum(1 for i in ids if i in labels)
        if ids and n_lab == len(ids):
            eligible.add(c["clip_id"])
        else:
            excluded.append({"clip_id": c["clip_id"], "source": c["source"],
                             "frames_labelled": n_lab, "frames_kept": len(ids)})
    return eligible, excluded


def model_test_metrics(val: list[FrameEval], test: list[FrameEval], classes: list[str], targets: set[str],
                       target_rate: float, eligible: set[str], clips: list[dict], hours: float,
                       evaluable_classes: list[str] | None = None) -> dict:
    """Threshold from validation, then every test figure for one model."""
    v_scores, v_tp, v_ngt = pooled_detections(val, sorted(targets))
    thr = select_threshold(v_scores, v_tp, v_ngt, target_rate)
    t = thr["threshold"]
    t_scores, t_tp, t_ngt = pooled_detections(test, sorted(targets))
    per_class = per_class_metrics(test, classes, t)
    if evaluable_classes is not None:  # baseline: classes it cannot predict have no AP/precision of its own
        for c in classes:
            if c not in evaluable_classes:
                per_class[c].update(ap50=None, precision=None, not_detectable=True)
    aps = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]

    elig_frames = [f for f in test if f.clip_id in eligible]
    fa = false_alarm_events(elig_frames, t, targets) if t is not None else None
    clip_by_id = {c["clip_id"]: c for c in clips}
    n_events = det = 0
    if t is not None:
        by_clip: dict[str, list[FrameEval]] = {}
        for f in elig_frames:
            by_clip.setdefault(f.clip_id, []).append(f)
        for cid in sorted(eligible):
            segs = bl.clip_segments(by_clip.get(cid, []), clip_by_id[cid]["duration_s"], targets)
            for ev in bl.segment_events(segs):
                n_events += 1
                det += event_detected_by_model({"frames": [s.frame for s in ev]}, t, targets)
    return {
        "threshold": {**thr, "chosen_on": "validation", "target_detection_rate": target_rate},
        "validation": {"target_objects": v_ngt, "detection_rate": thr["recall"]},
        "test": {
            "target_objects": t_ngt,
            "detection_rate": recall_at(t_scores, t_tp, t_ngt, t) if t is not None else None,
            "false_alarm_events": fa["events"] if fa else None,
            "frames_with_false_alarm": fa["frames_with_false_alarm"] if fa else None,
            "frames_evaluated_for_false_alarms": len(elig_frames),
            "hours_evaluated": hours,
            "false_alarms_per_hour": per_hour(fa["events"], hours) if fa else None,
            "target_events": n_events,
            "target_events_detected": det if t is not None else None,
            "event_detection_rate": (det / n_events) if (t is not None and n_events) else None,
            "map50": float(np.mean(aps)) if aps else None,
            "per_class": per_class,
        },
    }


def _fp_reason(f: FrameEval, i: int) -> str:
    """Describe what a false detection landed on: another labelled object, or nothing labelled."""
    if f.gt_boxes:
        ious = iou_matrix([f.det_boxes[i]], f.gt_boxes)[0]
        j = int(np.argmax(ious))
        if ious[j] >= 0.3:
            c = f.gt_classes[j]
            article = "an" if c[:1].lower() in "aeiou" else "a"
            if c != f.det_classes[i]:
                return f"on {article} {c}"
            return f"duplicate or badly placed box on {article} {c}"
    return "on background (nothing labelled there)"


def _dets_above(f: FrameEval, t: float) -> list[dict]:
    return [{"box": b, "class": c, "score": s, "matched": m >= 0}
            for b, s, c, m in zip(f.det_boxes, f.det_scores, f.det_classes, f.det_matched) if s >= t]


def select_examples(ours: list[FrameEval], base: list[FrameEval] | None, t_ours: float | None,
                    t_base: float | None, targets: set[str], paths: dict[str, str], k: int) -> dict:
    out = {"false_alarms_removed": [], "remaining_failures": []}
    if t_ours is None:
        return out
    base_by_id = {f.frame_id: f for f in base} if base else {}
    if base and t_base is not None:
        cands = []
        for f in ours:
            b = base_by_id[f.frame_id]
            if frame_has_false_alarm(b, t_base, targets) and not frame_has_false_alarm(f, t_ours, targets):
                fps = [i for i, (s, c, m) in enumerate(zip(b.det_scores, b.det_classes, b.det_matched))
                       if c in targets and s >= t_base and m < 0]
                top = max(fps, key=lambda i: b.det_scores[i])
                cands.append((-b.det_scores[top], f.frame_id, {
                    "frame_id": f.frame_id, "path": paths[f.frame_id],
                    "what": f"generic model alerted '{b.det_classes[top]}' ({b.det_scores[top]:.2f}) {_fp_reason(b, top)}",
                    "gt": [{"box": bb, "class": c} for bb, c in zip(f.gt_boxes, f.gt_classes)],
                    "baseline": _dets_above(b, t_base), "ours": _dets_above(f, t_ours)}))
        out["false_alarms_removed"] = [c[2] for c in sorted(cands)[:k]]
    fails = []
    for f in ours:
        fps = [i for i, (s, c, m) in enumerate(zip(f.det_scores, f.det_classes, f.det_matched))
               if c in targets and s >= t_ours and m < 0]
        hit = {m for s, c, m in zip(f.det_scores, f.det_classes, f.det_matched) if s >= t_ours and m >= 0}
        missed = [j for j, c in enumerate(f.gt_classes) if c in targets and j not in hit]
        if not fps and not missed:
            continue
        parts = []
        if fps:
            top = max(fps, key=lambda i: f.det_scores[i])
            parts.append(f"false alarm '{f.det_classes[top]}' ({f.det_scores[top]:.2f}) {_fp_reason(f, top)}")
        if missed:
            parts.append("missed " + ", ".join(f.gt_classes[j] for j in missed))
        score = max((f.det_scores[i] for i in fps), default=0.0)
        fails.append((0 if fps else 1, -score, f.frame_id, {
            "frame_id": f.frame_id, "path": paths[f.frame_id], "what": "; ".join(parts),
            "gt": [{"box": bb, "class": c} for bb, c in zip(f.gt_boxes, f.gt_classes)],
            "ours": _dets_above(f, t_ours)}))
    out["remaining_failures"] = [c[3] for c in sorted(fails)[:k]]
    return out


def data_summary(cfg: dict, clips: list[dict], manifest: list[dict], labels: dict) -> dict:
    classes = class_list(cfg)
    out = {"classes": {"targets": cfg["classes"]["targets"], "distractors": cfg["classes"]["distractors"]},
           "sample_fps": cfg["ingest"]["sample_fps"], "dedup_max_distance": cfg["ingest"]["dedup_max_distance"],
           "splits": {}}
    for s in ("train", "val", "test"):
        cs = [c for c in clips if c["split"] == s]
        fs = [f for f in manifest if f["split"] == s]
        lab = [f for f in fs if f["frame_id"] in labels]
        boxes = Counter(c for f in lab for c in labels[f["frame_id"]]["classes"])
        out["splits"][s] = {
            "clips": len(cs),
            "hours": sum(c["duration_s"] for c in cs) / 3600.0,
            "frames_sampled": sum(c["frames_sampled"] for c in cs),
            "frames_kept": len(fs),
            "frames_labelled": len(lab),
            "frames_labelled_empty": sum(1 for f in lab if not labels[f["frame_id"]]["boxes"]),
            "boxes_per_class": {c: boxes.get(c, 0) for c in classes},
            "clips_colour": sum(1 for c in cs if c["modality"] == "colour"),
            "clips_thermal": sum(1 for c in cs if c["modality"] == "thermal"),
            "recorded_from": min((c["recorded_at"] for c in cs), default=None),
            "recorded_to": max((c["recorded_at"] for c in cs), default=None),
        }
    out["recording_time_sources"] = dict(Counter(c["recorded_at_source"] for c in clips))
    return out


def _save_detections(path: Path, evals: list[FrameEval], name: str) -> None:
    write_json(path, {"model": name, "frames": {f.frame_id: {"boxes": f.det_boxes, "scores": f.det_scores,
                                                            "classes": f.det_classes} for f in evals}})


def evaluate(project: Project, run: str | None = None, log=print) -> dict:
    cfg = load_config(project.config_path)
    ecfg = cfg["evaluate"]
    classes = class_list(cfg)
    targets = set(cfg["classes"]["targets"])
    manifest = load_manifest(project)
    clips = load_clips(project)
    labels = load_labels(project)
    run_dir = project.run_dir(run)
    device = pick_device(cfg["train"]["device"])

    frames = {s: [f for f in manifest if f["split"] == s and f["frame_id"] in labels] for s in ("val", "test")}
    if not frames["test"]:
        raise SitetuneError("no labelled frames in the test split; nothing to evaluate")
    if not frames["val"]:
        raise SitetuneError("no labelled frames in the validation split; the threshold cannot be chosen")
    eligible, excluded = eligible_test_clips(clips, manifest, labels)
    clip_by_id = {c["clip_id"]: c for c in clips}
    hours = sum(clip_by_id[c]["duration_s"] for c in eligible) / 3600.0
    paths = {f["frame_id"]: f["path"] for f in manifest}

    detectors = {"fine_tuned": ProjectDetector.from_run(run_dir, ecfg["score_floor"], device)}
    cmap = cfg["baseline"].get("coco_class_map") or {}
    if cmap:
        detectors["generic_pretrained"] = ProjectDetector.coco_baseline(cfg["model"]["arch"], cmap,
                                                                       ecfg["score_floor"], device)
    results, evals = {}, {}
    for key, det in detectors.items():
        log(f"  running {det.name} on {len(frames['val'])} val + {len(frames['test'])} test frames")
        ev = {}
        for s in ("val", "test"):
            preds = det.predict_paths([project.root / f["path"] for f in frames[s]])
            ev[s] = make_frame_evals(frames[s], labels, preds)
            apply_matching(ev[s], ecfg["iou_threshold"])
            _save_detections(project.eval_dir / f"detections_{key}_{s}.json", ev[s], det.name)
        evals[key] = ev
        res = model_test_metrics(ev["val"], ev["test"], classes, targets, ecfg["target_detection_rate"],
                                 eligible, clips, hours,
                                 evaluable_classes=list(cmap) if key == "generic_pretrained" else None)
        res["name"] = det.name
        if key == "generic_pretrained":
            res["classes_not_detectable"] = [c for c in classes if c not in cmap]
            res["coco_class_map"] = cmap
        results[key] = res

    alert = None
    log_path = cfg["baseline"].get("alert_log")
    if log_path:
        alerts = bl.load_alert_log(project.root / log_path)
        alert = bl.compare_alert_log(alerts, clips, evals["fine_tuned"]["test"], eligible, targets,
                                     cfg["baseline"]["alert_match_seconds"],
                                     results["fine_tuned"]["threshold"]["threshold"])
        alert.update(file=str(log_path), synthetic=bool(cfg["baseline"].get("alert_log_is_synthetic")),
                     match_seconds=cfg["baseline"]["alert_match_seconds"])
        if alert["unmatched_sources"]:
            log(f"  WARNING: {alert['alerts_unmatched_source']} alert(s) name files not in the footage: "
                f"{', '.join(alert['unmatched_sources'][:5])}")

    base = evals.get("generic_pretrained", {}).get("test")
    examples = select_examples(evals["fine_tuned"]["test"], base, results["fine_tuned"]["threshold"]["threshold"],
                               results.get("generic_pretrained", {}).get("threshold", {}).get("threshold"),
                               targets, paths, ecfg["examples_per_section"])
    run_info = read_json(run_dir / "run.json") if (run_dir / "run.json").exists() else {"run": run_dir.name}
    evaluation = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": {"customer": cfg["project"]["customer"], "site": cfg["project"]["site"],
                    "demo": bool(cfg["project"].get("demo"))},
        "run": run_info,
        "settings": {"iou_threshold": ecfg["iou_threshold"], "target_detection_rate": ecfg["target_detection_rate"],
                     "score_floor": ecfg["score_floor"], "targets": sorted(targets),
                     "distractors": cfg["classes"]["distractors"]},
        "test_footage": {"clips_total": sum(1 for c in clips if c["split"] == "test"),
                         "clips_evaluated_for_false_alarms": len(eligible), "hours_evaluated": hours,
                         "excluded_clips": excluded},
        "models": results,
        "alert_log": alert,
    }
    write_json(project.eval_dir / "evaluation.json", evaluation)
    write_json(project.eval_dir / "data_summary.json", data_summary(cfg, clips, manifest, labels))
    write_json(project.eval_dir / "examples.json", examples)

    for key, r in results.items():
        t = r["test"]
        thr = r["threshold"]["threshold"]
        log(f"  {r['name']}: threshold {thr if thr is None else round(thr, 3)} "
            f"(target {'reached' if r['threshold']['reached'] else 'NOT reached'} on validation); test detection "
            f"rate {_pct(t['detection_rate'])}, false alarms/hour {_num(t['false_alarms_per_hour'])}, "
            f"mAP@0.5 {_num(t['map50'])}")
    if alert:
        log(f"  customer alert log: {alert['false_alarms']} false of {alert['alerts_evaluated']} test alerts, "
            f"false alarms/hour {_num(alert['false_alarms_per_hour'])}")
    if excluded:
        log(f"  note: {len(excluded)} test clip(s) not fully labelled were left out of false alarms per hour")
    log(f"  wrote {project.rel(project.eval_dir / 'evaluation.json')}")
    return evaluation


def _pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _num(v):
    return "n/a" if v is None else f"{v:.3g}"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
