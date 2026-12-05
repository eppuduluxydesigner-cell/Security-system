"""prelabel (pretrained detector -> Label Studio tasks) and import (Label Studio export -> labels.json).

Label Studio stores rectangles as percentages of the image size:
value = {x, y, width, height} in [0, 100], plus rectanglelabels = [class].
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from xml.sax.saxutils import quoteattr

from .config import class_list, load_config
from .project import Project, SitetuneError, read_json, write_json

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c",
           "#fabebe", "#008080", "#e6beff", "#9a6324"]


# --- prelabel ---------------------------------------------------------------------

def label_config_xml(classes: list[str]) -> str:
    labels = "\n".join(f'    <Label value={quoteattr(c)} background="{PALETTE[i % len(PALETTE)]}"/>'
                       for i, c in enumerate(classes))
    return ("<View>\n  <Header value=\"$frame_id\"/>\n  <Image name=\"image\" value=\"$image\" zoom=\"true\"/>\n"
            f"  <RectangleLabels name=\"label\" toName=\"image\">\n{labels}\n  </RectangleLabels>\n</View>\n")


def _to_ls_result(box, cls, score, w, h, idx) -> dict:
    x1, y1, x2, y2 = box
    return {"id": f"p{idx}", "type": "rectanglelabels", "from_name": "label", "to_name": "image",
            "original_width": w, "original_height": h, "score": round(score, 4),
            "value": {"x": 100 * x1 / w, "y": 100 * y1 / h, "width": 100 * (x2 - x1) / w,
                      "height": 100 * (y2 - y1) / h, "rotation": 0, "rectanglelabels": [cls]}}


def prelabel(project: Project, run: str | None = None, log=print) -> Path:
    from .detector import ProjectDetector, pick_device
    from .ingest import load_manifest

    cfg = load_config(project.config_path)
    frames = load_manifest(project)
    classes = class_list(cfg)
    device = pick_device(cfg["train"]["device"])
    thr = cfg["prelabel"]["score_threshold"]
    if run:
        det = ProjectDetector.from_run(project.run_dir(run), thr, device)
    else:
        det = ProjectDetector.coco_baseline(cfg["model"]["arch"], cfg["baseline"]["coco_class_map"], thr, device)
        unmapped = [c for c in classes if c not in (cfg["baseline"]["coco_class_map"] or {})]
        if unmapped:
            log(f"  no pretrained proposals for {', '.join(unmapped)} (no COCO equivalent): draw these by hand")

    labelled = set()
    if project.labels_path.exists():
        labelled = set(read_json(project.labels_path)["frames"])

    preds = det.predict_paths([project.root / f["path"] for f in frames])
    tasks, n_boxes = [], 0
    for fr, p in zip(frames, preds):
        result = [_to_ls_result(b, c, s, fr["width"], fr["height"], k)
                  for k, (b, c, s) in enumerate(zip(p["boxes"], p["classes"], p["scores"])) if c in classes]
        n_boxes += len(result)
        tasks.append({
            "data": {"image": f"/data/local-files/?d={fr['path']}", "frame_id": fr["frame_id"],
                     "split": fr["split"], "source": fr["source"], "timestamp_s": fr["timestamp_s"],
                     "already_labelled": fr["frame_id"] in labelled},
            "predictions": [{"model_version": det.name, "result": result}],
        })
    out = project.labelling_dir / "tasks.json"
    write_json(out, tasks)
    (project.labelling_dir / "label_config.xml").write_text(label_config_xml(classes), encoding="utf-8")
    log(f"  wrote {len(tasks)} tasks with {n_boxes} proposed boxes to {project.rel(out)}")
    log(f"  labelling interface: {project.rel(project.labelling_dir / 'label_config.xml')} (see README: Labelling)")
    return out


# --- import ------------------------------------------------------------------------

def _frame_id_for_task(task: dict, by_path: dict[str, str]) -> str | None:
    data = task.get("data") or {}
    if data.get("frame_id"):
        return str(data["frame_id"])
    image = str(data.get("image") or "")
    q = parse_qs(urlparse(image).query).get("d")
    path = unquote(q[0]) if q else image
    return by_path.get(path.replace("\\", "/").lstrip("/"))


def _pick_annotation(task: dict) -> dict | None:
    anns = [a for a in (task.get("annotations") or []) if not a.get("was_cancelled")]
    if not anns:
        return None
    return max(anns, key=lambda a: (str(a.get("updated_at") or a.get("created_at") or ""), a.get("id") or 0))


def validate_export(tasks, manifest: dict[str, dict], classes: list[str]) -> tuple[dict, list[str], dict]:
    """Validate a Label Studio JSON export against the manifest and class list.

    Returns (frames, problems, stats). `frames` maps frame_id -> {"boxes": [[x1,y1,x2,y2] px], "classes": [...]}
    and includes frames labelled as empty. Unannotated or only-cancelled tasks are left out (unlabelled).
    """
    problems: list[str] = []
    stats = {"tasks": 0, "labelled": 0, "labelled_empty": 0, "unlabelled": 0, "boxes": 0,
             "multiple_annotations": 0, "ignored_results": 0}
    if not isinstance(tasks, list):
        return {}, ["export must be a JSON list of tasks (Label Studio 'JSON' export format)"], stats
    by_path = {m["path"]: fid for fid, m in manifest.items()}
    frames: dict[str, dict] = {}
    for n, task in enumerate(tasks):
        stats["tasks"] += 1
        where = f"task {task.get('id', n)}"
        fid = _frame_id_for_task(task, by_path)
        if fid is None or fid not in manifest:
            problems.append(f"{where}: frame not found in the manifest ({(task.get('data') or {}).get('frame_id') or (task.get('data') or {}).get('image')})")
            continue
        if fid in frames:
            problems.append(f"{where}: frame {fid} appears in more than one task")
            continue
        if len([a for a in (task.get("annotations") or []) if not a.get("was_cancelled")]) > 1:
            stats["multiple_annotations"] += 1
        ann = _pick_annotation(task)
        if ann is None:
            stats["unlabelled"] += 1
            continue
        W, H = manifest[fid]["width"], manifest[fid]["height"]
        boxes, labs = [], []
        for r in ann.get("result") or []:
            if r.get("type") != "rectanglelabels":
                stats["ignored_results"] += 1
                continue
            v = r.get("value") or {}
            ow, oh = r.get("original_width"), r.get("original_height")
            if ow is not None and oh is not None and (int(ow) != W or int(oh) != H):
                problems.append(f"{where} ({fid}): image size {ow}x{oh} does not match the frame {W}x{H}")
                continue
            names = v.get("rectanglelabels") or []
            if len(names) != 1:
                problems.append(f"{where} ({fid}): each box needs exactly one class, got {names}")
                continue
            if names[0] not in classes:
                problems.append(f"{where} ({fid}): class '{names[0]}' is not in the project class list")
                continue
            if abs(float(v.get("rotation") or 0)) > 1e-6:
                problems.append(f"{where} ({fid}): rotated boxes are not supported")
                continue
            try:
                x, y, w, h = (float(v[k]) for k in ("x", "y", "width", "height"))
            except (KeyError, TypeError, ValueError):
                problems.append(f"{where} ({fid}): box is missing x/y/width/height")
                continue
            x1, y1, x2, y2 = x * W / 100, y * H / 100, (x + w) * W / 100, (y + h) * H / 100
            if w <= 0 or h <= 0 or x2 - x1 < 1 or y2 - y1 < 1:
                problems.append(f"{where} ({fid}): box has no area")
                continue
            tol = 1.0
            if x1 < -tol or y1 < -tol or x2 > W + tol or y2 > H + tol:
                problems.append(f"{where} ({fid}): box {x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f} lies outside the {W}x{H} image")
                continue
            boxes.append([max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2)])
            labs.append(names[0])
        frames[fid] = {"boxes": boxes, "classes": labs}
        stats["labelled"] += 1
        stats["boxes"] += len(boxes)
        if not boxes:
            stats["labelled_empty"] += 1
    return frames, problems, stats


def import_labels(project: Project, export_path: Path, log=print) -> dict:
    from .ingest import load_manifest

    cfg = load_config(project.config_path)
    classes = class_list(cfg)
    manifest = {m["frame_id"]: m for m in load_manifest(project)}
    try:
        tasks = json.loads(Path(export_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SitetuneError(f"cannot read {export_path}: {e}") from e

    frames, problems, stats = validate_export(tasks, manifest, classes)
    if problems:
        shown = "\n  - ".join(problems[:50])
        more = f"\n  ... and {len(problems) - 50} more" if len(problems) > 50 else ""
        raise SitetuneError(f"label import rejected, nothing was written ({len(problems)} problem(s)):\n  - {shown}{more}")

    existing = read_json(project.labels_path)["frames"] if project.labels_path.exists() else {}
    kept_old = {fid: v for fid, v in existing.items()
                if fid in manifest and fid not in frames and all(c in classes for c in v["classes"])}
    merged = {**kept_old, **frames}
    write_json(project.labels_path, {
        "classes": classes,
        "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_import": str(Path(export_path).name),
        "frames": dict(sorted(merged.items())),
    })
    log(f"  imported {stats['labelled']} labelled frames ({stats['labelled_empty']} empty) with "
        f"{stats['boxes']} boxes; {stats['unlabelled']} tasks unlabelled")
    if stats["multiple_annotations"]:
        log(f"  note: {stats['multiple_annotations']} tasks had several annotations; the latest was used")
    if stats["ignored_results"]:
        log(f"  note: {stats['ignored_results']} non-rectangle results were ignored")
    log(f"  labels.json now covers {len(merged)} of {len(manifest)} frames")
    return stats


def load_labels(project: Project) -> dict[str, dict]:
    project.require(project.labels_path, "Run `sitetune prelabel`, label in Label Studio, then `sitetune import`.")
    return read_json(project.labels_path)["frames"]
