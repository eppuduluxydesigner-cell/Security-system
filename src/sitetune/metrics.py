"""Detection metrics. Pure functions, no I/O, unit-tested.

Definitions (also in PLAN.md and the report):

* A detection matches a ground-truth box of the same class with IoU >= iou_thr.
  Matching is greedy in descending score order, one detection per box. Because
  higher-scored detections claim boxes first, matching once at the score floor
  gives the correct true/false flags at every higher threshold.
* Detection rate = pooled recall over target classes.
* A false alarm is a target-class detection at or above the threshold that
  matches nothing. A false-alarm event is a run of consecutive frames of one
  clip that each contain at least one false alarm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FrameEval:
    frame_id: str
    clip_id: str
    timestamp_s: float
    gt_boxes: list[list[float]]
    gt_classes: list[str]
    det_boxes: list[list[float]] = field(default_factory=list)
    det_scores: list[float] = field(default_factory=list)
    det_classes: list[str] = field(default_factory=list)
    det_matched: list[int] = field(default_factory=list)   # index of matched gt box, or -1


def iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_frame(det_boxes, det_scores, det_classes, gt_boxes, gt_classes, iou_thr: float = 0.5) -> list[int]:
    """Greedy same-class matching in descending score order. Returns matched gt index per detection or -1."""
    matched = [-1] * len(det_boxes)
    if not det_boxes or not gt_boxes:
        return matched
    ious = iou_matrix(det_boxes, gt_boxes)
    taken = [False] * len(gt_boxes)
    order = sorted(range(len(det_boxes)), key=lambda i: (-det_scores[i], i))
    for d in order:
        best, best_iou = -1, iou_thr
        for g in range(len(gt_boxes)):
            if taken[g] or gt_classes[g] != det_classes[d]:
                continue
            if ious[d, g] >= best_iou:
                best, best_iou = g, ious[d, g]
        if best >= 0:
            taken[best] = True
            matched[d] = best
    return matched


def apply_matching(frames: list[FrameEval], iou_thr: float = 0.5) -> None:
    for f in frames:
        f.det_matched = match_frame(f.det_boxes, f.det_scores, f.det_classes, f.gt_boxes, f.gt_classes, iou_thr)


def average_precision(scores: list[float], is_tp: list[bool], n_gt: int) -> float | None:
    """All-point interpolated AP (area under the monotone precision envelope)."""
    if n_gt == 0:
        return None
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    tp = np.asarray(is_tp, dtype=np.float64)[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def class_detections(frames: list[FrameEval], cls: str) -> tuple[list[float], list[bool], int]:
    scores, tps, n_gt = [], [], 0
    for f in frames:
        n_gt += sum(1 for c in f.gt_classes if c == cls)
        for s, c, m in zip(f.det_scores, f.det_classes, f.det_matched):
            if c == cls:
                scores.append(s)
                tps.append(m >= 0)
    return scores, tps, n_gt


def per_class_metrics(frames: list[FrameEval], classes: list[str], threshold: float | None) -> dict:
    out = {}
    for c in classes:
        scores, tps, n_gt = class_detections(frames, c)
        row = {"n_gt": n_gt, "ap50": average_precision(scores, tps, n_gt),
               "precision": None, "recall": None, "tp": None, "fp": None}
        if threshold is not None:
            tp = sum(1 for s, t in zip(scores, tps) if s >= threshold and t)
            fp = sum(1 for s, t in zip(scores, tps) if s >= threshold and not t)
            row.update(tp=tp, fp=fp, recall=(tp / n_gt) if n_gt else None,
                       precision=(tp / (tp + fp)) if (tp + fp) else None)
        out[c] = row
    return out


def pooled_detections(frames: list[FrameEval], classes: list[str]) -> tuple[list[float], list[bool], int]:
    scores, tps, n_gt = [], [], 0
    for c in classes:
        s, t, n = class_detections(frames, c)
        scores += s
        tps += t
        n_gt += n
    return scores, tps, n_gt


def recall_at(scores: list[float], is_tp: list[bool], n_gt: int, threshold: float) -> float | None:
    if n_gt == 0:
        return None
    return sum(1 for s, t in zip(scores, is_tp) if s >= threshold and t) / n_gt


def select_threshold(scores: list[float], is_tp: list[bool], n_gt: int, target: float) -> dict:
    """Highest score threshold whose recall (detection rate) is at least `target`.

    Thresholds are inclusive (a detection counts if score >= threshold) and the
    candidates are the detection scores themselves. If no threshold reaches the
    target, the lowest candidate is returned with reached=False.
    """
    if n_gt == 0:
        return {"threshold": None, "recall": None, "reached": False,
                "reason": "no target objects in the validation split"}
    if not scores:
        return {"threshold": None, "recall": 0.0, "reached": False,
                "reason": "the model made no target-class detections on the validation split"}
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp_cum = 0
    best_reached = None
    i = 0
    while i < len(order):
        s = scores[order[i]]
        while i < len(order) and scores[order[i]] == s:  # consume ties: they all pass together
            tp_cum += 1 if is_tp[order[i]] else 0
            i += 1
        if tp_cum / n_gt >= target - 1e-12:
            best_reached = (s, tp_cum / n_gt)
            break
    if best_reached is not None:
        return {"threshold": float(best_reached[0]), "recall": best_reached[1], "reached": True, "reason": None}
    lowest = float(min(scores))
    return {"threshold": lowest, "recall": tp_cum / n_gt, "reached": False,
            "reason": "the target detection rate cannot be reached at any threshold; the lowest threshold is used"}


def frame_has_false_alarm(f: FrameEval, threshold: float, targets: set[str]) -> bool:
    return any(c in targets and s >= threshold and m < 0
               for s, c, m in zip(f.det_scores, f.det_classes, f.det_matched))


def _by_clip(frames: list[FrameEval]) -> dict[str, list[FrameEval]]:
    clips: dict[str, list[FrameEval]] = {}
    for f in frames:
        clips.setdefault(f.clip_id, []).append(f)
    for v in clips.values():
        v.sort(key=lambda f: f.timestamp_s)
    return clips


def false_alarm_events(frames: list[FrameEval], threshold: float, targets: set[str]) -> dict:
    """Count false-alarm events: runs of consecutive frames (per clip, in time order) with a false alarm."""
    events, fa_frames = 0, 0
    examples = []
    for clip_id, fs in sorted(_by_clip(frames).items()):
        in_run = False
        for f in fs:
            has = frame_has_false_alarm(f, threshold, targets)
            if has:
                fa_frames += 1
                if not in_run:
                    events += 1
                    examples.append(f.frame_id)
            in_run = has
    return {"events": events, "frames_with_false_alarm": fa_frames, "event_start_frames": examples}


def per_hour(count: int | None, hours: float | None) -> float | None:
    if count is None or hours is None or hours <= 0:
        return None
    return count / hours


def target_events(frames: list[FrameEval], targets: set[str]) -> list[dict]:
    """Runs of consecutive frames (per clip) that contain at least one target ground-truth box."""
    out = []
    for clip_id, fs in sorted(_by_clip(frames).items()):
        run: list[FrameEval] = []
        for f in fs + [None]:
            has = f is not None and any(c in targets for c in f.gt_classes)
            if has:
                run.append(f)
            elif run:
                out.append({"clip_id": clip_id, "start_s": run[0].timestamp_s, "end_s": run[-1].timestamp_s,
                            "frames": run})
                run = []
    return out


def event_detected_by_model(event: dict, threshold: float, targets: set[str]) -> bool:
    return any(c in targets and s >= threshold and m >= 0
               for f in event["frames"] for s, c, m in zip(f.det_scores, f.det_classes, f.det_matched))
