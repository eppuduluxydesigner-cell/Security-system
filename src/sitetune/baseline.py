"""Customer alert-log baseline and event-level comparison. Pure functions, unit-tested.

Footage representation: ingest keeps a frame only when the scene changed, so
each kept frame stands for the footage from its timestamp until the next kept
frame (or the clip end). Those spans are called segments here.

Alert classification (alert window = [start - tol, end + tol]):
  * true          an overlapping segment contains a target object
  * false         overlapping segments exist and none contains a target
  * unverifiable  no labelled segment overlaps the window (e.g. outside the clip)

A target event is a run of consecutive segments containing a target object.
The customer's system detects it if any alert window overlaps the event; our
model detects it if any frame in the event has a matched target detection at
or above the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .metrics import FrameEval, event_detected_by_model
from .project import SitetuneError, read_csv


@dataclass
class Alert:
    source_file: str
    start_s: float
    end_s: float
    label: str = ""


@dataclass
class Segment:
    frame: FrameEval
    start_s: float
    end_s: float
    has_target: bool


def load_alert_log(path: Path) -> list[Alert]:
    if not path.exists():
        raise SitetuneError(f"alert log {path} not found (baseline.alert_log in project.yaml)")
    rows = read_csv(path)
    if rows and not {"source_file", "timestamp_s"} <= set(rows[0].keys()):
        raise SitetuneError(f"{path.name}: needs columns source_file,timestamp_s (optional end_s,label)")
    out = []
    for i, r in enumerate(rows, start=2):
        try:
            start = float(r["timestamp_s"])
            end = float(r["end_s"]) if r.get("end_s") not in (None, "") else start
        except ValueError as e:
            raise SitetuneError(f"{path.name} line {i}: bad time value ({e})") from e
        if end < start:
            raise SitetuneError(f"{path.name} line {i}: end_s is before timestamp_s")
        out.append(Alert(r["source_file"].strip().replace("\\", "/"), start, end, (r.get("label") or "").strip()))
    return out


def clip_segments(frames: list[FrameEval], duration_s: float, targets: set[str]) -> list[Segment]:
    fs = sorted(frames, key=lambda f: f.timestamp_s)
    segs = []
    for i, f in enumerate(fs):
        end = fs[i + 1].timestamp_s if i + 1 < len(fs) else max(duration_s, f.timestamp_s)
        segs.append(Segment(f, f.timestamp_s, end, any(c in targets for c in f.gt_classes)))
    return segs


def _overlaps(seg: Segment, lo: float, hi: float) -> bool:
    # segment covers [start, end); a zero-length final segment still covers its own instant
    return seg.start_s <= hi and (seg.end_s > lo or (seg.end_s == seg.start_s and seg.start_s >= lo))


def classify_alert(alert: Alert, segments: list[Segment], tol: float) -> str:
    lo, hi = alert.start_s - tol, alert.end_s + tol
    hit = [s for s in segments if _overlaps(s, lo, hi)]
    if not hit:
        return "unverifiable"
    return "true" if any(s.has_target for s in hit) else "false"


def segment_events(segments: list[Segment]) -> list[list[Segment]]:
    events, run = [], []
    for s in segments:
        if s.has_target:
            run.append(s)
        elif run:
            events.append(run)
            run = []
    if run:
        events.append(run)
    return events


def resolve_sources(alerts: list[Alert], clip_sources: dict[str, str]) -> tuple[dict[int, str], list[str]]:
    """Map each alert to a clip id by relative path, falling back to a unique file name."""
    by_rel = dict(clip_sources)
    names: dict[str, list[str]] = {}
    for rel, cid in clip_sources.items():
        names.setdefault(Path(rel).name, []).append(cid)
    mapping, unmatched = {}, set()
    for i, a in enumerate(alerts):
        if a.source_file in by_rel:
            mapping[i] = by_rel[a.source_file]
        elif len(names.get(Path(a.source_file).name, [])) == 1:
            mapping[i] = names[Path(a.source_file).name][0]
        else:
            unmatched.add(a.source_file)
    return mapping, sorted(unmatched)


def compare_alert_log(alerts: list[Alert], clips: list[dict], frames: list[FrameEval], eligible: set[str],
                      targets: set[str], tol: float, model_threshold: float | None) -> dict:
    """Evaluate the customer's alert log on the test split, and our model on the same events.

    clips: rows from clips.csv (clip_id, source, split, duration_s); eligible: fully labelled test clip ids.
    """
    clip_by_id = {c["clip_id"]: c for c in clips}
    mapping, unmatched = resolve_sources(alerts, {c["source"]: c["clip_id"] for c in clips})
    by_clip: dict[str, list[FrameEval]] = {}
    for f in frames:
        by_clip.setdefault(f.clip_id, []).append(f)
    segs = {cid: clip_segments(by_clip.get(cid, []), clip_by_id[cid]["duration_s"], targets) for cid in eligible}

    counts = {"true": 0, "false": 0, "unverifiable": 0}
    outside_test = in_excluded = 0
    alerts_by_clip: dict[str, list[Alert]] = {}
    for i, a in enumerate(alerts):
        cid = mapping.get(i)
        if cid is None:
            continue
        if clip_by_id[cid]["split"] != "test":
            outside_test += 1
            continue
        if cid not in eligible:
            in_excluded += 1
            continue
        alerts_by_clip.setdefault(cid, []).append(a)
        counts[classify_alert(a, segs[cid], tol)] += 1

    n_events = det_alert = det_model = 0
    for cid in sorted(eligible):
        for ev in segment_events(segs[cid]):
            n_events += 1
            lo, hi = ev[0].start_s, ev[-1].end_s
            if any(a.start_s - tol <= hi and a.end_s + tol >= lo for a in alerts_by_clip.get(cid, [])):
                det_alert += 1
            if model_threshold is not None and event_detected_by_model(
                    {"frames": [s.frame for s in ev]}, model_threshold, targets):
                det_model += 1

    hours = sum(clip_by_id[c]["duration_s"] for c in eligible) / 3600.0
    evaluated = counts["true"] + counts["false"] + counts["unverifiable"]
    return {
        "alerts_total": len(alerts),
        "alerts_unmatched_source": len(alerts) - len(mapping),
        "unmatched_sources": unmatched,
        "alerts_outside_test": outside_test,
        "alerts_in_excluded_clips": in_excluded,
        "alerts_evaluated": evaluated,
        "true_alerts": counts["true"],
        "false_alarms": counts["false"],
        "unverifiable_alerts": counts["unverifiable"],
        "hours_evaluated": hours,
        "false_alarms_per_hour": (counts["false"] / hours) if hours > 0 else None,
        "target_events": n_events,
        "events_detected_by_alert_log": det_alert,
        "event_detection_rate_alert_log": (det_alert / n_events) if n_events else None,
        "events_detected_by_model": det_model if model_threshold is not None else None,
        "event_detection_rate_model": (det_model / n_events) if (n_events and model_threshold is not None) else None,
    }
