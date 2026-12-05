"""infer: annotated video plus an events file, raising an alert only when a detection persists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .detector import ProjectDetector, image_to_tensor, pick_device
from .ingest import preprocess_bgr, source_is_thermal
from .project import Project, SitetuneError, read_json, write_csv, write_json

EVENT_FIELDS = ["event_id", "class", "start_s", "alert_s", "end_s", "peak_score", "frames_detected"]


@dataclass
class _State:
    streak: list          # (t, score) of the current run of consecutive frames with a detection
    active: dict | None   # the open event
    absent: int = 0


def persistence_events(frames: list[tuple[float, dict[str, float]]], classes: list[str],
                       persistence: int, clear: int) -> list[dict]:
    """Turn per-frame detections into alert events.

    frames: (timestamp_s, {class: max score at or above threshold}) for every processed frame, in order.
    An alert opens when a class is present in `persistence` consecutive frames (start_s = first of them,
    alert_s = the frame where it fired) and closes after `clear` consecutive frames without it
    (end_s = the last frame it was present).
    """
    if persistence < 1 or clear < 1:
        raise ValueError("persistence and clear must be at least 1")
    states = {c: _State([], None) for c in classes}
    events: list[dict] = []

    def close(c: str) -> None:
        ev = states[c].active
        events.append(ev)
        states[c].active = None

    for t, present in frames:
        for c in classes:
            st = states[c]
            if c in present:
                s = present[c]
                st.absent = 0
                if st.active is not None:
                    st.active["end_s"] = t
                    st.active["peak_score"] = max(st.active["peak_score"], s)
                    st.active["frames_detected"] += 1
                else:
                    st.streak.append((t, s))
                    if len(st.streak) >= persistence:
                        st.active = {"class": c, "start_s": st.streak[0][0], "alert_s": t, "end_s": t,
                                     "peak_score": max(x[1] for x in st.streak),
                                     "frames_detected": len(st.streak)}
                        st.streak = []
            else:
                st.streak = []
                if st.active is not None:
                    st.absent += 1
                    if st.absent >= clear:
                        close(c)
                        st.absent = 0
    for c in classes:
        if states[c].active is not None:
            close(c)
    events.sort(key=lambda e: (e["alert_s"], e["class"]))
    for i, e in enumerate(events, 1):
        e["event_id"] = i
    return events


def resolve_threshold(project: Project, run_dir: Path, cfg: dict, log=print) -> tuple[float, str]:
    path = project.eval_dir / "evaluation.json"
    if path.exists():
        ev = read_json(path)
        thr = ev["models"]["fine_tuned"]["threshold"]["threshold"]
        if ev.get("run", {}).get("run") == run_dir.name and thr is not None:
            return float(thr), "chosen on validation by `sitetune evaluate`"
        log("  note: eval/evaluation.json is for a different run or has no threshold; not using it")
    if cfg["infer"].get("threshold") is not None:
        return float(cfg["infer"]["threshold"]), "infer.threshold in project.yaml"
    raise SitetuneError("no alert threshold: run `sitetune evaluate` for this run, or set infer.threshold")


COLOURS = [(60, 180, 75), (230, 25, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240)]


def infer(project: Project, video: Path, run: str | None = None, log=print) -> Path:
    cfg = load_config(project.config_path)
    icfg = cfg["infer"]
    targets = list(cfg["classes"]["targets"])
    run_dir = project.run_dir(run)
    device = pick_device(cfg["train"]["device"])
    thr, thr_source = resolve_threshold(project, run_dir, cfg, log)
    det = ProjectDetector.from_run(run_dir, min(thr, cfg["evaluate"]["score_floor"]), device)
    classes_all = list(det.label_names.values())

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SitetuneError(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        raise SitetuneError(f"{video.name}: video reports no frame rate")
    stride = max(1, int(icfg["frame_stride"]))
    out_dir = project.infer_dir / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    per_frame: list[tuple[float, dict[str, float]]] = []
    thermal = None
    active_hist: dict[str, int] = {c: 0 for c in targets}
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride:
                idx += 1
                continue
            t = idx / fps
            if thermal is None:
                thermal = source_is_thermal(video.name, frame, cfg)
            img = preprocess_bgr(frame, thermal, cfg)
            pred = det.predict_tensors([image_to_tensor(img)])[0]
            present: dict[str, float] = {}
            for b, s, c in zip(pred["boxes"], pred["scores"], pred["classes"]):
                if s >= thr and c in targets:
                    present[c] = max(present.get(c, 0.0), s)
            per_frame.append((t, present))

            canvas = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
            for b, s, c in zip(pred["boxes"], pred["scores"], pred["classes"]):
                if s < thr:
                    continue
                col = COLOURS[classes_all.index(c) % len(COLOURS)]
                x1, y1, x2, y2 = (int(round(v)) for v in b)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
                cv2.putText(canvas, f"{c} {s:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                            cv2.LINE_AA)
            # Live banner mirrors the persistence rule so the video shows exactly when an alert would fire.
            for c in targets:
                active_hist[c] = active_hist[c] + 1 if c in present else 0
            firing = [c for c in targets if active_hist[c] >= icfg["persistence_frames"]]
            if firing:
                cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 22), (0, 0, 200), -1)
                cv2.putText(canvas, "ALERT: " + ", ".join(firing), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{t:7.2f}s", (6, canvas.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / stride, (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    events = persistence_events(per_frame, targets, int(icfg["persistence_frames"]), int(icfg["clear_frames"]))
    for e in events:
        for k in ("start_s", "alert_s", "end_s"):
            e[k] = round(e[k], 3)
        e["peak_score"] = round(e["peak_score"], 4)
    write_csv(out_dir / "events.csv", events, EVENT_FIELDS)
    write_json(out_dir / "events.json", {
        "video": str(video), "run": run_dir.name, "threshold": thr, "threshold_source": thr_source,
        "persistence_frames": icfg["persistence_frames"], "clear_frames": icfg["clear_frames"],
        "frame_stride": stride, "frames_processed": len(per_frame), "fps": fps, "events": events,
    })
    log(f"  {len(per_frame)} frames processed, {len(events)} alert event(s); threshold {thr:.3f} ({thr_source})")
    log(f"  wrote {project.rel(out_dir / 'annotated.mp4')}, events.csv, events.json")
    return out_dir
