"""ingest: extract frames from videos and images, dedup, record provenance, split by clip and time."""

from __future__ import annotations

import fnmatch
import hashlib
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import splits as splitlib
from .config import load_config
from .phash import hamming, phash
from .project import Project, SitetuneError, read_csv, read_json, write_csv, write_json

MANIFEST_FIELDS = ["frame_id", "clip_id", "source", "timestamp_s", "modality", "width", "height", "path", "split"]
CLIP_FIELDS = ["clip_id", "source", "kind", "modality", "recorded_at", "recorded_at_source", "duration_s",
               "fps", "frames_sampled", "frames_kept", "split"]


@dataclass
class Source:
    rel: str                      # path relative to the source folder (posix); a folder for image clips
    kind: str                     # "video" or "images"
    files: list[Path] = field(default_factory=list)


# --- frame preprocessing (shared with infer) --------------------------------

def is_grayscale_bgr(frame: np.ndarray, tol: int = 3) -> bool:
    if frame.ndim == 2 or frame.shape[2] == 1:
        return True
    f = frame.astype(np.int16)
    d = np.maximum(np.abs(f[..., 0] - f[..., 1]), np.abs(f[..., 1] - f[..., 2]))
    return float(np.mean(d <= tol)) >= 0.99


def thermal_stretch(gray: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    """Map the p_low percentile to 0 and p_high to 255, clipping outside."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, [p_low, p_high])
    if hi - lo < 1e-6:
        return np.zeros_like(gray, dtype=np.uint8)
    return np.clip((g - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                         Image.Resampling.BILINEAR)
    return img


def preprocess_bgr(frame: np.ndarray, thermal: bool, cfg: dict) -> Image.Image:
    """BGR (or single-channel) frame -> the PIL image the model sees on disk ('RGB' or 'L')."""
    tcfg = cfg["ingest"]["thermal"]
    if thermal:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = Image.fromarray(thermal_stretch(gray, tcfg["percentile_low"], tcfg["percentile_high"]), "L")
    else:
        if frame.dtype != np.uint8:  # e.g. 16-bit colour stills
            frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "RGB")
    return resize_max_side(img, cfg["ingest"]["max_side"])


def source_is_thermal(rel: str, first_frame: np.ndarray | None, cfg: dict) -> bool:
    tcfg = cfg["ingest"]["thermal"]
    low = rel.lower()
    if any(fnmatch.fnmatch(low, pat.lower()) for pat in tcfg.get("sources") or []):
        return True
    return bool(tcfg.get("auto_detect")) and first_frame is not None and is_grayscale_bgr(first_frame)


# --- discovery ----------------------------------------------------------------

def discover(source_dir: Path, cfg: dict) -> list[Source]:
    vexts = {e.lower() for e in cfg["ingest"]["video_extensions"]}
    iexts = {e.lower() for e in cfg["ingest"]["image_extensions"]}
    videos: list[Source] = []
    image_groups: dict[str, list[Path]] = {}
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        rel = p.relative_to(source_dir).as_posix()
        if ext in vexts:
            videos.append(Source(rel=rel, kind="video", files=[p]))
        elif ext in iexts:
            parent = p.parent.relative_to(source_dir).as_posix()
            image_groups.setdefault(parent, []).append(p)
    images = [Source(rel=(k if k != "." else "(root images)"), kind="images", files=sorted(v))
              for k, v in sorted(image_groups.items())]
    return videos + images


def make_clip_id(rel: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", rel).strip("_")[:40] or "clip"
    return f"{stem}_{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:6]}"


def _parse_time(text: str) -> float:
    dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # naive times: only their order matters
    return dt.timestamp()


def load_recording_times(source_dir: Path, cfg: dict) -> dict[str, str]:
    name = cfg["split"].get("recording_times_file")
    if not name:
        return {}
    path = source_dir / name
    if not path.exists():
        return {}
    rows = read_csv(path)
    out = {}
    for r in rows:
        if not r.get("source") or not r.get("recorded_at"):
            raise SitetuneError(f"{path.name}: every row needs 'source' and 'recorded_at' columns")
        _parse_time(r["recorded_at"])  # validate early
        out[r["source"].strip().replace("\\", "/")] = r["recorded_at"].strip()
    return out


def _recording_time(src: Source, times: dict[str, str]) -> tuple[float, str, str]:
    for key in (src.rel, Path(src.rel).name):
        if key in times:
            return _parse_time(times[key]), times[key], "recording_times_file"
    mtime = min(f.stat().st_mtime for f in src.files)
    iso = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    return mtime, iso, "file_mtime"


# --- extraction -----------------------------------------------------------------

def _save(img: Image.Image, out_dir: Path, ts: float, thermal: bool) -> tuple[Path, str]:
    ms = int(round(ts * 1000))
    name = f"t{ms:010d}." + ("png" if thermal else "jpg")
    path = out_dir / name
    if thermal:
        img.save(path)
    else:
        img.save(path, quality=95)
    return path, f"{ms:010d}"


class VideoSampler:
    """Yield (timestamp_s, frame) at sample_fps; afterwards n_frames and fps describe the whole video."""

    def __init__(self, path: Path, sample_fps: float):
        self.path = path
        self.sample_fps = sample_fps
        self.n_frames = 0
        self.fps = 0.0

    def __iter__(self):
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise SitetuneError(f"cannot open video {self.path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps <= 0:
            cap.release()
            raise SitetuneError(f"{self.path.name}: video reports no frame rate; cannot timestamp frames")
        self.fps = fps
        idx = 0
        next_t = 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = idx / fps
                if t + 1e-9 >= next_t:
                    yield t, frame
                    while next_t <= t + 1e-9:
                        next_t += 1.0 / self.sample_fps
                idx += 1
        finally:
            cap.release()
            self.n_frames = idx


def ingest(project: Project, source_dir: Path | None = None, log=print) -> dict:
    cfg = load_config(project.config_path)
    source_dir = Path(source_dir) if source_dir else project.raw_dir
    if not source_dir.exists():
        raise SitetuneError(f"source folder {source_dir} does not exist")
    sources = discover(source_dir, cfg)
    if not sources:
        raise SitetuneError(f"no videos or images found under {source_dir}")
    times = load_recording_times(source_dir, cfg)
    icfg = cfg["ingest"]

    old_ids: set[str] = set()
    if project.labels_path.exists():
        old_ids = set(read_json(project.labels_path).get("frames", {}).keys())

    if project.frames_dir.exists():
        shutil.rmtree(project.frames_dir)
    project.frames_dir.mkdir(parents=True)

    frames: list[dict] = []
    clips: list[dict] = []
    fallback_mtime = []
    for src in sources:
        clip_id = make_clip_id(src.rel)
        out_dir = project.frames_dir / clip_id
        out_dir.mkdir(parents=True)
        rec_ts, rec_iso, rec_src = _recording_time(src, times)
        if rec_src == "file_mtime":
            fallback_mtime.append(src.rel)

        sampled = kept = 0
        last_hash: int | None = None
        thermal: bool | None = None
        clip_frames: list[dict] = []

        sampler = None
        if src.kind == "video":
            stream = sampler = VideoSampler(src.files[0], icfg["sample_fps"])
        else:
            def _images(files=src.files):
                for i, f in enumerate(files):
                    arr = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                    if arr is None:
                        raise SitetuneError(f"cannot read image {f}")
                    if arr.ndim == 3 and arr.shape[2] == 4:
                        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                    if arr.dtype != np.uint8:  # 16-bit radiometric thermal: keep the full range for the stretch
                        arr = arr.astype(np.float32)
                    yield i / icfg["image_sequence_fps"], arr
            stream = _images()

        for ts, frame in stream:
            if thermal is None:
                thermal = source_is_thermal(src.rel, frame if frame.dtype == np.uint8 else None, cfg)
                if frame.dtype != np.uint8 and frame.ndim == 2:
                    thermal = True
            sampled += 1
            img = preprocess_bgr(frame, thermal, cfg)
            h = phash(img)
            if last_hash is not None and hamming(h, last_hash) <= icfg["dedup_max_distance"]:
                continue
            last_hash = h
            path, stamp = _save(img, out_dir, ts, thermal)
            kept += 1
            clip_frames.append({
                "frame_id": f"{clip_id}/{stamp}", "clip_id": clip_id, "source": src.rel,
                "timestamp_s": f"{ts:.3f}", "modality": "thermal" if thermal else "colour",
                "width": img.width, "height": img.height, "path": project.rel(path),
            })

        if sampler is not None:
            fps = sampler.fps
            duration = sampler.n_frames / fps
        else:
            fps = icfg["image_sequence_fps"]
            duration = len(src.files) / fps
        frames.extend(clip_frames)
        clips.append({
            "clip_id": clip_id, "source": src.rel, "kind": src.kind,
            "modality": "thermal" if thermal else "colour",
            "recorded_at": rec_iso, "recorded_at_source": rec_src, "_ts": rec_ts,
            "duration_s": f"{duration:.3f}", "fps": f"{fps:.3f}",
            "frames_sampled": sampled, "frames_kept": kept,
        })
        log(f"  {src.rel}: {'thermal' if thermal else 'colour'}, {duration:.1f}s, "
            f"sampled {sampled}, kept {kept} after dedup")

    infos = [splitlib.ClipInfo(c["clip_id"], c["_ts"], float(c["duration_s"])) for c in clips]
    try:
        split_map = splitlib.assign_splits(infos, cfg["split"]["train"], cfg["split"]["val"], cfg["split"]["test"])
        splitlib.check_disjoint(split_map)
    except splitlib.SplitError as e:
        raise SitetuneError(str(e)) from e
    clip_split = {cid: s for s, ids in split_map.items() for cid in ids}
    for c in clips:
        c["split"] = clip_split[c["clip_id"]]
        c.pop("_ts")
    for fr in frames:
        fr["split"] = clip_split[fr["clip_id"]]

    write_csv(project.manifest_path, frames, MANIFEST_FIELDS)
    write_csv(project.clips_path, clips, CLIP_FIELDS)
    write_json(project.splits_path, {
        "method": "clips ordered by recording time; each clip assigned by the midpoint of its footage "
                  "along cumulative duration; clips never divided",
        "fractions": {k: cfg["split"][k] for k in splitlib.SPLITS},
        **split_map,
    })

    if fallback_mtime:
        log(f"WARNING: no recording time given for {len(fallback_mtime)} source(s); used file modified time. "
            f"Add them to {cfg['split']['recording_times_file']} if that time is not the recording time.")
    if old_ids:
        lost = old_ids - {f["frame_id"] for f in frames}
        if lost:
            log(f"WARNING: {len(lost)} labelled frame(s) no longer exist after re-ingest; "
                f"their labels will be ignored. Did the source or sampling settings change?")

    summary = {s: {"clips": len(split_map[s]),
                   "frames": sum(1 for f in frames if f["split"] == s),
                   "hours": sum(float(c["duration_s"]) for c in clips if c["split"] == s) / 3600.0}
               for s in splitlib.SPLITS}
    log("Split: " + ", ".join(f"{s} {v['clips']} clips / {v['frames']} frames" for s, v in summary.items()))
    return summary


def load_manifest(project: Project) -> list[dict]:
    project.require(project.manifest_path, "Run `sitetune ingest` first.")
    rows = read_csv(project.manifest_path)
    for r in rows:
        r["timestamp_s"] = float(r["timestamp_s"])
        r["width"] = int(r["width"])
        r["height"] = int(r["height"])
    return rows


def load_clips(project: Project) -> list[dict]:
    project.require(project.clips_path, "Run `sitetune ingest` first.")
    rows = read_csv(project.clips_path)
    for r in rows:
        r["duration_s"] = float(r["duration_s"])
        r["frames_kept"] = int(r["frames_kept"])
        r["frames_sampled"] = int(r["frames_sampled"])
    return rows
