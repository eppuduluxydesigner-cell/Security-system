"""demo: download a small permissively licensed public dataset and run every stage end to end.

Data: Open Images V7 validation set (Google). Images are listed as CC BY 2.0
and annotations as CC BY 4.0. We keep only images whose licence field is CC BY
2.0 and record author and source for each in raw/ATTRIBUTION.csv.

The photos are turned into short synthetic "camera clips" so the video path,
dedup, timestamps and time-ordered splitting are all exercised. The human
labelling step is simulated by writing a Label Studio export from the Open
Images ground truth, which then goes through the real `import` command.
Nothing here pretends to be customer data; the report carries a demo banner.
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
import shutil
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .config import DEFAULTS
from .project import Project, SitetuneError, read_json, write_csv, write_json

BBOX_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
IMAGES_URL = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
CLASSES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/validation/{id}.jpg"
CC_BY_2 = "creativecommons.org/licenses/by/2.0"

# Open Images display names -> demo classes.
OI_CLASS_MAP = {
    "person": ["Person", "Man", "Woman", "Boy", "Girl"],
    "vehicle": ["Car", "Truck", "Bus", "Van", "Motorcycle", "Taxi", "Ambulance"],
    "animal": ["Dog", "Horse", "Cattle", "Sheep", "Goat", "Kangaroo", "Deer", "Cat", "Fox", "Camel", "Pig"],
    "bird": ["Bird", "Duck", "Goose", "Swan", "Eagle", "Owl", "Parrot", "Sparrow", "Falcon", "Chicken",
             "Magpie", "Woodpecker", "Raven"],
}
DEMO_CLASSES = {"targets": ["person", "vehicle"], "distractors": ["animal", "bird"]}

CANVAS_W, CANVAS_H = 640, 480
HOLD_S = 6          # each photo is shown for this long
VIDEO_FPS = 5
IMAGES_PER_CLIP = 5
SEED = 17


def _log(msg: str) -> None:
    print(msg, flush=True)


def _download(url: str, dest: Path, retries: int = 3) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sitetune-demo"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f)
            dest.with_suffix(".part").replace(dest)
            return dest
        except Exception as e:  # network errors vary by platform
            last = e
            time.sleep(1 + attempt)
    raise SitetuneError(f"download failed: {url}: {last}")


# --- dataset selection ---------------------------------------------------------

def select_images(cache: Path, n_images: int) -> list[dict]:
    _log("Downloading Open Images annotation files (about 40 MB, cached after the first run)...")
    classes_csv = _download(CLASSES_URL, cache / "oi_classes.csv")
    bbox_csv = _download(BBOX_URL, cache / "oi_boxes.csv")
    images_csv = _download(IMAGES_URL, cache / "oi_images.csv")

    name_to_mid = {}
    with open(classes_csv, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].startswith("/m/"):
                name_to_mid[row[1]] = row[0]
    mid_to_cls = {name_to_mid[n]: c for c, names in OI_CLASS_MAP.items() for n in names if n in name_to_mid}

    meta = {}
    with open(images_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if CC_BY_2 in (r.get("License") or "") and (r.get("Rotation") or "").strip() in ("0", "0.0"):
                meta[r["ImageID"]] = r

    boxes: dict[str, list] = defaultdict(list)
    rejected: set[str] = set()
    with open(bbox_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cls = mid_to_cls.get(r["LabelName"])
            if cls is None:
                continue
            iid = r["ImageID"]
            if iid not in meta:
                continue
            if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                rejected.add(iid)
                continue
            x1, x2, y1, y2 = (float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            boxes[iid].append((cls, x1, y1, x2, y2))

    candidates = []
    for iid, bs in boxes.items():
        if iid in rejected:
            continue
        bs = _dedupe_boxes(bs)
        if not 1 <= len(bs) <= 5:
            continue
        if min((b[3] - b[1]) * (b[4] - b[2]) for b in bs) < 0.015:
            continue
        primary = Counter(b[0] for b in bs).most_common(1)[0][0]
        candidates.append((hashlib.sha1(f"{SEED}{iid}".encode()).hexdigest(), iid, primary, bs))
    candidates.sort()

    # Object images: equal numbers per demo class; background images: the remaining fifth.
    per_class = (n_images * 4 // 5) // 4
    n_background = n_images - per_class * 4
    chosen, counts = [], Counter()
    for _, iid, primary, bs in candidates:
        if counts[primary] < per_class:
            chosen.append({"id": iid, "primary": primary, "boxes": bs, "meta": meta[iid]})
            counts[primary] += 1
        if len(chosen) >= per_class * 4:
            break
    if len(chosen) < 20:
        raise SitetuneError("too few suitable Open Images found; check the downloaded files")
    background = _select_background(cache, name_to_mid, meta, set(boxes) | rejected, n_background)
    chosen.extend(background)
    counts["background (no objects)"] = len(background)
    _log(f"Selected {len(chosen)} CC BY 2.0 images: {dict(counts)}")

    img_dir = cache / "images"
    for i, rec in enumerate(chosen):
        rec["path"] = _download(IMAGE_URL.format(id=rec["id"]), img_dir / f"{rec['id']}.jpg")
        if (i + 1) % 20 == 0:
            _log(f"  downloaded {i + 1}/{len(chosen)} images")
    return chosen


SCENERY = ["Building", "Tree", "House", "Skyscraper", "Tower", "Bridge"]
# Anything suggesting a person, animal or vehicle may be present, even if it was not boxed.
NOT_BACKGROUND = sorted({n for names in OI_CLASS_MAP.values() for n in names} | {
    "Animal", "Mammal", "Vehicle", "Land vehicle", "Human face", "Human head", "Human hand", "Human arm",
    "Human leg", "Human body", "Human eye", "Human hair", "Human mouth", "Human nose", "Human ear",
    "Human foot", "Human beard", "Clothing", "Footwear", "Bicycle", "Boat", "Aircraft", "Airplane",
    "Helicopter", "Train", "Toy", "Poster", "Billboard", "Sculpture", "Doll"})
LABELS_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels-boxable.csv"


def _select_background(cache: Path, name_to_mid: dict, meta: dict, has_our_boxes: set, n: int) -> list[dict]:
    """Scenes with a human-verified scenery label and no verified-present person/animal/vehicle label."""
    if n <= 0:
        return []
    labels_csv = _download(LABELS_URL, cache / "oi_labels.csv")
    scenery = {name_to_mid[n] for n in SCENERY if n in name_to_mid}
    banned = {name_to_mid[n] for n in NOT_BACKGROUND if n in name_to_mid}
    pos_scenery, pos_banned = set(), set()
    with open(labels_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Confidence"] != "1":
                continue
            if r["LabelName"] in banned:
                pos_banned.add(r["ImageID"])
            elif r["LabelName"] in scenery:
                pos_scenery.add(r["ImageID"])
    ids = sorted((pos_scenery - pos_banned - has_our_boxes) & set(meta),
                 key=lambda i: hashlib.sha1(f"{SEED}bg{i}".encode()).hexdigest())
    return [{"id": i, "primary": "background", "boxes": [], "meta": meta[i]} for i in ids[:n]]


def _dedupe_boxes(bs: list) -> list:
    """Open Images can box one object as both e.g. 'Person' and 'Man'; keep one per object."""
    out: list = []
    for b in bs:
        dup = False
        for o in out:
            if o[0] != b[0]:
                continue
            ix = max(0, min(b[3], o[3]) - max(b[1], o[1]))
            iy = max(0, min(b[4], o[4]) - max(b[2], o[2]))
            inter = ix * iy
            union = (b[3] - b[1]) * (b[4] - b[2]) + (o[3] - o[1]) * (o[4] - o[2]) - inter
            if union > 0 and inter / union > 0.7:
                dup = True
                break
        if not dup:
            out.append(b)
    return out


# --- synthetic clips ---------------------------------------------------------------

def _letterbox(img: Image.Image) -> tuple[np.ndarray, float, int, int]:
    scale = min(CANVAS_W / img.width, CANVAS_H / img.height)
    w, h = round(img.width * scale), round(img.height * scale)
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 110, dtype=np.uint8)
    ox, oy = (CANVAS_W - w) // 2, (CANVAS_H - h) // 2
    canvas[oy:oy + h, ox:ox + w] = np.asarray(img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))
    return canvas, scale, ox, oy


def build_clips(chosen: list[dict], raw_dir: Path) -> dict:
    rng = random.Random(SEED)
    nrng = np.random.default_rng(SEED)
    order = list(chosen)
    rng.shuffle(order)
    n_clips = len(order) // IMAGES_PER_CLIP
    n_thermal = max(1, n_clips // 4)
    thermal_idx = set(rng.sample(range(n_clips), n_thermal))

    raw_dir.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 3, 2, 5, 30, tzinfo=timezone.utc)
    time_order = list(range(n_clips))
    rng.shuffle(time_order)  # recording order differs from file-name order on purpose
    gt: dict = {}
    times, attribution = [], []
    for ci in range(n_clips):
        recs = order[ci * IMAGES_PER_CLIP:(ci + 1) * IMAGES_PER_CLIP]
        thermal = ci in thermal_idx
        name = f"{'thermal' if thermal else 'cam'}_{ci:02d}.mp4"
        writer = cv2.VideoWriter(str(raw_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS,
                                 (CANVAS_W, CANVAS_H))
        if not writer.isOpened():
            raise SitetuneError("OpenCV could not open an MP4 writer (mp4v)")
        segments = []
        for rec in recs:
            canvas, scale, ox, oy = _letterbox(Image.open(rec["path"]))
            W, H = Image.open(rec["path"]).size
            seg_boxes = [[c, ox + x1 * W * scale, oy + y1 * H * scale, ox + x2 * W * scale, oy + y2 * H * scale]
                         for c, x1, y1, x2, y2 in rec["boxes"]]
            segments.append({"image_id": rec["id"], "boxes": seg_boxes})
            bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
            if thermal:
                g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                bgr = cv2.cvtColor(255 - g if ci % 2 else g, cv2.COLOR_GRAY2BGR)  # some "white-hot", some "black-hot"
            for _ in range(HOLD_S * VIDEO_FPS):
                noise = nrng.normal(0, 3, bgr.shape)
                writer.write(np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8))
            m = rec["meta"]
            attribution.append({"clip": name, "image_id": rec["id"], "author": m.get("Author", ""),
                                "license": m.get("License", ""), "source": m.get("OriginalLandingURL", ""),
                                "title": m.get("Title", "")})
        writer.release()
        rec_time = base + timedelta(minutes=37 * time_order[ci])
        times.append({"source": name, "recorded_at": rec_time.isoformat()})
        gt[name] = {"hold_s": HOLD_S, "segments": segments, "thermal_style": thermal}
    write_csv(raw_dir / "recording_times.csv", times, ["source", "recorded_at"])
    write_csv(raw_dir / "ATTRIBUTION.csv", attribution, ["clip", "image_id", "author", "license", "source", "title"])
    (raw_dir / "README.txt").write_text(
        "Demo footage built by `sitetune demo` from Open Images V7 validation photos (CC BY 2.0; see "
        "ATTRIBUTION.csv). Each photo is held for a few seconds to imitate a camera clip. 'thermal_*' clips "
        "are grayscale conversions of colour photos, NOT real thermal footage.\n", encoding="utf-8")
    return gt


# --- simulated human labelling and a synthetic alert log -----------------------------

def _segment_for(gt_clip: dict, ts: float) -> dict | None:
    i = int(ts / gt_clip["hold_s"] + 1e-6)
    segs = gt_clip["segments"]
    return segs[i] if i < len(segs) else None


def simulate_labelstudio_export(project: Project, gt: dict, out_path: Path) -> Path:
    """Write what a labeller would export from Label Studio after correcting the pre-labels."""
    from .ingest import load_manifest

    tasks = []
    for i, fr in enumerate(load_manifest(project)):
        seg = _segment_for(gt[fr["source"]], fr["timestamp_s"])
        sx = fr["width"] / CANVAS_W
        sy = fr["height"] / CANVAS_H
        result = []
        for c, x1, y1, x2, y2 in (seg["boxes"] if seg else []):
            result.append({
                "id": f"r{i}_{len(result)}", "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                "original_width": fr["width"], "original_height": fr["height"],
                "value": {"x": 100 * x1 * sx / fr["width"], "y": 100 * y1 * sy / fr["height"],
                          "width": 100 * (x2 - x1) * sx / fr["width"], "height": 100 * (y2 - y1) * sy / fr["height"],
                          "rotation": 0, "rectanglelabels": [c]},
            })
        tasks.append({"id": i + 1, "data": {"image": f"/data/local-files/?d={fr['path']}", "frame_id": fr["frame_id"]},
                      "annotations": [{"id": i + 1, "was_cancelled": False, "result": result,
                                       "updated_at": "2026-03-10T00:00:00Z"}]})
    write_json(out_path, tasks)
    return out_path


def synthetic_alert_log(gt: dict, out_path: Path) -> Path:
    """A stand-in 'customer system' that alerts whenever anything is in view, animals and birds included."""
    rows = []
    for name, clip in sorted(gt.items()):
        for i, seg in enumerate(clip["segments"]):
            if seg["boxes"]:
                rows.append({"source_file": name, "timestamp_s": f"{i * clip['hold_s'] + 1.0:.1f}",
                             "label": "intrusion"})
    write_csv(out_path, rows, ["source_file", "timestamp_s", "label"])
    return out_path


# --- orchestration ----------------------------------------------------------------

def demo_config(epochs: int) -> dict:
    cfg = yaml.safe_load(yaml.safe_dump(DEFAULTS))
    cfg["project"].update({"customer": "Demo (public Open Images data)", "site": "Synthetic demo site", "demo": True})
    cfg["classes"] = dict(DEMO_CLASSES)
    cfg["ingest"]["max_side"] = 640
    # Some Open Images photos are black-and-white; only the 'thermal_*' clips should be treated as thermal.
    cfg["ingest"]["thermal"]["auto_detect"] = False
    cfg["model"]["arch"] = "fasterrcnn_mobilenet_v3_large_320_fpn"
    cfg["train"].update({"epochs": epochs, "batch_size": 4, "lr": 0.01, "warmup_iters": 30,
                         "lr_drop_epochs": [max(1, epochs - 3)], "device": "cpu"})
    cfg["baseline"].update({"alert_log": "customer_alerts.csv", "alert_log_is_synthetic": True})
    return cfg


def run_demo(demo_dir: Path, n_images: int = 120, epochs: int = 12) -> None:
    from .cli import init_project
    from .evaluate import evaluate
    from .export import export
    from .infer import infer
    from .ingest import ingest, load_clips
    from .labels import import_labels, prelabel
    from .report import build_report
    from .train import train

    t0 = time.time()
    demo_dir = Path(demo_dir).resolve()
    cache = demo_dir.parent / f".{demo_dir.name}_download_cache"
    _log(f"== sitetune demo in {demo_dir}")
    project = init_project(demo_dir, force=True, log=lambda m: None)
    project.config_path.write_text(
        "# Demo configuration written by `sitetune demo`. Run `sitetune init` for the documented template.\n"
        + yaml.safe_dump(demo_config(epochs), sort_keys=False), encoding="utf-8")

    _log("\n== 1. data")
    chosen = select_images(cache, n_images)
    if project.raw_dir.exists():
        shutil.rmtree(project.raw_dir)
    gt = build_clips(chosen, project.raw_dir)
    write_json(demo_dir / "demo_ground_truth.json", gt)
    synthetic_alert_log(gt, demo_dir / "customer_alerts.csv")

    _log("\n== 2. ingest")
    ingest(project)

    _log("\n== 3. prelabel (generic pretrained detector -> Label Studio tasks)")
    prelabel(project)
    _log("   simulating the human correction step from Open Images ground truth")
    export_path = simulate_labelstudio_export(project, gt, project.labelling_dir / "demo_labelstudio_export.json")
    import_labels(project, export_path)

    _log("\n== 4. train")
    train(project)

    _log("\n== 5. evaluate")
    evaluate(project)

    _log("\n== 6. infer (one test clip)")
    test_clip = next(c for c in load_clips(project) if c["split"] == "test" and c["kind"] == "video")
    infer(project, project.raw_dir / test_clip["source"])

    _log("\n== 7. report")
    report = build_report(project)

    _log("\n== 8. export")
    ok = export(project)

    _log(f"\nDemo finished in {(time.time() - t0) / 60:.1f} min. ONNX verification {'passed' if ok else 'FAILED'}.")
    _log(f"Report: {report}")
    if not ok:
        raise SitetuneError("ONNX export verification failed; see export/verification.json")
