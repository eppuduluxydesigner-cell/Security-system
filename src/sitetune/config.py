"""project.yaml: the template written by `init`, loading, defaults and validation.

The commented template below is the single source of defaults: any key missing
from a project's file falls back to the value here.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .project import SitetuneError

TEMPLATE = """\
# sitetune project configuration. One file per customer job.
# Every stage reads its settings from here; nothing is hard-coded per customer.

project:
  customer: "{customer}"
  site: "{site}"
  demo: false            # true only for the bundled demo; the report then carries a banner

classes:
  # Things that should raise an alert.
  targets: [person, vehicle]
  # Known look-alikes we train on so the model learns NOT to alert on them.
  distractors: [animal, bird]

ingest:
  sample_fps: 1.0          # frames per second sampled from video
  image_sequence_fps: 1.0  # images in one folder are treated as a clip at this rate
  dedup_max_distance: 6    # perceptual-hash Hamming distance (0-64); <= this vs the previous kept frame is skipped
  max_side: 1280           # resize so the longest side is at most this (0 = never resize)
  video_extensions: [.mp4, .avi, .mov, .mkv, .m4v]
  image_extensions: [.jpg, .jpeg, .png, .bmp, .tif, .tiff]
  thermal:
    sources: ["thermal*", "*/thermal*", "*_thermal*", "*ir_*"]   # globs on the path relative to the source folder
    auto_detect: true      # also treat a source as thermal if its first frame has R == G == B
    percentile_low: 1.0
    percentile_high: 99.0

split:
  # Clips are ordered by recording time and divided by footage duration.
  train: 0.70
  val: 0.15
  test: 0.15
  recording_times_file: recording_times.csv   # optional, in the source folder: source,recorded_at

model:
  # fasterrcnn_mobilenet_v3_large_320_fpn (CPU/demo), fasterrcnn_mobilenet_v3_large_fpn,
  # fasterrcnn_resnet50_fpn_v2 (recommended on a GPU)
  arch: fasterrcnn_resnet50_fpn_v2

train:
  seed: 17
  device: auto             # auto, cpu or cuda
  epochs: 30
  batch_size: 4
  optimizer: sgd           # sgd or adamw
  lr: 0.01
  momentum: 0.9
  weight_decay: 0.0001
  warmup_iters: 100
  lr_drop_epochs: [20, 26] # multiply lr by 0.1 at these epochs
  num_workers: 0
  augment:
    hflip_p: 0.5
    brightness: 0.35       # brightness factor drawn from [1-x, 1+x]
    contrast: 0.35
    color_p: 0.8
    haze_p: 0.3
    blur_p: 0.3
    noise_p: 0.3

evaluate:
  iou_threshold: 0.5
  target_detection_rate: 0.90   # the fixed detection rate the alert threshold is chosen for (on validation)
  score_floor: 0.05             # detections below this are discarded before any metric
  examples_per_section: 6

baseline:
  # How the generic COCO-pretrained detector's classes map onto ours.
  # A class with no entry (for example a site-specific fault) cannot be detected by the baseline.
  coco_class_map:
    person: [person]
    vehicle: [car, truck, bus, motorcycle]
    animal: [dog, horse, sheep, cow, cat, bear, elephant, zebra, giraffe]
    bird: [bird]
  alert_log: null               # optional customer alert log CSV, path relative to the project folder
  alert_log_is_synthetic: false
  alert_match_seconds: 2.0      # an alert matches labelled frames within +/- this many seconds

prelabel:
  score_threshold: 0.3

infer:
  persistence_frames: 3    # a class must be detected in this many consecutive processed frames to alert
  clear_frames: 3          # an alert ends after this many consecutive processed frames without it
  frame_stride: 1          # process every Nth video frame
  threshold: null          # used only when no evaluation exists; otherwise the validated threshold is used

export:
  opset: 17
  verify_frames: 5
  box_tolerance_px: 1.0
  score_tolerance: 0.001
"""

SUPPORTED_ARCHS = (
    "fasterrcnn_mobilenet_v3_large_320_fpn",
    "fasterrcnn_mobilenet_v3_large_fpn",
    "fasterrcnn_resnet50_fpn_v2",
)

DEFAULTS: dict = yaml.safe_load(TEMPLATE.format(customer="", site=""))


def render_template(customer: str, site: str) -> str:
    return TEMPLATE.format(customer=customer.replace('"', "'"), site=site.replace('"', "'"))


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "coco_class_map":
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path) -> dict:
    if not path.exists():
        raise SitetuneError(f"{path} not found. Run `sitetune init` first.")
    try:
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise SitetuneError(f"{path} is not valid YAML: {e}") from e
    cfg = _merge(DEFAULTS, user)
    validate(cfg)
    return cfg


def class_list(cfg: dict) -> list[str]:
    """All classes in model order: targets first, then distractors."""
    return list(cfg["classes"]["targets"]) + list(cfg["classes"]["distractors"])


def validate(cfg: dict) -> None:
    problems: list[str] = []
    targets = cfg["classes"].get("targets") or []
    distractors = cfg["classes"].get("distractors") or []
    names = list(targets) + list(distractors)
    if not targets:
        problems.append("classes.targets must list at least one class")
    if len(set(names)) != len(names):
        problems.append("class names must be unique across targets and distractors")
    for n in names:
        if not isinstance(n, str) or not n.strip():
            problems.append(f"invalid class name {n!r}")
    s = cfg["split"]
    if abs(s["train"] + s["val"] + s["test"] - 1.0) > 1e-6:
        problems.append("split.train + split.val + split.test must equal 1.0")
    if min(s["train"], s["val"], s["test"]) <= 0:
        problems.append("every split fraction must be above 0")
    if cfg["model"]["arch"] not in SUPPORTED_ARCHS:
        problems.append(f"model.arch must be one of {', '.join(SUPPORTED_ARCHS)}")
    rate = cfg["evaluate"]["target_detection_rate"]
    if not 0 < rate <= 1:
        problems.append("evaluate.target_detection_rate must be in (0, 1]")
    if cfg["ingest"]["sample_fps"] <= 0:
        problems.append("ingest.sample_fps must be above 0")
    for k in cfg["baseline"].get("coco_class_map") or {}:
        if k not in names:
            problems.append(f"baseline.coco_class_map has '{k}', which is not in the class list")
    if cfg["infer"]["persistence_frames"] < 1 or cfg["infer"]["clear_frames"] < 1:
        problems.append("infer.persistence_frames and infer.clear_frames must be at least 1")
    if problems:
        raise SitetuneError("project.yaml problems:\n  - " + "\n  - ".join(problems))


def dump(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False)


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
