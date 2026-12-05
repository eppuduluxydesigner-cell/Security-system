"""Ingest end to end on tiny synthetic videos: provenance, dedup, thermal handling and leak-free splits."""

import cv2
import numpy as np
import pytest
from PIL import Image

from sitetune.cli import init_project
from sitetune.ingest import ingest, load_clips, load_manifest, thermal_stretch
from sitetune.phash import hamming, phash
from sitetune.project import read_json


def _video(path, frames, fps=5):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def _scene(seed, h=96, w=128):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    for _ in range(6):
        x, y = rng.integers(0, w - 30), rng.integers(0, h - 30)
        img[y:y + 30, x:x + 30] = rng.integers(0, 255, 3)
    return img


@pytest.fixture()
def project(tmp_path):
    p = init_project(tmp_path / "proj", log=lambda m: None)
    raw = p.raw_dir
    names = ["cam_a.mp4", "cam_b.mp4", "cam_c.mp4", "cam_d.mp4", "cam_e.mp4", "thermal_f.mp4"]
    for i, n in enumerate(names):
        if n.startswith("thermal"):
            g = cv2.cvtColor(_scene(100 + i), cv2.COLOR_BGR2GRAY)
            frames = [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)] * 20
        elif n == "cam_c.mp4":
            frames = [_scene(7)] * 20                        # static: dedup should keep one frame
        else:
            frames = [_scene(i * 10 + k // 5) for k in range(20)]  # scene changes every second
        _video(raw / n, frames)
    # recording times in the reverse order of the file names
    rows = "\n".join(f"{n},2026-01-0{9 - i}T08:00:00" for i, n in enumerate(names))
    (raw / "recording_times.csv").write_text("source,recorded_at\n" + rows + "\n", encoding="utf-8")
    ingest(p, log=lambda m: None)
    return p


def test_no_clip_or_frame_in_two_splits(project):
    clips = load_clips(project)
    frames = load_manifest(project)
    splits = read_json(project.splits_path)
    seen = {}
    for s in ("train", "val", "test"):
        for cid in splits[s]:
            assert cid not in seen, f"{cid} in {seen.get(cid)} and {s}"
            seen[cid] = s
    assert set(seen) == {c["clip_id"] for c in clips}
    clip_split = {c["clip_id"]: c["split"] for c in clips}
    for f in frames:
        assert f["split"] == clip_split[f["clip_id"]] == seen[f["clip_id"]]


def test_splits_follow_recording_time_not_file_names(project):
    clips = load_clips(project)
    by = {s: [c["recorded_at"] for c in clips if c["split"] == s] for s in ("train", "val", "test")}
    assert max(by["train"]) < min(by["val"]) <= max(by["val"]) < min(by["test"])
    assert all(c["recorded_at_source"] == "recording_times_file" for c in clips)
    # the alphabetically first file was recorded last, so it must be in test
    assert next(c for c in clips if c["source"] == "cam_a.mp4")["split"] == "test"


def test_provenance_dedup_and_thermal(project):
    clips = {c["source"]: c for c in load_clips(project)}
    frames = load_manifest(project)
    assert clips["cam_c.mp4"]["frames_sampled"] == 4 and clips["cam_c.mp4"]["frames_kept"] == 1
    assert clips["cam_a.mp4"]["frames_kept"] == 4
    assert clips["thermal_f.mp4"]["modality"] == "thermal"
    assert clips["cam_a.mp4"]["duration_s"] == pytest.approx(4.0)
    for f in frames:
        assert f["source"] in clips and 0 <= f["timestamp_s"] < 4.0
        img = Image.open(project.root / f["path"])
        assert img.mode == ("L" if f["modality"] == "thermal" else "RGB")
    assert sorted(f["timestamp_s"] for f in frames if f["source"] == "cam_a.mp4") == [0.0, 1.0, 2.0, 3.0]


def test_reingest_is_repeatable(project):
    before = [f["frame_id"] for f in load_manifest(project)]
    ingest(project, log=lambda m: None)
    assert [f["frame_id"] for f in load_manifest(project)] == before


def test_thermal_stretch_percentiles():
    g = np.arange(0, 1000, dtype=np.float32).reshape(10, 100)
    out = thermal_stretch(g, 1, 99)
    assert out.min() == 0 and out.max() == 255 and out.dtype == np.uint8


def test_phash_distances():
    a = Image.fromarray(_scene(1))
    noisy = Image.fromarray(np.clip(_scene(1).astype(int) + np.random.default_rng(0).normal(0, 4, (96, 128, 3)),
                                    0, 255).astype(np.uint8))
    other = Image.fromarray(_scene(2))
    assert hamming(phash(a), phash(a)) == 0
    assert hamming(phash(a), phash(noisy)) <= 6
    assert hamming(phash(a), phash(other)) > 10
