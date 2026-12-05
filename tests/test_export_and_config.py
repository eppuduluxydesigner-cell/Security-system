import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from sitetune.config import DEFAULTS, load_config, render_template
from sitetune.export import compare_outputs
from sitetune.project import SitetuneError


def _d(rows):
    return {"scores": np.array([r[0] for r in rows], dtype=np.float32),
            "labels": np.array([r[1] for r in rows], dtype=np.int64),
            "boxes": np.array([r[2] for r in rows], dtype=np.float32).reshape(-1, 4)}


A = [(0.9, 1, [0, 0, 10, 10]), (0.5, 2, [20, 20, 40, 40])]


def test_identical_outputs_pass():
    r = compare_outputs(_d(A), _d(A), 1.0, 1e-3, 0.05)
    assert r["ok"] and r["max_box_diff_px"] == 0


def test_box_shift_and_label_change_fail():
    shifted = [(0.9, 1, [0, 0, 12, 10]), A[1]]
    assert not compare_outputs(_d(A), _d(shifted), 1.0, 1e-3, 0.05)["ok"]
    relabelled = [(0.9, 3, [0, 0, 10, 10]), A[1]]
    assert not compare_outputs(_d(A), _d(relabelled), 1.0, 1e-3, 0.05)["ok"]


def test_detection_at_the_score_floor_may_be_missing_on_one_side():
    edge = A + [(0.0505, 1, [50, 50, 60, 60])]
    assert compare_outputs(_d(edge), _d(A), 1.0, 1e-3, 0.05)["ok"]
    strong_extra = A + [(0.7, 1, [50, 50, 60, 60])]
    assert not compare_outputs(_d(A), _d(strong_extra), 1.0, 1e-3, 0.05)["ok"]


def test_template_is_valid_and_matches_defaults(tmp_path):
    p = tmp_path / "project.yaml"
    p.write_text(render_template("Acme", "Pit 3"), encoding="utf-8")
    cfg = load_config(p)
    assert cfg["project"]["customer"] == "Acme"
    assert cfg["train"]["seed"] == DEFAULTS["train"]["seed"] == 17


def test_partial_config_falls_back_to_defaults_and_validation_catches_mistakes(tmp_path):
    p = tmp_path / "project.yaml"
    p.write_text(yaml.safe_dump({"classes": {"targets": ["leaking pipe"], "distractors": []},
                                 "baseline": {"coco_class_map": {}}}), encoding="utf-8")
    cfg = load_config(p)
    assert cfg["classes"]["targets"] == ["leaking pipe"] and cfg["evaluate"]["iou_threshold"] == 0.5
    p.write_text(yaml.safe_dump({"split": {"train": 0.8, "val": 0.15, "test": 0.15}}), encoding="utf-8")
    with pytest.raises(SitetuneError, match="must equal 1.0"):
        load_config(p)
    p.write_text(yaml.safe_dump({"classes": {"targets": ["person"], "distractors": ["person"]}}), encoding="utf-8")
    with pytest.raises(SitetuneError, match="unique"):
        load_config(p)


def test_no_gpl_dependencies_installed():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_licenses.py"
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
