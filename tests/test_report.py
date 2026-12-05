"""The report must show exactly the numbers in eval/, and 'not available' when one is missing."""

import copy

from sitetune.project import Project, write_json
from sitetune.report import NA, build_report, compare_phrase, fmt_hours, fmt_num, fmt_pct

PER_CLASS = {"person": {"n_gt": 40, "ap50": 0.8123, "precision": 0.75, "recall": 0.9, "tp": 36, "fp": 12},
             "animal": {"n_gt": 9, "ap50": None, "precision": None, "recall": None, "tp": None, "fp": None}}


def _model(fa_h, rate, thr=0.42, reached=True):
    return {"name": "m", "threshold": {"threshold": thr, "recall": 0.91, "reached": reached, "reason": None,
                                       "chosen_on": "validation", "target_detection_rate": 0.9},
            "validation": {"target_objects": 30, "detection_rate": 0.91},
            "test": {"target_objects": 40, "detection_rate": rate, "false_alarm_events": 7,
                     "frames_with_false_alarm": 9, "frames_evaluated_for_false_alarms": 100, "hours_evaluated": 2.5,
                     "false_alarms_per_hour": fa_h, "target_events": 10, "target_events_detected": 9,
                     "event_detection_rate": 0.9, "map50": 0.8123, "per_class": copy.deepcopy(PER_CLASS)}}


def _project(tmp_path, ev_overrides=None):
    p = Project.at(tmp_path)
    ev = {"generated_at": "2026-06-01T00:00:00+00:00",
          "project": {"customer": "Acme Mining", "site": "Pit <3>", "demo": False},
          "run": {"run": "r1", "arch": "fasterrcnn_resnet50_fpn_v2", "best_epoch": 4},
          "settings": {"iou_threshold": 0.5, "target_detection_rate": 0.9, "score_floor": 0.05,
                       "targets": ["person"], "distractors": ["animal"]},
          "test_footage": {"clips_total": 3, "clips_evaluated_for_false_alarms": 3, "hours_evaluated": 2.5,
                           "excluded_clips": []},
          "models": {"fine_tuned": _model(4.8, 0.925), "generic_pretrained": _model(37.2, 0.95, thr=0.6)},
          "alert_log": None}
    ev["models"]["generic_pretrained"]["classes_not_detectable"] = []
    for path, value in (ev_overrides or {}).items():
        cur = ev
        keys = path.split(".")
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = value
    split = {"clips": 3, "hours": 2.5, "frames_sampled": 900, "frames_kept": 100, "frames_labelled": 100,
             "frames_labelled_empty": 20, "boxes_per_class": {"person": 40, "animal": 9}, "clips_colour": 3,
             "clips_thermal": 0, "recorded_from": "2026-01-01T00:00:00", "recorded_to": "2026-01-02T00:00:00"}
    ds = {"classes": {"targets": ["person"], "distractors": ["animal"]}, "sample_fps": 1.0, "dedup_max_distance": 6,
          "splits": {"train": split, "val": split, "test": split}, "recording_time_sources": {"recording_times_file": 9}}
    write_json(p.eval_dir / "evaluation.json", ev)
    write_json(p.eval_dir / "data_summary.json", ds)
    write_json(p.eval_dir / "examples.json", {"false_alarms_removed": [], "remaining_failures": []})
    return p


def test_formatters():
    assert fmt_pct(None) == NA and fmt_pct(0.925) == "92.5%"
    assert fmt_num(None) == NA and fmt_num(4.8) == "4.8" and fmt_num(1234.5) == "1,234"
    assert fmt_hours(0.5) == "30.0 minutes" and fmt_hours(2.5) == "2.5 hours" and fmt_hours(None) == NA


def test_compare_phrase_follows_the_numbers():
    assert compare_phrase(4.8, 37.2, True, "false alarms").startswith("fewer")
    assert compare_phrase(40.0, 37.2, True, "false alarms").startswith("more")
    assert "(worse)" in compare_phrase(0.8, 0.9, False, "detection rate")
    assert NA in compare_phrase(None, 1.0, True, "x")


def test_report_shows_the_numbers_from_the_evaluation_file(tmp_path):
    html = build_report(_project(tmp_path), log=lambda m: None).read_text(encoding="utf-8")
    assert ">4.8<" in html and ">37.2<" in html                 # false alarms per hour, both models
    assert "92.5%" in html and "95.0%" in html                  # detection rates
    assert "0.812" in html                                       # AP from the file
    assert "fewer false alarms per hour (better)" in html
    assert "Pit &lt;3&gt;" in html and "<3>" not in html          # customer text is escaped
    assert "Demonstration report" not in html


def test_missing_values_print_not_available(tmp_path):
    p = _project(tmp_path, {"models.fine_tuned.test.false_alarms_per_hour": None,
                            "models.fine_tuned.test.detection_rate": None})
    html = build_report(p, log=lambda m: None).read_text(encoding="utf-8")
    assert f">{NA}<" in html
    assert f"a comparison of false alarms per hour is {NA}" in html


def test_changed_numbers_change_the_report(tmp_path):
    p = _project(tmp_path, {"models.fine_tuned.test.false_alarms_per_hour": 61.7})
    html = build_report(p, log=lambda m: None).read_text(encoding="utf-8")
    assert ">61.7<" in html and ">4.8<" not in html
    assert "more false alarms per hour (worse)" in html


def test_threshold_not_reached_and_demo_banners(tmp_path):
    p = _project(tmp_path, {"models.fine_tuned.threshold.reached": False, "project.demo": True})
    html = build_report(p, log=lambda m: None).read_text(encoding="utf-8")
    assert "could not reach the target detection rate" in html
    assert "Demonstration report" in html


def test_report_is_self_contained(tmp_path):
    html = build_report(_project(tmp_path), log=lambda m: None).read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html and "<script" not in html
