import pytest

from sitetune.baseline import (Alert, classify_alert, clip_segments, compare_alert_log, load_alert_log,
                               resolve_sources)
from sitetune.metrics import FrameEval, apply_matching
from sitetune.project import SitetuneError

T = {"person", "vehicle"}
BOX = [0, 0, 10, 10]


def _frames():
    # Test clip "T1", 30 s: kept frames at 0 s (person), 10 s (only an animal), 20 s (vehicle).
    fs = [
        FrameEval("T1/0", "T1", 0.0, [BOX], ["person"], [BOX], [0.9], ["person"]),
        FrameEval("T1/10", "T1", 10.0, [BOX], ["animal"], [], [], []),
        FrameEval("T1/20", "T1", 20.0, [BOX], ["vehicle"], [], [], []),
    ]
    apply_matching(fs)
    return fs


CLIPS = [
    {"clip_id": "T1", "source": "site/cam_a.mp4", "split": "test", "duration_s": 30.0},
    {"clip_id": "T2", "source": "cam_b.mp4", "split": "test", "duration_s": 60.0},   # not fully labelled
    {"clip_id": "R1", "source": "cam_c.mp4", "split": "train", "duration_s": 60.0},
]


def test_segments_extend_until_next_kept_frame():
    segs = clip_segments(_frames(), 30.0, T)
    assert [(s.start_s, s.end_s, s.has_target) for s in segs] == [(0, 10, True), (10, 20, False), (20, 30, True)]


@pytest.mark.parametrize("t,expected", [
    (5.0, "true"),            # covered by the person segment
    (15.0, "false"),          # window 13-17 only sees the animal-only segment
    (19.0, "true"),           # window 17-21 reaches the vehicle segment
    (9.0, "true"),            # window 7-11 touches the person segment
    (40.0, "unverifiable"),   # after the end of the clip
])
def test_alert_classification(t, expected):
    assert classify_alert(Alert("x", t, t), clip_segments(_frames(), 30.0, T), 2.0) == expected


def test_alert_with_end_time_uses_whole_interval():
    segs = clip_segments(_frames(), 30.0, T)
    assert classify_alert(Alert("x", 12.0, 25.0), segs, 0.0) == "true"


def test_resolve_sources_by_path_then_unique_name():
    alerts = [Alert("site/cam_a.mp4", 1, 1), Alert("cam_a.mp4", 1, 1), Alert("other/cam_b.mp4", 1, 1),
              Alert("missing.mp4", 1, 1)]
    mapping, unmatched = resolve_sources(alerts, {c["source"]: c["clip_id"] for c in CLIPS})
    assert mapping == {0: "T1", 1: "T1", 2: "T2"}
    assert unmatched == ["missing.mp4"]


def test_compare_alert_log_counts_and_rates():
    alerts = [
        Alert("site/cam_a.mp4", 5.0, 5.0),    # true
        Alert("site/cam_a.mp4", 15.0, 15.0),  # false (animal only)
        Alert("cam_a.mp4", 45.0, 45.0),       # unverifiable (beyond clip)
        Alert("cam_b.mp4", 5.0, 5.0),         # test clip, not fully labelled -> excluded
        Alert("cam_c.mp4", 5.0, 5.0),         # train clip -> ignored
        Alert("nope.mp4", 5.0, 5.0),          # unknown source
    ]
    r = compare_alert_log(alerts, CLIPS, _frames(), eligible={"T1"}, targets=T, tol=2.0, model_threshold=0.5)
    assert r["alerts_total"] == 6
    assert (r["true_alerts"], r["false_alarms"], r["unverifiable_alerts"]) == (1, 1, 1)
    assert r["alerts_in_excluded_clips"] == 1 and r["alerts_outside_test"] == 1
    assert r["alerts_unmatched_source"] == 1
    assert r["hours_evaluated"] == pytest.approx(30 / 3600)
    assert r["false_alarms_per_hour"] == pytest.approx(1 / (30 / 3600))
    # target events: [0,10) person and [20,30) vehicle. Alert at 5 hits the first; none reaches 20-30.
    assert r["target_events"] == 2
    assert r["events_detected_by_alert_log"] == 1
    # our model matched the person at 0 s but not the vehicle
    assert r["events_detected_by_model"] == 1 and r["event_detection_rate_model"] == 0.5


def test_compare_alert_log_without_threshold_reports_none_for_model():
    r = compare_alert_log([], CLIPS, _frames(), {"T1"}, T, 2.0, None)
    assert r["event_detection_rate_model"] is None and r["false_alarms_per_hour"] == 0.0


def test_load_alert_log_validates(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("source_file,timestamp_s,end_s,label\ncam.mp4,1.5,,x\ncam.mp4,2,3.5,y\n", encoding="utf-8")
    a = load_alert_log(p)
    assert (a[0].start_s, a[0].end_s, a[1].end_s) == (1.5, 1.5, 3.5)
    p.write_text("file,time\ncam.mp4,1\n", encoding="utf-8")
    with pytest.raises(SitetuneError):
        load_alert_log(p)
    p.write_text("source_file,timestamp_s,end_s\ncam.mp4,5,4\n", encoding="utf-8")
    with pytest.raises(SitetuneError):
        load_alert_log(p)
