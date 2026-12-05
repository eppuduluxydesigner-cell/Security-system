import pytest

from sitetune.infer import persistence_events

P = "person"


def _frames(pattern, cls=P, score=0.9):
    """'x' = detected, '.' = not; one frame per second."""
    return [(float(i), {cls: score} if ch == "x" else {}) for i, ch in enumerate(pattern)]


def test_single_frame_flickers_never_alert():
    assert persistence_events(_frames("x.x.x.x.x"), [P], 3, 2) == []


def test_alert_fires_on_nth_consecutive_frame_and_closes_after_clear_frames():
    ev = persistence_events(_frames("..xxxx..........."), [P], 3, 2)
    assert len(ev) == 1
    e = ev[0]
    assert (e["start_s"], e["alert_s"], e["end_s"], e["frames_detected"]) == (2.0, 4.0, 5.0, 4)


def test_short_gap_does_not_split_an_event():
    ev = persistence_events(_frames("xxx.xx.xxx"), [P], 3, 2)
    assert len(ev) == 1 and ev[0]["end_s"] == 9.0  # gaps of 1 frame are shorter than clear=2


def test_long_gap_splits_events_and_open_event_closes_at_end():
    ev = persistence_events(_frames("xxx...xxx"), [P], 3, 2)
    assert [(e["start_s"], e["end_s"]) for e in ev] == [(0.0, 2.0), (6.0, 8.0)]
    assert [e["event_id"] for e in ev] == [1, 2]


def test_classes_are_independent_and_peak_score_tracked():
    frames = [(0.0, {P: 0.6}), (1.0, {P: 0.95, "vehicle": 0.7}), (2.0, {P: 0.7, "vehicle": 0.7}),
              (3.0, {"vehicle": 0.8})]
    ev = persistence_events(frames, [P, "vehicle"], 2, 1)
    by = {e["class"]: e for e in ev}
    assert by[P]["peak_score"] == 0.95 and by[P]["alert_s"] == 1.0
    assert by["vehicle"]["start_s"] == 1.0 and by["vehicle"]["end_s"] == 3.0


def test_persistence_one_alerts_immediately():
    assert len(persistence_events(_frames(".x."), [P], 1, 1)) == 1


def test_invalid_settings():
    with pytest.raises(ValueError):
        persistence_events([], [P], 0, 1)
