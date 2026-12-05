import random

import pytest

from sitetune.metrics import (FrameEval, apply_matching, average_precision, false_alarm_events, iou_matrix,
                              match_frame, per_class_metrics, per_hour, pooled_detections, recall_at,
                              select_threshold)

TARGETS = {"person", "vehicle"}


def test_iou_basic():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert m[0, 0] == pytest.approx(1.0)
    assert m[0, 1] == pytest.approx(50 / 150)
    assert m[0, 2] == 0.0
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)


def test_matching_greedy_by_score_same_class_only():
    gt = [[0, 0, 10, 10]]
    # two overlapping detections of the right class: the higher score wins, the other is a false positive
    m = match_frame([[0, 0, 10, 10], [1, 0, 11, 10]], [0.6, 0.9], ["person", "person"], gt, ["person"])
    assert m == [-1, 0]
    # wrong class never matches
    assert match_frame([[0, 0, 10, 10]], [0.9], ["vehicle"], gt, ["person"]) == [-1]


def test_matching_iou_threshold_is_inclusive():
    # IoU exactly 0.5: [0,0,10,10] vs [0,0,10,20] -> 100/200
    assert match_frame([[0, 0, 10, 20]], [0.9], ["person"], [[0, 0, 10, 10]], ["person"], 0.5) == [0]
    assert match_frame([[0, 0, 10, 21]], [0.9], ["person"], [[0, 0, 10, 10]], ["person"], 0.5) == [-1]


def test_average_precision_hand_computed():
    # 3 ground-truth boxes; detections TP, FP, TP, FP in score order
    # recall 1/3,1/3,2/3,2/3; precision 1,1/2,2/3,1/2 -> AP = 1/3*1 + 1/3*2/3 = 5/9
    ap = average_precision([0.9, 0.8, 0.7, 0.6], [True, False, True, False], 3)
    assert ap == pytest.approx(5 / 9)
    assert average_precision([0.9], [True], 1) == pytest.approx(1.0)
    assert average_precision([], [], 2) == 0.0
    assert average_precision([0.5], [False], 0) is None


def _thr_bruteforce(scores, tps, n_gt, target):
    for s in sorted(set(scores), reverse=True):
        if recall_at(scores, tps, n_gt, s) >= target:
            return s
    return None


def test_select_threshold_examples():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    tps = [True, False, True, True, False]
    assert select_threshold(scores, tps, 4, 0.5)["threshold"] == 0.7
    r = select_threshold(scores, tps, 4, 0.75)
    assert (r["threshold"], r["recall"], r["reached"]) == (0.6, 0.75, True)
    r = select_threshold(scores, tps, 4, 1.0)
    assert r["reached"] is False and r["threshold"] == 0.5 and r["recall"] == 0.75


def test_select_threshold_ties_pass_together():
    r = select_threshold([0.9, 0.8, 0.8], [True, True, False], 2, 1.0)
    assert r["threshold"] == 0.8 and r["reached"]


def test_select_threshold_no_ground_truth_or_no_detections():
    assert select_threshold([0.9], [False], 0, 0.9)["threshold"] is None
    r = select_threshold([], [], 5, 0.9)
    assert r["threshold"] is None and r["reached"] is False


@pytest.mark.parametrize("seed", range(25))
def test_select_threshold_is_highest_meeting_target(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 40)
    scores = [round(rng.random(), 2) for _ in range(n)]  # rounding creates ties
    tps = [rng.random() < 0.6 for _ in range(n)]
    n_gt = sum(tps) + rng.randint(0, 5)
    target = rng.choice([0.5, 0.8, 0.9, 1.0])
    r = select_threshold(scores, tps, n_gt, target)
    expect = _thr_bruteforce(scores, tps, n_gt, target)
    if expect is None:
        assert r["reached"] is False and r["threshold"] == min(scores)
    else:
        assert r["reached"] and r["threshold"] == expect
        assert recall_at(scores, tps, n_gt, r["threshold"]) >= target
        assert all(recall_at(scores, tps, n_gt, s) < target for s in set(scores) if s > r["threshold"])


def _f(fid, clip, ts, gt=(), dets=()):
    f = FrameEval(fid, clip, ts, [g[1] for g in gt], [g[0] for g in gt],
                  [d[1] for d in dets], [d[2] for d in dets], [d[0] for d in dets])
    return f


BOX = [0, 0, 10, 10]
FAR = [50, 50, 60, 60]


def test_false_alarm_events_are_runs_of_consecutive_frames():
    fa = ("person", FAR, 0.9)           # unmatched target detection
    frames = [
        _f("a3", "A", 3.0, dets=[fa]),   # deliberately out of order
        _f("a0", "A", 0.0, dets=[fa]),
        _f("a1", "A", 1.0, dets=[fa]),
        _f("a2", "A", 2.0),
        _f("a4", "A", 4.0),
        _f("b0", "B", 0.0, dets=[fa]),
    ]
    apply_matching(frames)
    r = false_alarm_events(frames, 0.5, TARGETS)
    assert r["events"] == 3            # A: [0,1], [3]; B: [0]
    assert r["frames_with_false_alarm"] == 4


def test_false_alarm_excludes_matched_below_threshold_and_distractors():
    frames = [
        _f("m", "A", 0.0, gt=[("person", BOX)], dets=[("person", BOX, 0.9)]),  # true detection
        _f("l", "A", 1.0, dets=[("person", FAR, 0.3)]),                        # below threshold
        _f("d", "A", 2.0, dets=[("animal", FAR, 0.99)]),                       # distractor class: not an alert
        _f("k", "A", 3.0, gt=[("animal", BOX)], dets=[("person", BOX, 0.8)]),  # person on a kangaroo: alarm
    ]
    apply_matching(frames)
    r = false_alarm_events(frames, 0.5, TARGETS)
    assert r["events"] == 1 and r["frames_with_false_alarm"] == 1


def test_false_alarms_per_hour():
    assert per_hour(3, 0.5) == pytest.approx(6.0)
    assert per_hour(0, 2.0) == 0.0
    assert per_hour(3, 0.0) is None
    assert per_hour(None, 1.0) is None


def test_per_class_and_pooled_metrics():
    frames = [
        _f("1", "A", 0, gt=[("person", BOX)], dets=[("person", BOX, 0.9), ("person", FAR, 0.4)]),
        _f("2", "A", 1, gt=[("vehicle", BOX)], dets=[]),
    ]
    apply_matching(frames)
    pc = per_class_metrics(frames, ["person", "vehicle", "bird"], 0.5)
    assert pc["person"]["recall"] == 1.0 and pc["person"]["precision"] == 1.0
    assert pc["vehicle"]["recall"] == 0.0 and pc["vehicle"]["precision"] is None
    assert pc["bird"]["n_gt"] == 0 and pc["bird"]["ap50"] is None
    pc_low = per_class_metrics(frames, ["person"], 0.3)
    assert pc_low["person"]["precision"] == 0.5
    s, t, n = pooled_detections(frames, ["person", "vehicle"])
    assert n == 2 and recall_at(s, t, n, 0.5) == 0.5
