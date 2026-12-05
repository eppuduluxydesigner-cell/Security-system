import random

import pytest

from sitetune.splits import ClipInfo, SplitError, assign_splits, check_disjoint


def _clips(n, durations=None, shuffle_seed=0):
    durations = durations or [60.0] * n
    clips = [ClipInfo(f"c{i:02d}", recorded_at=1000.0 * i, duration_s=d) for i, d in enumerate(durations)]
    random.Random(shuffle_seed).shuffle(clips)  # input order must not matter
    return clips


def _all_ids(s):
    return [c for k in ("train", "val", "test") for c in s[k]]


@pytest.mark.parametrize("n", [3, 4, 5, 7, 10, 20, 57])
def test_every_clip_in_exactly_one_split(n):
    s = assign_splits(_clips(n))
    ids = _all_ids(s)
    assert sorted(ids) == sorted(f"c{i:02d}" for i in range(n))
    assert len(ids) == len(set(ids)), "a clip appears in two splits"
    check_disjoint(s)
    assert all(s[k] for k in ("train", "val", "test")), "a split is empty"


@pytest.mark.parametrize("n", [3, 4, 6, 10, 33])
def test_time_order_train_before_val_before_test(n):
    clips = _clips(n, durations=[random.Random(i).uniform(5, 300) for i in range(n)], shuffle_seed=n)
    t = {c.clip_id: c.recorded_at for c in clips}
    s = assign_splits(clips)
    assert max(t[c] for c in s["train"]) < min(t[c] for c in s["val"])
    assert max(t[c] for c in s["val"]) < min(t[c] for c in s["test"])


def test_proportions_follow_footage_duration():
    s = assign_splits(_clips(100))
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (70, 15, 15)


def test_long_clip_is_not_divided_and_is_placed_by_its_midpoint():
    # A 10-hour clip in the middle: its midpoint (50% of footage) falls in train. Everything after it
    # lies beyond 85%, so validation would be empty; the short first test clip is moved to validation,
    # not the 10-hour clip.
    durations = [600.0] * 10 + [36000.0] + [600.0] * 10
    s = assign_splits(_clips(len(durations), durations))
    assert "c10" in s["train"]
    assert s["val"] == ["c11"]
    assert s["test"] == [f"c{i}" for i in range(12, 21)]
    check_disjoint(s)


def test_fewer_than_three_clips_is_an_error():
    with pytest.raises(SplitError):
        assign_splits(_clips(2))


def test_deterministic_with_ties_in_recording_time():
    clips = [ClipInfo(f"x{i}", 0.0, 10.0) for i in range(8)]
    a = assign_splits(clips)
    b = assign_splits(list(reversed(clips)))
    assert a == b


def test_check_disjoint_detects_leak():
    with pytest.raises(SplitError):
        check_disjoint({"train": ["a", "b"], "val": ["b"], "test": ["c"]})
    with pytest.raises(SplitError):
        check_disjoint({"train": ["a", "a"], "val": [], "test": []})


def test_duplicate_clip_ids_rejected():
    with pytest.raises(SplitError):
        assign_splits([ClipInfo("a", 0, 1), ClipInfo("a", 1, 1), ClipInfo("b", 2, 1)])
