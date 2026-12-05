"""Train / validation / test split by source clip and recording time.

Pure functions, unit-tested. The rules:

* a clip is never divided between splits;
* clips are ordered by recording time (ties broken by clip id, so the result
  is deterministic);
* each clip goes to the split in which the midpoint of its footage falls along
  the cumulative duration, so train gets the earliest ~70% of footage, val the
  next ~15% and test the latest ~15%;
* with at least 3 clips, validation and test each get at least one clip; with
  fewer than 3 clips no honest split exists and an error is raised.
"""

from __future__ import annotations

from dataclasses import dataclass

SPLITS = ("train", "val", "test")


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class ClipInfo:
    clip_id: str
    recorded_at: float   # seconds since epoch (or any monotonic time)
    duration_s: float


def assign_splits(clips: list[ClipInfo], train: float = 0.70, val: float = 0.15,
                  test: float = 0.15) -> dict[str, list[str]]:
    if abs(train + val + test - 1.0) > 1e-6:
        raise SplitError("split fractions must sum to 1")
    ids = [c.clip_id for c in clips]
    if len(set(ids)) != len(ids):
        raise SplitError("duplicate clip ids")
    if len(clips) < 3:
        raise SplitError(f"need at least 3 source clips to make train/val/test splits, got {len(clips)}")

    ordered = sorted(clips, key=lambda c: (c.recorded_at, c.clip_id))
    # Zero-length clips (a single still) still need a position; give them a tiny weight.
    weights = [max(c.duration_s, 1e-6) for c in ordered]
    total = sum(weights)

    labels: list[str] = []
    cum = 0.0
    for w in weights:
        mid = (cum + w / 2.0) / total
        cum += w
        if mid < train:
            labels.append("train")
        elif mid < train + val:
            labels.append("val")
        else:
            labels.append("test")

    labels = _ensure_nonempty(labels, weights)
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for clip, lab in zip(ordered, labels):
        out[lab].append(clip.clip_id)
    return out


def _ensure_nonempty(labels: list[str], weights: list[float]) -> list[str]:
    """Guarantee each split has a clip while keeping time order (train, then val, then test).

    Labels are already in time order, so a split is fully described by its count.
    An empty split takes one clip from the nearest split that has more than one;
    moving the boundaries keeps every split contiguous in time. When two donors are
    equally near, the one whose boundary clip is shorter gives it up, which disturbs
    the footage proportions least.
    """
    counts = [labels.count(s) for s in SPLITS]
    if len(labels) < 3:
        raise SplitError("need at least 3 clips")
    while 0 in counts:
        empty = counts.index(0)
        starts = [0, counts[0], counts[0] + counts[1]]

        def boundary_weight(i: int) -> float:
            # the clip of split i that sits next to the empty split
            return weights[starts[i] + counts[i] - 1] if i < empty else weights[starts[i]]

        donors = [i for i in range(3) if counts[i] > 1]
        donor = min(donors, key=lambda i: (abs(i - empty), boundary_weight(i), -counts[i]))
        counts[donor] -= 1
        counts[empty] += 1
    return [s for s, c in zip(SPLITS, counts) for _ in range(c)]


def check_disjoint(splits: dict[str, list[str]]) -> None:
    """Raise if any clip appears in more than one split (or twice in one)."""
    seen: dict[str, str] = {}
    for s, ids in splits.items():
        for cid in ids:
            if cid in seen:
                raise SplitError(f"clip {cid} appears in both {seen[cid]} and {s}")
            seen[cid] = s
