"""A part-turn ring (turn = "part", an arc) is open: mask check (b) and the flag list don't
treat its first and last frames as neighbours. Full-turn
rings give exactly what they gave before."""

from __future__ import annotations

import numpy as np

from turntable2mesh.qa import checks
from turntable2mesh.stages import flags


def test_kept_jumps_open_ring_ends_have_one_neighbour():
    # an arc: the kept area grows steadily from one end to the other. Closed, the two ends
    # are compared with each other (a dip at the start, a jump at the end); open, each end is
    # compared with its one neighbour and nothing is flagged.
    kept = [1000 + 100 * i for i in range(12)]
    closed = checks.kept_jumps(kept, 0.15, 0.0, 1)
    assert closed[0]["flag"] and closed[0]["kind"] == "dip"
    assert closed[-1]["flag"] and closed[-1]["kind"] == "jump"
    opened = checks.kept_jumps(kept, 0.15, 0.0, 1, closed=False)
    assert not any(r["flag"] for r in opened)
    assert opened[0]["neighbour_ref"] == kept[1]
    assert opened[-1]["neighbour_ref"] == kept[-2]
    # the inner frames are judged as before
    assert opened[1:-1] == closed[1:-1]


def test_kept_jumps_open_ring_still_flags_a_real_jump_at_an_end():
    kept = [1000] * 10
    kept[0] = 3000
    rows = checks.kept_jumps(kept, 0.15, 0.0, 1, closed=False)
    assert rows[0]["flag"] and rows[0]["kind"] == "jump"
    # frame 1's reference includes the jump (the usual neighbour echo); the rest are clean
    assert not any(r["flag"] for r in rows[2:])


def test_kept_jumps_closed_is_the_default_and_unchanged():
    rng = np.random.default_rng(3)
    kept = list(rng.integers(500, 5000, 40))
    assert checks.kept_jumps(kept, 0.15, 0.002, 10_000) == checks.kept_jumps(
        kept, 0.15, 0.002, 10_000, closed=True
    )


def test_cyclic_runs_open_ring_doesnt_wrap():
    hit = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1], bool)
    assert flags.cyclic_runs(hit).tolist() == [5, 5, 0, 0, 0, 0, 5, 5, 5]
    assert flags.cyclic_runs(hit, closed=False).tolist() == [2, 2, 0, 0, 0, 0, 3, 3, 3]
    every = np.ones(6, bool)
    assert flags.cyclic_runs(every, closed=False).tolist() == [6] * 6
    assert not flags.cyclic_runs(np.zeros(4, bool), closed=False).any()


def test_box_runs_open_ring_doesnt_wrap():
    b = [10, 10, 50, 50]
    boxes = [b, b, None, None, None, b, b, b]
    assert flags.box_runs(boxes) == [5, 5, 0, 0, 0, 5, 5, 5]
    assert flags.box_runs(boxes, closed=False) == [2, 2, 0, 0, 0, 3, 3, 3]


def test_class_b_open_ring_end_points_are_not_one_run():
    # a point hit on the arc's last 2 and first 2 frames: closed, one run of 4 (B with
    # n_consecutive = 4); open, two runs of 2 (not B)
    n = 10
    rows = [
        {"ring": "K", "frame": k, "stem": f"s{k}", "pose_unreliable": False,
         "clusters": [{"point_ids": [7], "bbox": [0, 0, 1, 1]}] if k in (0, 1, 8, 9) else []}
        for k in range(n)
    ]  # fmt: skip
    p = flags.FlagsParams(n_consecutive=4)
    closed = flags.class_b(rows, {"K": n}, {}, p, min_hits=1)
    assert sorted(closed) == ["s0", "s1", "s8", "s9"]
    assert flags.class_b(rows, {"K": n}, {}, p, min_hits=1, open_rings=frozenset({"K"})) == {}
