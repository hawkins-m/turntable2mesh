"""Blind sheets (qa/blind.py): position and letter shuffled independently, every row twice in
another order, "can't tell" recorded as such, and a right-tile habit detected."""

from __future__ import annotations

import random

import pytest

from turntable2mesh.qa import blind as B


def test_plan_shows_every_item_twice_with_another_order_and_free_letters():
    rng = random.Random(1)
    rows = B.plan([f"view{k}" for k in range(10)], ["level 2", "level 3"], rng)
    assert len(rows) == 20
    for it in {r.item for r in rows}:
        a, b = sorted((r for r in rows if r.item == it), key=lambda r: r.shown)
        assert a.order == b.order[::-1]  # two variants: the repeat is swapped
    assert all(x.item != y.item for x, y in zip(rows, rows[1:], strict=False))  # repeats apart
    # letters don't follow positions: each letter appears on both sides somewhere
    left = {r.letters[0] for r in rows}
    right = {r.letters[1] for r in rows}
    assert len(left & right) >= 2
    lines = B.key_lines(rows, "Key")
    assert lines[0] == "Key" and "showing 2 of 2" in "\n".join(lines) and "left" in lines[2]


def test_three_variants_never_repeat_the_same_order():
    rows = B.plan(["a", "b", "c"], ["x", "y", "z"], random.Random(3))
    for it in "abc":
        a, b = (r.order for r in rows if r.item == it)
        assert a != b and sorted(a) == ["x", "y", "z"]
    with pytest.raises(ValueError):
        B.plan(["a"], ["x"])


def test_a_right_tile_habit_reads_as_cant_tell_not_as_a_preference():
    """The owner's level 2/3 pattern, replayed on a new sheet: always the right tile. Each item's
    repeat swaps the tiles, so its winner flips: can't tell, and the habit is named."""
    rows = B.plan([f"v{k}" for k in range(12)], ["level 2", "level 3"], random.Random(7))
    answers = [r.letters[1] for r in rows]  # always the right-hand tile
    s = B.score(rows, answers)
    assert s.first_position_picks == {"right": 24}
    assert s.flipped == 12 and s.consistent == 0 and s.verdict == "can't tell"
    assert s.position_p < 0.001 and "tile position" in s.notes[0]
    assert s.avg_rank == {"level 2": 1.5, "level 3": 1.5}


def test_a_seen_difference_and_cant_tell_answers():
    rows = B.plan([f"v{k}" for k in range(6)], ["old", "new"], random.Random(5))
    answers = []
    for k, r in enumerate(rows):
        if k < 2:
            answers.append("?")
        else:
            answers.append(r.letter_of("new") + r.letter_of("old"))
    s = B.score(rows, answers)
    assert s.cant_tell == 2 and s.wins == {"new": 10} and s.avg_rank == {"old": 2.0, "new": 1.0}
    assert s.verdict == "new" and s.consistent >= 4 and s.flipped == 0
    assert "can't tell" in s.notes[-1]
    with pytest.raises(ValueError):
        B.score(rows, answers[:-1])
