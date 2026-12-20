"""Shape order (owner, 2026-11-21): shapes apply in drawing order and a later shape wins where it
overlaps an earlier one. The canvas resolves its shapes into one result (app/shape_order.py)
that the mask stage's own rule (every add, then every cut: ml/sam2.py) and the per-frame cuts'
union (core/frame_cuts.rasterize) reproduce exactly, also after the prompt file's rounding to
fractions of the frame. No Qt, no GPU."""

from __future__ import annotations

import numpy as np
import pytest

from turntable2mesh.app import shape_order as S
from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.ml import sam2

SIZE = (100, 80)  # (w, h)


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _stage_rule(base, fg, res, size):
    """The mask stage's rule for a correction (pass 2, ml/sam2.propagate): OR lasso ∩ backdrop,
    then minus cut, after the prompt file's rounding to fractions of the frame."""
    frac = {k: [P.to_frac(p, size) for p in v] for k, v in res.items()}
    pr = {k: [P.to_px(p, size) for p in v] for k, v in frac.items()}
    out = base | (sam2.lasso_mask(base.shape, pr["add"]) & fg) if pr["add"] else base.copy()
    return sam2.apply_cut(out, {"cut": pr["cut"]})


def _drawing_order(base, fg, shapes, size):
    """What the owner expects: each shape applied in turn, the later one on top."""
    out = base.copy()
    for pts, kind in shapes:
        m = S.fill([pts], size)
        out = out | (m & fg) if kind == "add" else out & ~m
    return out


def test_a_later_cut_wins_inside_an_earlier_add():
    """The owner's case: an add around the base catches some turntable; a cut over the turntable
    then removes it, even inside the add."""
    shapes = [(_box(10, 10, 60, 60), "add"), (_box(40, 40, 80, 70), "cut")]
    res = S.resolve(shapes, SIZE)
    add, cut = S.fill(res["add"], SIZE), S.fill(res["cut"], SIZE)
    assert cut[50, 50] and not add[50, 50]  # the overlap belongs to the cut
    assert add[20, 20] and not cut[20, 20] and cut[65, 75]
    assert not (add & cut).any()  # one result: the regions never overlap


def test_a_later_add_wins_inside_an_earlier_cut():
    """The other order, which the stage's rule alone gets wrong (a cut always wins there)."""
    shapes = [(_box(40, 40, 80, 70), "cut"), (_box(10, 10, 60, 60), "add")]
    res = S.resolve(shapes, SIZE)
    add, cut = S.fill(res["add"], SIZE), S.fill(res["cut"], SIZE)
    assert add[50, 50] and not cut[50, 50]  # the overlap belongs to the add
    assert cut[65, 75] and not (add & cut).any()
    base, fg = np.zeros((80, 100), bool), np.ones((80, 100), bool)
    assert _stage_rule(base, fg, res, SIZE)[50, 50]  # kept by the mask stage too
    assert not _stage_rule(base, fg, {"add": [shapes[1][0]], "cut": [shapes[0][0]]}, SIZE)[50, 50]


def test_an_add_inside_a_cut_becomes_polygons_without_holes():
    """A small add inside a big earlier cut leaves the cut with a hole; it is split into pieces
    without holes, which PIL fills back to exactly the cut minus the add."""
    shapes = [(_box(5, 5, 95, 75), "cut"), (_box(40, 30, 60, 50), "add")]
    res = S.resolve(shapes, SIZE)
    lab = S.label_map(shapes, SIZE, S.LASSO)
    assert len(res["cut"]) >= 2  # split through the hole
    assert np.array_equal(S.fill(res["cut"], SIZE), lab == 2)
    assert np.array_equal(S.fill(res["add"], SIZE), lab == 1)
    base = np.ones((80, 100), bool)
    out = _stage_rule(base, np.ones_like(base), res, SIZE)
    assert out[40, 50] and not out[10, 10] and out[0, 0]


@pytest.mark.parametrize("order", ["cut-then-keep", "keep-then-cut"])
def test_frame_cut_keep_shapes_in_both_orders(order):
    """The per-frame cut: a keep shape after a cut takes back the overlap; a keep before a cut is
    covered by it."""
    cut, keep = (_box(10, 10, 60, 60), "framecut"), (_box(40, 40, 80, 70), "keep")
    shapes = [cut, keep] if order == "cut-then-keep" else [keep, cut]
    res = S.resolve(shapes, SIZE, S.FRAME_CUT)
    full = (1000, 800)  # cuts are stored in full-resolution pixels, filled on the mask's grid
    area = FC.rasterize(S.scale(res["framecut"], SIZE, full), full, (80, 100))
    assert area[20, 20] and not area[65, 75]
    assert area[50, 50] == (order == "keep-then-cut")
    final = np.ones((80, 100), bool)
    assert np.array_equal(S.apply_frame_cut(final, res), final & ~area)


def test_random_shapes_match_drawing_order_through_the_prompt_files():
    """Many random shapes (some self-crossing), odd frame sizes: the stage's rule on the resolved
    result equals applying the shapes one by one, except where an add covers a pixel the backdrop
    says is background (an add only adds backdrop pixels; there the label decides)."""
    rng = np.random.default_rng(7)
    for _ in range(60):
        w, h = int(rng.integers(40, 400)), int(rng.integers(40, 300))
        shapes = []
        for _ in range(int(rng.integers(1, 6))):
            c, n = rng.uniform(0, [w, h]), int(rng.integers(3, 20))
            ang = rng.uniform(0, 2 * np.pi, n)
            if rng.uniform() < 0.7:
                ang = np.sort(ang)
            r = rng.uniform(2, min(w, h) / 2, n)
            pts = [(float(c[0] + ri * np.cos(a)), float(c[1] + ri * np.sin(a)))
                   for a, ri in zip(ang, r, strict=True)]  # fmt: skip
            shapes.append((pts, "add" if rng.uniform() < 0.5 else "cut"))
        base = rng.uniform(size=(h, w)) < 0.5
        fg = np.ones((h, w), bool)
        res = S.resolve(shapes, (w, h))
        assert np.array_equal(_stage_rule(base, fg, res, (w, h)),
                              _drawing_order(base, fg, shapes, (w, h)))  # fmt: skip


def test_saved_shapes_count_as_drawn_first():
    """A frame's saved lassos (their own rule: adds, then cuts) come before the new shapes, so a
    new add over a saved cut wins, and a new cut over a saved add wins."""
    from turntable2mesh.app.editing import resolve_lassos

    msize, scene = (100, 80), (1000, 800)
    saved_cut = [P.to_frac(_box(40, 40, 80, 70), msize)]
    new_add = [(x * 10, y * 10) for x, y in _box(10, 10, 60, 60)]  # scene pixels
    lasso, cut = resolve_lassos([], saved_cut, [(new_add, False)], scene, msize)
    px = {"add": [P.to_px(p, msize) for p in lasso], "cut": [P.to_px(p, msize) for p in cut]}
    assert S.fill(px["add"], msize)[50, 50] and not S.fill(px["cut"], msize)[50, 50]
    assert S.fill(px["cut"], msize)[65, 75]  # the rest of the saved cut stays
    saved_add = [P.to_frac(_box(10, 10, 60, 60), msize)]
    new_cut = [(x * 10, y * 10) for x, y in _box(40, 40, 80, 70)]
    lasso, cut = resolve_lassos(saved_add, [], [(new_cut, True)], scene, msize)
    px = {"add": [P.to_px(p, msize) for p in lasso], "cut": [P.to_px(p, msize) for p in cut]}
    assert S.fill(px["cut"], msize)[50, 50] and not S.fill(px["add"], msize)[50, 50]
