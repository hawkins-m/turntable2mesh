"""cull (R1 d): blur measures, broken-file checks, ring verdicts and the coverage rule, on
synthetic data."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from turntable2mesh.stages import cull


def _texture(seed: int = 0, size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    for _ in range(300):  # sharp-edged rectangles: detail at every scale
        x, y = rng.integers(0, size - 40, 2)
        w, h = rng.integers(4, 40, 2)
        img[y : y + h, x : x + w] = rng.random()
    return img


def test_tile_score_drops_with_blur_not_with_less_detail():
    g = _texture()
    mask = np.ones_like(g, bool)
    sharp, _, _ = cull.tile_scores(g, mask, 64)
    blurred, _, _ = cull.tile_scores(cv2.GaussianBlur(g, (0, 0), 1.5), mask, 64)
    plain = g * 0.2 + 0.4  # same edges, a fifth of the contrast
    low, _, _ = cull.tile_scores(plain, mask, 64)
    assert np.median(blurred) < 0.75 * np.median(sharp)
    assert abs(np.median(low) / np.median(sharp) - 1) < 0.05


def test_horizontal_smear_lowers_the_direction_ratio():
    g = _texture(1)
    mask = np.ones_like(g, bool)
    _, r0, _ = cull.tile_scores(g, mask, 64)
    k = np.ones((1, 7), np.float32) / 7
    _, r1, _ = cull.tile_scores(cv2.filter2D(g, -1, k), mask, 64)
    assert r1 < 0.7 * r0


def test_truncated_jpeg_is_caught(tmp_path):
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), (_texture() * 255).astype(np.uint8))
    assert cull.jpeg_complete(p)
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])
    assert not cull.jpeg_complete(p)


def _meas(tiles, gxgy=1.0, backdrop=0.5, edge=0.0, thumb=None, broken=()):
    t = thumb if thumb is not None else np.random.default_rng(len(tiles)).random((4, 4)) * 50
    return {"tiles": list(tiles), "gxgy": gxgy, "backdrop": backdrop, "edge": edge,
            "thumb": t.tolist(), "broken": list(broken)}  # fmt: skip


def test_ring_verdicts_find_soft_motion_exposure_and_duplicates():
    rng = np.random.default_rng(3)
    stems = [f"f{i:02d}" for i in range(12)]
    m = {s: _meas(1.0 + 0.02 * rng.standard_normal(20), thumb=rng.random((4, 4)) * 100)
         for s in stems}  # fmt: skip
    m["f03"]["tiles"] = list(np.full(20, 0.5))  # soft
    m["f06"]["gxgy"] = 0.5  # horizontal smear
    m["f08"]["backdrop"] = 0.5 * 2**1.5  # +1.5 EV
    m["f10"]["thumb"] = m["f09"]["thumb"]  # duplicate of the previous frame
    p = cull.CullParams()
    rows = cull.ring_verdicts(stems, m, p, True, {}, {})
    got = {(x["stem"], x["reason"]) for x in rows}
    assert {("f03", "soft"), ("f06", "motion blur"), ("f08", "exposure"),
            ("f10", "duplicate")} <= got  # fmt: skip
    assert not {x["stem"] for x in rows if x["reason"] in cull.REASONS} - {
        "f03",
        "f06",
        "f08",
        "f10",
    }


def test_coverage_rule_blocks_a_drop_that_leaves_a_gap_over_twice_the_step():
    a = np.radians(np.arange(0, 360, 10.0))
    keep = [True] * len(a)
    assert cull.coverage_ok(a, keep, 5, True, 2.0)  # one frame: a 20° gap = 2 steps
    keep[5] = False
    assert not cull.coverage_ok(a, keep, 6, True, 2.0)  # its neighbour too: 30°
    assert cull.coverage_ok(a, keep, 20, True, 2.0)  # elsewhere in the ring: fine


def test_coverage_ignores_gaps_the_ring_already_has():
    a = np.radians(np.r_[np.arange(0, 200, 10.0), np.arange(240, 360, 10.0)])  # a 40° hole
    assert cull.coverage_ok(a, [True] * len(a), 3, True, 2.0)
    assert math.isclose(float(np.median(np.diff(np.sort(a)))), math.radians(10))


# --- cut off: edge length in pixels, runs, the outside-share drop rule ---------------------


def _figure(h=200, w=150, top=40, spear=False, shift=0):
    """A synthetic figure mask: a body block, optionally a 5 px spear up to the top edge;
    `shift` moves the whole figure up (negative top = cut away)."""
    m = np.zeros((h, w), bool)
    t = top - shift
    m[max(0, t) : 190 - shift, 50:100] = True
    if spear:
        m[0 : max(1, t), 70:75] = True
    return m


def test_edge_pixels_in_full_res_and_extent():
    px, ext = cull.edge_pixels(_figure(spear=True), scale=3.0)
    assert px["top"] == 15.0 and px["bottom"] == px["left"] == px["right"] == 0
    assert ext == {"w": 150.0, "h": 570.0}


def test_runs_wrap_on_a_closed_ring():
    on = [True, True, False, False, True, False, True]
    assert cull._runs(on, closed=False) == [[0, 1], [4], [6]]
    assert cull._runs(on, closed=True) == [[6, 0, 1], [4]]
    assert cull._runs([True] * 3, closed=True) == [[0, 1, 2]]


def _ring_with(masks):
    stems = [f"f{i:02d}" for i in range(len(masks))]
    m = {}
    for s, mk in zip(stems, masks, strict=True):
        px, ext = cull.edge_pixels(mk, scale=3.0)
        m[s] = {"edge_px": px, "extent": ext}
    return stems, m


def test_a_spear_run_is_one_flagged_finding_and_nothing_is_dropped():
    # 12 frames; frames 3-6 have the spear tip past the top edge (the figure's height barely
    # changes: the tip is a thin part), the rest show the spear inside the frame
    masks = [_figure(top=40) for _ in range(12)]
    for k in (3, 4, 5, 6):
        masks[k] = _figure(top=40, spear=True)
    for k in (0, 1, 2, 7, 8, 9, 10, 11):
        masks[k][2:40, 70:75] = True  # the spear, inside the frame (top at row 2)
    stems, m = _ring_with(masks)
    rows, runs = cull.cutoff_findings(stems, m, cull.CullParams(), closed=True)
    assert [(r["edge"], r["first"], r["last"], r["frames"]) for r in runs] == [
        ("top", "f03", "f06", 4)
    ]
    assert [x["stem"] for x in rows] == ["f03", "f04", "f05", "f06"]
    assert all(x["info"] and x["edge_px"] == 15.0 and x["outside"] < 0.02 for x in rows)
    assert "run f03-f06 (4 frames)" in rows[0]["detail"]


def test_a_cut_away_head_is_proposed_for_dropping():
    masks = [_figure(top=40) for _ in range(12)]
    masks[5] = _figure(top=40, shift=70)  # 30 rows of 150 px of figure past the top edge
    stems, m = _ring_with(masks)
    rows, runs = cull.cutoff_findings(stems, m, cull.CullParams(), closed=True)
    assert len(runs) == 1 and rows[0]["stem"] == "f05"
    assert rows[0]["outside"] == pytest.approx(30 / 150, abs=0.01)
    assert not rows[0]["info"]  # 20 % outside: over cutoff_drop_share


def test_whole_ring_cut_off_is_flagged_never_proposed():
    stems, m = _ring_with([_figure(top=40, shift=70) for _ in range(6)])
    rows, runs = cull.cutoff_findings(stems, m, cull.CullParams(), closed=True)
    assert runs[0]["frames"] == 6 and runs[0]["max_outside"] is None
    assert all(x["info"] and x["outside"] is None for x in rows)
    assert "no uncut frame" in rows[0]["detail"]


def test_ring_verdicts_without_edge_measures_find_no_cut_off():
    stems = [f"f{i:02d}" for i in range(6)]
    m = {s: _meas(np.ones(20), edge=0.5) for s in stems}  # old measures: no edge_px
    rows = cull.ring_verdicts(stems, m, cull.CullParams(), True, {}, {})
    assert not [x for x in rows if x["reason"] == "cut off"]
