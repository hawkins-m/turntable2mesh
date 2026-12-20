"""Guided-filter mask upsampling (full-resolution mask edges), on synthetic images made in code."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from turntable2mesh.qa import upsample as U

S = 4  # full / ML scale (6022 / 1600 is 3.8)


def _low(true_full: np.ndarray, s: int = S) -> np.ndarray:
    """The ML-size mask of a full-size truth: block majority (an ideal 1600 px mask)."""
    h, w = true_full.shape
    return true_full.reshape(h // s, s, w // s, s).mean((1, 3)) > 0.5


def _edge_zone(true_full: np.ndarray, r: float) -> np.ndarray:
    d = ndi.distance_transform_edt(true_full) + ndi.distance_transform_edt(~true_full)
    return d <= r


def _wrong(m: np.ndarray, truth: np.ndarray, zone: np.ndarray) -> float:
    return float((m != truth)[zone].mean())


def test_guided_filter_is_identity_on_a_flat_source_and_keeps_range():
    rng = np.random.default_rng(0)
    g = rng.random((40, 50), dtype=np.float32)
    assert np.allclose(U.guided_filter(g, np.full_like(g, 0.7), 3, 1e-4), 0.7, atol=1e-5)
    a = U.upsample_mask(np.eye(10, dtype=bool), np.zeros((40, 40, 3), np.uint8))
    assert a.dtype == np.float32 and a.shape == (40, 40) and a.min() >= 0 and a.max() <= 1
    with pytest.raises(ValueError):
        U.upsample_mask(np.eye(10, dtype=bool), np.zeros((40, 40, 3), np.uint8), "cubic")


def test_stair_edge_snaps_to_the_photo_edge():
    """A slanted edge between a dark object and a grey backdrop: nearest neighbour leaves S px
    stairs; the guided filter's 0.5 contour lies on the photo's edge."""
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w]
    truth = xx < 0.37 * yy + 50.3  # object on the left
    rgb = np.where(truth[..., None], 40, 150).astype(np.uint8).repeat(3, -1)
    rgb = ndi.gaussian_filter(rgb.astype(np.float32), (0.8, 0.8, 0)).astype(np.uint8)
    lo = _low(truth)
    zone = _edge_zone(truth, 2 * S)
    near = U.upsample_mask(lo, rgb, "nearest") > 0.5
    guided = U.upsample_mask(lo, rgb, "guided") > 0.5
    w_near, w_guided = _wrong(near, truth, zone), _wrong(guided, truth, zone)
    assert w_near > 0.04  # the stairs
    assert w_guided < 0.25 * w_near and w_guided < 0.01
    # the binary edge sits within 1 px of the true edge everywhere
    e = guided & ~ndi.binary_erosion(guided)
    d = ndi.distance_transform_edt(~(truth & ~ndi.binary_erosion(truth)))
    assert np.percentile(d[e], 99) <= 1.0


def test_thin_dark_line_survives():
    """A cord 1.5 ML px wide (6 px at full size), dark on grey and kept in the ML mask, stays
    kept and connected; the backdrop beside it stays removed."""
    h, w = 160, 200
    truth = np.zeros((h, w), bool)
    truth[77:83, 10:190] = True  # 6 px wide
    rgb = np.where(truth[..., None], 50, 160).astype(np.uint8).repeat(3, -1)
    lo = np.zeros((h // S, w // S), bool)
    lo[19:21, 2:48] = True  # 2 ML px: the ML mask holds the cord, a little fat
    g = U.upsample_mask(lo, rgb, "guided") > 0.5
    assert g[77:83, 16:184].all()  # the cord is kept along its length
    assert ndi.label(g)[1] == 1
    assert not g[:74].any() and not g[86:].any()  # nothing far from it


def test_crop_like_scene_shroud_edge_on_grey():
    """A generated crop like the GPU shroud's left edge: a textured dark object with a soft
    (slightly defocused) curved edge over a lit grey backdrop with noise, and a coarse mask
    as BiRefNet gives it (made at 1/4 of the ML size, then thresholded at the ML size)."""
    rng = np.random.default_rng(1)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge_x = 90 + 18 * np.sin(yy / 47.0) + 0.15 * yy
    truth = xx < edge_x
    backdrop = 150 + 25 * (xx / w) - 10 * (yy / h)
    obj = 35 + 12 * np.sin(xx / 3.1) * np.cos(yy / 5.3) + 6 * rng.standard_normal((h, w))
    img = np.where(truth, obj, backdrop)
    img = ndi.gaussian_filter(img, 1.2) + 2.5 * rng.standard_normal((h, w))
    rgb = np.clip(img, 0, 255).astype(np.uint8)[..., None].repeat(3, -1)
    ideal = _low(truth).astype(np.float32)  # 64 x 64
    coarse = ndi.zoom(ndi.zoom(ideal, 0.25, order=1), 4, order=1) > 0.5  # coarser edge
    zone = _edge_zone(truth, 2 * S)
    res = {m: _wrong(U.upsample_mask(coarse, rgb, m) > 0.5, truth, zone)
           for m in ("nearest", "bilinear", "guided")}  # fmt: skip
    assert res["nearest"] > 0.06
    assert res["guided"] < 0.4 * res["nearest"], res
    # backdrop kept inside the band just outside the true edge (the "light outline")
    band_out = ~truth & _edge_zone(truth, S)
    kept = {m: int((U.upsample_mask(coarse, rgb, m) > 0.5)[band_out].sum())
            for m in ("nearest", "guided")}  # fmt: skip
    assert kept["guided"] < 0.4 * kept["nearest"], kept


def test_radius_and_binary_helpers():
    assert U.radius_px(1600, 6022, 4.0) == 15 and U.radius_px(1600, 9504, 4.0) == 24
    a = np.array([[0.2, 0.49, 0.51, 1.0]], np.float32)
    assert U.binary(a).tolist() == [[0, 0, 255, 255]]
    assert U.binary(U.to_u8(a)).tolist() == [[0, 0, 255, 255]]


def _lip_scene(seed: int = 0):
    """A dark object under a slanted top edge with a 4 px bright lit lip along it, on a light grey
    backdrop with noise. The ML mask misses the lip (as BiRefNet does) and the nearest mask's
    stairs reach 1 ML px outward, over the lip: the a2 failure, the grey-guided filter reads the
    bright lip as backdrop."""
    h, w = 160, 200
    yy, xx = np.mgrid[0:h, 0:w]
    top = 0.3 * xx + 40.3
    obj = yy > top
    lip = obj & (yy <= top + 4)
    rng = np.random.default_rng(seed)
    g = np.where(obj, 0.15, 0.6) + rng.normal(0, 0.01, (h, w))
    g[lip] = 0.95
    rgb = (np.clip(g, 0, 1)[..., None].repeat(3, -1) * 255 + 0.5).astype(np.uint8)
    lo = ndi.binary_dilation(_low(obj & ~lip), iterations=1)
    near = U.upsample_mask(lo, rgb, "nearest") > 0.5
    return rgb, lo, near, obj, lip


def test_backdrop_guard_keeps_the_bright_lip_and_removes_matching_backdrop():
    """Conservative mode: the guard removes only pixels that match the local backdrop: the lip
    guided cuts stays, the grey stair backdrop goes; nothing beyond nearest | guided."""
    rgb, lo, near, obj, lip = _lip_scene()
    a = U.upsample_mask(lo, rgb, "guided")
    G = a > 0.5
    C = U.backdrop_guard(a.copy(), near, rgb, lo.shape[1])[0] > 0.5
    assert (lip & near & ~G).sum() > 0.3 * (lip & near).sum()  # guided cuts the lip (the bug)
    assert not (lip & near & ~C).any()  # conservative keeps all of it
    assert (C | ~G).all() and not (C & ~(near | G)).any()  # G <= C <= near | G
    stair = near & ~obj  # backdrop the nearest stairs keep
    assert (stair & ~C).sum() > 0.5 * (stair & ~G).sum()  # most of guided's backdrop gain stays


def test_backdrop_guard_never_removes_a_brighter_pixel_and_needs_a_backdrop():
    rgb, lo, near, obj, lip = _lip_scene(1)
    ys, xs = np.nonzero(near & ~obj)  # stair backdrop pixels
    like = U.backdrop_like(rgb, near, ys, xs, lo.shape[1])
    assert like.mean() > 0.9  # the stairs match the backdrop
    lifted = rgb.copy()
    lifted[ys, xs] = np.clip(rgb[ys, xs].astype(int) + 20, 0, 255)  # +0.08: 8 std, not noise
    assert not U.backdrop_like(lifted, near, ys, xs, lo.shape[1]).any()
    everything = np.ones_like(near)  # no backdrop anywhere near: nothing may be removed
    assert not U.backdrop_like(rgb, everything, ys, xs, lo.shape[1]).any()
