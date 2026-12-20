"""Mask upsampling with a guided filter (full-resolution mask edges).

Masks are made at the ML size (1600 px), from BiRefNet run at 1024 px, so their edges are
coarser than the photo. Scaled up with nearest neighbour they leave 4-6 px stairs at 6,000 px
that lean outward and keep a grey backdrop strip.
The guided filter (He et al. 2010) snaps the bilinear-upsampled mask to the photo's own
edges, using the full-resolution grey image as the guide:

    soft = guided(gray, bilinear_up(mask), r, eps)          float in [0, 1]
    binary = soft > 0.5                                      (COLMAP masks, Brush masks)

r is given in ML px (4 by default: 15 px at 6,022 wide, 24 px at 9,504); eps 1e-4 (on a 0-1
grey scale) lets edges of ~1 % contrast steer the mask. Plain box filters (cv2.boxFilter), no
ximgproc; about 0.3 s per 24 MP frame on the CPU.

Conservative mode (`backdrop_guard`): the filter decides by grey level, so a highlight
brighter than the light grey backdrop (a lit bracket lip, a white chamfer) can read as backdrop
and be cut. The guard lets the guided step remove a pixel the nearest mask kept only if that
pixel matches the local backdrop colour, within the backdrop's own spread near that edge:

    backdrop_like = |rgb - local backdrop mean| <= k * local backdrop std, every channel
    kept = guided > 0.5  |  (nearest & ~backdrop_like)

The local backdrop is the photo just outside the nearest mask (2.5-10 ML px out), Gaussian-weighted
(sigma 6.5 ML px). A pixel brighter than that backdrop by more than k std can't match it, so it is
never removed; where no backdrop lies near, nothing is removed. Nothing is added beyond what
nearest or guided keep.

This is a mask operation only: no colour or exposure of any frame changes (DESIGN.md §4.3).
"""

from __future__ import annotations

import numpy as np


def _box(x: np.ndarray, r: int) -> np.ndarray:
    import cv2

    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Grey-guide guided filter: (H, W) float32 guide and source, box radius r px."""
    guide = guide.astype(np.float32, copy=False)
    src = src.astype(np.float32, copy=False)
    m_i, m_p = _box(guide, r), _box(src, r)
    a = _box(guide * src, r) - m_i * m_p
    a /= _box(guide * guide, r) - m_i * m_i + np.float32(eps)
    b = m_p - a * m_i
    del m_i, m_p
    return _box(a, r) * guide + _box(b, r)


def gray(rgb: np.ndarray) -> np.ndarray:
    """(H, W) float32 grey in [0, 1] from an RGB image (uint8, or float in [0, 1])."""
    import cv2

    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)  # 0.299 R + 0.587 G + 0.114 B
    return g.astype(np.float32) / np.float32(255) if rgb.dtype == np.uint8 else g.astype(np.float32)


def radius_px(ml_width: int, full_width: int, radius_ml: float) -> int:
    """The filter radius at full size for a radius given in ML px."""
    return max(1, int(round(radius_ml * full_width / ml_width)))


def upsample_mask(
    mask: np.ndarray,
    guide_rgb: np.ndarray,
    method: str = "guided",
    radius_ml: float = 4.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """A low-resolution mask (bool or 0-255) at the guide's size, as a soft float32 alpha in
    [0, 1]. method: "guided" (default), "bilinear" or "nearest" (the old export; 0 or 1)."""
    import cv2

    h, w = guide_rgb.shape[:2]
    lo = mask.astype(np.float32)
    if mask.dtype != bool and lo.max() > 1:
        lo /= 255
    if method == "nearest":
        return cv2.resize(lo, (w, h), interpolation=cv2.INTER_NEAREST)
    up = cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR)
    if method == "bilinear":
        return up
    if method != "guided":
        raise ValueError(f"no mask upsampling method {method!r}")
    r = radius_px(mask.shape[1], w, radius_ml)
    out = guided_filter(gray(guide_rgb), up, r, eps)
    return np.clip(out, 0, 1, out=out)


def to_u8(alpha: np.ndarray) -> np.ndarray:
    return (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)


def binary(alpha: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """The binary mask (uint8 0 / 255) from a soft alpha: float [0, 1] > threshold, or uint8
    > int(threshold * 255) (> 127 at 0.5, as the splat stage reads masks)."""
    if alpha.dtype == np.uint8:
        return np.where(alpha > int(threshold * 255), 255, 0).astype(np.uint8)
    return np.where(alpha > threshold, 255, 0).astype(np.uint8)


def backdrop_like(
    rgb: np.ndarray,
    near: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    ml_width: int,
    ring_ml: tuple[float, float] = (2.5, 10.0),
    sigma_ml: float = 6.5,
    k: float = 3.0,
    sd_floor: float = 0.03,
    bright_floor: float = 0.01,
    min_weight: float = 0.02,
) -> np.ndarray:
    """For the pixels (ys, xs): does the photo match the local backdrop, i.e. is every channel
    within k std of the backdrop's local mean? The std is at least sd_floor below the mean and
    at least bright_floor above it (0-1 scale), so the brighter side allows only the backdrop's
    own noise: a pixel brighter than the backdrop never matches. The backdrop
    is the photo outside `near` (bool, full size), ring_ml ML px from its edge, weighted with a
    Gaussian of sigma_ml ML px. False where that weight is below min_weight (no backdrop near).
    rgb: (H, W, 3) uint8 or float in [0, 1]."""
    import cv2
    from scipy import ndimage

    h, w = near.shape
    s = w / ml_width
    dout = cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 5)
    ring = ((dout >= ring_ml[0] * s) & (dout <= ring_ml[1] * s)).astype(np.float32)
    del dout
    f = max(1, int(s))  # the stats are smooth (sigma ~25 px): work on a grid about the ML size
    small = (max(1, w // f), max(1, h // f))
    sig = sigma_ml * s / f

    def local(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(cv2.resize(x, small, interpolation=cv2.INTER_AREA), (0, 0), sig)

    wgt = local(ring)
    # sample positions on the small grid (pixel centres)
    cy = (ys + 0.5) * small[1] / h - 0.5
    cx = (xs + 0.5) * small[0] / w - 0.5

    def at(a: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(a, [cy, cx], order=1, mode="nearest")

    wq = at(wgt)
    ok = wq > min_weight
    scale = np.float32(1 / 255) if rgb.dtype == np.uint8 else np.float32(1)
    for c in range(3):
        x = rgb[..., c].astype(np.float32) * scale
        m = local(x * ring) / np.maximum(wgt, 1e-6)
        m2 = local(x * x * ring) / np.maximum(wgt, 1e-6)
        sd = np.sqrt(np.maximum(m2 - m * m, 0))
        d = x[ys, xs] - at(m)
        sdq = at(sd)
        ok &= np.where(
            d > 0, d <= k * np.maximum(sdq, bright_floor), -d <= k * np.maximum(sdq, sd_floor)
        )
        del x, m, m2, sd
    return ok


def backdrop_guard(
    alpha: np.ndarray,
    near: np.ndarray,
    rgb: np.ndarray,
    ml_width: int,
    threshold: float = 0.5,
    **kw,
) -> tuple[np.ndarray, dict]:
    """The conservative guided mask: `alpha` (the guided soft mask, float, full size) set to 1
    where the nearest mask `near` kept a pixel that guided > threshold drops and that doesn't
    match the local backdrop (`backdrop_like`). So the binary mask is guided | (near & ~backdrop
    like): it never removes a pixel brighter than the backdrop, never adds beyond near | guided.
    Returns (alpha, counts)."""
    ys, xs = np.nonzero(near & (alpha <= threshold))
    like = backdrop_like(rgb, near, ys, xs, ml_width, **kw) if len(ys) else np.zeros(0, bool)
    keep = ~like
    alpha[ys[keep], xs[keep]] = 1.0
    return alpha, {"candidates": int(len(ys)), "restored": int(keep.sum())}
