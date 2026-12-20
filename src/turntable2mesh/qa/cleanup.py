"""Final mask from the backdrop and object masks (DESIGN.md §4.4 step 3)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def contact_erode(
    final: np.ndarray,
    turntable: np.ndarray,
    erode_px: int = 2,
    reach_px: int = 6,
    open_px: int = 5,
) -> np.ndarray:
    """Erode `final` by erode_px, but only within reach_px of the turntable. Eroding the
    whole outline trimmed a rim off every object. `turntable` (backdrop mask minus
    object mask) also holds 1–3 px slivers around the whole outline where the two models'
    edges disagree; an opening of open_px removes those first."""
    if erode_px <= 0 or not turntable.any():
        return final
    tt = turntable
    if open_px > 0:
        tt = ndimage.binary_opening(tt, np.ones((2 * open_px + 1,) * 2))
    near = ndimage.binary_dilation(tt, np.ones((2 * reach_px + 1,) * 2))
    eroded = ndimage.binary_erosion(final, np.ones((2 * erode_px + 1,) * 2))
    return np.where(near, eroded, final)


def combine(
    fg: np.ndarray, obj: np.ndarray, erode_px: int = 2, reach_px: int = 6, dilate_px: int = 4
) -> np.ndarray:
    """final = (fg alpha > 0.5) ∩ dilate(object, dilate_px), contact-line erosion.
    SAM 2 says *what* the object is, BiRefNet *where* its edge is. No hole filling (it would
    close see-through gaps SAM 2 correctly removes; DESIGN.md §4.4)."""
    o = obj > 0.5
    o_dil = ndimage.binary_dilation(o, np.ones((2 * dilate_px + 1,) * 2)) if dilate_px else o
    final = (fg > 0.5) & o_dil
    return contact_erode(final, (fg > 0.5) & ~o, erode_px, reach_px)


def poly_fill(shape: tuple[int, int], polygons) -> np.ndarray:
    """Polygons (points in px of an (h, w) image) filled as one boolean mask."""
    from PIL import Image, ImageDraw

    m = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(m)
    for poly in polygons or []:
        if len(poly) >= 3:
            d.polygon([(float(x), float(y)) for x, y in poly], fill=255)
    return np.asarray(m) > 127


def exact_lassos(final: np.ndarray, fg: np.ndarray | None, lassos) -> tuple:
    """A frame's own lassos, exactly (owner, 2026-11-22): after SAM 2 and `combine` (whose
    dilation grew the object back into a thin remove strip), everything inside a keep lasso is
    kept except real backdrop (fg <= 0.5), everything inside a remove lasso is removed.
    `lassos`: (keep polygons, remove polygons) per prompt, in drawing order, polygons in px; a
    later prompt's shapes win over an earlier one's, and within one prompt the shapes are
    already resolved (a later shape wins), so a remove only wins where both still cover a pixel.
    Returns (mask, keep) where keep is what the keep lassos hold (to protect from the speck
    clean-up)."""
    out = final > 0.5
    keep = np.zeros_like(out)
    shape = out.shape
    for add, cut in lassos:
        a = poly_fill(shape, add) if add else None
        c = poly_fill(shape, cut) if cut else None
        if a is not None:
            a = a & (fg > 0.5) if fg is not None else a
            out |= a
            keep |= a
        if c is not None:
            out &= ~c
            keep &= ~c
    return out, keep


def clean_specks(final: np.ndarray, region: np.ndarray, max_frac: float = 0.002) -> tuple:
    """Remove kept islands smaller than max_frac of the frame lying mostly inside the
    turntable region (turntable lattice bits SAM 2 kept). Returns (cleaned, removed_px)."""
    lab, n = ndimage.label(final)
    if n <= 1:
        return final, 0
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum(final, lab, idx)
    inside = ndimage.sum(region & final, lab, idx)
    drop = idx[(sizes < max_frac * final.size) & (inside > 0.5 * sizes)]
    if len(drop) == 0:
        return final, 0
    gone = np.isin(lab, drop)
    return final & ~gone, int(gone.sum())
