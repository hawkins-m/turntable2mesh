"""QA checks (a) dropped parts, (b) kept turntable (area), (d) kept turntable inside the
object outline (DESIGN.md §4.4 step 4)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def backdrop_reference(rgbs: list[np.ndarray], fgs: list[np.ndarray]) -> tuple:
    """(median colour, backdrop fraction) per pixel over a ring."""
    med = np.median(np.stack(rgbs).astype(np.float32), 0)
    bg_frac = np.mean(np.stack([fg <= 0.5 for fg in fgs]), 0)
    return med, bg_frac


def blobs_of(mask: np.ndarray, min_px: int) -> list[tuple[int, int, int, int, int]]:
    """[(px, x0, y0, x1, y1)] of connected pieces >= min_px, largest first."""
    lab, _ = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        px = int((lab[sl] == i).sum())
        if px >= min_px:
            out.append((px, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return sorted(out, reverse=True)


def dropped(
    fg: np.ndarray,
    final: np.ndarray,
    region_grown: np.ndarray,
    rgb: np.ndarray | None = None,
    ref: tuple | None = None,
    color_tol: float = 14.0,
    min_blob: int = 30,
) -> tuple[np.ndarray, list]:
    """Check (a): pixels in the backdrop mask the object mask removed, outside the turntable
    region, minus backdrop-looking ones (backdrop seen through gaps in the object)."""
    removed = (fg > 0.5) & ~final & ~region_grown
    if rgb is not None and ref is not None:
        med, bg_frac = ref
        looks_bg = (np.abs(rgb.astype(np.float32) - med).mean(2) < color_tol) & (bg_frac > 0.5)
        removed &= ~looks_bg
    removed = ndimage.binary_opening(removed, np.ones((3, 3)))
    blobs = blobs_of(removed, min_blob)
    keep = np.zeros_like(removed)
    if blobs:
        lab, _ = ndimage.label(removed)
        sizes = ndimage.sum(removed, lab, range(1, lab.max() + 1))
        keep = np.isin(lab, 1 + np.nonzero(sizes >= min_blob)[0])
    return keep, blobs


def kept_jumps(
    kept_in_region: list[float],
    rel: float = 0.15,
    abs_frac: float = 0.002,
    frame_px: int = 1,
    closed: bool = True,
) -> list[dict]:
    """Check (b): kept area inside the turntable region vs the mean of the two neighbours (a
    full ring is a loop; on an open one, `closed=False`, a partial arc, each end has one
    neighbour); flag jumps (turntable kept) and dips (object part dropped) larger than rel of
    the reference AND abs_frac of the frame."""
    k = np.asarray(kept_in_region, float)
    n = len(k)
    rows = []
    for i in range(n):
        if n <= 2:
            ref = float(k[i])
        elif not closed and i in (0, n - 1):
            ref = float(k[1] if i == 0 else k[n - 2])
        else:
            ref = float((k[(i - 1) % n] + k[(i + 1) % n]) / 2)
        jump = k[i] - ref
        big = abs(jump) > rel * max(ref, 1) and abs(jump) > abs_frac * frame_px
        rows.append(
            {
                "kept_in_region": int(k[i]),
                "neighbour_ref": int(ref),
                "jump_px": int(jump),
                "flag": bool(n > 2 and big),
                "kind": ("jump" if jump > 0 else "dip") if n > 2 and big else "",
            }
        )
    return rows


TEX_EDGES = (1.5, 3.0, 6.0)  # local luminance std (TEX_WIN window) bin edges, 8-bit levels
TEX_WIN = 7


def local_std(rgb: np.ndarray, win: int = TEX_WIN) -> np.ndarray:
    lum = rgb.astype(np.float32).mean(2)
    m = ndimage.uniform_filter(lum, win)
    return np.sqrt(np.maximum(ndimage.uniform_filter(lum * lum, win) - m * m, 0))


def appearance_bins(rgb: np.ndarray, bins: int = 16) -> np.ndarray:
    """Cell index per pixel in a joint colour (bins³) × texture (4 levels of local std)
    histogram. The texture axis matters: on the sample figure a black charcoal stick has the
    turntable's colour but none of its ridged lattice (local std ≈ 1 vs ≈ 5)."""
    q = (rgb.astype(np.int32) * bins) // 256
    col = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]
    tex = np.digitize(local_std(rgb), TEX_EDGES)
    return col * (len(TEX_EDGES) + 1) + tex


def appearance_model(
    rgbs: list[np.ndarray],
    fgs: list[np.ndarray],
    finals: list[np.ndarray],
    region: np.ndarray,
    region_grown: np.ndarray,
    bins: int = 16,
    edge_px: int = 3,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Appearance histograms over a ring for check (d): turntable = removed pixels inside the
    turntable region, object = kept pixels outside the grown region (both eroded by edge_px,
    away from the edges where the two models disagree). Returns (p_turntable, p_object),
    normalised and lightly smoothed, or None without enough samples of either."""
    n = bins**3 * (len(TEX_EDGES) + 1)
    h_tt, h_obj = np.zeros(n), np.zeros(n)
    st = np.ones((2 * edge_px + 1,) * 2)
    for rgb, fg, fin in zip(rgbs, fgs, finals, strict=True):
        idx = appearance_bins(rgb, bins)
        tt = ndimage.binary_erosion((fg > 0.5) & ~fin, st) & region
        ob = ndimage.binary_erosion(fin, st) & ~region_grown
        h_tt += np.bincount(idx[tt], minlength=n)
        h_obj += np.bincount(idx[ob], minlength=n)
    if h_tt.sum() < 500 or h_obj.sum() < 500:
        return None
    return h_tt / h_tt.sum() + 1e-6, h_obj / h_obj.sum() + 1e-6


def kept_turntable(
    final: np.ndarray,
    region_grown: np.ndarray,
    rgb: np.ndarray,
    model: tuple[np.ndarray, np.ndarray],
    min_ratio: float = 32.0,
    edge_px: int = 3,
    min_blob: int = 30,
    min_enclosed: float = 0.97,
    open_px: int = 5,
) -> tuple[np.ndarray, list]:
    """Check (d): turntable seen through a gap in the object that the mask kept.

    Only the turntable region can show turntable, so candidates are kept pixels inside it, at
    least edge_px from the removed area (not the contact line), whose appearance (colour and
    local texture) is min_ratio times likelier under the ring's turntable histogram than under
    its object histogram. That alone also picks dark or shadowed object parts, so a blob counts
    only when it lies *inside* the outline: at least min_enclosed of a thin ring around it is
    kept. A dark part at the object's edge borders removed turntable and fails that; a kept
    see-through gap is surrounded by object. Check (a) and the post-solve audit only find
    dropped parts, so neither sees this.
    Returns (hit pixels, [(px, x0, y0, x1, y1, enclosed)] largest first)."""
    p_tt, p_obj = model
    bins = round((len(p_tt) / (len(TEX_EDGES) + 1)) ** (1 / 3))
    inner = ndimage.binary_erosion(final, np.ones((2 * edge_px + 1,) * 2)) & region_grown
    idx = appearance_bins(rgb, bins)
    looks_tt = inner & (p_tt[idx] > min_ratio * p_obj[idx])
    # The texture window also reads high variance on a thin band where a dark object part meets
    # a light one (painted lines, a dark part's rim); a solid see-through gap survives this.
    looks_tt = ndimage.binary_opening(looks_tt, np.ones((open_px, open_px)))
    lab, _ = ndimage.label(looks_tt)
    keep = np.zeros_like(looks_tt)
    blobs = []
    reach = np.ones((2 * (edge_px + 3) + 1,) * 2)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        # the blob's bounding box grown by the ring width, so the dilation stays local
        r = edge_px + 4
        y0, y1 = max(sl[0].start - r, 0), min(sl[0].stop + r, lab.shape[0])
        x0, x1 = max(sl[1].start - r, 0), min(sl[1].stop + r, lab.shape[1])
        blob = lab[y0:y1, x0:x1] == i
        px = int(blob.sum())
        if px < min_blob:
            continue
        ring = ndimage.binary_dilation(blob, reach) & ~blob
        enclosed = float(final[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0
        if enclosed < min_enclosed:
            continue
        keep[y0:y1, x0:x1] |= blob
        blobs.append((px, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop, round(enclosed, 3)))
    return keep, sorted(blobs, reverse=True)


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's approximation."""
    return float(np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))))


def rim_run(
    final: np.ndarray, params: tuple[float, ...], near_px: float = 3.0, probe_px: int = 5
) -> dict:
    """Class A hypothesis A1 (DESIGN.md §4.7): the mask edge runs along the turntable's outline.

    An object's outline crosses the turntable rim; it rarely follows it. Where the mask keeps
    turntable up to its edge (a kept pocket, or a sliver beside the object), the mask edge
    lies on the rim for a long stretch, with kept pixels on the turntable side and removed
    ones beyond. `params`: the turntable region (cx, cy, a, b, t, theta) at the mask's size.
    Returns the longest such stretch as arc length in px and as a share of the outline, and
    its bounding box."""
    from turntable2mesh.qa.turntable import ellipse_r

    cx, cy, a, b, t, _th = params
    h, w = final.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = ellipse_r(params, xx, yy)
    rim = np.abs(r - 1) * min(a, b) <= 0.7
    ry, rx = np.nonzero(rim)
    out = {"run_px": 0.0, "run_frac": 0.0, "bbox": None}
    if len(rx) == 0:
        return out
    edge = final ^ ndimage.binary_erosion(final)
    near = ndimage.distance_transform_edt(~edge)[ry, rx] <= near_px
    vx, vy = rx - cx, ry - cy
    n = np.hypot(vx, vy) + 1e-9
    ux, uy = vx / n, vy / n

    def at(k: int) -> np.ndarray:
        x = np.clip(np.round(rx + ux * k).astype(int), 0, w - 1)
        y = np.clip(np.round(ry + uy * k).astype(int), 0, h - 1)
        return final[y, x]

    on = near & at(-probe_px) & ~at(probe_px)
    nb = max(int(2 * np.pi * max(a, b)), 8)  # angle bins of <= 1 px of arc
    ang = np.arctan2(vy, vx)
    k = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    cnt = np.bincount(k, minlength=nb)
    mx = np.bincount(k, weights=rx, minlength=nb) / np.maximum(cnt, 1)
    my = np.bincount(k, weights=ry, minlength=nb) / np.maximum(cnt, 1)
    hit = np.zeros(nb, bool)
    hit[k[on]] = True
    if hit.all():
        best = (0, nb)
    else:  # longest cyclic run of hit bins
        start = int(np.argmin(hit))  # a miss: runs don't wrap past it
        order = (np.arange(nb) + start) % nb
        best, cur = (0, 0), None
        for i, j in enumerate(order):
            if hit[j]:
                cur = (cur[0], i + 1) if cur else (i, i + 1)
                if cur[1] - cur[0] > best[1] - best[0]:
                    best = cur
            else:
                cur = None
        best = (best[0] + start, best[1] + start)
    idx = [j % nb for j in range(best[0], best[1]) if cnt[j % nb] > 0]
    if len(idx) < 2:
        return out
    px, py = mx[idx], my[idx]
    run = float(np.hypot(np.diff(px), np.diff(py)).sum())
    perim = ellipse_perimeter(a, b) + 2 * t
    return {
        "run_px": round(run, 1),
        "run_frac": round(run / perim, 4),
        "bbox": [int(px.min()), int(py.min()), int(px.max()) + 1, int(py.max()) + 1],
    }
