"""Turntable region (DESIGN.md §4.4 step 4).

The turntable is static in the image (fixed camera, it only spins), so its silhouette is the
same in every frame of a ring. Model: an ellipse (top face) swept down by t px (side band),
rolled by up to ±10°, fitted to rim points of the turntable candidate (backdrop mask or dark
pixels, minus the object mask) pooled over the whole ring.

A fit is checked for plausibility. Low, nearly edge-on rings (the figure's) gave
fits covering most of the frame, and check (a) then flagged every frame; such a ring now
reports (a) as unavailable instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares


@dataclass
class Turntable:
    cx: float
    cy: float
    a: float  # half width of the top-face ellipse
    b: float  # half height of the top-face ellipse
    t: float  # vertical sweep (side band), px
    theta: float = 0.0  # roll, radians

    def region(self, shape: tuple[int, int], grow: float = 0.0) -> np.ndarray:
        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w]
        return ellipse_r(self.as_params(), xx, yy, grow) <= 1

    def as_params(self) -> tuple[float, ...]:
        return (self.cx, self.cy, self.a, self.b, self.t, self.theta)

    def as_list(self) -> list[float]:
        v = [round(x, 1) for x in (self.cx, self.cy, self.a, self.b, self.t)]
        return v + [round(float(np.degrees(self.theta)), 2)]

    def scaled(self, s: float) -> Turntable:
        return Turntable(self.cx * s, self.cy * s, self.a * s, self.b * s, self.t * s, self.theta)


def ellipse_r(p, x, y, grow: float = 0.0):
    """Normalised radius of (x, y) w.r.t. the swept, rotated ellipse (<= 1 is inside)."""
    cx, cy, a, b, t, th = p
    c, s = np.cos(th), np.sin(th)
    u = (x - cx) * c + (y - cy) * s
    v = -(x - cx) * s + (y - cy) * c
    vc = np.clip(v, -t / 2, t / 2)
    return np.sqrt((u / (a + grow)) ** 2 + ((v - vc) / (b + grow)) ** 2)


def candidate(fg: np.ndarray, obj: np.ndarray, rgb: np.ndarray | None) -> tuple:
    """(candidate, filled_fg): (backdrop mask or dark pixels) minus the object mask. BiRefNet
    sometimes drops parts of a black turntable; dark pixels fill the gaps (assumes a dark
    turntable on a light backdrop, as in the sample sets)."""
    f = fg > 0.5
    if rgb is not None:
        lum = rgb.astype(np.float32).mean(2)
        bd = np.median(lum[~f]) if (~f).any() else 255.0
        f = f | ndimage.binary_opening(lum < 0.35 * bd, np.ones((5, 5)))
    tt = ndimage.binary_opening(f & (obj <= 0.5), np.ones((11, 11)))
    lab, n = ndimage.label(tt)
    if n == 0:
        return tt, f
    sizes = ndimage.sum(tt, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sizes > 0.1 * sizes.max())[0]), f


def rim_points(tt: np.ndarray, f: np.ndarray, step: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Rim points of the candidate that border the backdrop: per column the lowest and highest
    pixel, per row the left/right ends."""
    h, w = tt.shape
    xs: list[int] = []
    ys: list[int] = []
    for x in range(0, w, step):
        col = np.nonzero(tt[:, x])[0]
        if len(col) == 0:
            continue
        lo, hi = col.max(), col.min()
        if lo + 3 < h and not f[lo + 3, x]:
            xs.append(x)
            ys.append(lo)
        if hi - 3 >= 0 and not f[hi - 3, x]:
            xs.append(x)
            ys.append(hi)
    for y in range(0, h, step):
        row = np.nonzero(tt[y])[0]
        if len(row) == 0:
            continue
        lft, rgt = row.min(), row.max()
        if lft - 3 >= 0 and not f[y, lft - 3]:
            xs.append(lft)
            ys.append(y)
        if rgt + 3 < w and not f[y, rgt + 3]:
            xs.append(rgt)
            ys.append(y)
    return np.array(xs, float), np.array(ys, float)


def fit(fgs, objs, rgbs=None, max_points: int = 20000) -> Turntable | None:
    """Fit the region to rim points pooled over the frames of a ring (bounded by the
    candidate's extent, soft-L1, fixed residual scale)."""
    rgbs = rgbs if rgbs is not None else [None] * len(fgs)
    pts_x, pts_y, cand = [], [], None
    for fg, obj, rgb in zip(fgs, objs, rgbs, strict=True):
        tt, f = candidate(fg, obj, rgb)
        x, y = rim_points(tt, f)
        pts_x.append(x)
        pts_y.append(y)
        cand = tt if cand is None else cand | tt
    xs, ys = np.concatenate(pts_x), np.concatenate(pts_y)
    if len(xs) < 20 or cand is None or not cand.any():
        return None
    if len(xs) > max_points:
        i = np.random.default_rng(0).choice(len(xs), max_points, replace=False)
        xs, ys = xs[i], ys[i]
    ky, kx = np.nonzero(cand)
    x0, x1, y1 = np.percentile(kx, 1), np.percentile(kx, 99), np.percentile(ky, 99)
    a0 = (x1 - x0) / 2
    b0, t0 = 0.25 * a0, 0.08 * a0
    roll = np.radians(10)
    lb = np.array([x0, ky.min() - 0.5 * a0, 0.85 * a0, 2, 0, -roll])
    ub = np.array([x1, y1, 1.15 * a0, 1.0 * a0, 0.2 * a0, roll])  # side band t <= 0.2 a
    p0 = np.clip([(x0 + x1) / 2, y1 - b0 - t0 / 2, a0, b0, t0, 0.0], lb + 1e-3, ub - 1e-3)

    def res(p):
        return (ellipse_r(p, xs, ys) - 1) * b0

    sol = least_squares(res, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0)
    return Turntable(*(float(v) for v in sol.x))


def plausibility(
    tt: Turntable | None,
    shape: tuple[int, int],
    elevation_deg: float | None = None,
    max_area_frac: float = 0.35,
    max_ratio_error: float = 0.2,
) -> tuple[bool, str]:
    """(ok, reason). A fit is implausible when its region covers more than max_area_frac of
    the frame, or when its b/a disagrees with sin(camera elevation) measured at grouping
    by more than max_ratio_error."""
    if tt is None:
        return False, "no turntable fit (too few rim points)"
    area = float(tt.region(shape).mean())
    if area > max_area_frac:
        return False, f"turntable region covers {area:.0%} of the frame"
    if elevation_deg is not None:
        expect = float(np.sin(np.radians(elevation_deg)))
        got = tt.b / tt.a
        if abs(got - expect) > max_ratio_error:
            return False, (
                f"turntable fit b/a {got:.2f} doesn't match the camera elevation "
                f"({elevation_deg:.0f}° → {expect:.2f})"
            )
    return True, ""
