"""Does a pixel show the object, by the other rings' masks? (flag list, DESIGN.md §4.7)

A ray test against a soft visual hull: a pixel of frame k shows the object when some point
along its ray (inside the depth range of k's own solved points) lands inside the masks of at
least `min_share` of the voting frames that see it. Voting frames are the frames of the
*other* rings, so a mask fault shared along one ring can't vote for itself, and their masks
are grown by the edge band first, so the solve's ordinary silhouette misfit (points landing a
little outside a mask) doesn't carve the object.

A pixel outside the object's true silhouette sees past the object (cardboard prop, turntable,
backdrop): its ray misses the object, every sample on it lands outside most voting masks and
the test says "not object". A pixel inside the true silhouette that a mask removed (a hole)
has a ray through the object: the samples near the surface land inside the voting masks.

Masks are held at `scale` of the ML size (a quarter by default) as packed booleans: 474 MSI
frames at 400 x 267 are 50 MB.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from turntable2mesh.colmap import geometry as G
from turntable2mesh.colmap import model as M

log = logging.getLogger(__name__)


@dataclass
class Voter:
    name: str
    ring: str
    cam: tuple
    R: np.ndarray
    t: np.ndarray
    mask: np.ndarray  # (h, w) bool at hull scale, grown by the band


class Hull:
    def __init__(
        self,
        model: M.Model,
        frames: dict[str, tuple[str, Callable[[], np.ndarray]]],
        band_frac: float,
        scale: float = 0.25,
        min_share: float = 0.9,
        min_views: int = 12,
        samples: int = 48,
    ):
        """`frames`: image name -> (ring, loader of the final mask at ML size, bool)."""
        self.model, self.min_share = model, min_share
        self.min_views, self.samples = min_views, samples
        self.voters: list[Voter] = []
        self.ml_shapes: dict[str, tuple[int, int]] = {}
        self.by_name = model.by_name()
        for name, (ring, load) in frames.items():
            im = self.by_name.get(name)
            if im is None:
                continue
            m = load()
            h, w = m.shape
            self.ml_shapes[name] = (h, w)
            band = band_frac * max(h, w)
            if band > 0:  # grow at full size (the band is a few px there), then shrink
                m = ndimage.distance_transform_edt(~m) <= band
            hs, ws = max(1, round(h * scale)), max(1, round(w * scale))
            small = _shrink_any(m, hs, ws)
            self.voters.append(Voter(name, ring, model.cameras[im.camera], im.R, im.t, small))
        self.ring_of = {n: r for n, (r, _l) in frames.items()}
        self.depth_cache: dict[str, tuple[float, float]] = {}
        log.debug("hull: %d voting frames", len(self.voters))

    def depth_range(self, name: str) -> tuple[float, float] | None:
        """Depths of the frame's own observed points (2nd-98th percentile, widened 10 %)."""
        if name in self.depth_cache:
            return self.depth_cache[name]
        im = self.by_name[name]
        if im.p3d is None:
            return None
        ids = im.p3d[im.p3d != -1]
        if len(ids) < 10 or self.model.point_ids is None:
            return None
        pos = {int(p): i for i, p in enumerate(self.model.point_ids)}
        X = self.model.xyz[[pos[int(p)] for p in ids if int(p) in pos]]
        z = (X @ im.R.T + im.t)[:, 2]
        lo, hi = np.percentile(z[z > 0], [2, 98])
        span = hi - lo
        out = (max(lo - 0.1 * span, 1e-6), hi + 0.1 * span)
        self.depth_cache[name] = out
        return out

    def object_pixels(
        self, name: str, xy: np.ndarray, skip: set[str] | None = None, share: float | None = None
    ) -> np.ndarray:
        """For pixels `xy` (N, 2; ML px, pixel centres) of image `name`: 1 = shows the object,
        0 = doesn't, -1 = undecided (too few voting frames see any sample on the ray). `skip`:
        image names that don't vote (default: the frame's whole ring). `share`: the voting share
        a sample needs (default min_share); a lower share makes "doesn't show it" a stronger
        claim (class A asks that no sample on the ray reaches it)."""
        im = self.by_name[name]
        cam = self.model.cameras[im.camera]
        dr = self.depth_range(name)
        out = np.full(len(xy), -1, int)
        if dr is None or len(xy) == 0:
            return out
        if skip is None:
            voters = [v for v in self.voters if v.ring != self.ring_of.get(name)]
        else:
            voters = [v for v in self.voters if v.name not in skip and v.name != name]
        if len(voters) < self.min_views:
            return out
        # rays in the solve's pixels: ML px are scaled by the camera / mask size ratio
        h_ml, w_ml = self.ml_shapes[name]
        sx, sy = cam[1] / w_ml, cam[2] / h_ml
        uv = G.normalized(cam, np.c_[xy[:, 0] * sx, xy[:, 1] * sy])
        d = np.c_[uv, np.ones(len(uv))]
        z = np.linspace(dr[0], dr[1], self.samples)
        Xc = (d[:, None, :] * z[None, :, None]).reshape(-1, 3)
        X = (Xc - im.t) @ im.R  # camera -> world (R orthonormal)
        inside = np.zeros(len(X), np.int32)
        views = np.zeros(len(X), np.int32)
        for v in voters:
            x, y, zz = G.project(v.cam, v.R, v.t, X)
            hs, ws = v.mask.shape
            x, y = x * ws / v.cam[1], y * hs / v.cam[2]
            ok = (zz > 0) & (x >= 0) & (y >= 0) & (x < ws) & (y < hs)
            xi = np.clip(np.nan_to_num(x).astype(int), 0, ws - 1)
            yi = np.clip(np.nan_to_num(y).astype(int), 0, hs - 1)
            views += ok
            inside += ok & v.mask[yi, xi]
        views = views.reshape(len(xy), -1)
        inside = inside.reshape(len(xy), -1)
        enough = views >= self.min_views
        need = self.min_share if share is None else share
        obj = enough & (inside >= need * views)
        out[enough.any(1)] = 0
        out[obj.any(1)] = 1
        return out


def _shrink_any(m: np.ndarray, hs: int, ws: int) -> np.ndarray:
    h, w = m.shape
    ys = np.arange(h) * hs // h
    xs = np.arange(w) * ws // w
    out = np.zeros((hs, ws), bool)
    yy, xx = np.nonzero(m)
    out[ys[yy], xs[xx]] = True
    return out


def sample_pixels(region: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Up to n pixel centres (x + 0.5, y + 0.5) drawn evenly from a boolean region."""
    yy, xx = np.nonzero(region)
    if len(xx) > n:
        k = np.random.default_rng(seed).choice(len(xx), n, replace=False)
        yy, xx = yy[k], xx[k]
    return np.c_[xx + 0.5, yy + 0.5]


def region_share(
    hull: Hull,
    name: str,
    region: np.ndarray,
    n: int,
    skip: set[str] | None = None,
    share: float | None = None,
) -> dict:
    """Test up to n pixels of `region` (ML size): {tested, object, empty, undecided, share}."""
    xy = sample_pixels(region, n)
    r = hull.object_pixels(name, xy, skip, share)
    dec = (r >= 0).sum()
    return {
        "tested": int(len(r)),
        "object": int((r == 1).sum()),
        "empty": int((r == 0).sum()),
        "undecided": int((r == -1).sum()),
        "share": round(float((r == 1).sum() / dec), 4) if dec else None,
        "area_px": int(region.sum()),
    }
