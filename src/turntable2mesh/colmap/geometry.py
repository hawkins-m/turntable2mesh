"""Camera projection, undistortion and linear triangulation for COLMAP models (audit, check c).

Pixel convention is COLMAP's: the centre of the top-left pixel is (0.5, 0.5), so pixel index
= floor(coordinate). Supported camera models: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL,
OPENCV (the ones the solve can produce).
"""

from __future__ import annotations

import numpy as np

from turntable2mesh.colmap.model import Model


def _split(model: str, prm: list[float]) -> tuple[float, float, float, float, list[float]]:
    """(fx, fy, cx, cy, distortion) for a COLMAP camera."""
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy, *k = prm
        return f, f, cx, cy, k
    if model in ("PINHOLE", "OPENCV"):
        fx, fy, cx, cy, *k = prm
        return fx, fy, cx, cy, k
    raise NotImplementedError(f"camera model {model}")


def _distort(model: str, k: list[float], u: np.ndarray, v: np.ndarray):
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        return u, v
    r2 = u * u + v * v
    if model == "SIMPLE_RADIAL":
        d = 1 + k[0] * r2
        return u * d, v * d
    if model == "RADIAL":
        d = 1 + k[0] * r2 + k[1] * r2 * r2
        return u * d, v * d
    if model == "OPENCV":
        k1, k2, p1, p2 = k
        d = 1 + k1 * r2 + k2 * r2 * r2
        uv = u * v
        return (
            u * d + 2 * p1 * uv + p2 * (r2 + 2 * u * u),
            v * d + 2 * p2 * uv + p1 * (r2 + 2 * v * v),
        )
    raise NotImplementedError(f"camera model {model}")


def project(cam: tuple, R: np.ndarray, t: np.ndarray, X: np.ndarray):
    """World points (N, 3) -> pixel x, y and camera depth z (each (N,))."""
    model, _w, _h, prm = cam
    fx, fy, cx, cy, k = _split(model, prm)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = Xc[:, 0] / z, Xc[:, 1] / z
    ud, vd = _distort(model, k, u, v)
    return fx * ud + cx, fy * vd + cy, z


def normalized(cam: tuple, xy: np.ndarray, iters: int = 20) -> np.ndarray:
    """Pixel coordinates (N, 2) -> undistorted normalized camera coordinates (N, 2)."""
    model, _w, _h, prm = cam
    fx, fy, cx, cy, k = _split(model, prm)
    ud, vd = (xy[:, 0] - cx) / fx, (xy[:, 1] - cy) / fy
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        return np.stack([ud, vd], 1)
    u, v = ud.copy(), vd.copy()
    for _ in range(iters):  # fixed point: u = u + (ud - distort(u))
        du, dv = _distort(model, k, u, v)
        u, v = u + (ud - du), v + (vd - dv)
    return np.stack([u, v], 1)


def triangulate(P: np.ndarray, uv: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Batched linear (DLT) triangulation.

    P (N, M, 3, 4) projection matrices [R|t] per point and view, uv (N, M, 2) normalized
    coordinates, valid (N, M) which views to use. Unused views contribute zero rows, which
    leave the least-squares solution unchanged. Returns (N, 3); rows with < 2 views are NaN.
    """
    rows_u = uv[..., 0:1] * P[..., 2, :] - P[..., 0, :]
    rows_v = uv[..., 1:2] * P[..., 2, :] - P[..., 1, :]
    A = np.concatenate([rows_u, rows_v], axis=1) * np.concatenate([valid, valid], 1)[..., None]
    _, _, vt = np.linalg.svd(A)
    Xh = vt[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = Xh[:, :3] / Xh[:, 3:4]
    X[valid.sum(1) < 2] = np.nan
    return X


class Tracks:
    """Observations of a model's 3D points, for leave-one-out re-triangulation.

    obs_pt (K,) index into model.xyz, obs_img (K,) image id, obs_uv (K, 2) normalized,
    undistorted coordinates. Points whose ids are missing from points3D are dropped.
    """

    def __init__(self, model: Model):
        if model.point_ids is None:
            raise ValueError("model was read without point ids")
        idx = {int(pid): i for i, pid in enumerate(model.point_ids)}
        pts, imgs, uvs = [], [], []
        for im in model.images.values():
            if im.p3d is None or im.xy is None:
                continue
            sel = im.p3d != -1
            if not sel.any():
                continue
            pi = np.array([idx.get(int(p), -1) for p in im.p3d[sel]])
            keep = pi >= 0
            pts.append(pi[keep])
            imgs.append(np.full(int(keep.sum()), im.id))
            uvs.append(normalized(model.cameras[im.camera], im.xy[sel][keep]))
        self.obs_pt = np.concatenate(pts) if pts else np.zeros(0, int)
        self.obs_img = np.concatenate(imgs) if imgs else np.zeros(0, int)
        self.obs_uv = np.concatenate(uvs) if uvs else np.zeros((0, 2))
        self.Rt = {i: np.c_[im.R, im.t] for i, im in model.images.items()}
        self.centers = {i: im.center for i, im in model.images.items()}

    def leave_one_out(
        self, image_id: int, points: np.ndarray, max_views: int = 12, min_angle_deg: float = 2.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Re-triangulate `points` (indices into model.xyz) without image `image_id`'s
        observations. Returns (X (n, 3), ok (n,)): ok is False with fewer than 2 other views,
        a triangulation angle below `min_angle_deg`, or a point behind any camera used."""
        points = np.asarray(points)
        n = len(points)
        if n == 0:
            return np.zeros((0, 3)), np.zeros(0, bool)
        srt = np.argsort(points)
        sel = np.isin(self.obs_pt, points) & (self.obs_img != image_id)
        o_pt = srt[np.searchsorted(points[srt], self.obs_pt[sel])]  # position in `points`
        o_img, o_uv = self.obs_img[sel], self.obs_uv[sel]
        order = np.argsort(o_pt, kind="stable")
        o_pt, o_img, o_uv = o_pt[order], o_img[order], o_uv[order]
        start = np.searchsorted(o_pt, np.arange(n))
        slot = np.arange(len(o_pt)) - start[o_pt]
        use = slot < max_views
        o_pt, o_img, o_uv, slot = o_pt[use], o_img[use], o_uv[use], slot[use]
        P = np.zeros((n, max_views, 3, 4))
        uv = np.zeros((n, max_views, 2))
        valid = np.zeros((n, max_views), bool)
        C = np.full((n, max_views, 3), np.nan)
        P[o_pt, slot] = np.stack([self.Rt[i] for i in o_img]) if len(o_img) else 0
        C[o_pt, slot] = np.stack([self.centers[i] for i in o_img]) if len(o_img) else np.nan
        uv[o_pt, slot] = o_uv
        valid[o_pt, slot] = True
        X = triangulate(P, uv, valid)
        ok = valid.sum(1) >= 2
        # cheirality in every view used
        Xh = np.c_[X, np.ones(n)]
        depth = np.einsum("nmj,nj->nm", P[:, :, 2, :], np.nan_to_num(Xh))
        ok &= ~np.any(valid & (depth <= 0), axis=1)
        # triangulation angle: widest angle between the first view's ray and the others
        rays = X[:, None, :] - C
        rays /= np.linalg.norm(rays, axis=2, keepdims=True)
        cos = np.einsum("nmj,nj->nm", rays, rays[:, 0, :])
        cos = np.where(valid, cos, 1.0)
        with np.errstate(invalid="ignore"):
            ang = np.degrees(np.arccos(np.clip(np.nanmin(cos, axis=1), -1, 1)))
        ok &= np.nan_to_num(ang) >= min_angle_deg
        ok &= np.all(np.isfinite(X), axis=1)
        return X, ok

    def observed_by(self, image_id: int) -> np.ndarray:
        """Indices (into model.xyz) of the points image `image_id` observes."""
        return np.unique(self.obs_pt[self.obs_img == image_id])
