"""Audit (QA check c, leave-one-out) on a synthetic model with known geometry."""

from __future__ import annotations

import numpy as np
import pytest

from turntable2mesh.colmap import geometry as G
from turntable2mesh.colmap import model as M
from turntable2mesh.stages.audit import AuditFrame, AuditParams, audit_model

W, H = 400, 300
CAM = ("SIMPLE_RADIAL", W, H, [380.0, W / 2, H / 2, -0.05])
N = 16


def look_at(center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = -center / np.linalg.norm(center)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ center


def sphere_points(n: int, r: float = 0.6, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return r * v / np.linalg.norm(v, axis=1, keepdims=True)


def build(points: np.ndarray, visible=lambda X, c: (X @ c) / np.linalg.norm(c) > 0.05):
    """A ring of N cameras; each observes the points on its side of the sphere (noise-free)."""
    imgs = {}
    for k in range(N):
        a = 2 * np.pi * k / N
        c = np.array([3 * np.cos(a), 0.8, 3 * np.sin(a)])
        R, t = look_at(c)
        vis = np.nonzero(visible(points, c))[0]
        x, y, _ = G.project(CAM, R, t, points[vis])
        imgs[k + 1] = M.Image(
            k + 1,
            f"f{k:02d}.jpg",
            1,
            R,
            t,
            len(vis),
            xy=np.stack([x, y], 1),
            p3d=vis.astype(np.int64) + 1,
        )
    track = np.zeros(len(points), int)
    for im in imgs.values():
        track[im.p3d - 1] += 1
    return M.Model(
        {1: CAM}, imgs, points.copy(), np.zeros(len(points)), track, np.arange(1, len(points) + 1)
    )


def silhouettes(model: M.Model, radius: float = 0.6) -> dict[str, np.ndarray]:
    """Kept mask per frame: the projected sphere (a filled disc of projected samples)."""
    from scipy import ndimage

    dense = sphere_points(4000, radius, seed=1) * np.linspace(0.2, 1, 4000)[:, None]
    out = {}
    for im in model.images.values():
        x, y, _ = G.project(CAM, im.R, im.t, dense)
        m = np.zeros((H, W), bool)
        m[np.clip(y.astype(int), 0, H - 1), np.clip(x.astype(int), 0, W - 1)] = True
        out[im.name] = ndimage.binary_fill_holes(ndimage.binary_dilation(m, iterations=6))
    return out


def frames_for(masks: dict[str, np.ndarray]) -> dict[str, AuditFrame]:
    fg = np.ones((H, W), bool)
    return {
        name: AuditFrame(name[:-4], "R", int(name[1:3]), lambda m=m: (m, fg))
        for name, m in masks.items()
    }


def test_projection_and_undistortion_round_trip():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (50, 3)) + [0, 0, 5]
    R, t = np.eye(3), np.zeros(3)
    for cam in (
        CAM,
        ("RADIAL", W, H, [380.0, 200, 150, -0.1, 0.02]),
        ("OPENCV", W, H, [380.0, 370.0, 200, 150, -0.1, 0.02, 0.001, -0.001]),
        ("PINHOLE", W, H, [380.0, 370.0, 200, 150]),
    ):
        x, y, _ = G.project(cam, R, t, X)
        uv = G.normalized(cam, np.stack([x, y], 1))
        assert np.allclose(uv, X[:, :2] / X[:, 2:], atol=1e-6), cam[0]


def test_leave_one_out_reproduces_noise_free_points():
    pts = sphere_points(300)
    m = build(pts)
    tr = G.Tracks(m)
    own = tr.observed_by(1)
    X, ok = tr.leave_one_out(1, own)
    assert ok.mean() > 0.8
    assert np.abs(X[ok] - pts[own[ok]]).max() < 1e-6


def test_clean_masks_flag_nothing():
    m = build(sphere_points(400))
    rows, stats = audit_model(m, frames_for(silhouettes(m)), AuditParams())
    assert stats["frames_audited"] == N and stats["frames_flagged"] == 0


def test_dropped_part_is_flagged_with_its_bbox():
    m = build(sphere_points(800))
    masks = silhouettes(m)
    cut = masks["f05.jpg"].copy()
    ys, xs = np.nonzero(cut)
    box = (int(np.median(xs)), int(ys.min()), int(xs.max()) + 1, int(np.median(ys)))
    cut[box[1] : box[3], box[0] : box[2]] = False  # drop the upper right quarter
    masks["f05.jpg"] = cut
    rows, stats = audit_model(m, frames_for(masks), AuditParams())
    flagged = [r for r in rows if r["flag"]]
    assert [r["stem"] for r in flagged] == ["f05"]
    x0, y0, x1, y1 = flagged[0]["clusters"][0]["bbox"]
    assert x0 >= box[0] - 1 and y0 >= box[1] - 1 and x1 <= box[2] + 1 and y1 <= box[3] + 1
    assert flagged[0]["clusters"][0]["hits"] >= 20


def test_points_removed_in_most_frames_are_not_object_points():
    pts = sphere_points(400)
    plate = np.c_[np.random.default_rng(5).uniform(-1.5, 1.5, (60, 2)), np.zeros(60)][:, [0, 2, 1]]
    plate[:, 1] = -0.9  # a "turntable" below the sphere, outside every silhouette
    m = build(np.r_[pts, plate], visible=lambda X, c: np.ones(len(X), bool))
    rows, stats = audit_model(m, frames_for(silhouettes(m)), AuditParams())
    assert stats["non_object_points"] >= 55
    assert stats["frames_flagged"] == 0


def test_leave_one_out_catches_a_frame_vouching_for_itself():
    """Frame 0's own (biased) observations pulled a point onto its kept mask; the point really
    lies on a part frame 0 dropped. Only the leave-one-out position shows the hit."""
    pts = sphere_points(800)
    m = build(pts, visible=lambda X, c: np.ones(len(X), bool))  # every frame sees every point
    masks = silhouettes(m)
    im0 = m.images[1]
    x, y, _ = G.project(CAM, im0.R, im0.t, pts)
    cx = np.median(x[im0.p3d - 1])
    part = np.nonzero(np.isin(np.arange(len(pts)), im0.p3d - 1) & (x > cx + 30))[0]
    assert len(part) > 25
    cut = masks["f00.jpg"].copy()
    cut[:, int(cx + 30) :] = False  # frame 0 dropped its right side
    masks["f00.jpg"] = cut
    # the stored points were triangulated with frame 0's biased observation: in frame 0 they
    # project at the cut edge, inside the kept mask
    m.xyz = m.xyz.copy()
    for i in part:
        ray = np.linalg.solve(im0.R, np.array([(cx + 10 - 200) / 380, (y[i] - 150) / 380, 1]))
        depth = np.linalg.norm(pts[i] - im0.center)
        m.xyz[i] = im0.center + ray / np.linalg.norm(ray) * depth
    p = AuditParams(max_removed_frac=1.0)
    with_loo = {r["stem"]: r for r in audit_model(m, frames_for(masks), p)[0]}
    without = {
        r["stem"]: r
        for r in audit_model(m, frames_for(masks), p.model_copy(update={"leave_one_out": False}))[0]
    }
    assert with_loo["f00"]["flag"]
    assert not without["f00"]["flag"]


def test_weakly_registered_frames_are_skipped():
    m = build(sphere_points(400))
    masks = silhouettes(m)
    masks["f03.jpg"] = np.zeros((H, W), bool)  # would be flagged
    rows, _ = audit_model(m, frames_for(masks), AuditParams(min_obs=10_000))
    assert all(r["pose_unreliable"] and not r["flag"] for r in rows)


@pytest.mark.parametrize("n", [0, 1])
def test_triangulate_needs_two_views(n):
    P = np.zeros((1, 3, 3, 4))
    P[0, :] = np.c_[np.eye(3), np.zeros(3)]
    valid = np.zeros((1, 3), bool)
    valid[0, :n] = True
    assert np.isnan(G.triangulate(P, np.zeros((1, 3, 2)), valid)).all()


def _occluded(X: np.ndarray, c: np.ndarray, r: float = 0.6) -> np.ndarray:
    """Points whose line of sight to camera centre c passes through the sphere of radius r."""
    d = X - c
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    t = -(u @ c)
    return (np.linalg.norm(c + u * t[:, None], axis=1) < r * 0.98) & (t > 0) & (t < L)


def test_visibility_drops_false_hits_from_hidden_turntable_points():
    """R1 audit: a turntable patch under the sphere's overhang is hidden behind the sphere in
    most frames, where it lands on kept pixels; counted there it passes as an object point and
    makes hits in the frames that see it. Counting only frames where it is visible removes
    those hits, and a real dropped part is still found."""
    pts = sphere_points(1500)
    patch = np.array([0.45, -0.45, 0]) + np.random.default_rng(3).normal(scale=0.03, size=(40, 3))
    X = np.r_[pts, patch]
    on_sphere = np.arange(len(X)) < len(pts)

    def visible(X, c):
        v = ~_occluded(X, c)
        v[on_sphere] = (X[on_sphere] @ c) / np.linalg.norm(c) > 0.05
        return v

    m = build(X, visible=visible)
    masks = silhouettes(m)

    def patch_hits(rows):
        return [p for r in rows for c in r["clusters"] for p in c["point_ids"] if p > len(pts)]

    off, _ = audit_model(m, frames_for(masks), AuditParams(visibility=False), ids=True)
    assert sum(r["flag"] for r in off) >= 1 and len(patch_hits(off)) >= 10  # the false hits
    on, _ = audit_model(m, frames_for(masks), AuditParams(visibility=True), ids=True)
    assert patch_hits(on) == [] and not any(r["flag"] for r in on)
    assert all(r["hidden"] >= 0 for r in on) and max(r["hidden"] for r in on) > 0
    # a real drop on f05 is still found with visibility on
    cut = masks["f05.jpg"].copy()
    ys, xs = np.nonzero(cut)
    cut[ys.min() : int(np.median(ys)), int(np.median(xs)) : xs.max() + 1] = False
    masks["f05.jpg"] = cut
    on, _ = audit_model(m, frames_for(masks), AuditParams(visibility=True), ids=True)
    assert [r["stem"] for r in on if r["flag"]] == ["f05"] and patch_hits(on) == []


def test_hidden_needs_nearer_neighbours():
    """A point is hidden only when most of the frame's own points around its projection are
    clearly nearer; same-depth or no neighbours means visible."""
    from turntable2mesh.stages.audit import hidden

    R, t = np.eye(3), np.zeros(3)
    im = M.Image(1, "f.jpg", 1, R, t, 0)
    cam = ("PINHOLE", W, H, [380.0, 380.0, W / 2, H / 2])
    p = AuditParams(vis_radius_px=16, vis_depth_tol=0.02)
    X = np.array([[0.0, 0, 4.0], [0.5, 0.3, 4.0], [-0.4, -0.2, 4.0]])
    near = np.array([[0.0, 0.0, 2.0], [0.004, 0, 2.0], [0, 0.004, 2.0]])  # in front of X[0]
    same = np.array([[0.5, 0.3, 4.0], [0.51, 0.3, 4.0], [0.5, 0.31, 4.03]])  # beside X[1]
    out = hidden(cam, im, X, np.r_[near, same], (H, W), p)
    assert out.tolist() == [True, False, False]  # X[2] has no neighbours: visible


def test_hidden_default_tolerance_is_6_percent():
    """R1 audit: neighbours 5 % nearer hide a point at 4 % but not at the 6 % default."""
    from turntable2mesh.stages.audit import hidden

    im = M.Image(1, "f.jpg", 1, np.eye(3), np.zeros(3), 0)
    cam = ("PINHOLE", W, H, [380.0, 380.0, W / 2, H / 2])
    X = np.array([[0.0, 0, 4.0]])
    z = 4.0 * 0.95
    own = np.array([[0.0, 0, z], [0.004 * z / 4, 0, z], [0, 0.004 * z / 4, z]])
    assert AuditParams().vis_depth_tol == 0.06
    assert hidden(cam, im, X, own, (H, W), AuditParams()).tolist() == [False]
    assert hidden(cam, im, X, own, (H, W), AuditParams(vis_depth_tol=0.04)).tolist() == [True]
