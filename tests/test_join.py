"""Silhouette join (colmap/join.py): a synthetic box seen by two camera rings sharing no point."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from turntable2mesh.colmap import join as J
from turntable2mesh.colmap import model as M

W, H, F = 320, 240, 300.0
BOX = np.array([1.6, 1.0, 0.25])  # a card-like box centred at the origin


def look_at(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = -c / np.linalg.norm(c)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ c


def ring(prefix: str, n: int, height: float, start: int) -> list[M.Image]:
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        c = np.array([5 * np.cos(a), 5 * np.sin(a), height])
        R, t = look_at(c)
        out.append(M.Image(start + k, f"{prefix}{k:03d}.jpg", 1, R, t, 0))
    return out


def face_points(sign: float, n: int, rng) -> np.ndarray:
    """Points on the top (+1) or bottom (-1) face and the upper or lower half of the sides."""
    top = np.c_[rng.uniform(-0.5, 0.5, (n, 2)) * BOX[:2], np.full(n, sign * BOX[2] / 2)]
    side = rng.uniform(-0.5, 0.5, (n, 3)) * BOX
    side[:, 2] = sign * np.abs(side[:, 2])
    side[: n // 2, 0] = np.sign(side[: n // 2, 0]) * BOX[0] / 2
    side[n // 2 :, 1] = np.sign(side[n // 2 :, 1]) * BOX[1] / 2
    return np.r_[top, side] * 0.98  # just inside the outline (no pixel aliasing at the edge)


def project(im: M.Image, X: np.ndarray) -> np.ndarray:
    Xc = X @ im.R.T + im.t
    return np.c_[F * Xc[:, 0] / Xc[:, 2] + W / 2, F * Xc[:, 1] / Xc[:, 2] + H / 2]


def silhouette(im: M.Image) -> np.ndarray:
    """The box's mask: every pixel inside the hull of its projected corners."""
    from scipy.spatial import Delaunay

    corners = (
        np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * BOX / 2
    )
    hull = Delaunay(project(im, corners))
    yy, xx = np.mgrid[0:H, 0:W]
    return (hull.find_simplex(np.c_[xx.ravel(), yy.ravel()]) >= 0).reshape(H, W)


def build(moved_by: np.ndarray | None) -> tuple[M.Model, dict[str, np.ndarray], set[str], set[str]]:
    """Ring A (above) sees top-side points, ring B (below) bottom-side ones; no point is seen by
    both. `moved_by`: similarity params applied to ring B and its points (the wrong join)."""
    rng = np.random.default_rng(1)
    a, b = ring("A", 16, 2.0, 1), ring("B", 16, -2.0, 101)
    XA, XB = face_points(1, 400, rng), face_points(-1, 400, rng)
    masks = {im.name: silhouette(im) for im in a + b}
    if moved_by is not None:
        fwd, _inv, Rs, ts, s = J.similarity(moved_by, XB.mean(0))
        c = XB.mean(0)
        XB = fwd(XB)
        b = [
            M.Image(
                im.id, im.name, 1, im.R @ Rs.T, -(im.R @ Rs.T) @ (c + ts) + s * (im.R @ c + im.t), 0
            )
            for im in b
        ]
    X = np.r_[XA, XB]
    ids = np.arange(1, len(X) + 1)
    imgs = {}
    for im, own in [(im, slice(0, len(XA))) for im in a] + [
        (im, slice(len(XA), len(X))) for im in b
    ]:
        p3d = ids[own]
        imgs[im.id] = M.Image(im.id, im.name, 1, im.R, im.t, len(p3d), project(im, X[own]), p3d)
    mod = M.Model({1: ("SIMPLE_PINHOLE", W, H, [F, W / 2, H / 2])}, imgs, X, np.full(len(X), 0.5),
                  np.full(len(X), 8), ids)  # fmt: skip
    return mod, masks, {im.name for im in a}, {im.name for im in b}


WRONG = np.r_[
    Rotation.from_euler("z", 14, degrees=True).as_rotvec(), [0.15, -0.05, 0.02], [np.log(0.92)]
]


def test_parts_are_found_by_shared_points():
    mod, _m, A, B = build(None)
    assert J.parts(mod) == [A, B] or J.parts(mod) == [B, A]


def test_stray_shared_points_dont_link_the_parts():
    """Each B image also observes one A point (a stray match, a different point each): one part
    by any shared point, two when a link needs 10 points shared by a pair of images (the MSI auto
    seed: no pair across the sides shared two)."""
    mod, _m, A, B = build(None)
    a_ids = [int(p) for p in next(im for im in mod.images.values() if im.name in A).p3d]
    imgs = dict(mod.images)
    for k, im in enumerate(i for i in mod.images.values() if i.name in B):
        p3d = np.r_[im.p3d, a_ids[k]]
        xy = np.r_[im.xy, im.xy[:1]]
        imgs[im.id] = M.Image(im.id, im.name, 1, im.R, im.t, len(p3d), xy, p3d)
    mod = M.Model(mod.cameras, imgs, mod.xyz, mod.error, mod.track, mod.point_ids)
    assert len(J.parts(mod)) == 1
    assert sorted(map(len, J.parts(mod, min_shared=10))) == [16, 16]


def test_a_correct_join_fits_both_masks():
    mod, masks, A, B = build(None)
    c = J.check(mod, A, B, lambda n: masks[n], min_obs=1)
    assert c["fixed_in_moved_outside_pct"] < 1 and c["moved_in_fixed_outside_pct"] < 1


def test_a_wrong_join_is_found_and_undone():
    mod, masks, A, B = build(WRONG)
    mask = lambda n: masks[n]  # noqa: E731
    before = J.check(mod, A, B, mask, min_obs=1)
    assert before["fixed_in_moved_outside_pct"] > 5 and before["moved_in_fixed_outside_pct"] > 5
    r = J.fit(mod, A, B, mask, frames_per_part=8, points_per_part=400, min_obs=1)
    assert (
        r["after"]["fixed_in_moved_outside_pct"] < 1
        and r["after"]["moved_in_fixed_outside_pct"] < 1
    )
    assert abs(r["rotation_deg"] - 14) < 1.5 and abs(r["scale"] - 1 / 0.92) < 0.02


# a misjoin the size of the MSI auto seed's (its sides 97 degrees and 2.1x apart)
FAR = np.r_[
    Rotation.from_euler("xz", [100, 30], degrees=True).as_rotvec(), [0.4, -0.3, 0.2], [np.log(2.1)]
]


def test_a_far_wrong_join_keeps_the_best_of_every_start():
    mod, masks, A, B = build(FAR)
    r = J.fit(mod, A, B, lambda n: masks[n], frames_per_part=8, points_per_part=400, min_obs=1)
    assert set(r["starts"]) == {"none", "axes+++", "axes+--", "axes-+-", "axes--+"}
    assert r["starts"][r["start"]] == min(r["starts"].values())
    assert (
        r["after"]["fixed_in_moved_outside_pct"] < 1
        and r["after"]["moved_in_fixed_outside_pct"] < 1
    )
    assert abs(r["scale"] - 1 / 2.1) < 0.02


def test_axis_starts_include_the_true_turn():
    rng = np.random.default_rng(3)
    XF = rng.normal(size=(500, 3)) * [1.6, 1.0, 0.25]
    R = Rotation.from_euler("xyz", [70, -20, 130], degrees=True)
    XM = 0.5 * R.apply(XF) + [1, 2, 3]
    errs = []
    for _name, p in J.starts(XF, XM):
        fwd, *_ = J.similarity(p, XM.mean(0))
        errs.append(float(np.abs(fwd(XM) - XF).max()))
    assert min(errs) < 0.05


def test_apply_txt_moves_one_part_and_keeps_its_reprojections(tmp_path: Path):
    mod, masks, A, B = build(WRONG)
    src = tmp_path / "src"
    src.mkdir()
    write_txt(mod, src)
    r = J.fit(mod, A, B, lambda n: masks[n], frames_per_part=8, points_per_part=400, min_obs=1)
    info = J.apply_txt(src, tmp_path / "dst", B, r["params"], r["center"])
    assert info == {"images_moved": 16, "points_moved": 800, "points_dropped": 0}
    m2 = M.read_txt(tmp_path / "dst")
    after = J.check(m2, A, B, lambda n: masks[n], min_obs=1)
    assert after["fixed_in_moved_outside_pct"] < 1 and after["moved_in_fixed_outside_pct"] < 1
    pidx = {int(p): i for i, p in enumerate(m2.point_ids)}
    for im in m2.images.values():  # every 2D point still lands where it was observed
        X = m2.xyz[[pidx[int(p)] for p in im.p3d]]
        assert np.abs(project(im, X) - im.xy).max() < 1e-6
    ma = {im.name: im for im in mod.images.values()}
    assert all(
        np.allclose(ma[im.name].center, im.center) for im in m2.images.values() if im.name in A
    )


def _r(v) -> str:
    return repr(float(v))


def write_txt(mod: M.Model, d: Path) -> None:
    """A COLMAP 4 text model (cameras, images, frames, rigs, points) for the synthetic scene."""
    d.joinpath("cameras.txt").write_text(
        "".join(
            f"{i} {m} {w} {h} {' '.join(map(_r, p))}\n" for i, (m, w, h, p) in mod.cameras.items()
        )
    )
    d.joinpath("rigs.txt").write_text("1 1 CAMERA 1\n")
    il, fl = [], []
    for im in mod.images.values():
        x, y, z, w = Rotation.from_matrix(im.R).as_quat()
        pose = " ".join(map(_r, (w, x, y, z, *im.t)))
        il.append(f"{im.id} {pose} 1 {im.name}")
        il.append(
            " ".join(f"{_r(u)} {_r(v)} {int(p)}" for (u, v), p in zip(im.xy, im.p3d, strict=True))
        )
        fl.append(f"{im.id} 1 {pose} 1 CAMERA 1 {im.id}")
    d.joinpath("images.txt").write_text("\n".join(il) + "\n")
    d.joinpath("frames.txt").write_text("\n".join(fl) + "\n")
    track: dict[int, list[str]] = {}
    for im in mod.images.values():
        for j, p in enumerate(im.p3d):
            track.setdefault(int(p), []).append(f"{im.id} {j}")
    d.joinpath("points3D.txt").write_text("".join(
        f"{int(p)} {' '.join(map(_r, X))} 128 128 128 0.5 {' '.join(track[int(p)])}\n"
        for p, X in zip(mod.point_ids, mod.xyz, strict=True)))  # fmt: skip


@pytest.mark.parametrize("model_name", ["CUSTOM"])
def test_unsupported_camera_model_says_so(model_name):
    mod, masks, A, B = build(None)
    mod.cameras[1] = (model_name, W, H, [F, W / 2, H / 2])
    with pytest.raises(ValueError, match="not supported"):
        J.check(mod, A, B, lambda n: masks[n], min_obs=1)


def test_frame_misfit_sees_a_pose_that_disagrees():
    """A frame at its true pose has (almost) every model point inside its mask; the same frame
    shifted sideways by 0.3 (about 18 px in the image) has a large share outside."""
    mod, masks, A, _B = build(None)
    name = sorted(A)[3]
    im = next(i for i in mod.images.values() if i.name == name)
    turned = M.Image(im.id, im.name, 1, im.R, im.t + [0.3, 0, 0], im.n_obs, im.xy, im.p3d)
    bad = M.Model(mod.cameras, {**mod.images, im.id: turned}, mod.xyz, mod.error, mod.track,
                  mod.point_ids)  # fmt: skip
    good_fit = J.frame_misfit(mod, [name, "missing.jpg"], masks.__getitem__)
    bad_fit = J.frame_misfit(bad, [name], masks.__getitem__)
    assert set(good_fit) == {name}  # a frame the model doesn't have is skipped
    assert good_fit[name] < 0.01
    assert bad_fit[name] > 0.1


def _sub(mod: M.Model, keep: set[str]) -> M.Model:
    """The images named in `keep` and the points they observe, as a model of their own."""
    imgs = {i: im for i, im in mod.images.items() if im.name in keep}
    seen = {int(p) for im in imgs.values() for p in im.p3d if p >= 0}
    sel = np.array([int(p) in seen for p in mod.point_ids])
    return M.Model(mod.cameras, imgs, mod.xyz[sel], mod.error[sel], mod.track[sel],
                   mod.point_ids[sel])  # fmt: skip


def test_separate_models_are_merged_and_joined(tmp_path: Path):
    """Join across models: ring B came out of the mapper as a model of its
    own, in its own frame (here FAR from A's). Merged into A's model it is a part the join fits;
    point IDs of the second model are moved above the first's."""
    mod, masks, A, B = build(FAR)
    (tmp_path / "a").mkdir()
    write_txt(_sub(mod, A), tmp_path / "a")
    (tmp_path / "b").mkdir()
    sb = _sub(mod, B)
    # the second model numbers its points from 1, as the mapper does
    remap = {int(p): k + 1 for k, p in enumerate(sb.point_ids)}
    imgs = {
        i: M.Image(
            im.id,
            im.name,
            1,
            im.R,
            im.t,
            im.n_obs,
            im.xy,
            np.array([remap[int(p)] for p in im.p3d]),
        )
        for i, im in sb.images.items()
    }
    sb = M.Model(sb.cameras, imgs, sb.xyz, sb.error, sb.track, np.arange(1, len(sb.xyz) + 1))
    write_txt(sb, tmp_path / "b")
    info = J.merge_txt(tmp_path / "a", tmp_path / "b", tmp_path / "m")
    assert info == {"images_added": 16, "images_in_both": 0, "points_added": 800,
                    "points_dropped": 0}  # fmt: skip
    m = M.read_txt(tmp_path / "m")
    assert len(m.images) == 32 and len(set(m.point_ids)) == 1600
    assert {im.name for im in m.images.values()} == A | B
    mask = lambda n: masks[n]  # noqa: E731
    r = J.fit(m, A, B, mask, frames_per_part=8, points_per_part=400, min_obs=1)
    assert min(r["before"]["fixed_in_moved_outside_pct"],
               r["before"]["moved_in_fixed_outside_pct"]) > 5  # fmt: skip
    J.apply_txt(tmp_path / "m", tmp_path / "j", B, r["params"], r["center"])
    after = J.check(M.read_txt(tmp_path / "j"), A, B, mask, min_obs=1)
    assert after["fixed_in_moved_outside_pct"] < 1 and after["moved_in_fixed_outside_pct"] < 1


def test_merge_drops_images_both_models_have(tmp_path: Path):
    mod, _masks, A, B = build(None)
    a0 = sorted(A)[0]
    for d, keep in (("a", A), ("b", B | {a0})):
        (tmp_path / d).mkdir()
        write_txt(_sub(mod, keep), tmp_path / d)
    info = J.merge_txt(tmp_path / "a", tmp_path / "b", tmp_path / "m")
    assert info["images_in_both"] == 1 and info["images_added"] == 16
    m = M.read_txt(tmp_path / "m")
    assert sorted(im.name for im in m.images.values()) == sorted(A | B)
    pidx = set(int(p) for p in m.point_ids)
    assert all(int(p) in pidx for im in m.images.values() for p in im.p3d if p >= 0)


def test_a_fit_found_the_other_way_is_inverted_onto_the_moved_part(tmp_path: Path):
    mod, masks, A, B = build(FAR)
    mask = lambda n: masks[n]  # noqa: E731
    r = J.fit_both(mod, A, B, mask, frames_per_part=8, points_per_part=400, min_obs=1)
    assert r["direction"] in ("moved onto fixed", "fixed onto moved (inverted)")
    (tmp_path / "src").mkdir()
    write_txt(mod, tmp_path / "src")
    J.apply_txt(tmp_path / "src", tmp_path / "dst", B, r["params"], r["center"])
    after = J.check(M.read_txt(tmp_path / "dst"), A, B, mask, min_obs=1)
    assert after["fixed_in_moved_outside_pct"] < 1 and after["moved_in_fixed_outside_pct"] < 1
    p = np.r_[Rotation.from_euler("xz", [40, 10], degrees=True).as_rotvec(), [1, 2, 3], 0.3]
    c = np.array([0.5, -1.0, 2.0])
    X = np.random.default_rng(0).normal(size=(20, 3))
    fwd, *_ = J.similarity(p, c)
    back, *_ = J.similarity(np.asarray(J.invert(list(p), list(c))), c)
    assert np.allclose(back(fwd(X)), X)


def test_the_camera_distance_ratio_ignores_a_part_s_own_scale():
    """A part sharing no points with the other has an SfM scale of its own,
    so the right join can have any scale (0.027 and 136.5 on the MSI). What it can't do is put
    the moved part's cameras much nearer or farther than the fixed part's."""
    rng = np.random.default_rng(1)  # build()'s draws: ring A's points, then ring B's
    face_points(1, 400, rng)
    c = list(face_points(-1, 400, rng).mean(0))  # the centre build() moves ring B about
    for s in (1 / 30, 1.0, 40.0):
        wrong = np.r_[WRONG[:6], [np.log(s)]]
        mod, _m, A, B = build(wrong)
        undo = J.invert(list(wrong), c)  # the right join: scale 1 / s
        assert J.camera_distance_ratio(mod, A, B, undo, c) == pytest.approx(1.0, abs=0.02), s
    mod, _m, A, B = build(None)
    collapse = list(np.r_[np.zeros(6), [np.log(0.01)]])  # the part shrunk onto its centre
    assert J.camera_distance_ratio(mod, A, B, collapse, c) < 0.1
