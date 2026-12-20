"""Turntable registration (colmap/turntable.py): the fit, repairs of folded or stray frames, the
near-only database copy and the pose rewrite, on synthetic rings."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from turntable2mesh.colmap import model as M
from turntable2mesh.colmap import turntable as TT

N = 72  # 5 degree steps


def look_at(c: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ c


AXIS, CENTRE = (0.1, -0.05, 1.0), (0.2, 0.1, 0.0)


def ring(n=AXIS, p=CENTRE, noise=0.0, seed=0):
    """A turntable ring: one camera at board level, the object turned in 5 degree steps (with a
    little jitter in the steps, as a hand-turned table has)."""
    n, p = np.asarray(n, float), np.asarray(p, float)
    n = n / np.linalg.norm(n)
    Rr, tr = look_at(np.array([2.7, 0.3, 0.1]), p)
    rng = np.random.default_rng(seed)
    phi = np.cumsum(np.r_[0, 5 + rng.uniform(-2, 2, N - 1)])
    R, t = TT.turned(Rr, tr, n, p, phi)
    stems = [f"DSC{k:05d}" for k in range(N)]
    poses = {}
    for k, s in enumerate(stems):
        Rk = Rotation.from_rotvec(rng.normal(0, np.radians(noise), 3)).as_matrix() @ R[k]
        poses[s] = (Rk, t[k])
    return poses, stems, n, p, phi


def ang(Ra, Rb) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra @ Rb.T).as_rotvec())))


def test_fit_recovers_the_turntable():
    poses, stems, n, p, _ = ring(noise=0.05)
    f = TT.fit(poses, stems)
    assert np.degrees(np.arccos(abs(f.n @ n))) < 0.2
    assert f.axis_consensus > 0.95
    assert np.median(f.rot_res) < 0.1 and f.rot_res.max() < 0.3
    # the axis line passes through p
    d = (p - f.p) - ((p - f.p) @ f.n) * f.n
    assert np.linalg.norm(d) < 0.02
    assert not TT.repairs(f, stems, 1.0)


def test_folded_and_stray_frames_are_repaired_near_the_truth():
    poses, stems, n, p, phi = ring(noise=0.03)
    truth = dict(poses)
    Rr, tr = poses[stems[0]]
    # four frames folded (half a turn about the axis), one stray (a 6 degree tilt)
    for k in (20, 21, 22, 50):
        R, t = TT.turned(Rr, tr, n, p, np.array([phi[k] + 180]))
        poses[stems[k]] = (R[0], t[0])
    tilt = Rotation.from_euler("x", 6, degrees=True).as_matrix()
    poses[stems[60]] = (tilt @ poses[stems[60]][0], poses[stems[60]][1])
    f = TT.fit(poses, stems)
    fix = TT.repairs(f, stems, 1.0)
    assert set(fix) == {stems[k] for k in (20, 21, 22, 50, 60)}
    for s, (R, t) in fix.items():
        # neighbours' mean angle: within a step's jitter of the truth
        assert ang(R, truth[s][0]) < 2.5
        assert np.linalg.norm(-R.T @ t - (-truth[s][0].T @ truth[s][1])) < 0.15


def _db(path: Path, names: list[str]) -> dict[str, int]:
    con = sqlite3.connect(path)
    con.execute("create table images (image_id integer primary key, name text)")
    con.execute("create table matches (pair_id integer primary key, rows int, cols int, data blob)")
    con.execute("create table two_view_geometries (pair_id integer primary key, rows int, "
                "cols int, data blob, config int)")  # fmt: skip
    ids = {}
    for i, nm in enumerate(names, 1):
        con.execute("insert into images values (?, ?)", (i, nm))
        ids[Path(nm).stem] = i
    for a in range(1, len(names) + 1):
        for b in range(a + 1, len(names) + 1):
            pid = a * TT.PAIR_BASE + b
            con.execute("insert into matches values (?, 10, 2, x'00')", (pid,))
            con.execute("insert into two_view_geometries values (?, 10, 2, x'00', 2)", (pid,))
    con.commit()
    con.close()
    return ids


def test_near_only_keeps_neighbours_in_shooting_order(tmp_path):
    ring_ = [f"R{k:02d}" for k in range(12)]
    db = tmp_path / "d.db"
    ids = _db(db, [f"{s}.jpg" for s in ring_] + ["X00.jpg"])
    gone = TT.near_only(db, [TT.Ring("R", ring_, full_turn=True)], max_gap=2)
    con = sqlite3.connect(db)
    left = {r[0] for r in con.execute("select pair_id from two_view_geometries")}
    assert left == {r[0] for r in con.execute("select pair_id from matches")}
    con.close()

    def pid(a, b):
        a, b = sorted((ids[a], ids[b]))
        return a * TT.PAIR_BASE + b

    assert pid("R00", "R02") in left and pid("R00", "R11") in left  # cyclic neighbours
    assert pid("R00", "R10") in left and pid("R00", "R03") not in left
    assert pid("R00", "R06") not in left  # half a turn apart: the look-alike pair
    assert all(pid(s, "X00") in left for s in ring_)  # pairs with other frames stay
    assert gone == 12 * 11 // 2 - 12 * 2
    gone_part = TT.near_only(db, [TT.Ring("R", ring_, full_turn=False)], max_gap=2)
    con = sqlite3.connect(db)
    left = {r[0] for r in con.execute("select pair_id from two_view_geometries")}
    con.close()
    assert gone_part == 3 and pid("R00", "R11") not in left  # a part turn doesn't wrap


def _write_model(d: Path) -> None:
    """Three cameras, four points: p1 seen by all, p2 by 0 and 2, p3 by 1 and 2, p4 by 0 and 1."""
    d.mkdir()
    (d / "cameras.txt").write_text("1 SIMPLE_PINHOLE 100 100 100 50 50\n")
    (d / "rigs.txt").write_text("1 1 CAMERA 1\n")
    obs = {1: [(1, 0), (2, 1), (4, 2)], 2: [(1, 0), (3, 1), (4, 2)], 3: [(1, 0), (2, 1), (3, 2)]}
    il, fl = [], []
    for i in (1, 2, 3):
        pose = f"1 0 0 0 {i}.0 0 5"
        il.append(f"{i} {pose} 1 F{i:02d}.jpg")
        il.append(" ".join(f"{10 + j} {20 + j} {p}" for p, j in obs[i]))
        fl.append(f"{i} 1 {pose} 1 CAMERA 1 {i}")
    (d / "images.txt").write_text("\n".join(il) + "\n")
    (d / "frames.txt").write_text("\n".join(fl) + "\n")
    tracks: dict[int, list[str]] = {}
    for i, o in obs.items():
        for p, j in o:
            tracks.setdefault(p, []).append(f"{i} {j}")
    (d / "points3D.txt").write_text(
        "".join(f"{p} 0 0 0 128 128 128 0.5 {' '.join(tracks[p])}\n" for p in (1, 2, 3, 4))
    )


def test_set_poses_txt_moves_only_the_named_frames_and_clears_their_observations(tmp_path):
    src = tmp_path / "src"
    _write_model(src)
    R = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    info = TT.set_poses_txt(src, tmp_path / "dst", {"F02": (R, np.array([9.0, 0, 5]))})
    # F02's three observations go; p3 (F02 + F03) and p4 (F01 + F02) are left with one each
    assert info == {"frames": 1, "observations_cleared": 3, "points_removed": 2}
    m = M.read_txt(tmp_path / "dst")
    by = {im.name: im for im in m.images.values()}
    assert np.allclose(by["F02.jpg"].R, R) and np.allclose(by["F02.jpg"].t, [9, 0, 5])
    assert np.allclose(by["F01.jpg"].t, [1, 0, 5]) and np.allclose(by["F03.jpg"].R, np.eye(3))
    assert (by["F02.jpg"].p3d == -1).all()
    assert list(by["F01.jpg"].p3d) == [1, 2, -1] and list(by["F03.jpg"].p3d) == [1, 2, -1]
    assert sorted(m.point_ids) == [1, 2]
    frames = (tmp_path / "dst" / "frames.txt").read_text().splitlines()
    f2 = next(ln.split() for ln in frames if ln.split()[0] == "2")
    assert [float(v) for v in f2[6:9]] == [9.0, 0.0, 5.0]


def _fit_with_bad(bad: set[int], step: float = 5.0) -> tuple[TT.Fit, list[str], np.ndarray]:
    """A turntable fit as `fit` returns it, made directly: true angles k x step, the frames in
    `bad` off the fit (rotation residual 5 degrees) with their angles scattered."""
    n = np.asarray(AXIS, float) / np.linalg.norm(AXIS)
    p = np.asarray(CENTRE, float)
    Rr, tr = look_at(np.array([2.7, 0.3, 0.1]), p)
    truth = np.arange(N) * step
    phi = TT._wrap(truth.copy())
    rng = np.random.default_rng(1)
    rot_res = np.full(N, 0.05)
    for k in bad:
        phi[k] = rng.uniform(-180, 180)
        rot_res[k] = 5.0
    f = TT.Fit(n, p, Rr, tr, phi, rot_res, np.zeros(N), 1.0, 1.0)
    return f, [f"DSC{k:05d}" for k in range(N)], truth


def test_a_bad_run_over_half_a_turn_is_filled_the_way_the_ring_turns():
    """MSI seed 0's E_level: a run of bad frames whose gap spans more than 180 degrees. The
    shorter way round put it in back to front (the ring folded); it goes forward now."""
    bad = set(range(20, 58))  # good 19 -> 58: 39 steps, 195 degrees
    f, stems, truth = _fit_with_bad(bad)
    fix = TT.repairs(f, stems, 1.0)
    assert set(fix) == {stems[k] for k in bad}
    for k in bad:
        R, t = fix[stems[k]]
        Rt, tt = f.pose(truth[k])
        assert ang(R, Rt[0]) < 1e-6, k


def test_bad_frames_at_the_ends_of_a_ring_are_extrapolated_not_stacked():
    bad = {0, 1, 2, 69, 70, 71}
    f, stems, truth = _fit_with_bad(bad)
    fix = TT.repairs(f, stems, 1.0)
    for k in bad:
        Rt, _ = f.pose(truth[k])
        assert ang(fix[stems[k]][0], Rt[0]) < 1e-6, k


def test_a_gap_under_half_a_turn_is_unchanged_bit_for_bit():
    """Where the shorter way is the turn's way, the angle is the old `_wrap` value exactly, so
    every ring the bug didn't touch is repaired as before."""
    for d, exp in ((170.0, 160.0), (-30.0, -25.0), (350.0, 5.0), (10.0, 190.0)):
        assert TT.gap_turn(d, exp) == float(TT._wrap(d))
    assert TT.gap_turn(-163.3, 160.0) == -163.3 + 360.0
    assert TT.gap_turn(163.3, -160.0) == 163.3 - 360.0
    assert TT.gap_turn(10.0, 400.0) == 370.0


def test_a_slip_at_the_ring_end_the_turn_check_rejects_is_repaired():
    """The MSI's F_level on seeds 3, 6, 10: the last frames slipped together 11-26 degrees, fit
    in rotation, under the old 20 degree order limit; the turn check fails a step back over 10.
    The limit is now the check's own (Params.max_order_deg 10)."""
    f, stems, truth = _fit_with_bad(set())
    for k in (69, 70, 71):
        f.phi[k] = TT._wrap(truth[k] + 15.0)
    assert not TT.repairs(f, stems, 1.0, max_order_deg=20.0)
    fix = TT.repairs(f, stems, 1.0, max_order_deg=TT.Params.max_order_deg)
    assert {stems[k] for k in (69, 70, 71)} <= set(fix)
    for k in (69, 70, 71):
        Rt, _ = f.pose(truth[k])
        assert ang(fix[stems[k]][0], Rt[0]) < 1e-6, k
