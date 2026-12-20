"""Turntable registration: rings that fold in the solve, registered again into the solved model
with the turntable's own constraint (DESIGN.md §4.6; first needed for the MSI's board-level rings).

A ring shot on a turntable with a fixed camera is one camera pose turned about one axis line.
Board-level rings fold because the two long edges look alike edge-on: frames half a turn apart
match, and the mapper packs the turn into half a circle. Two things undo it:

1. Near-only matches. On a copy of the database, matches between frames of the same ring that
   are more than `max_gap` frames apart in shooting order (cyclic for a full turn) are deleted.
   The half-turn look-alikes go; neighbours keep hundreds of inliers. The ring is then
   registered into the model, everything already there held, in rounds at COLMAP's default
   thresholds (weak ones only until `weak_until` frames are in, to get a start).
2. Turntable repair. The model "one pose turned by phi_k about the axis (n, p)" is fitted to the
   ring's registered poses (robust); a frame whose rotation disagrees with it by more than
   `max_rot_deg`, or whose angle jumps against the shooting order (a fold, a frame placed ahead),
   gets the pose the fit predicts at the angle its good neighbours put it, loses its old
   observations, and is held from then on; the ring is re-triangulated and bundle adjusted
   with everything else held. Repeated until no frame disagrees (or `repair_passes`).

The caller judges the result (turn coverage, the gate) and keeps it only if it passes."""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import model as M
from turntable2mesh.colmap import tool
from turntable2mesh.colmap.register import drop_from_database, held_unchanged, run_held_ba

log = logging.getLogger(__name__)

WEAK = ["--Mapper.abs_pose_min_num_inliers", "15", "--Mapper.abs_pose_min_inlier_ratio", "0.15"]
PAIR_BASE = 2147483647  # COLMAP's pair_id = id1 * PAIR_BASE + id2 (id1 < id2)


@dataclass
class Ring:
    id: str
    stems: list[str]  # shooting order
    full_turn: bool = True


@dataclass
class Params:
    max_gap: int = 4  # near pairs: at most this many frames apart in shooting order
    weak_until: int = 10  # weak registration thresholds until this many ring frames are in
    max_rounds: int = 30
    max_rot_deg: float = 1.0  # a frame further off the turntable fit is repaired
    # a frame further than this from where its neighbours put it is repaired: the turn check's
    # turn_back_deg, so the repair fixes what the check would reject (a slip of 11-26 degrees at
    # the MSI's F_level end passed the old 20 and failed the check)
    max_order_deg: float = 10.0
    repair_passes: int = 4
    threads: int = -1  # mapper threads (colmap/commands._threads)


@dataclass
class Fit:
    n: np.ndarray  # axis direction (world)
    p: np.ndarray  # a point on the axis
    R_ref: np.ndarray  # the reference frame's pose (phi = 0)
    t_ref: np.ndarray
    phi: np.ndarray  # degrees, per frame (the order given)
    rot_res: np.ndarray  # degrees, per frame: fitted vs registered rotation
    centre_res_pct: np.ndarray  # per frame: camera centre distance, % of the radius
    radius: float
    axis_consensus: float = 0.0  # share of frame pairs whose relative rotation agrees on n

    def pose(self, phi: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return turned(self.R_ref, self.t_ref, self.n, self.p, np.atleast_1d(phi))


def turned(R_ref: np.ndarray, t_ref: np.ndarray, n: np.ndarray, p: np.ndarray,
           phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Poses (A,3,3), (A,3) of the reference camera with the object turned by phi degrees about
    the line (n, p): x = R_ref (Q (X - p) + p) + t_ref."""
    Q = Rotation.from_rotvec(np.outer(np.radians(phi), n)).as_matrix()
    R = R_ref @ Q
    t = t_ref + np.einsum("ij,aj->ai", R_ref, p - np.einsum("aij,j->ai", Q, p))
    return R, t


def _basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def axis(Rs: list[np.ndarray], centres: np.ndarray, tol_deg: float = 5.0
         ) -> tuple[np.ndarray, np.ndarray, float, float]:  # fmt: skip
    """Axis direction, axis point and radius from registered poses, and the share of pairs that
    agree. Pairs' relative rotations share the turntable axis, a frame folded by half a turn
    about it included; the direction most of them lie within tol_deg of wins (either sign)."""
    ax = []
    for i in range(len(Rs)):
        for j in range(i + 1, len(Rs)):
            rv = Rotation.from_matrix(Rs[i].T @ Rs[j]).as_rotvec()
            a = np.linalg.norm(rv)
            if np.degrees(a) > 10:
                ax.append(rv / a)
    if len(ax) < 3:
        raise ValueError("turntable fit: too few frames far enough apart to find the axis")
    A = np.array(ax)
    cos = np.cos(np.radians(tol_deg))
    cand = A[np.random.default_rng(0).choice(len(A), min(400, len(A)), replace=False)]
    best = max(cand, key=lambda c: int((np.abs(A @ c) > cos).sum()))
    sel = A[np.abs(A @ best) > cos]
    n = (sel * np.sign(sel @ best)[:, None]).mean(0)
    n /= np.linalg.norm(n)
    u, v = _basis(n)
    P2 = np.c_[centres @ u, centres @ v]
    sol = np.linalg.lstsq(np.c_[2 * P2, np.ones(len(P2))], (P2**2).sum(1), rcond=None)[0]
    p = sol[0] * u + sol[1] * v + float((centres @ n).mean()) * n
    r = float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2))
    return n, p, r, len(sel) / len(A)


def fit(poses: dict[str, tuple[np.ndarray, np.ndarray]], stems: list[str]) -> Fit:
    """The turntable model fitted to the registered poses of `stems` (robust: a few frames far off
    it don't move it). poses: stem -> (R, t), world to camera."""
    st = [s for s in stems if s in poses]
    if len(st) < 5:
        raise ValueError(f"turntable fit: {len(st)} registered frames (5 needed)")
    Rs = [poses[s][0] for s in st]
    cs = np.array([-R.T @ t for R, t in (poses[s] for s in st)])
    n, p, r, frac = axis(Rs, cs)
    k0 = len(st) // 2
    Rr, tr = poses[st[k0]]
    phi0 = np.array([np.degrees(Rotation.from_matrix(Rr.T @ R).as_rotvec() @ n) for R in Rs])
    u, v = _basis(n)

    def unpack(x):
        n_ = n + x[6] * u + x[7] * v
        n_ /= np.linalg.norm(n_)
        return (Rotation.from_rotvec(x[:3]).as_matrix() @ Rr, tr + x[3:6], n_,
                p + x[8] * u + x[9] * v, phi0 + x[10:])  # fmt: skip

    def res(x):
        R, t = turned(*unpack(x))
        out = []
        for k in range(len(st)):
            out.append(np.degrees(Rotation.from_matrix(R[k] @ Rs[k].T).as_rotvec()))
            out.append((-R[k].T @ t[k] - cs[k]) / r * 100)
        return np.concatenate(out)

    sol = least_squares(res, np.zeros(10 + len(st)), loss="soft_l1", f_scale=0.3)
    e = sol.fun.reshape(-1, 2, 3)
    Rr2, tr2, n2, p2, phi = unpack(sol.x)
    return Fit(n2, p2, Rr2, tr2, phi, np.linalg.norm(e[:, 0], axis=1),
               np.linalg.norm(e[:, 1], axis=1), r, frac)  # fmt: skip


def _wrap(a: np.ndarray | float) -> np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def order_offsets(phi: np.ndarray, window: int = 6) -> np.ndarray:
    """Per frame: how far its angle sits from where its neighbours in shooting order put it
    (degrees). Each neighbour j within `window` frames predicts phi_k = phi_j + (k - j) * step
    (step: the median step); the median of the wrapped differences is the frame's offset. A run
    of a few folded frames among good ones is outvoted."""
    n = len(phi)
    step = float(np.median(_wrap(np.diff(phi)))) if n > 1 else 0.0
    out = np.zeros(n)
    for k in range(n):
        js = [j for j in range(max(0, k - window), min(n, k + window + 1)) if j != k]
        if js:
            out[k] = float(np.median(_wrap(phi[k] - phi[js] - (k - np.array(js)) * step)))
    return out


def repairs(f: Fit, stems: list[str], max_rot_deg: float, max_order_deg: float = 10.0
            ) -> dict[str, tuple[np.ndarray, np.ndarray]]:  # fmt: skip
    """stem -> the turntable pose for each frame that is off the fit (rotation residual above
    max_rot_deg: tilted or shifted off the turn) or out of order (its angle more than
    max_order_deg from where its neighbours put it: folded, or jumped ahead). The new angle is
    interpolated by shooting order between the nearest good frames on each side, the gap going
    the way the turn goes; before the first or after the last good frame it is extrapolated by
    the ring's step (it used to take the end frame's angle: frames stacked on one pose)."""
    off = np.abs(order_offsets(f.phi))
    bad = {k for k in range(len(stems)) if f.rot_res[k] > max_rot_deg or off[k] > max_order_deg}
    good = [k for k in range(len(stems)) if k not in bad]
    if len(good) < 2:
        return {}
    step = turn_step(f.phi, good)
    g_phi = np.array([f.phi[good[0]]])
    for a, b in zip(good, good[1:], strict=False):
        g_phi = np.r_[g_phi, g_phi[-1] + gap_turn(f.phi[b] - f.phi[a], (b - a) * step)]
    out = {}
    for k in sorted(bad):
        if k < good[0]:
            ph = float(g_phi[0] + (k - good[0]) * step)
        elif k > good[-1]:
            ph = float(g_phi[-1] + (k - good[-1]) * step)
        else:
            ph = float(np.interp(k, good, g_phi))
        R, t = f.pose(ph)
        out[stems[k]] = (R[0], t[0])
    return out


def turn_step(phi: np.ndarray, good: list[int]) -> float:
    """The ring's step (degrees per frame, signed by the turn's direction): the median step
    between neighbouring good frames (between all neighbours when no two good frames are)."""
    d = [_wrap(phi[b] - phi[a]) for a, b in zip(good, good[1:], strict=False) if b == a + 1]
    return float(np.median(d)) if d else float(np.median(_wrap(np.diff(phi))))


def gap_turn(d: float, expected: float) -> float:
    """The turn across a gap between two good frames whose angles differ by `d`: the shorter way
    round, unless the turn expected over the gap (frames x step) lies the other way round; then
    the branch nearest the expected turn. The shorter way reverses a gap of more than 180
    degrees: MSI seed 0's E_level had 33 bad frames where about +160 was expected and -163 is
    the short way, so the arc went in back to front and the ring folded (net turn 1 degree)."""
    short = float(_wrap(d))
    if abs(short - expected) <= 180.0:
        return short  # as before, bit for bit
    return short + 360.0 * round((expected - short) / 360.0)


def near_only(database: Path, rings: list[Ring], max_gap: int) -> int:
    """Delete, in place, matches between frames of one ring more than max_gap frames apart in
    shooting order (cyclic for a full turn). Returns the number of pairs deleted."""
    con = sqlite3.connect(database)
    try:
        ids = {Path(n).stem: i for i, n in con.execute("select image_id, name from images")}
        drop = []
        for r in rings:
            st = [s for s in r.stems if s in ids]
            n = len(st)
            for i in range(n):
                for j in range(i + 1, n):
                    d = j - i if not r.full_turn else min(j - i, n - (j - i))
                    if d > max_gap:
                        a, b = sorted((ids[st[i]], ids[st[j]]))
                        drop.append((a * PAIR_BASE + b,))
        con.executemany("delete from matches where pair_id=?", drop)
        gone = con.executemany("delete from two_view_geometries where pair_id=?", drop).rowcount
        con.commit()
        return gone
    finally:
        con.close()


def _quat(R: np.ndarray) -> list[float]:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def set_poses_txt(src: Path, dst: Path, new: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Copy the text model src to dst with the images named in `new` (by stem) given those poses
    (images.txt and frames.txt) and none of their old observations; points left with fewer than
    two observations are removed. Returns counts."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for nm in ("cameras.txt", "rigs.txt"):
        if (src / nm).exists():
            shutil.copy2(src / nm, dst / nm)
    lines = (src / "images.txt").read_text().splitlines()
    heads: list[tuple[list[str], list[str]]] = []
    comments = [ln for ln in lines if ln.startswith("#")]
    body = [ln for ln in lines if not ln.startswith("#")]
    for k in range(0, len(body) - 1, 2):
        if body[k].strip():
            heads.append((body[k].split(), body[k + 1].split()))
    pose: dict[int, list[str]] = {}
    cleared: dict[int, set[int]] = {}
    for f, pts in heads:
        stem = Path(f[9]).stem
        if stem in new:
            R, t = new[stem]
            f[1:8] = [repr(float(v)) for v in (*_quat(R), *t)]
            pose[int(f[0])] = f[1:8]
            for j in range(2, len(pts), 3):
                if pts[j] != "-1":
                    cleared.setdefault(int(pts[j]), set()).add(int(f[0]))
                    pts[j] = "-1"
    gone: set[int] = set()
    pl = []
    for ln in (src / "points3D.txt").read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            pl.append(ln)
            continue
        f = ln.split()
        pid = int(f[0])
        if pid in cleared:
            tr = f[8:]
            keep = [tr[j : j + 2] for j in range(0, len(tr), 2) if int(tr[j]) not in cleared[pid]]
            if len(keep) < 2:
                gone.add(pid)
                continue
            f = f[:8] + [x for pair in keep for x in pair]
        pl.append(" ".join(f))
    (dst / "points3D.txt").write_text("\n".join(pl) + "\n")
    out = list(comments)
    for f, pts in heads:
        for j in range(2, len(pts), 3):
            if pts[j] != "-1" and int(pts[j]) in gone:
                pts[j] = "-1"
        out += [" ".join(f), " ".join(pts)]
    (dst / "images.txt").write_text("\n".join(out) + "\n")
    if (src / "frames.txt").exists():
        fl = []
        for ln in (src / "frames.txt").read_text().splitlines():
            f = ln.split()
            if ln.startswith("#") or not f:
                fl.append(ln)
                continue
            # FRAME_ID RIG_ID QW QX QY QZ TX TY TZ NUM_DATA_IDS (SENSOR_TYPE SENSOR_ID DATA_ID)...
            if int(f[9]) != 1 or f[10] != "CAMERA":
                raise ValueError("turntable repair: only single-camera frames are supported")
            if int(f[12]) in pose:
                f[2:9] = pose[int(f[12])]
            fl.append(" ".join(f))
        (dst / "frames.txt").write_text("\n".join(fl) + "\n")
    return {"frames": len(pose), "observations_cleared": sum(len(v) for v in cleared.values()),
            "points_removed": len(gone)}  # fmt: skip


@dataclass
class _Run:
    colmap: str
    stage: Path
    logs: Path
    times: dict[str, float] = field(default_factory=dict)

    def run(self, args: list[str], name: str) -> float:
        dt = tool.run(self.colmap, args, self.logs / f"{name}.log")
        self.times[name.split("_")[0]] = self.times.get(name.split("_")[0], 0.0) + dt
        return dt

    def poses(self, model: Path, name: str) -> tuple[Path, M.Model]:
        txt = self.stage / "txt" / name
        txt.mkdir(parents=True, exist_ok=True)
        self.run(C.model_converter(model, txt), f"convert_{name}")
        return txt, M.read_txt(txt)


def register_rings(colmap: str, stage: Path, database: Path, model: Path, image_dir: Path,
                   rings: list[Ring], p: Params,
                   judge: Callable[[M.Model], dict[str, bool]] | None = None) -> dict:  # fmt: skip
    """Register `rings` into `model` (every frame in it held) on a copy of `database`, in `stage`
    (emptied first): near-only matches, rounds, then turntable repair passes. `judge(model) ->
    {ring: ok}` is reported for the result (the caller decides). The result model is
    summary["model_dir"]; a held frame or the camera moving raises."""
    if stage.exists():
        shutil.rmtree(stage)
    logs = stage / "logs"
    logs.mkdir(parents=True)
    t0 = time.monotonic()
    R = _Run(colmap, stage, logs)
    db = stage / "database.db"
    shutil.copy2(database, db)
    held = set(M.read_poses_bin(model))
    want = {f"{s}.jpg" for r in rings for s in r.stems}
    con = sqlite3.connect(db)
    names = {n for (n,) in con.execute("select name from images")}
    con.close()
    dropped = drop_from_database(db, names - held - want)
    far = near_only(db, rings, p.max_gap)
    log.info("turntable registration: %d frames of %s into %d held; %d far pairs removed",
             len(want), ", ".join(r.id for r in rings), len(held), far)  # fmt: skip
    rounds: list[int] = []
    current, got = model, 0
    for k in range(1, p.max_rounds + 1):
        rd = stage / f"round{k}"
        (rd / "reg").mkdir(parents=True)
        (rd / "tri").mkdir()
        weak = got < p.weak_until
        R.run(C.image_registrator(db, current, rd / "reg", p.threads) + (WEAK if weak else []),
              f"registrator_{k}")  # fmt: skip
        R.run(C.point_triangulator(db, image_dir, rd / "reg", rd / "tri", p.threads),
              f"triangulator_{k}")  # fmt: skip
        run_held_ba(rd / "tri", rd / "ba", held, logs / f"held_ba_{k}.log", restore_from=model,
                    threads=p.threads)  # fmt: skip
        n = len(want & set(M.read_poses_bin(rd / "ba")))
        rounds.append(n)
        log.info("turntable registration round %d%s: %d of %d frames", k,
                 " (weak thresholds)" if weak else "", n, len(want))  # fmt: skip
        current = rd / "ba"
        if n <= got:
            break
        got = n
    passes: list[dict] = []
    fixed: set[str] = set()  # repaired frames: held at the turntable pose from then on
    for k in range(1, p.repair_passes + 1):
        txt, mod = R.poses(current, f"pass{k}")
        by = {Path(im.name).stem: (im.R, im.t) for im in mod.images.values()}
        new: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        rec: dict[str, dict] = {}
        for r in rings:
            st = [s for s in r.stems if s in by]
            try:
                f = fit(by, st)
            except ValueError as e:
                rec[r.id] = {"error": str(e)}
                continue
            # a frame held from the start (in `model`) is never moved: a retry holds the ring's
            # good frames and registers only the rest
            fix = {s: v for s, v in repairs(f, st, p.max_rot_deg, p.max_order_deg).items()
                   if f"{s}.jpg" not in held}  # fmt: skip
            new |= fix
            rec[r.id] = {"frames": len(st), "axis_consensus": round(f.axis_consensus, 3),
                         "rot_res_median_deg": round(float(np.median(f.rot_res)), 3),
                         "rot_res_max_deg": round(float(f.rot_res.max()), 3),
                         "repaired": sorted(fix)}  # fmt: skip
        passes.append(rec)
        if not new:
            break
        fixed |= {f"{s}.jpg" for s in new}
        pd = stage / "repair" / f"pass{k}"
        info = set_poses_txt(txt, pd / "txt", new)
        (pd / "bin").mkdir()
        (pd / "tri").mkdir()
        R.run(C.model_converter(pd / "txt", pd / "bin", "BIN"), f"convert_repair{k}")
        tri = C.point_triangulator(db, image_dir, pd / "bin", pd / "tri", p.threads)
        R.run(tri, f"triangulator_repair{k}")
        out = pd / "ba"
        lg = logs / f"held_ba_repair{k}.log"
        run_held_ba(pd / "tri", out, held | fixed, lg, restore_from=model, threads=p.threads)
        rec["points"] = info
        shown = ", ".join(sorted(new)[:6]) + (" ..." if len(new) > 6 else "")
        log.info("turntable repair pass %d: %d frames given the turntable pose (%s)", k,
                 len(new), shown)  # fmt: skip
        current = out
    check = held_unchanged(model, current, held)
    if not check["ok"]:
        raise RuntimeError(f"turntable registration moved {check['moved']} held frame(s) or the "
                           f"camera (e.g. {check['example']})")  # fmt: skip
    _txt, final = R.poses(current, "final")
    have = {im.name for im in final.images.values()}
    return {
        "model_dir": str(current),
        "rings": [r.id for r in rings],
        "frames": len(want),
        "registered": len(want & have),
        "dropped_from_database": dropped,
        "far_pairs_removed": far,
        "rounds": rounds,
        "repair_passes": passes,
        "repaired": sorted(n.removesuffix(".jpg") for n in fixed),
        "judge": judge(final) if judge else None,
        "times_s": {k: round(v, 1) for k, v in R.times.items()},
        "s": round(time.monotonic() - t0, 1),
    }
