"""Silhouette join: put together the parts of a solved model that share no 3D points.

DESIGN.md §4.6. A turntable set shot on both sides of a flat object (a card cooler side up,
then PCB side up) can come out of the mapper as one model whose two sides share not one 3D point:
the mapper joined them through a few registrations, and bundle adjustment can't correct a join no
point constrains. The MSI's full solve and its staged seed were both off this way (16 degrees and
7 % in scale in the seed).

Each side's points must still fall inside the other side's object masks. `fit` finds the
similarity transform of one part (its cameras and points together, so its own reprojections don't
change) that minimises the mean distance outside the masks of each part's points projected into
the other part's frames. `apply_txt` writes it into a COLMAP text model. On the MSI: 21.2 % /
14.6 % of the points outside the other side's masks before, 1.2 % / 0.9 % after (all 325 frames,
202 k points), the level inside a side (0.5-3 %).
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, optimize
from scipy.spatial.transform import Rotation

from turntable2mesh.colmap import model as M

log = logging.getLogger(__name__)

CLIP_PX = 300.0  # distances outside the mask are clipped here (one wild point mustn't dominate)


def parts(mod: M.Model, min_shared: int = 1) -> list[set[str]]:
    """Image names grouped into parts that are linked by shared 3D points (at least `min_shared`
    points between two images joins them), largest first."""
    names = {im.id: im.name for im in mod.images.values()}
    parent = {i: i for i in names}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[int, list[int]] = {}
    for im in mod.images.values():
        if im.p3d is None:
            continue
        for pid in set(int(p) for p in im.p3d if p >= 0):
            seen.setdefault(pid, []).append(im.id)
    if min_shared <= 1:
        for ids in seen.values():
            for j in ids[1:]:
                parent[find(j)] = find(ids[0])
    else:
        pair: dict[tuple[int, int], int] = {}
        for ids in seen.values():
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    k = (min(ids[a], ids[b]), max(ids[a], ids[b]))
                    pair[k] = pair.get(k, 0) + 1
        for (a, b), n in pair.items():
            if n >= min_shared:
                parent[find(b)] = find(a)
    groups: dict[int, set[str]] = {}
    for i, n in names.items():
        groups.setdefault(find(i), set()).add(n)
    return sorted(groups.values(), key=len, reverse=True)


def _points_of(mod: M.Model, part: set[str], other: set[str], good: np.ndarray) -> np.ndarray:
    """Indexes of good points seen by `part` and not by `other`."""
    pidx = {int(p): i for i, p in enumerate(mod.point_ids)}
    by: dict[int, int] = {}
    for im in mod.images.values():
        side = 1 if im.name in part else 2 if im.name in other else 0
        if not side or im.p3d is None:
            continue
        for p in im.p3d[im.p3d >= 0]:
            q = pidx.get(int(p))
            if q is not None and good[q]:
                by[q] = by.get(q, 0) | side
    return np.array(sorted(q for q, s in by.items() if s == 1), int)


def _projector(mod: M.Model):
    """Pixel coordinates of world points in an image (SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL,
    RADIAL)."""

    def project(im: M.Image, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        model_name, w, h, par = mod.cameras[im.camera]
        if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = par[0]
            cx, cy = par[1], par[2]
            k1 = par[3] if model_name != "SIMPLE_PINHOLE" else 0.0
            k2 = par[4] if model_name == "RADIAL" else 0.0
        elif model_name == "PINHOLE":
            fx, fy, cx, cy = par[:4]
            k1 = k2 = 0.0
        else:
            raise ValueError(f"silhouette join: camera model {model_name} not supported")
        Xc = X @ im.R.T + im.t
        z = Xc[:, 2]
        ok = z > 1e-9
        zs = np.where(ok, z, 1.0)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        return fx * x * d + cx, fy * y * d + cy, ok, w, h

    return project


class _Frames:
    """Distance-outside-mask maps of a set of frames, loaded once."""

    def __init__(self, ims: list[M.Image], mask: Callable[[str], np.ndarray]):
        self.ims = ims
        self.dist = {im.name: np.minimum(ndimage.distance_transform_edt(~mask(im.name)), CLIP_PX)
                     .astype(np.float32) for im in ims}  # fmt: skip


def _outside(project, frames: _Frames, X: np.ndarray) -> np.ndarray:
    vals = []
    for im in frames.ims:
        u, v, ok, w, h = project(im, X)
        dt = frames.dist[im.name]
        sx, sy = dt.shape[1] / w, dt.shape[0] / h
        ui, vi = (u * sx).astype(int), (v * sy).astype(int)
        inb = ok & (ui >= 0) & (vi >= 0) & (ui < dt.shape[1]) & (vi < dt.shape[0])
        val = np.full(len(X), CLIP_PX, np.float32)
        val[inb] = dt[vi[inb], ui[inb]]
        vals.append(val)
    return np.concatenate(vals) if vals else np.zeros(0, np.float32)


def similarity(params: np.ndarray, center: np.ndarray):
    """S(X) = s R (X - c) + c + t, from (rotation vector, translation, log scale)."""
    R = Rotation.from_rotvec(params[:3]).as_matrix()
    t, s = np.asarray(params[3:6]), float(np.exp(params[6]))

    def fwd(X: np.ndarray) -> np.ndarray:
        return s * (X - center) @ R.T + center + t

    def inv(X: np.ndarray) -> np.ndarray:
        return ((X - center - t) / s) @ R + center

    return fwd, inv, R, t, s


def _summary(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    return {"fixed_in_moved_outside_pct": round(100 * float((a > 0).mean()), 1),
            "moved_in_fixed_outside_pct": round(100 * float((b > 0).mean()), 1),
            "beyond_20px_pct": round(100 * float((np.concatenate([a, b]) > 20).mean()), 1),
            "mean_px": round(float(np.concatenate([a, b]).mean()), 2)}  # fmt: skip


def starts(XF: np.ndarray, XM: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Starting similarities for the fit: none, and the four that put the moved part's points on
    the fixed part's by centroid, spread and principal axes (each proper sign choice). A flat
    object's silhouettes nearly match it turned over, so a single start can settle on a flipped
    fit (the MSI auto seed: 5 % outside from no start, 1 % from the best axis start)."""

    def axes(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, v = np.linalg.eigh(np.cov((X - X.mean(0)).T))
        return v[:, ::-1], np.sqrt(np.maximum(w[::-1], 0))

    (VF, sF), (VM, sM) = axes(XF), axes(XM)
    log_s = float(np.log(np.sqrt((sF**2).sum() / max((sM**2).sum(), 1e-12))))
    t = XF.mean(0) - XM.mean(0)
    out = [("none", np.zeros(7))]
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        R = VF @ np.diag(signs) @ VM.T
        if np.linalg.det(R) < 0:  # VF, VM may differ in handedness
            R = VF @ np.diag(signs) @ np.diag([1, 1, -1]) @ VM.T
        name = "axes" + "".join("+" if v > 0 else "-" for v in signs)
        out.append((name, np.r_[Rotation.from_matrix(R).as_rotvec(), t, log_s]))
    return out


def fit(mod: M.Model, fixed: set[str], moved: set[str], mask: Callable[[str], np.ndarray],
        frames_per_part: int = 24, points_per_part: int = 4000, min_obs: int = 50,
        seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The similarity of the `moved` part that best fits both parts to each other's masks.

    mask(name) -> bool array (True = object), any size (scaled to the camera). Returns the
    parameters, the centre they turn about, and the outside-mask figures before and after on
    the frames and points used."""
    good = (mod.track >= 3) & (mod.error < 1.5)
    rng = np.random.default_rng(seed)
    pf, pm = _points_of(mod, fixed, moved, good), _points_of(mod, moved, fixed, good)
    if len(pf) < 50 or len(pm) < 50:
        raise ValueError(
            f"silhouette join: too few points of each part alone ({len(pf)}, {len(pm)})"
        )
    XF = mod.xyz[rng.choice(pf, min(points_per_part, len(pf)), replace=False)]
    XM = mod.xyz[rng.choice(pm, min(points_per_part, len(pm)), replace=False)]
    center = XM.mean(0)

    def frames(part: set[str]) -> list[M.Image]:
        ims = sorted((im for im in mod.images.values() if im.name in part and im.n_obs >= min_obs),
                     key=lambda im: im.name)  # fmt: skip
        return ims[:: max(1, len(ims) // frames_per_part)]

    in_moved, in_fixed = _Frames(frames(moved), mask), _Frames(frames(fixed), mask)
    project = _projector(mod)

    def parts_out(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fwd, inv, *_ = similarity(p, center)
        # moving the moved part by S: the fixed points seen from a moved camera are S^-1(X);
        # the moved points seen from a fixed camera are S(X)
        return _outside(project, in_moved, inv(XF)), _outside(project, in_fixed, fwd(XM))

    def cost(p: np.ndarray) -> float:
        a, b = parts_out(p)
        return float(np.concatenate([a, b]).mean())

    x0 = np.zeros(7)
    before = _summary(*parts_out(x0))
    tried: dict[str, float] = {}
    res = None
    for name, start in starts(XF, XM):
        r = optimize.minimize(
            cost, start, method="Powell", options={"xtol": 1e-4, "ftol": 1e-4, "maxfev": 4000}
        )
        tried[name] = round(float(r.fun), 3)
        if res is None or r.fun < res.fun:
            res, best = r, name
    after = _summary(*parts_out(res.x))
    _f, _i, R, t, s = similarity(res.x, center)
    return {"params": [float(v) for v in res.x], "center": [float(v) for v in center],
            "rotation_deg": round(float(np.degrees(np.linalg.norm(res.x[:3]))), 2),
            "translation": [round(float(v), 5) for v in t], "scale": round(s, 5),
            "before": before, "after": after, "start": best, "starts": tried,
            "evaluations": int(res.nfev),
            "frames": {"fixed": len(in_fixed.ims), "moved": len(in_moved.ims)},
            "points": {"fixed": len(XF), "moved": len(XM)}}  # fmt: skip


def invert(params: list[float], center: list[float]) -> list[float]:
    """Parameters (about the same centre) of the inverse of similarity(params, center):
    S^-1(X) = (1/s) R^T (X - c - t) + c = (1/s) R^T (X - c) + c - (1/s) R^T t."""
    _f, _i, R, t, s = similarity(np.asarray(params), np.asarray(center))
    rv = Rotation.from_matrix(R.T).as_rotvec()
    return [float(v) for v in (*rv, *(-(R.T @ t) / s), -np.log(s))]


def fit_both(mod: M.Model, fixed: set[str], moved: set[str],
             mask: Callable[[str], np.ndarray], **kw) -> dict[str, Any]:  # fmt: skip
    """`fit` both ways: `moved` onto `fixed`, and `fixed` onto `moved` (its transform inverted
    and applied to `moved`), keeping the lower cost. The fit's starts and centre depend on which
    part moves, and one way can settle in a local optimum the other doesn't (a synthetic split
    solve: 0.51 px mean outside one way, 0.04 px the other). The figures are recomputed for
    the kept transform as applied to `moved`; `direction` says which way won."""
    a = fit(mod, fixed, moved, mask, **kw)
    try:
        b = fit(mod, moved, fixed, mask, **kw)
    except ValueError:
        return a | {"direction": "moved onto fixed", "reverse_mean_px": None}
    if b["after"]["mean_px"] >= a["after"]["mean_px"]:
        return a | {"direction": "moved onto fixed", "reverse_mean_px": b["after"]["mean_px"]}
    params = invert(b["params"], b["center"])
    after = {
        "fixed_in_moved_outside_pct": b["after"]["moved_in_fixed_outside_pct"],
        "moved_in_fixed_outside_pct": b["after"]["fixed_in_moved_outside_pct"],
        "beyond_20px_pct": b["after"]["beyond_20px_pct"],
        "mean_px": b["after"]["mean_px"],
    }
    _f, _i, R, t, s = similarity(np.asarray(params), np.asarray(b["center"]))
    return a | {"params": params, "center": b["center"],
                "rotation_deg": round(float(np.degrees(np.linalg.norm(params[:3]))), 2),
                "translation": [round(float(v), 5) for v in t], "scale": round(float(s), 5),
                "after": after, "direction": "fixed onto moved (inverted)",
                "forward_mean_px": a["after"]["mean_px"]}  # fmt: skip


def camera_distance_ratio(mod: M.Model, fixed: set[str], moved: set[str], params: list[float],
                          center: list[float]) -> float:  # fmt: skip
    """After moving `moved` by the similarity: the median distance of its cameras to the fixed
    part's object (the median of the fixed part's own good points), over the same for the fixed
    part's cameras. The similarity's own scale says nothing (a part that shares no points with
    the other has an SfM scale of its own: applied joins on the MSI ranged 0.027-136.5), but a
    turntable set keeps the camera about as far from the object on every ring
    (0.87-0.91 on the 16 applied joins measured). NaN when the fixed part has no
    point of its own."""
    good = (mod.track >= 3) & (mod.error < 1.5)
    pf = _points_of(mod, fixed, moved, good)
    if len(pf) == 0:
        return float("nan")
    c = np.median(mod.xyz[pf], axis=0)
    fwd, *_ = similarity(np.asarray(params), np.asarray(center))
    cf = np.array([im.center for im in mod.images.values() if im.name in fixed])
    cm = np.array([im.center for im in mod.images.values() if im.name in moved])
    if not len(cf) or not len(cm):
        return float("nan")
    df = float(np.median(np.linalg.norm(cf - c, axis=1)))
    dm = float(np.median(np.linalg.norm(fwd(cm) - c, axis=1)))
    return dm / df if df > 0 else float("nan")


def cross_points(mod: M.Model, pairs: list[tuple[set[str], set[str]]]) -> list[dict[str, int]]:
    """For each (fixed, moved) pair of joined parts: how many 3D points are seen from both parts
    ("both_parts"), and from a frame in neither part together with each part ("other_and_fixed",
    "other_and_moved": the links a staged ring adds between them)."""
    seen: dict[int, set[str]] = {}
    for im in mod.images.values():
        if im.p3d is None:
            continue
        for p in set(int(q) for q in im.p3d if q >= 0):
            seen.setdefault(p, set()).add(im.name)
    out = []
    for fixed, moved in pairs:
        n = {"both_parts": 0, "other_and_fixed": 0, "other_and_moved": 0}
        for names in seen.values():
            f, m = bool(names & fixed), bool(names & moved)
            o = bool(names - fixed - moved)
            n["both_parts"] += f and m
            n["other_and_fixed"] += o and f
            n["other_and_moved"] += o and m
        out.append(n)
    return out


def check(mod: M.Model, fixed: set[str], moved: set[str], mask: Callable[[str], np.ndarray],
          min_obs: int = 50) -> dict[str, float]:  # fmt: skip
    """Outside-mask figures on every frame and every point of the two parts (no transform)."""
    good = (mod.track >= 3) & (mod.error < 1.5)
    XF = mod.xyz[_points_of(mod, fixed, moved, good)]
    XM = mod.xyz[_points_of(mod, moved, fixed, good)]

    def frames(part: set[str]) -> _Frames:
        return _Frames(
            [im for im in mod.images.values() if im.name in part and im.n_obs >= min_obs], mask
        )

    project = _projector(mod)
    return _summary(_outside(project, frames(moved), XF), _outside(project, frames(fixed), XM))


def apply_txt(
    src: Path, dst: Path, moved: set[str], params: list[float], center: list[float]
) -> dict:
    """Write the text model in `src` to `dst` with the `moved` images and their points transformed.

    A moved camera keeps seeing its points exactly as before: R' = R Rs^T and
    t' = -R' (c + t) + s (R c + t_cam). Points seen by both parts can't be put right by one
    transform and are removed with their observations (there are none when the parts share no
    points, the case this is for). Poses live in images.txt and frames.txt (COLMAP 4)."""
    _f, _i, Rs, ts, s = similarity(np.asarray(params), np.asarray(center))
    fwd = _f
    c = np.asarray(center)
    mod = M.read_txt(src)
    side = {im.id: im.name in moved for im in mod.images.values()}
    obs: dict[int, set[bool]] = {}
    for im in mod.images.values():
        for pid in im.p3d[im.p3d >= 0]:
            obs.setdefault(int(pid), set()).add(side[im.id])
    drop = {pid for pid, sides in obs.items() if len(sides) > 1}
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in ("cameras.txt", "rigs.txt"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)

    def quat(R: np.ndarray) -> list[float]:
        x, y, z, w = Rotation.from_matrix(R).as_quat()
        return [w, x, y, z]

    pose: dict[int, list[str]] = {}
    lines = (src / "images.txt").read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            out.append(ln)
            i += 1
            continue
        if not ln.strip():  # a blank line here is a header with no image (end of file)
            i += 1
            continue
        f = ln.split()
        iid = int(f[0])
        if side.get(iid):
            R = M.quat_to_rot(*map(float, f[1:5]))
            t = np.array([float(v) for v in f[5:8]])
            R2 = R @ Rs.T
            t2 = -R2 @ (c + ts) + s * (R @ c + t)
            f[1:8] = [repr(float(v)) for v in (*quat(R2), *t2)]
        pose[iid] = f[1:8]
        out.append(" ".join(f))
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        for j in range(2, len(pts), 3):
            if int(pts[j]) in drop:
                pts[j] = "-1"
        out.append(" ".join(pts))
        i += 2
    (dst / "images.txt").write_text("\n".join(out) + "\n")
    if (src / "frames.txt").exists():
        fl = []
        for ln in (src / "frames.txt").read_text().splitlines():
            if ln.startswith("#") or not ln.strip():
                fl.append(ln)
                continue
            f = ln.split()
            # FRAME_ID RIG_ID QW QX QY QZ TX TY TZ NUM_DATA_IDS (SENSOR_TYPE SENSOR_ID DATA_ID)...
            if int(f[9]) != 1 or f[10] != "CAMERA":
                raise ValueError("silhouette join: only single-camera frames are supported")
            f[2:9] = pose[int(f[12])]
            fl.append(" ".join(f))
        (dst / "frames.txt").write_text("\n".join(fl) + "\n")
    pl, moved_pts = [], 0
    for ln in (src / "points3D.txt").read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            pl.append(ln)
            continue
        f = ln.split()
        pid = int(f[0])
        if pid in drop:
            continue
        if obs.get(pid) == {True}:
            X = np.array([float(v) for v in f[1:4]])[None]
            f[1:4] = [repr(float(v)) for v in fwd(X)[0]]
            moved_pts += 1
        pl.append(" ".join(f))
    (dst / "points3D.txt").write_text("\n".join(pl) + "\n")
    return {
        "images_moved": sum(side.values()),
        "points_moved": moved_pts,
        "points_dropped": len(drop),
    }


def merge_txt(main: Path, other: Path, dst: Path) -> dict:
    """Write the text models `main` and `other` (separate models of one mapper run, so their
    image IDs are the database's and don't collide) as one model in `dst`, for the silhouette
    join to fit `other` to `main` as a part (join across models).

    `other`'s points get new IDs above `main`'s. Its images that `main` also has are dropped,
    with their observations; its points left with fewer than two observations go too. Cameras,
    rigs and frames: `main`'s, plus `other`'s that `main` lacks. Returns the counts."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    def rows(path: Path) -> list[str]:
        if not path.exists():
            return []
        return [ln for ln in path.read_text().splitlines() if ln.strip() and ln[0] != "#"]

    def ids(lines: list[str]) -> set[int]:
        return {int(ln.split()[0]) for ln in lines}

    for name in ("cameras.txt", "rigs.txt"):
        a, b = rows(main / name), rows(other / name)
        have = ids(a)
        (dst / name).write_text(
            "".join(f"{ln}\n" for ln in a + [x for x in b if int(x.split()[0]) not in have])
        )

    def images(path: Path) -> list[tuple[list[str], list[str]]]:
        raw = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
        return [(h.split(), p.split()) for h, p in zip(raw[0::2], raw[1::2], strict=False)
                if h.strip()]  # fmt: skip

    im_a, im_b = images(main / "images.txt"), images(other / "images.txt")
    names_a = {h[9] for h, _p in im_a}
    dup = {int(h[0]) for h, _p in im_b if h[9] in names_a}
    if {int(h[0]) for h, _p in im_b if int(h[0]) not in dup} & {int(h[0]) for h, _p in im_a}:
        raise ValueError("merge_txt: the models give one image ID to different images")
    pts_a, pts_b = rows(main / "points3D.txt"), rows(other / "points3D.txt")
    off = max(ids(pts_a), default=0)
    # other's points: tracks without the dropped images; fewer than two observations -> gone
    keep: dict[int, list[str]] = {}
    for ln in pts_b:
        f = ln.split()
        tr = [(int(f[k]), f[k + 1]) for k in range(8, len(f), 2)]
        tr = [(i, j) for i, j in tr if i not in dup]
        if len(tr) >= 2:
            keep[int(f[0])] = f[:8] + [v for i, j in tr for v in (str(i), j)]
    out = [" ".join(h) + "\n" + " ".join(p) for h, p in im_a]
    for h, p in im_b:
        if int(h[0]) in dup:
            continue
        for j in range(2, len(p), 3):
            pid = int(p[j])
            p[j] = str(pid + off) if pid in keep else "-1"
        out.append(" ".join(h) + "\n" + " ".join(p))
    (dst / "images.txt").write_text("\n".join(out) + "\n")
    fr_a, fr_b = rows(main / "frames.txt"), rows(other / "frames.txt")
    if fr_a or fr_b:
        # FRAME_ID RIG_ID QW QX QY QZ TX TY TZ NUM_DATA_IDS (SENSOR_TYPE SENSOR_ID DATA_ID)...:
        # a frame goes with its image (single-camera frames, as apply_txt requires)
        fr_b = [x for x in fr_b if int(x.split()[12]) not in dup]
        if ids(fr_a) & ids(fr_b):
            raise ValueError("merge_txt: the models give one frame ID to different frames")
        (dst / "frames.txt").write_text("".join(f"{ln}\n" for ln in fr_a + fr_b))
    pl = pts_a + [" ".join([str(pid + off)] + f[1:]) for pid, f in keep.items()]
    (dst / "points3D.txt").write_text("".join(f"{ln}\n" for ln in pl))
    return {"images_added": len(im_b) - len(dup), "images_in_both": len(dup),
            "points_added": len(keep), "points_dropped": len(pts_b) - len(keep)}  # fmt: skip


def frame_misfit(mod: M.Model, names: list[str], mask: Callable[[str], np.ndarray],
                 band: float = 0.0075, max_points: int = 20000) -> dict[str, float]:  # fmt: skip
    """name -> share of the model's good points (track >= 3, error < 1.5 px; a fixed sample of
    at most `max_points`) that land in the frame but outside its mask by more than `band` of the
    mask's long edge. A pose that disagrees with the rest of the model shows as a high share;
    the audit's `misfit` is the same idea with
    visibility and leave-one-out. Frames in `names` the model doesn't have are skipped."""
    good = np.nonzero((mod.track >= 3) & (mod.error < 1.5))[0]
    if len(good) > max_points:
        good = np.sort(np.random.default_rng(0).choice(good, max_points, replace=False))
    X = mod.xyz[good]
    project = _projector(mod)
    by_name = {im.name: im for im in mod.images.values()}
    out: dict[str, float] = {}
    for n in names:
        im = by_name.get(n)
        if im is None:
            continue
        m = mask(n)
        dt = ndimage.distance_transform_edt(~m)
        u, v, ok, w, h = project(im, X)
        ok &= np.isfinite(u) & np.isfinite(v)
        sx, sy = dt.shape[1] / w, dt.shape[0] / h
        ui = np.where(ok, u * sx, -1).astype(int)
        vi = np.where(ok, v * sy, -1).astype(int)
        inb = ok & (ui >= 0) & (vi >= 0) & (ui < dt.shape[1]) & (vi < dt.shape[0])
        lim = band * max(dt.shape)
        out[n] = round(float((dt[vi[inb], ui[inb]] > lim).mean()), 5) if inb.any() else 1.0
    return out
