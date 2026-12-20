"""Register new frames into a solved model with the old frames held (photos added; DESIGN.md
§4.6).

On a copy of the database: SIFT for the new frames into the existing camera of their lens group
(the solve's SIFT settings), exhaustive matching (COLMAP matches only the pairs not matched yet:
new x all), then rounds of

  1. `image_registrator` (old frames and intrinsics held, local adjustments only),
  2. `point_triangulator` (existing points kept, new ones from the new frames),
  3. a global bundle adjustment with the old frames' poses and the camera constant (pycolmap,
     `held_ba.py`; COLMAP's CLI can't hold a subset), points filtered at 4 px,

until a round registers no new frame. Each round's new points let more new frames register (on
the Radeon: 94, 141, 149 of 153). A new frame that doesn't register is listed; it can't move an
old frame. Afterwards every held frame's pose and the camera are compared bit for bit with the
model they came from; any difference is an error and nothing is kept.

Frames to re-register (their masks changed after an earlier add) are first removed from the
database copy (features, matches) and from the model, then treated as new.

A group can instead get a camera of its own (`NewGroup.camera_params`; e.g. the HIS
close-ups, focused much nearer than the rings, so a longer focal).
Its frames register with that camera held at the given start values; with `refine` its focal
length (and with `refine_k` its radial term) is refined in one more held adjustment after the
rounds, every old frame and every old camera still constant. The held check covers the old
cameras only.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import model as M
from turntable2mesh.colmap import tool
from turntable2mesh.colmap.tool import ColmapError

log = logging.getLogger(__name__)

MAX_ROUNDS = 6
_PAIR = 2147483647  # COLMAP's pair id: min * this + max


@dataclass
class NewGroup:
    """New frames of one lens group and the camera they join (`camera_id`), or, with
    `camera_params` (COLMAP's parameter string for the solve's camera model) in place of a camera
    ID, a new camera of their own that starts at those values."""

    name: str
    stems: list[str]
    camera_id: int | None
    camera_params: str | None = None
    refine: bool = False
    refine_k: bool = False

    def __post_init__(self) -> None:
        if (self.camera_id is None) == (self.camera_params is None):
            raise ValueError(f"group {self.name}: give either camera_id or camera_params")
        if (self.refine or self.refine_k) and self.camera_id is not None:
            raise ValueError(f"group {self.name}: only a group's own camera can be refined")


def camera_for(database: Path, names: list[str]) -> int | None:
    """The camera most of `names` use in the database (a lens group's shared camera)."""
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        q = ",".join("?" * len(names))
        rows = con.execute(
            f"SELECT camera_id, COUNT(*) FROM images WHERE name IN ({q}) GROUP BY camera_id "
            "ORDER BY COUNT(*) DESC",
            names,
        ).fetchall()
    finally:
        con.close()
    return int(rows[0][0]) if rows else None


def drop_from_database(database: Path, names: set[str]) -> int:
    """Remove images (and their keypoints, descriptors, matches, frames) from a database."""
    con = sqlite3.connect(database)
    try:
        ids = [i for i, n in con.execute("SELECT image_id, name FROM images") if n in names]
        if not ids:
            return 0
        q = ",".join(map(str, ids))
        for t in ("keypoints", "descriptors"):
            con.execute(f"DELETE FROM {t} WHERE image_id IN ({q})")
        others = [r[0] for r in con.execute("SELECT image_id FROM images")]
        pairs = [(min(a, b) * _PAIR + max(a, b),) for a in ids for b in others if a != b]
        for t in ("matches", "two_view_geometries"):
            con.executemany(f"DELETE FROM {t} WHERE pair_id = ?", pairs)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "frame_data" in tables:
            fids = [r[0] for r in con.execute(
                f"SELECT frame_id FROM frame_data WHERE data_id IN ({q})")]  # fmt: skip
            con.execute(f"DELETE FROM frame_data WHERE data_id IN ({q})")
            if fids and "frames" in tables:
                con.execute(f"DELETE FROM frames WHERE frame_id IN ({','.join(map(str, fids))})")
        con.execute(f"DELETE FROM images WHERE image_id IN ({q})")
        con.commit()
        return len(ids)
    finally:
        con.close()


def renumber_images(database: Path, after: int = 0) -> int:
    """Give the images with an ID above `after` new IDs in name order (after + 1, after + 2, ...),
    their frames too, before any matching. COLMAP's feature extractor numbers images in the order
    its threads finish, so the same photos got different IDs run to run, and the mapper (initial
    pair, registration order, ties) followed them: a synthetic test failed 1 in 3 under load.
    Images up to `after` (already in a model) keep theirs. Returns how
    many were renumbered."""
    con = sqlite3.connect(database)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in ("matches", "two_view_geometries"):
            if t in tables and any(p // _PAIR > after or p % _PAIR > after
                   for (p,) in con.execute(f"SELECT pair_id FROM {t}")):  # fmt: skip
                raise RuntimeError(f"renumber_images: images above {after} already in {t}")
        rows = con.execute("SELECT image_id, name FROM images WHERE image_id > ? ORDER BY name",
                           (after,)).fetchall()  # fmt: skip
        new = {old: after + 1 + k for k, (old, _n) in enumerate(rows)}
        if all(o == n for o, n in new.items()):
            return 0
        off = 1_000_000_000
        cols = [(t, "image_id") for t in ("images", "keypoints", "descriptors") if t in tables]
        if "frame_data" in tables:
            cols.append(("frame_data", "data_id"))
        if "pose_priors" in tables:
            cols.append(("pose_priors", "corr_data_id"))
        for step in ("park", "place"):
            for old, n in new.items():
                src, dst = (old, off + n) if step == "park" else (off + n, n)
                for t, c in cols:
                    con.execute(f"UPDATE {t} SET {c} = ? WHERE {c} = ?", (dst, src))
        if "frames" in tables and "frame_data" in tables:
            # the frames of the renumbered images, numbered in the same order after the others
            fr = con.execute(
                f"SELECT frame_id, data_id FROM frame_data WHERE data_id > {after} "
                "ORDER BY data_id").fetchall()  # fmt: skip
            keep = [r[0] for r in con.execute(
                f"SELECT frame_id FROM frame_data WHERE data_id <= {after}")]  # fmt: skip
            base = max(keep, default=0)
            fnew = {old: base + 1 + k for k, (old, _d) in enumerate(fr)}
            for step in ("park", "place"):
                for old, n in fnew.items():
                    src, dst = (old, off + n) if step == "park" else (off + n, n)
                    con.execute("UPDATE frames SET frame_id = ? WHERE frame_id = ?", (dst, src))
                    con.execute("UPDATE frame_data SET frame_id = ? WHERE frame_id = ?",
                                (dst, src))  # fmt: skip
        con.commit()
        return sum(o != n for o, n in new.items())
    finally:
        con.close()


def _python_env() -> dict[str, str]:
    """The child imports this checkout's package (a worktree's tests import src/, not the
    editable install's)."""
    import turntable2mesh

    env = dict(os.environ)
    src = str(Path(turntable2mesh.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run_held_ba(model_in: Path, model_out: Path, held: set[str], log_file: Path,
                drop: set[str] | None = None, ba: bool = True,
                restore_from: Path | None = None, threads: int = -1,
                free_cameras: set[int] | None = None, refine_k: bool = False,
                ) -> tuple[dict, float]:  # fmt: skip
    """`held_ba.py` in its own process; returns (its summary, seconds)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)  # as tool.run does
    held_file = log_file.with_suffix(".held.txt")
    held_file.write_text("".join(f"{n}\n" for n in sorted(held)))
    cmd = [sys.executable, "-m", "turntable2mesh.colmap.held_ba", str(model_in), str(model_out),
           str(held_file)]  # fmt: skip
    if drop:
        drop_file = log_file.with_suffix(".drop.txt")
        drop_file.write_text("".join(f"{n}\n" for n in sorted(drop)))
        cmd += ["--drop", str(drop_file)]
    if not ba:
        cmd.append("--no-ba")
    if restore_from is not None:
        cmd += ["--restore-from", str(restore_from)]
    if threads != -1:
        cmd += ["--threads", str(threads)]
    if free_cameras:
        cmd += ["--free-cameras", ",".join(map(str, sorted(free_cameras)))]
        if refine_k:
            cmd.append("--refine-k")
    out_file = log_file.with_suffix(".out.json")
    t = time.monotonic()
    with open(log_file, "w") as fh, open(out_file, "w") as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=fh, env=_python_env())
        try:
            status, peak_kib = tool._wait_with_peak(p.pid)  # its own peak, as tool.run keeps
        except BaseException:
            p.kill()
            p.wait()
            raise
        p.returncode = os.waitstatus_to_exitcode(status)
    dt = time.monotonic() - t
    sink = tool.peaks.get()
    if sink is not None:  # a start's COLMAP peak includes its held bundle adjustments
        sink.append(peak_kib / 1024)
    if p.returncode != 0:
        tail = log_file.read_text(errors="replace").strip().splitlines()[-5:]
        raise ColmapError(f"held bundle adjustment failed (exit {p.returncode}); see {log_file}\n"
                          + "\n".join(tail))  # fmt: skip
    return json.loads(out_file.read_text().strip().splitlines()[-1]), dt


def register_into(
    colmap: str,
    stage: Path,
    database: Path,
    model: Path,
    image_dir: Path,
    feature_dir: Path,
    mask_dir: Path,
    groups: list[NewGroup],
    camera_model: str,
    low_texture: bool,
    use_gpu: bool = False,
    num_threads: int | None = None,
    reregister: set[str] | None = None,
    mapper_threads: int = -1,
    max_rounds: int = MAX_ROUNDS,
) -> dict:
    """Register `groups`' frames into `model` (old frames held) on a copy of `database`, in
    `stage` (emptied first). Returns the summary; the result is stage/database.db and the
    model folder named in summary["model_dir"]. `reregister`: image names to remove first."""
    if stage.exists():
        shutil.rmtree(stage)
    logs, lists = stage / "logs", stage / "lists"
    lists.mkdir(parents=True)
    logs.mkdir()
    db = stage / "database.db"
    shutil.copy2(database, db)
    times: dict[str, float] = {}
    base = model
    held_all = set(M.read_poses_bin(model))
    dropped = 0
    if reregister:
        dropped = drop_from_database(db, reregister)
        res, times["drop_s"] = run_held_ba(model, stage / "base", set(), logs / "drop.log",
                                           drop=reregister, ba=False)  # fmt: skip
        base = stage / "base"
        held_all -= reregister
    new_names = {f"{s}.jpg" for g in groups for s in g.stems}
    con = sqlite3.connect(db)
    max_before = con.execute("SELECT coalesce(max(image_id), 0) FROM images").fetchone()[0]
    con.close()
    dt = 0.0
    for g in groups:
        lst = lists / f"{g.name}.txt"
        lst.write_text("".join(f"{s}.jpg\n" for s in g.stems))
        args = C.feature_extractor(
            db,
            feature_dir,
            mask_dir,
            lst,
            camera_model,
            None,
            use_gpu=use_gpu,
            low_texture=low_texture,
            num_threads=num_threads,
            existing_camera_id=g.camera_id,
        ) if g.camera_id is not None else C.feature_extractor(
            db, feature_dir, mask_dir, lst, camera_model, g.camera_params, use_gpu=use_gpu,
            low_texture=low_texture, num_threads=num_threads,
        )  # fmt: skip
        dt += tool.run(colmap, args, logs / f"feature_extractor_{g.name}.log")  # fmt: skip
    times["extract_s"] = dt
    renumber_images(db, after=max_before)
    own = {g.name: camera_for(db, [f"{s}.jpg" for s in g.stems]) for g in groups
           if g.camera_id is None}  # fmt: skip
    old_cams = set(M.read_cameras_bin(model))
    clash = {n: c for n, c in own.items() if c is None or c in old_cams}
    if clash or len(set(own.values())) != len(own):
        raise ColmapError(f"own cameras not created as new cameras: {own}")
    times["match_s"] = tool.run(colmap, C.exhaustive_matcher(db, use_gpu), logs / "matcher.log")
    rounds: list[dict] = []
    current, registered = base, 0
    for k in range(1, max_rounds + 1):
        rd = stage / f"round{k}"
        reg, tri, ba = rd / "reg", rd / "tri", rd / "ba"
        for d in (reg, tri):
            d.mkdir(parents=True)
        t0 = time.monotonic()
        tool.run(colmap, C.image_registrator(db, current, reg, mapper_threads),
                 logs / f"registrator_{k}.log")  # fmt: skip
        tool.run(colmap, C.point_triangulator(db, image_dir, reg, tri, mapper_threads),
                 logs / f"triangulator_{k}.log")  # fmt: skip
        bares, _ = run_held_ba(tri, ba, held_all, logs / f"held_ba_{k}.log", restore_from=model,
                               threads=mapper_threads)  # fmt: skip
        n = len(new_names & set(M.read_poses_bin(ba)))
        rounds.append({"round": k, "new_registered": n, "s": round(time.monotonic() - t0, 1),
                       "ba": bares})  # fmt: skip
        log.info("register round %d: %d of %d new frames registered (%.1f px after BA)",
                 k, n, len(new_names), bares["passes"][-1]["mean_reproj_px"] if bares["passes"]
                 else float("nan"))  # fmt: skip
        current = ba
        if n <= registered:
            break
        registered = n
    times["rounds_s"] = round(sum(r["s"] for r in rounds), 1)
    free = {own[g.name] for g in groups if g.refine}
    refine_k = any(g.refine_k for g in groups)
    if any(g.refine_k and not g.refine for g in groups) or (
            refine_k and {own[g.name] for g in groups if g.refine_k} != free):  # fmt: skip
        raise ValueError("refine_k applies to every refined group or none (one adjustment)")
    final = None
    if free:
        final, times["refine_s"] = run_held_ba(
            current, stage / "refine", held_all, logs / "held_ba_refine.log", restore_from=model,
            threads=mapper_threads, free_cameras=free, refine_k=refine_k,
        )  # fmt: skip
        current = stage / "refine"
    check = held_unchanged(model, current, held_all)
    if not check["ok"]:
        raise ColmapError(
            f"registering the added photos moved {check['moved']} held frame(s) or the camera "
            f"(e.g. {check['example']}); nothing kept"
        )
    after = set(M.read_poses_bin(current))
    missing = sorted(n.removesuffix(".jpg") for n in new_names - after)
    return {
        "model_dir": str(current),
        "new_frames": len(new_names),
        "registered": len(new_names & after),
        "not_registered": missing,
        "held_frames": len(held_all),
        "reregistered": sorted(n.removesuffix(".jpg") for n in (reregister or set())),
        "dropped_from_database": dropped,
        "rounds": rounds,
        "held_check": check,
        "times_s": {k: round(v, 1) for k, v in times.items()},
        "sift": "low_texture" if low_texture else "default",
        **({"own_cameras": own_cameras(current, groups, own), "refine": final} if own else {}),
    }


def own_cameras(model: Path, groups: list[NewGroup], own: dict[str, int | None]) -> dict:
    """Per own-camera group: its camera ID, start and final parameters, registered frames."""
    cams = M.read_cameras_bin(model)
    poses = M.read_poses_bin(model)
    out = {}
    for g in groups:
        if g.camera_id is not None:
            continue
        cid = own[g.name]
        out[g.name] = {
            "camera_id": cid,
            "start": [float(v) for v in str(g.camera_params).split(",")],
            "final": list(cams[cid][3]) if cid in cams else None,
            "refined": g.refine,
            "registered": sorted(s for s in g.stems if f"{s}.jpg" in poses),
        }
    return out


def held_unchanged(before: Path, after: Path, held: set[str]) -> dict:
    """Every held frame's pose and every camera of `before` bit-equal in `after` (cameras that
    `after` has and `before` hasn't, a group's own, aren't compared)."""
    pa, pb = M.read_poses_bin(before), M.read_poses_bin(after)
    ca, cb = M.read_cameras_bin(before), M.read_cameras_bin(after)
    moved = [n for n in sorted(held) if n not in pb or pa[n] != pb[n]]
    cams = [c for c in ca if cb.get(c) != ca[c]]
    return {"ok": not moved and not cams, "held": len(held), "moved": len(moved) + len(cams),
            "example": (moved or [f"camera {c}" for c in cams] or [None])[0],
            "cameras_unchanged": not cams}  # fmt: skip
