"""Global bundle adjustment with some frames held (photos added to a solved project).

COLMAP's CLI can't hold a subset of poses in a global adjustment (`bundle_adjuster` refines all
or none), so this uses pycolmap (pinned to the CLI's COLMAP, 4.1.1): the held frames' poses and
every camera's intrinsics are constant (except `--free-cameras`: those cameras' focal length, and
with `--refine-k` their radial term, are refined; the principal point always stays); the other
frames' poses and all 3D points are refined.
After each pass, points with a reprojection error above `max_reproj_px` or a triangulation angle
below `min_tri_angle_deg` lose those observations (COLMAP's own filter).

COLMAP's point_triangulator re-normalises some held quaternions by a unit in the last place
(values equal, bits not); `--restore-from MODEL` copies every held frame's pose from the model
it came from, bit for bit, before and after the adjustment (the poses were constant throughout,
so this changes nothing but those last bits) and reports the largest difference it undid.

Run as a separate process (`python -m turntable2mesh.colmap.held_ba IN OUT HELD`), like the
COLMAP binary, so a cancel stops it and its threads never share the caller's: prints one JSON
line with the summary. Also: `--drop NAMES` removes frames (and their observations) from a
model before anything else, and `--no-ba` only drops.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def drop_frames(rec, names: set[str]) -> int:
    """Remove the named images' frames from `rec` (deregistered frames aren't written)."""
    n = 0
    for im in list(rec.images.values()):
        if im.name in names and im.has_pose:
            rec.deregister_frame(im.frame_id)
            n += 1
    return n


def restore_held(rec, orig, held: set[str]) -> float:
    """Copy each held frame's pose from `orig` (bit for bit); returns the largest absolute
    difference undone (quaternion and translation components)."""
    import numpy as np

    by_name = {im.name: im for im in orig.images.values() if im.has_pose}
    worst = 0.0
    for im in rec.images.values():
        o = by_name.get(im.name)
        if o is None or im.name not in held or not im.has_pose:
            continue
        f, of = rec.frame(im.frame_id), orig.frame(o.frame_id)
        a, b = f.rig_from_world, of.rig_from_world
        d = max(np.abs(np.asarray(a.rotation.quat) - np.asarray(b.rotation.quat)).max(),
                np.abs(np.asarray(a.translation) - np.asarray(b.translation)).max())  # fmt: skip
        worst = max(worst, float(d))
        f.rig_from_world = of.rig_from_world
    return worst


def held_ba(rec, held: set[str], passes: int, max_reproj_px: float, min_tri_angle_deg: float,
            threads: int = -1, free_cameras: frozenset[int] = frozenset(),
            refine_k: bool = False) -> dict:  # fmt: skip
    import pycolmap as pc

    cfg = pc.BundleAdjustmentConfig()
    n_held = n_free = 0
    for iid, im in rec.images.items():
        if not im.has_pose:
            continue
        cfg.add_image(iid)
        if im.name in held:
            cfg.set_constant_rig_from_world_pose(im.frame_id)
            n_held += 1
        else:
            n_free += 1
    unknown = set(free_cameras) - set(rec.cameras)
    if unknown:
        raise ValueError(f"--free-cameras: no camera {sorted(unknown)} in the model")
    for cid in rec.cameras:
        if cid not in free_cameras:
            cfg.set_constant_cam_intrinsics(cid)
    opt = pc.BundleAdjustmentOptions()
    opt.refine_focal_length = bool(free_cameras)
    opt.refine_extra_params = bool(free_cameras) and refine_k
    opt.refine_principal_point = False
    if threads == 1:  # repeatable: Ceres goes multi-threaded above 50,000 residuals otherwise
        opt.ceres.min_num_residuals_for_cpu_multi_threading = 2**31 - 1
    out: dict = {"held_frames": n_held, "free_frames": n_free, "passes": []}
    if free_cameras:
        out["free_cameras"] = {str(c): list(map(float, rec.cameras[c].params))
                               for c in sorted(free_cameras)}  # fmt: skip
    for _ in range(passes):
        summary = pc.create_default_bundle_adjuster(opt, cfg, rec).solve()
        filtered = pc.ObservationManager(rec).filter_all_points3D(max_reproj_px, min_tri_angle_deg)
        out["passes"].append({
            "termination": str(getattr(summary, "termination_type", "")),
            "filtered_observations": int(filtered),
            "mean_reproj_px": round(float(rec.compute_mean_reprojection_error()), 4),
        })  # fmt: skip
    if free_cameras:
        out["free_cameras_after"] = {str(c): list(map(float, rec.cameras[c].params))
                                     for c in sorted(free_cameras)}  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="held_ba")
    ap.add_argument("model_in", type=Path)
    ap.add_argument("model_out", type=Path)
    ap.add_argument("held", type=Path, help="file with the held images' names, one per line")
    ap.add_argument("--drop", type=Path, help="file with names of images to remove first")
    ap.add_argument("--no-ba", action="store_true")
    ap.add_argument("--restore-from", type=Path, help="model the held frames' poses come from")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--max-reproj-px", type=float, default=4.0)
    ap.add_argument("--min-tri-angle-deg", type=float, default=1.5)
    ap.add_argument("--threads", type=int, default=-1, help="1: single-threaded (repeatable)")
    ap.add_argument(
        "--free-cameras",
        default="",
        help="camera IDs (comma-separated) whose focal "
        "length is refined; every other camera stays constant",
    )
    ap.add_argument("--refine-k", action="store_true", help="also the free cameras' radial term")
    a = ap.parse_args(argv)
    import pycolmap as pc

    rec = pc.Reconstruction(str(a.model_in))
    res: dict = {"pycolmap": pc.__version__, "colmap": pc.COLMAP_version}
    if a.drop is not None:
        res["dropped"] = drop_frames(rec, set(a.drop.read_text().split()))
    held = set(a.held.read_text().split())
    orig = pc.Reconstruction(str(a.restore_from)) if a.restore_from else None
    if orig is not None:
        res["restored_before_max"] = restore_held(rec, orig, held)
    if not a.no_ba:
        free = frozenset(int(c) for c in a.free_cameras.split(",") if c.strip())
        res |= held_ba(rec, held, a.passes, a.max_reproj_px, a.min_tri_angle_deg, a.threads,
                       free_cameras=free, refine_k=a.refine_k)  # fmt: skip
    if orig is not None:
        res["restored_after_max"] = restore_held(rec, orig, held)
    res["frames"] = int(rec.num_reg_frames())
    res["points"] = int(rec.num_points3D())
    a.model_out.mkdir(parents=True, exist_ok=True)
    rec.write(str(a.model_out))
    sys.stdout.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
