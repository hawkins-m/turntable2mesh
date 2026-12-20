"""Frames registered into a held model with a camera of their own: a closer ring shot with a
longer lens joins with a new camera, held at the given start or with its focal length refined;
the old frames and camera stay bit for bit (real COLMAP + pycolmap on the synthetic ring)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
from turntable2mesh.stages import ingest

N, SIZE = 24, (640, 480)


def test_a_group_takes_either_a_camera_or_start_values():
    from turntable2mesh.colmap.register import NewGroup

    NewGroup("g", ["a"], 1)
    NewGroup("g", ["a"], None, "1,2,3,0", refine=True)
    with pytest.raises(ValueError):
        NewGroup("g", ["a"], None)
    with pytest.raises(ValueError):
        NewGroup("g", ["a"], 1, "1,2,3,0")
    with pytest.raises(ValueError):
        NewGroup("g", ["a"], 1, refine=True)


def test_held_ba_names_the_free_cameras(tmp_path):
    """The child gets --free-cameras only when asked (the default command is unchanged)."""
    import subprocess

    from turntable2mesh.colmap import register as R

    seen = []

    class Done(Exception):
        pass

    def fake(cmd, **_kw):
        seen.append(cmd)
        raise Done

    orig = subprocess.Popen
    subprocess.Popen = fake
    try:
        for kw in ({}, {"free_cameras": {3, 2}, "refine_k": True}):
            with pytest.raises(Done):
                R.run_held_ba(tmp_path / "i", tmp_path / "o", set(), tmp_path / "l.log", **kw)
    finally:
        subprocess.Popen = orig
    assert "--free-cameras" not in seen[0] and "--refine-k" not in seen[0]
    assert seen[1][seen[1].index("--free-cameras") + 1] == "2,3" and "--refine-k" in seen[1]


@pytest.mark.colmap
def test_a_closer_ring_registers_with_its_own_camera(tmp_path, isolated_config):
    from fixtures.synth import render_ring

    from turntable2mesh.colmap import model as M
    from turntable2mesh.colmap import register as R
    from turntable2mesh.colmap import tool
    from turntable2mesh.stages import mask, solve, validate

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames, rings = [], {}
    specs = (("A_low", 1.2, 5.0, 30.0), ("A_high", 2.4, 5.0, 30.0), ("C_close", 1.6, 3.4, 21.0))
    for r, height, dist, fov in specs:
        ring = render_ring(N, height, SIZE, distance=dist, fov_deg=fov, coarse_texture=True)
        start = len(frames)
        for k, fr in enumerate(ring.frames):
            stem = f"IMG_{start + k:04d}"
            px = proj.proxy_dir / f"{stem}.jpg"
            px.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fr.rgb).save(px, quality=95)
            cm = mask.colmap_mask(proj, stem)
            cm.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fr.obj.astype(np.uint8) * 255).save(cm)
            frames.append(ingest.Frame(stem=stem, kind="image",
                                       exif=ingest.ExifInfo(time=len(frames) * 6.0),
                                       proxy=proj.rel(px), proxy_size=SIZE,
                                       focal_px=ring.focal_px, lens_group="g0"))  # fmt: skip
        rings[r] = ([f"IMG_{k:04d}" for k in range(start, start + N)], ring.focal_px)
    ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0, exposure_scale=1,
                           exposure_stat=0, lens_groups={}, warning_counts={},
                           frames=frames[:2 * N])  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    run_cached(proj, CacheSpec("ingest", 1, ingest.IngestParams(), {}, {}),
               lambda: UnitOutput([proj.frames_json]))  # fmt: skip
    toml = "".join(f'[[ring]]\nid = "{r}"\nside = "A"\nframes = ["{rings[r][0][0]}-'
                   f'{rings[r][0][-1]}"]\n' for r in ("A_low", "A_high"))  # fmt: skip
    proj.grouping_toml.write_text("confirmed = true\n" + toml)
    for r in ("A_low", "A_high"):
        run_cached(proj, CacheSpec("mask", 2, mask.MaskParams(), {}, {}, unit=r),
                   lambda r=r: UnitOutput([mask.colmap_mask(proj, s) for s in rings[r][0]]),
                   force=True)  # fmt: skip
    proj.meta["params"]["solve"] = {"low_texture": "off", "mapper_threads": 1,
                                    "sfm_proxies": False}  # fmt: skip
    proj.save_meta()
    solve.run(proj)
    main = str(validate.run(proj).summary["main_model"])
    work = proj.colmap_dir
    mdir = work / "sparse" / main
    poses0, cams0 = M.read_poses_bin(mdir), M.read_cameras_bin(mdir)
    assert len(cams0) == 1
    old_f = next(iter(cams0.values()))[3][0]

    stems, true_f = rings["C_close"]
    assert true_f > 1.3 * old_f  # a much longer focal than the rings' camera
    for s in stems:
        link = work / "images" / f"{s}.jpg"
        os.symlink(os.path.relpath(proj.proxy_dir / f"{s}.jpg", link.parent), link)
    colmap = tool.colmap_binary(proj.config)
    cx, cy = SIZE[0] / 2, SIZE[1] / 2

    def register(name, f, refine):
        return R.register_into(
            colmap, tmp_path / name, work / "database.db", mdir, work / "images",
            work / "images", proj.masks_dir / "colmap",
            [R.NewGroup("C_close", stems, None, f"{f},{cx},{cy},0", refine=refine)],
            "SIMPLE_RADIAL", low_texture=False, mapper_threads=1,
        )  # fmt: skip

    held = register("held", true_f, False)
    own = held["own_cameras"]["C_close"]
    assert held["held_check"]["ok"] and held["registered"] >= N - 2
    assert own["camera_id"] not in cams0 and own["final"] == own["start"]  # held exactly
    out = Path(held["model_dir"])
    assert M.read_cameras_bin(out)[next(iter(cams0))] == next(iter(cams0.values()))
    assert all(M.read_poses_bin(out)[n] == p for n, p in poses0.items())

    start = 0.95 * true_f
    ref = register("refine", start, True)
    f_end = ref["own_cameras"]["C_close"]["final"][0]
    assert ref["held_check"]["ok"] and ref["registered"] >= N - 2
    assert abs(f_end - true_f) < 0.5 * abs(start - true_f), (start, f_end, true_f)
    assert ref["refine"]["free_cameras"] == {str(own["camera_id"]): [start, cx, cy, 0.0]}
    assert all(M.read_poses_bin(tmp_path / "refine" / "refine")[n] == p
               for n, p in poses0.items())  # fmt: skip
