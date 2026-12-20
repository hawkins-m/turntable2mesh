"""Solve → validate → export on a synthetic two-height ring with the real COLMAP binary."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fixtures.synth import render_ring
from PIL import Image

from turntable2mesh.colmap import memory
from turntable2mesh.colmap import model as M
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, load_manifest, run_cached
from turntable2mesh.exporters import colmap as colmap_export
from turntable2mesh.stages import ingest, mask, solve, validate

pytestmark = pytest.mark.colmap

N, SIZE = 36, (640, 480)


@pytest.fixture
def project(tmp_path, isolated_config):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames, rings = [], {}
    for r, height in (("A_low", 1.2), ("A_high", 2.4)):
        ring = render_ring(N, height, SIZE, coarse_texture=True)
        start = len(frames)
        for k, fr in enumerate(ring.frames):
            stem = f"IMG_{start + k:04d}"
            px = proj.proxy_dir / f"{stem}.jpg"
            px.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fr.rgb).save(px, quality=95)
            cm = mask.colmap_mask(proj, stem)
            cm.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fr.obj.astype(np.uint8) * 255).save(cm)
            frames.append(
                ingest.Frame(
                    stem=stem,
                    kind="image",
                    exif=ingest.ExifInfo(time=len(frames) * 6.0),
                    proxy=proj.rel(px),
                    proxy_size=SIZE,
                    focal_px=ring.focal_px,
                    lens_group="g0",
                )
            )
        rings[r] = (start, start + N - 1)
    ff = ingest.FramesFile(
        white_balance=[1, 1, 1, 1],
        white_balance_spread=0,
        exposure_scale=1,
        exposure_stat=0,
        lens_groups={},
        warning_counts={"ALO on": 48},
        frames=frames,
    )
    proj.frames_json.write_text(ff.model_dump_json())
    run_cached(
        proj,
        CacheSpec("ingest", 1, ingest.IngestParams(), {}, {}),
        lambda: UnitOutput([proj.frames_json]),
    )
    toml = "confirmed = true\n"
    for r, (a, b) in rings.items():
        toml += f'[[ring]]\nid = "{r}"\nside = "A"\nframes = ["IMG_{a:04d}-IMG_{b:04d}"]\n'
        stems = [f"IMG_{k:04d}" for k in range(a, b + 1)]
        run_cached(
            proj,
            CacheSpec("mask", 2, mask.MaskParams(), {}, {}, unit=r),
            lambda stems=stems: UnitOutput([mask.colmap_mask(proj, s) for s in stems]),
        )
    proj.grouping_toml.write_text(toml)
    # the synthetic box has ~600 keypoints per frame: skip the (slow) low-texture pass; one
    # mapper thread so a solve repeats exactly under any CPU load. One
    # mapper run: the repair tests below count and fake calls a multi-start's scoring would use
    # up; multi-start (the default) runs in the tests that turn it on (multi_start(project))
    proj.meta["params"]["solve"] = {"low_texture": "off", "mapper_threads": 1,
                                    "multi_start": False}  # fmt: skip
    proj.save_meta()
    return proj


def multi_start(project, **more) -> None:
    project.meta["params"]["solve"] |= {"multi_start": True, **more}
    project.save_meta()


def test_solve_validate_export(project):
    multi_start(project)  # the default path
    res = solve.run(project)
    s = res.summary
    assert s["images"] == 2 * N and s["sift"] == "default"
    main = max(s["models"], key=lambda m: m["images"])
    assert main["images"] >= 0.9 * 2 * N
    m = M.read_txt(project.colmap_dir / "txt" / main["model"])
    cam = next(iter(m.cameras.values()))
    assert cam[0] == "SIMPLE_RADIAL"
    # the focal prior was the start, and the refined focal stays near the true value
    assert cam[3][0] == pytest.approx(render_ring(1, 1.2, SIZE).focal_px, rel=0.05)
    assert solve.run(project).status == "cached"

    # SfM-only proxies (default): parameters in the summary, every file hashed in the manifest
    assert s["sfm_proxies"]["sharpen"] == solve.SfmProxyParams().sharpen.model_dump()
    man_solve = load_manifest(project, "solve")
    sfm = {k: v for k, v in man_solve.outputs.items() if k.startswith("40_colmap/sfm_images/")}
    assert len(sfm) == 2 * N and all(len(v.sha256) == 64 for v in sfm.values())

    v = validate.run(project)
    gate = json.loads(validate.gate_path(project).read_text())
    assert v.summary["gate"] == gate["gate"]
    assert gate["gate"]["pass"], gate["gate"]
    assert gate["main_model"] == main["model"]
    assert set(gate["circularity"]) == {"A_low", "A_high"}

    e = colmap_export.run(project)
    out = colmap_export.export_dir(project)
    assert len(list((out / "images").glob("*.jpg"))) == 2 * N
    assert len(list((out / "masks").glob("*.jpg.png"))) == 2 * N
    for f in ("cameras", "images", "points3D"):
        assert (out / "sparse" / "0" / f"{f}.bin").exists()
        assert (out / "sparse" / "0" / f"{f}.txt").exists()
    assert (out / "database.db").exists()
    man = json.loads((out / "manifest.json").read_text())
    assert man["registered"] == gate["registered"] and man["capture_warnings"] == {"ALO on": 48}
    assert {d["stage"] for d in man["stages"]} >= {"ingest", "mask", "solve", "validate"}
    text = (out / "manifest.json").read_text()
    assert str(project.root) not in text and "/home/" not in text  # no absolute paths
    assert e.summary["images"] == 2 * N
    # the export carries the normal proxies, never the SfM-only ones
    for f in sorted((out / "images").iterdir())[:5]:
        assert f.read_bytes() == (project.proxy_dir / f.name).read_bytes()
        assert f.read_bytes() != (project.colmap_dir / "sfm_images" / f.name).read_bytes()
    assert "sfm_images" not in json.dumps(man["rings"]) and not (out / "sfm_images").exists()

    # frames whose pose disagrees (the audit's P list) are left out of images, masks and the
    # model, and named in the manifest; the project.toml switch keeps them
    from test_leftout import fake_audit

    names = sorted(im.name for im in m.images.values())
    p_frames = [names[3][:-4], names[30][:-4]]
    fake_audit(project, {s: 0.1 for s in p_frames})
    e = colmap_export.run(project)
    assert e.status == "done"  # the left-out list is part of the key
    have = sorted(f.stem for f in (out / "images").glob("*.jpg"))
    assert len(have) == 2 * N - 2 and not set(p_frames) & set(have)
    assert not any((out / "masks" / f"{s}.jpg.png").exists() for s in p_frames)
    exp = M.read_txt(out / "sparse" / "0")
    assert {im.name[:-4] for im in exp.images.values()} == {
        im.name[:-4] for im in m.images.values()
    } - set(p_frames)
    man = json.loads((out / "manifest.json").read_text())
    assert man["left_out"] == {s: "pose disagrees with solve" for s in p_frames}
    assert e.summary["left_out"] == sorted(p_frames)
    project.meta["params"]["exports"] = {"include_pose_disagrees": True}
    project.save_meta()
    e = colmap_export.run(project)
    assert len(list((out / "images").glob("*.jpg"))) == 2 * N
    assert json.loads((out / "manifest.json").read_text())["left_out"] == {}


def test_auto_registers_the_board_level_ring_last(project, monkeypatch):
    """A_low named board level: the mapper sees A_high only, A_low is registered into it."""
    project.grouping_toml.write_text(
        project.grouping_toml.read_text().replace(
            'id = "A_low"\n', 'id = "A_low"\nlevel = "level"\n'
        )
    )
    res = solve.run(project)
    s = res.summary
    assert s["strategy"] == "auto" and s["seed_frames"] == N
    st = s["staged"]
    assert st["board_level"] == ["A_low"] and st["seed_rings"] == ["A_high"]
    step = next(x for x in st["steps"] if x["ring"] == "A_low")
    assert step["phase"] == "level" and step["kept"] and step["registered"] >= 0.9 * N
    assert s["left_out_rings"] == []
    v = validate.run(project)
    assert v.summary["gate"]["pass"] and v.summary["registered"] >= 0.9 * 2 * N
    # a ring the solve leaves out is judged as out of the solve, and named
    monkeypatch.setattr(validate, "left_out_rings", lambda p: ["A_low"])
    v = validate.run(project, force=True)
    gate = json.loads(validate.gate_path(project).read_text())
    assert gate["left_out_rings"] == {"A_low": N} and gate["images"] == N
    assert "A_low" not in gate["rings"]


def test_auto_gives_a_level_ring_it_cant_keep_to_the_turntable(project, monkeypatch):
    """A_low board level and its staged registration failing every attempt: the turntable
    registration (near-only matches) puts it in, and nothing is left out."""
    from turntable2mesh.colmap import staged as S
    from turntable2mesh.colmap import tool

    project.grouping_toml.write_text(
        project.grouping_toml.read_text().replace(
            'id = "A_low"\n', 'id = "A_low"\nlevel = "level"\n'
        )
    )

    def fail(*a, **k):
        raise tool.ColmapError("staged registration made to fail")

    monkeypatch.setattr(S, "register_ring", fail)
    s = solve.run(project).summary
    # nothing was kept between its attempts, so no retry; no weak attempt (removed with multi-start)
    assert [x["attempt"] for x in s["staged"]["steps"]] == ["default"]
    assert s["staged"]["left_out"] == ["A_low"]
    tt = s["turntable"]
    assert tt["applied"] and tt["rings"] == ["A_low"] and tt["registered"] >= 0.9 * N
    assert s["left_out_rings"] == []
    v = validate.run(project)
    assert v.summary["gate"]["pass"] and v.summary["registered"] >= 0.9 * 2 * N


def test_a_solve_repeats_exactly(project):
    """Fixed RANSAC seeds: solving the same input twice gives
    the same verified matches, the same poses and the same points, whatever else the CPU is
    doing (the clock seed made a synthetic test fail 1 in 3 under load)."""
    import sqlite3

    def state():
        txt = project.colmap_dir / "txt"
        con = sqlite3.connect(project.colmap_dir / "database.db")
        tvg = con.execute("select pair_id, rows, F, E, H from two_view_geometries "
                          "order by pair_id").fetchall()  # fmt: skip
        con.close()
        return tvg, {d.name: ((d / "images.txt").read_text(), (d / "points3D.txt").read_text())
                     for d in sorted(txt.iterdir()) if d.is_dir()}  # fmt: skip

    multi_start(project)  # every start single-threaded, the kept seed's steps too
    solve.run(project)
    first = state()
    solve.run(project, force=True)
    assert state() == first


def _level_a_low_staged_failing(project, monkeypatch):
    from turntable2mesh.colmap import staged as S
    from turntable2mesh.colmap import tool

    project.grouping_toml.write_text(
        project.grouping_toml.read_text().replace(
            'id = "A_low"\n', 'id = "A_low"\nlevel = "level"\n'
        )
    )

    def fail(*a, **k):
        raise tool.ColmapError("staged registration made to fail")

    monkeypatch.setattr(S, "register_ring", fail)


def test_frames_the_turntable_cant_fit_are_left_out_named(project, monkeypatch):
    """Three of A_low's frames misfit their masks after the turntable registration and still do
    after the retry: they are left out of the model and named, the gate judges them as out of
    the solve, the exports name them and the flag list lists them as P."""
    from turntable2mesh.colmap import join as J
    from turntable2mesh.core import leftout
    from turntable2mesh.core.leftout import POSE_REASON
    from turntable2mesh.stages import flags

    _level_a_low_staged_failing(project, monkeypatch)
    # the synthetic box's near-only matches leave some frames below the default 50 observations
    project.meta["params"]["validate"] = {"min_obs": 5}
    project.save_meta()
    bad = {f"IMG_{k:04d}.jpg" for k in (5, 6, 7)}
    real = J.frame_misfit

    def fake(mod, names, mask, **k):  # misfit set for every frame: only these three are off
        return {n: (0.2 if n in bad else 0.0) for n in real(mod, names, mask, **k)}

    monkeypatch.setattr(J, "frame_misfit", fake)
    s = solve.run(project).summary
    assert s["turntable"]["applied"]
    tf = s["turntable_frames"]
    assert sorted(tf["bad"]) == ["IMG_0005", "IMG_0006", "IMG_0007"]
    assert "retry" in tf and "error" not in tf["retry"]
    assert sorted(s["left_out_frames"]) == ["IMG_0005", "IMG_0006", "IMG_0007"]
    assert all(v["reason"] == POSE_REASON for v in s["left_out_frames"].values())
    have = {im.name for im in M.read_txt(project.colmap_dir / "txt" / "0").images.values()}
    assert not have & bad
    v = validate.run(project).summary
    assert v["gate"]["pass"] and v["images"] == 2 * N - 3
    assert v["left_out_frames"] == ["IMG_0005", "IMG_0006", "IMG_0007"]
    # the backstop (the gate's left-out limit): 3 of 72 frames out (4.2 %) passes the 5 % limit,
    # and fails a 4 % one
    assert v["left_out_share"] == round(3 / 72, 4) and v["gate"]["left_out_ok"]
    tight = validate.run(project, params=validate.params_for(project, max_left_out_share=0.04))
    assert not tight.summary["gate"]["pass"] and tight.summary["gate"]["left_out_ok"] is False
    left = leftout.pose_left_out(project)
    assert {k: left[k] for k in ("IMG_0005", "IMG_0006", "IMG_0007")} == dict.fromkeys(
        ("IMG_0005", "IMG_0006", "IMG_0007"), POSE_REASON
    )
    summary: dict = {"P": 0}
    rows = flags.solve_left_out(project, summary)
    assert [r["stem"] for r in rows] == ["IMG_0005", "IMG_0006", "IMG_0007"]
    assert summary["P"] == 3 and all(r["P"]["left_out_by_solve"] for r in rows)
    assert "left out of every output" in flags._reason(rows[0])


def test_a_ring_misfitting_its_masks_goes_to_the_turntable(project, monkeypatch):
    """A_high isn't folded but misfits its masks (faked at 5 %): it goes through the turntable
    registration and is kept only when it then fits better."""
    from turntable2mesh.colmap import join as J

    project.meta["params"]["validate"] = {"min_obs": 5}  # see the left-out frames test
    project.meta["params"]["solve"]["turntable_keep_fitted"] = False  # the calls counted below
    project.save_meta()

    calls = {"n": 0}
    real = J.frame_misfit

    def fake(mod, names, mask, **k):
        out = dict.fromkeys(real(mod, names, mask, **k), 0.0)
        if any(n in names for n in (f"IMG_{N + k:04d}.jpg" for k in range(N))):
            calls["n"] += 1
            if calls["n"] <= 2:  # the check and the turntable step's "before" (guard off)
                return {n: (0.05 if int(n[4:8]) >= N else v) for n, v in out.items()}
        return out

    monkeypatch.setattr(J, "frame_misfit", fake)
    s = solve.run(project).summary
    assert s["ring_misfit"]["A_high"] == 0.05
    tm = s["turntable_misfit"]
    assert tm["rings"] == ["A_high"] and tm["misfit"] == {"A_high": 0.05}
    assert tm["applied"] and tm["fit"]["after"]["off"] < tm["fit"]["before"]["off"] == N
    assert validate.run(project).summary["gate"]["pass"]


def test_a_misfit_ring_the_turntable_doesnt_improve_is_kept_as_it_was(project, monkeypatch):
    from turntable2mesh.colmap import join as J

    project.meta["params"]["validate"] = {"min_obs": 5}  # see the left-out frames test
    project.save_meta()

    real = J.frame_misfit

    def fake(mod, names, mask, **k):
        return {n: (0.05 if int(n[4:8]) >= N else 0.0) for n in real(mod, names, mask, **k)}

    monkeypatch.setattr(J, "frame_misfit", fake)
    s = solve.run(project).summary
    tm = s["turntable_misfit"]
    assert tm["rings"] == ["A_high"] and not tm["applied"]
    assert tm["fit"]["before"]["median"] == tm["fit"]["after"]["median"] == {"A_high": 0.05}
    assert "turntable_frames" in s and s["turntable_frames"]["checked"] == []


def test_frames_that_fitted_before_the_misfit_step_get_their_pose_back(project, monkeypatch):
    """The guard for frames that fitted: A_high misfits (median 5 %) though its first 12 frames
    fit; after its turntable registration three of those are off. The retry gives them their
    old pose back (held) instead of registering them again, and they stay."""
    from turntable2mesh.colmap import join as J

    project.meta["params"]["validate"] = {"min_obs": 5}  # see the left-out frames test
    project.meta["params"]["solve"]["turntable_keep_fitted"] = True
    project.save_meta()
    real = J.frame_misfit
    calls = {"n": 0}
    hi = [f"IMG_{N + k:04d}.jpg" for k in range(N)]
    off_after = set(hi[:3])

    def fake(mod, names, mask, **k):
        out = dict.fromkeys(real(mod, names, mask, **k), 0.0)
        if not any(n in hi for n in names):
            return out
        calls["n"] += 1
        if calls["n"] <= 3:  # the check, the guard's poses, the turntable step's "before"
            return {n: (0.05 if n in hi[12:] else v) for n, v in out.items()}
        if calls["n"] <= 5:  # its "after", and the frames left off by it
            return {n: (0.2 if n in off_after else v) for n, v in out.items()}
        return out  # after the retry: the restored poses fit

    monkeypatch.setattr(J, "frame_misfit", fake)
    s = solve.run(project).summary
    assert s["turntable_misfit"]["applied"]
    tf = s["turntable_frames"]
    assert sorted(tf["bad"]) == sorted(n[:-4] for n in off_after)
    assert tf["restored"] == tf["restored_kept"] == sorted(n[:-4] for n in off_after)
    assert "left_out_frames" not in s
    txt = project.colmap_dir / "txt"
    have = {im.name for m in txt.iterdir() if m.is_dir() for im in M.read_txt(m).images.values()}
    assert off_after <= have


# a misplacement like the seed-0 Radeon solve's blocks: A_high turned about 86
# degrees and scaled 2.1x relative to A_low
FAR = [1.4, 0.3, -0.5, 0.4, -0.3, 0.2, float(np.log(2.1))]  # rotation vector, shift, log scale


def _misplace_a_high(project, monkeypatch, split: bool) -> None:
    """After the mapper: A_high's frames and points moved by FAR (points seen by both rings
    dropped), in the main model (`split` False) or as a separate model 1 (`split` True)."""
    import shutil

    import pycolmap

    from turntable2mesh.colmap import commands as C
    from turntable2mesh.colmap import join as J
    from turntable2mesh.colmap import tool

    real = solve.map_folder
    hi = {f"IMG_{N + k:04d}.jpg" for k in range(N)}

    def wrapped(colmap, work, *a, **k):  # every start's mapper output (multi-start or not)
        out = real(colmap, work, *a, **k)
        main = max(out["models"], key=lambda m: m["images"])["model"]  # the mapper may add
        txt = work / "txt" / main  # a two-image fragment
        mod = M.read_txt(txt)
        moved = hi & {im.name for im in mod.images.values()}
        center = mod.xyz[(mod.track >= 3)].mean(0)
        J.apply_txt(txt, work / "moved_txt", moved, FAR, list(center))
        rec = pycolmap.Reconstruction(str(work / "moved_txt"))
        shutil.rmtree(work / "moved_txt")
        parts = {main: rec}
        if split:
            other = pycolmap.Reconstruction(rec)
            for im in list(rec.images.values()):
                if im.name in moved and im.has_pose:
                    rec.deregister_frame(im.frame_id)
            for im in list(other.images.values()):
                if im.name not in moved and im.has_pose:
                    other.deregister_frame(im.frame_id)
            parts[str(max(int(m["model"]) for m in out["models"]) + 1)] = other
        out["models"] = [m for m in out["models"] if m["model"] != main]
        for name, r in parts.items():
            for d in (work / "sparse" / name, work / "txt" / name):
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
            r.write(str(work / "sparse" / name))
            tool.run(colmap, C.model_converter(work / "sparse" / name, work / "txt" / name),
                     work / "logs" / f"misplace_{name}.log")  # fmt: skip
            stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(work / "sparse" / name)))
            out["models"].append({"model": name, **stats})
        return out

    monkeypatch.setattr(solve, "map_folder", wrapped)
    project.meta["params"]["validate"] = {"min_obs": 5}  # see the left-out frames test
    # the synthetic box's points seen by one ring only lie near its outline: about 6 % land
    # outside the other ring's masks even where the rings belong (0.04 px mean), against 1-3 %
    # on real sets, so the join's limit is 10 % here
    project.meta["params"]["solve"]["join_max_outside_pct"] = 10.0
    project.save_meta()


def test_a_separate_model_is_joined_to_the_main_one(project, monkeypatch):
    """Join across models: A_high came out of the mapper as a model of its own, in
    the wrong place. The join fits it to A_low's model, the joint adjustment ties them with new
    points, and the gate sees one model."""
    _misplace_a_high(project, monkeypatch, split=True)
    s = solve.run(project).summary
    mj = s["model_join"]
    assert mj["applied"] and len(mj["joins"]) == 1
    j = mj["joins"][0]
    assert j["applied"] and j["after"]["mean_px"] < j["before"]["mean_px"]
    jb = mj["joint_ba"]
    assert jb["kept"] and jb["guard"] == "block" and jb["guard_passed"]
    assert len(jb["checks_before"]) == len(jb["checks"]) == 1
    # the split parts share no point until the adjustment's new points
    assert jb["shared_points"] == [{"both_parts": 0, "other_and_fixed": 0, "other_and_moved": 0}]
    assert len([m for m in s["models"] if m["images"] >= 10]) == 1
    assert not (project.colmap_dir / "txt" / j["model"]).exists()
    v = validate.run(project).summary
    assert v["gate"]["pass"] and v["gate"]["one_model"], v["gate"]
    assert v["registered"] >= 0.9 * 2 * N


def test_a_misplaced_block_is_named_and_fails_the_gate(project, monkeypatch):
    """Block problem: A_high sits in the main model in the wrong place,
    so both rings misfit their masks (2 of 2, above half). No per-ring repair runs; the rings
    are named and the gate fails instead of passing a misplaced model."""
    _misplace_a_high(project, monkeypatch, split=False)
    project.meta["params"]["solve"] |= {"silhouette_join": "off"}
    project.save_meta()
    s = solve.run(project).summary
    assert all(v > 0.01 for v in s["ring_misfit"].values()), s["ring_misfit"]
    assert s["block_problem"]["rings"] == ["A_high", "A_low"]
    assert s["block_problem"]["turning_rings"] == 2
    assert "turntable_misfit" not in s  # no per-ring repair
    v = validate.run(project).summary
    assert not v["gate"]["pass"] and v["gate"]["blocks_ok"] is False, v["gate"]


def test_a_block_problem_fails_the_gate(project, monkeypatch):
    """Every ring misfits (faked at 5 %): no per-ring repair, the rings are named, and the gate
    fails on them instead of passing a misplaced model."""
    from turntable2mesh.colmap import join as J

    real = J.frame_misfit
    monkeypatch.setattr(J, "frame_misfit", lambda mod, names, mask, **k: {
        n: 0.05 for n in real(mod, names, mask, **k)})  # fmt: skip
    s = solve.run(project).summary
    assert s["block_problem"]["rings"] == ["A_high", "A_low"]
    assert "turntable_misfit" not in s
    v = validate.run(project).summary
    assert not v["gate"]["pass"] and v["gate"]["blocks_ok"] is False
    assert v["block_problem"] == ["A_high", "A_low"]


def test_multi_start_keeps_the_best_start_of_the_first_clean_batch(project):
    """Multi-start: seeds 0-3 mapped side by side (one thread each), each scored after
    its joins and staged registration; the synthetic set is clean on every seed, so batch 1 is
    the last, and the best-ranked start is repaired, checked by the gate and kept."""
    multi_start(project)
    s = solve.run(project).summary
    ms = s["multi_start"]
    assert ms["batch_reached"] == 1
    assert sorted(r["seed"] for r in ms["starts"]) == [0, 1, 2, 3]
    assert all(r["class"] == "clean" for r in ms["starts"])
    assert ms["kept"] == ms["starts"][0]["seed"] == ms["usable"][0]
    assert ms["attempts"] == [{"seed": ms["kept"], "class": "clean",
                               "gate": ms["attempts"][0]["gate"]}]  # fmt: skip
    assert ms["attempts"][0]["gate"]["pass"]
    assert ms["plans"][0]["parallel"] == 4 and ms["plans"][0]["seeds"] == [0, 1, 2, 3]
    starts = project.colmap_dir / "starts"
    for r in ms["starts"]:  # every start's mapper output kept; the database copies gone
        d = starts / f"s{r['seed']:02d}"
        assert (d / "sparse" / "0").is_dir() and not (d / "database.db").exists()
        assert not (d / "staged").exists() and r["peak_colmap_gib"] > 0
    assert not (starts / "first_attempt").exists()
    kept = starts / f"s{ms['kept']:02d}" / "txt" / "0" / "images.txt"
    main = project.colmap_dir / "txt" / "0" / "images.txt"
    assert kept.read_text() == main.read_text()  # nothing to repair here: the start as mapped
    v = validate.run(project).summary
    assert v["gate"]["pass"] and "starts_ok" not in v["gate"]


def test_multi_start_tries_the_next_start_when_the_kept_one_fails_the_gate(project, monkeypatch):
    """The kept start's repair failing the gate: the next-ranked start already mapped is tried
    (no new mapping), and kept when it passes."""
    real = validate.judge
    calls = []

    def judge(proj, summary, params=None):
        res = real(proj, summary, params)
        calls.append(1)
        if len(calls) == 1:
            res["gate"] |= {"left_out_ok": False, "pass": False}
        return res

    monkeypatch.setattr(validate, "judge", judge)
    multi_start(project)
    s = solve.run(project).summary
    ms = s["multi_start"]
    assert [a["gate"]["pass"] for a in ms["attempts"]] == [False, True]
    assert [a["seed"] for a in ms["attempts"]] == ms["usable"][:2]
    assert ms["kept"] == ms["usable"][1] and len(ms["plans"]) == 1  # mapped once
    assert not (project.colmap_dir / "starts" / "first_attempt").exists()


def test_multi_start_repairs_a_level_ring_in_the_multi_start_layout(project, monkeypatch):
    """The kept start's repair in the real multi-start layout: A_low board level, its staged
    registration failing in every start, so the repair's turntable registration puts it in.
    40_colmap/logs removed after extraction (a run that reuses a matched database has none):
    the repair makes the folders it writes to (the MSI e2e crashed there, 2026-11-29)."""
    from turntable2mesh.colmap import staged as S
    from turntable2mesh.colmap import tool

    project.grouping_toml.write_text(
        project.grouping_toml.read_text().replace(
            'id = "A_low"\n', 'id = "A_low"\nlevel = "level"\n'
        )
    )

    def fail(*a, **k):
        raise tool.ColmapError("staged registration made to fail")

    monkeypatch.setattr(S, "register_ring", fail)
    real_prepare = solve.prepare_folder

    def prepare(colmap, work, *a, **k):
        out = real_prepare(colmap, work, *a, **k)
        shutil.rmtree(work / "logs")
        return out

    monkeypatch.setattr(solve, "prepare_folder", prepare)
    multi_start(project, start_max=2, start_batch=2)
    s = solve.run(project).summary
    ms = s["multi_start"]
    assert ms["batch_reached"] == 1 and sorted(r["seed"] for r in ms["starts"]) == [0, 1]
    assert ms["attempts"][0]["gate"]["pass"] and ms["kept"] == ms["usable"][0]
    tt = s["turntable"]
    assert tt["applied"] and tt["rings"] == ["A_low"] and tt["registered"] >= 0.9 * N
    assert s["left_out_rings"] == []
    work = project.colmap_dir
    assert (work / "logs" / "turntable_drop.held.txt").is_file()
    assert (work / "starts" / f"s{ms['kept']:02d}" / "logs").is_dir()
    v = validate.run(project).summary
    assert v["gate"]["pass"] and v["registered"] >= 0.9 * 2 * N


def test_no_usable_start_fails_the_gate_and_ram_caps_the_starts(project, monkeypatch, caplog):
    """No usable start in the seeds allowed: the best is kept as mapped and the gate fails on it,
    the starts named. Free RAM for one start only: one runs at a time. Each start's measured use
    is recorded next to its budget; with the warning share set to 0 every start is warned about,
    in the manifest and the log, the set, frame count and join named."""
    multi_start(project, start_max=2, start_batch=2)
    monkeypatch.setattr(solve, "classify_start", lambda sc, p: "unusable")
    # 6 GiB free: room for SIFT extraction (4 threads) and, with 1 GiB headroom, for one 4.0 GiB
    # start (1.5 x 0.009 x 72 frames + 3.0), not two
    monkeypatch.setattr(memory, "START_PYTHON_GIB", 3.0)
    monkeypatch.setattr(memory, "START_HEADROOM_GIB", 1.0)
    monkeypatch.setattr(solve, "free_ram_gb", lambda: 6.0)
    real, live, most = solve.run_start, [0], [0]

    def counted(*a, **k):
        live[0] += 1
        most[0] = max(most[0], live[0])
        try:
            return real(*a, **k)
        finally:
            live[0] -= 1

    monkeypatch.setattr(solve, "run_start", counted)
    monkeypatch.setattr(memory, "START_WARN_SHARE", 0.0)
    caplog.set_level("WARNING", logger="turntable2mesh.stages.solve")
    res = solve.run(project)
    s = res.summary
    ms = s["multi_start"]
    assert ms["failed"] and ms["usable"] == [] and len(ms["starts"]) == 2
    assert ms["plans"][0]["parallel"] == 1 and most[0] == 1
    for st in ms["starts"]:
        m = st["memory"]
        assert m["budget_gib"] == ms["plans"][0]["per_start_gib"] and m["python_budget_gib"] == 3.0
        assert m["colmap_gib"] == st["peak_colmap_gib"] > 0 and m["python_gib"] >= 0
        assert m["used_gib"] == pytest.approx(m["colmap_gib"] + m["python_gib"], abs=0.02)
        assert m["warn"] and m["join"] in ("none", "models joined", "parts joined",
                                           "models joined, parts joined")  # fmt: skip
    assert len(res.warnings) == 2 and ms["memory_warnings"] == res.warnings
    for w in res.warnings:
        assert w.startswith("memory: start s0") and f"of {project.root.name} (" in w
        assert "frames)" in w and ("no join" in w or "a join happened" in w)
    logged = [r.getMessage() for r in caplog.records if "memory: start" in r.getMessage()]
    assert len(logged) == 2
    assert "turntable" not in s  # no repair of an unusable start
    v = validate.run(project).summary
    assert not v["gate"]["pass"] and v["gate"]["starts_ok"] is False
    assert v["starts_failed"] == {"s00": "unusable", "s01": "unusable"}


def test_a_join_that_would_move_the_cameras_far_is_not_applied(project, monkeypatch):
    """The join's distance check: with an allowed range the right join
    misses, the separate model isn't joined, and the reason says why."""
    _misplace_a_high(project, monkeypatch, split=True)
    multi_start(project, join_distance_range=(5.0, 10.0), start_max=1, start_batch=1)
    s = solve.run(project).summary
    j = s["model_join"]["joins"][0]
    assert not j["applied"] and "degenerate" in j["reason"]
    assert 0.5 < j["camera_distance_ratio"] < 2.0  # the right join keeps the distance


def _counted(monkeypatch, calls, name, crash=False):
    real = getattr(solve, name)

    def f(*a, **k):
        calls[name] = calls.get(name, 0) + 1
        if crash:
            raise RuntimeError(f"{name} made to crash on purpose")
        return real(*a, **k)

    monkeypatch.setattr(solve, name, f)
    return real


def _model_bytes(project) -> dict[str, bytes]:
    d = project.colmap_dir / "txt" / "0"
    return {f: (d / f).read_bytes() for f in ("cameras.txt", "images.txt", "points3D.txt")}


def _scores(s) -> list[dict]:
    drop = {"map_s", "wall_s", "peak_colmap_gib", "memory"}  # measured, not part of the result
    return [{k: v for k, v in r.items() if k not in drop} for r in s["multi_start"]["starts"]]


def test_a_solve_that_crashed_in_repair_resumes_with_only_the_repair(project, monkeypatch):
    """Owner's test (2026-11-29): a run crashed in the repair; the re-run reuses the database and
    every seed's output (hash checked), runs only the repair, and gives the same result as a run
    that didn't crash (solve --fresh)."""
    multi_start(project, start_max=2, start_batch=2)
    calls: dict[str, int] = {}
    _counted(monkeypatch, calls, "prepare_folder")
    _counted(monkeypatch, calls, "run_start")
    real_repair = solve.repair
    _counted(monkeypatch, calls, "repair", crash=True)
    with pytest.raises(RuntimeError, match="on purpose"):
        solve.run(project)
    assert calls == {"prepare_folder": 1, "run_start": 2, "repair": 1}
    monkeypatch.setattr(solve, "repair", real_repair)
    _counted(monkeypatch, calls, "repair")
    s = solve.run(project).summary
    assert calls == {"prepare_folder": 1, "run_start": 2, "repair": 2}  # only the repair
    assert s["resumed"] == {"database": True, "seeds": [0, 1]}
    assert s["multi_start"]["plans"] == []  # nothing mapped
    resumed, resumed_scores = _model_bytes(project), _scores(s)
    s2 = solve.run(project, fresh=True).summary
    assert calls == {"prepare_folder": 2, "run_start": 4, "repair": 3}
    assert s2["resumed"] == {"database": False, "seeds": []}
    assert _model_bytes(project) == resumed and _scores(s2) == resumed_scores
    assert validate.run(project).summary["gate"]["pass"]


def test_a_resume_redoes_what_a_changed_setting_or_input_touches(project, monkeypatch):
    """A start's setting changed: the database stays, the seeds re-run. An extraction setting
    changed: everything re-runs. A forced re-run with nothing changed: only the repair."""
    multi_start(project, start_max=2, start_batch=2)
    calls: dict[str, int] = {}
    _counted(monkeypatch, calls, "prepare_folder")
    _counted(monkeypatch, calls, "run_start")
    solve.run(project)
    assert calls == {"prepare_folder": 1, "run_start": 2}
    s = solve.run(project, force=True).summary
    assert calls == {"prepare_folder": 1, "run_start": 2}
    assert s["resumed"] == {"database": True, "seeds": [0, 1]}
    multi_start(project, join_max_outside_pct=4.0)  # a start's setting
    s = solve.run(project).summary
    assert calls == {"prepare_folder": 1, "run_start": 4}
    assert s["resumed"] == {"database": True, "seeds": []}
    multi_start(project, low_texture_features_per_mp=471.0)  # extraction's (off: no new pass)
    s = solve.run(project).summary
    assert calls == {"prepare_folder": 2, "run_start": 6}
    assert s["resumed"] == {"database": False, "seeds": []}
    monkeypatch.setattr(solve, "START_VERSION", solve.START_VERSION + 1)  # a start's code
    s = solve.run(project, force=True).summary
    assert calls == {"prepare_folder": 2, "run_start": 8}
    assert s["resumed"] == {"database": True, "seeds": []}


def test_the_turntable_check_says_why_it_rejects_a_ring():
    vp = validate.ValidateParams()
    r = {
        "rings": {"A": {"registered": 3}, "B": {"registered": 74}, "C": {"registered": 70},
                  "D": {"registered": 70}},
        "turn": {"B": {"ok": False, "net_turn_deg": 1.2, "fail": [
            {"frame": "DSC01618", "after": "DSC01615", "step_deg": -13.7, "why": "back"}]},
                 "C": {"ok": True}, "D": {"ok": True}},
        "turn_failed": ["B"], "bad_rings": ["C"],
        "circularity": {"C": {"off_plane_rel": 0.0412, "radial_rel": 0.003}},
    }  # fmt: skip
    why = solve.judge_reasons(r, ["A", "B", "C", "D"], vp)
    assert set(why) == {"A", "B", "C"}
    assert why["A"].startswith("not judged: 3 frames registered")
    assert why["B"] == ("turn coverage: back -13.7 deg at DSC01618 after DSC01615; "
                        "net turn 1.2 deg")  # fmt: skip
    assert why["C"].startswith("circularity: off_plane_rel 0.0412, radial_rel 0.0030")


def test_the_turntable_fix_reruns_only_solves_whose_turntable_step_ran(project, monkeypatch):
    """solve 11's declared fix holds only where the turntable registration ran (the main step,
    the misfit rings' or the frame retry); a solve without one is written as before."""
    from types import SimpleNamespace

    from turntable2mesh.core import effects
    from turntable2mesh.core import stage as st

    def holds(summary):
        monkeypatch.setattr(st, "load_manifest",
                            lambda p, n, unit=None: SimpleNamespace(summary=summary))  # fmt: skip
        return effects._turntable_ran(project)

    assert not holds({})
    assert not holds({"turntable": {"applied": False, "reason": "no ring fails turn coverage"}})
    assert holds({"turntable": {"applied": False, "registered": 149, "repair_passes": []}})
    assert holds({"turntable_misfit": {"applied": True, "registered": 70}})
    assert holds({"turntable_frames": {"retry": {"registered": 75, "repaired": []}}})


def _recheck(monkeypatch, final_misfit: dict[str, float]) -> dict:
    """recheck_block_problem on a summary that named a block problem (A-D misfitting after the
    turntable registration of E and F), the final model's ring misfits given."""
    from types import SimpleNamespace

    rings = [SimpleNamespace(id=r, solve=True, mode="video",
                             frames=[f"{r}{i:02d}" for i in range(20)])
             for r in "ABCDEF"]  # fmt: skip
    monkeypatch.setattr(solve, "load_grouping", lambda p: SimpleNamespace(rings=rings))
    monkeypatch.setattr(solve.M, "read_txt", lambda d: None)
    monkeypatch.setattr(solve, "ring_misfit", lambda p, m, ids: {r: final_misfit[r] for r in ids})
    summary = {"models": [{"model": "0", "images": 120}],
               "block_problem": {"rings": list("ABCD"), "turning_rings": 4,
                                 "share_max": 0.5}}  # fmt: skip
    solve.recheck_block_problem(None, Path("work"), solve.SolveParams(), summary,
                                skip=["E", "F"])  # fmt: skip
    return summary, SimpleNamespace(rings=rings)


def _gate(summary, grouping, left_frames=()):
    gate = {"one_model": True, "registered_ok": True, "pass": True}
    res = {"gate": gate}
    bp = list((summary.get("block_problem") or {}).get("rings") or [])
    validate.backstop(res, grouping, [], list(left_frames), bp, validate.ValidateParams())
    return gate


def test_a_block_problem_the_clean_up_fixed_no_longer_fails_the_gate(monkeypatch):
    """MSI seeds 3 and 6 after the turn fix: four rings misfit right after the turntable
    registration, none on the final model (the frame retry and the leave-out fixed it)."""
    s, g = _recheck(monkeypatch, {"A": 0.002, "B": 0.004, "C": 0.001, "D": 0.012})
    assert "block_problem" not in s
    assert s["block_problem_cleared"]["rings"] == list("ABCD")
    assert s["block_problem_cleared"]["final_misfit"] == {"A": 0.002, "B": 0.004, "C": 0.001,
                                                          "D": 0.012}  # fmt: skip
    gate = _gate(s, g, left_frames=["A00", "A01", "B05"])  # 3 of 120 left out: 2.5 %
    assert "blocks_ok" not in gate and gate["left_out_ok"] and gate["pass"]


def test_a_block_problem_still_there_on_the_final_model_fails_the_gate(monkeypatch):
    s, g = _recheck(monkeypatch, {"A": 0.03, "B": 0.02, "C": 0.004, "D": 0.015})
    assert s["block_problem"]["rings"] == list("ABCD")
    assert s["block_problem"]["final_misfit"]["A"] == 0.03
    assert "block_problem_cleared" not in s
    gate = _gate(s, g)
    assert gate["blocks_ok"] is False and not gate["pass"]


def test_a_block_problem_cleared_by_leaving_frames_out_still_meets_the_left_out_limit(monkeypatch):
    """Dropping frames can't hide a block problem: the frames the clean-up left out still count
    against the gate's 5 % left-out limit."""
    s, g = _recheck(monkeypatch, {"A": 0.001, "B": 0.001, "C": 0.001, "D": 0.001})
    assert "block_problem" not in s
    gate = _gate(s, g, left_frames=[f"{r}{i:02d}" for r in "AB" for i in range(4)])  # 8: 6.7 %
    assert gate["left_out_ok"] is False and not gate["pass"]
