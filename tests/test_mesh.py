"""Mesh stages (DESIGN.md §4.10) with a fake OpenMVS: the five programs are small scripts that
print the version banner and write what the real ones write."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest
from test_fullres import project as fullres_project  # noqa: F401 (fixture)

from turntable2mesh.exporters import fullres
from turntable2mesh.stages import mesh

FAKE = r"""#!{py}
import sys, os
from pathlib import Path
print("OpenMVS x64 v2.4.0")
a = sys.argv[1:]
if "--help" in a:
    sys.exit(0)
opt = lambda k: a[a.index(k) + 1] if k in a else None
w = Path(opt("-w"))
tool = Path(sys.argv[0]).name
(w / "args.{{}}.txt".format(tool)).write_text(" ".join(a))
def ply(path, v, f=None):
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\n" % v
    if f is not None:
        head += "element face %d\nproperty list uchar int vertex_indices\n" % f
    (w / path).write_bytes((head + "end_header\n").encode())
if tool == "InterfaceCOLMAP":
    assert Path(opt("-i"), "sparse", "images.txt").exists()
    (w / opt("-o")).write_text("scene")
elif tool == "DensifyPointCloud":
    masks = list(Path(opt("-m")).glob("*.mask.png"))
    assert masks and opt("--ignore-mask-label") == "0", "masks missing"
    (w / "dense.mvs").write_text("dense"); ply("dense.ply", 1000 + len(masks))
elif tool == "ReconstructMesh":
    ply("mesh.ply", 500, 900)
elif tool == "RefineMesh":
    ply("refined.ply", 80, 150)
elif tool == "TextureMesh":
    from PIL import Image as I
    ims = sorted((w / "colmap" / "images").glob("*"))
    (w / "images_seen.txt").write_text(" ".join("%dx%d" % I.open(f).size for f in ims))
    assert Path(opt("-m")).exists(), "mesh missing"
    ext = opt("--export-type")
    if ext == "obj":
        obj = "mtllib textured.mtl\nv 0 0 0\nv 2 0 0\nv 0 1 0\nv 0 0 0.5\nf 1 2 3\nf 1 3 4\n"
        (w / "textured.obj").write_text(obj)
        (w / "textured.mtl").write_text("newmtl m\nmap_Kd textured0.png\n")
    from PIL import Image
    Image.new("RGB", (64, 64)).save(w / "textured0.png")
"""


@pytest.fixture
def openmvs(tmp_path, monkeypatch):
    d = tmp_path / "openmvs"
    d.mkdir()
    for t in mesh.TOOLS:
        f = d / t
        f.write_text(FAKE.format(py=sys.executable))
        f.chmod(0o755)
    monkeypatch.setenv(mesh.ENV, str(d))
    monkeypatch.setattr(mesh, "machine_dir", lambda: tmp_path / "machine")
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 1000.0)
    return d


@pytest.fixture
def exported(fullres_project):  # noqa: F811
    fullres.run(fullres_project, workers=0)
    return fullres_project


def test_pipeline_writes_manifests_summary_and_latest(exported, openmvs):
    res = mesh.run(exported)
    assert [r.stage for r in res] == ["mesh_import", "mesh_densify", "mesh_reconstruct",
                                     "mesh_refine", "mesh_texture", "mesh_scale"]  # fmt: skip
    od = mesh.out_dir(exported, "nearest")
    assert sorted(p.name for p in (od / "masks").iterdir())[0].endswith(".mask.png")
    assert res[1].summary["points"] > 1000 and res[2].summary["faces"] == 900
    tex = res[4].summary
    assert tex["texture_max_image_px"] == 4096
    assert tex["vertices"] == 4 and tex["faces"] == 2 and tex["units"] == "solve"
    assert tex["atlases"] == [{"file": "textured0.png", "size": [64, 64]}]
    args = (od / "texture" / "args.TextureMesh.txt").read_text()
    assert "--global-seam-leveling 1 --local-seam-leveling 1" in args and "/refined.ply " in args
    s = json.loads((od / "summary.json").read_text())
    latest = json.loads((mesh.root_dir(exported) / "latest.json").read_text())
    assert s == latest
    # master, raw_geometry: the archival master (full-size reconstruct mesh, untextured)
    assert set(s) == {"mesh", "mesh_sha256", "manifest", "vertices", "faces", "units",
                      "scale_source", "mask_mode", "openmvs_version", "finished",
                      "boxes", "master", "raw_geometry"}  # fmt: skip
    assert s["mesh"] == "60_exports/mesh-openmvs/nearest/textured.obj" and s["faces"] == 2
    assert s["openmvs_version"] == "v2.4.0" and s["units"] == "solve"
    assert (exported.root / s["manifest"]).exists()
    assert not list(mesh.running_dir(exported).glob("*.json"))  # records removed when done


def test_second_run_skips_every_stage(exported, openmvs):
    mesh.run(exported)
    latest = mesh.root_dir(exported) / "latest.json"
    before = latest.stat().st_mtime_ns
    res = mesh.run(exported)
    assert all(r.status == "cached" for r in res)
    assert latest.stat().st_mtime_ns == before  # unchanged content is not rewritten


def test_refine_and_seam_params(exported, openmvs):
    p = mesh.params_for(exported, refine=True, seam_leveling=True)
    res = mesh.run(exported, p)
    assert [r.stage for r in res][-3:] == ["mesh_refine", "mesh_texture", "mesh_scale"]
    args = (mesh.out_dir(exported, "nearest") / "texture" / "args.TextureMesh.txt").read_text()
    assert "/refined.ply " in args and "--global-seam-leveling 1" in args


def test_refine_on_at_level_3_by_default(exported, openmvs):
    p = mesh.MeshParams()
    assert p.refine and p.refine_resolution_level == 3
    mesh.run(exported)
    args = (mesh.out_dir(exported, "nearest") / "args.RefineMesh.txt").read_text()
    assert "--resolution-level 3" in args


def test_texture_reads_image_copies_capped_at_the_setting(exported, openmvs):
    from PIL import Image

    od = mesh.out_dir(exported, "nearest")
    mesh.run(exported, mesh.params_for(exported, texture_max_image_px=40))
    full = [Image.open(f).size for f in sorted((od / "colmap" / "images").iterdir())]
    seen_txt = (od / "texture" / "images_seen.txt").read_text().split()
    seen = [tuple(map(int, s.split("x"))) for s in seen_txt]
    assert len(seen) == len(full) and all(max(s) <= 40 for s in seen)
    assert all(abs(a[0] / a[1] - b[0] / b[1]) < 0.05 for a, b in zip(full, seen, strict=True))
    assert (od / "textured.obj").exists() and not (od / "texture" / "colmap").exists()
    assert all(max(Image.open(f).size) > 40 for f in (od / "colmap" / "images").iterdir())
    # 0 = the full-res images, in the export folder itself, as before
    mesh.run(exported, mesh.params_for(exported, texture_max_image_px=0))
    assert (od / "args.TextureMesh.txt").exists() and not (od / "texture" / "colmap").exists()


def test_latest_follows_the_configured_mode(exported, openmvs):
    mesh.run(exported)
    latest = mesh.root_dir(exported) / "latest.json"
    # a mesh for another mode (pretend the export was conservative) doesn't take over latest.json
    m = fullres.export_dir(exported)  # noqa: F841
    import turntable2mesh.stages.mesh as M

    orig = M._export_mode
    M._export_mode = lambda project: "conservative"
    try:
        mesh.run(exported, mesh.params_for(exported, mask_mode="conservative"))
    finally:
        M._export_mode = orig
    assert json.loads(latest.read_text())["mask_mode"] == "nearest"
    assert (mesh.out_dir(exported, "conservative") / "summary.json").exists()


def test_refuses_a_mask_mode_the_export_wasnt_made_with(exported, openmvs):
    with pytest.raises(mesh.NeedsInput, match="mask_upsample"):
        mesh.run(exported, mesh.params_for(exported, mask_mode="conservative"))


def test_missing_openmvs_names_the_config_key_and_the_env_var(exported, monkeypatch):
    monkeypatch.delenv(mesh.ENV, raising=False)
    with pytest.raises(mesh.OpenMVSMissing) as e:
        mesh.run(exported)
    assert "[binaries] openmvs_dir" in str(e.value) and "TURNTABLE2MESH_OPENMVS" in str(e.value)
    found, text = mesh.doctor_check()
    assert not found and text.startswith("not found")


def test_doctor_shows_the_version(openmvs):
    found, text = mesh.doctor_check()
    assert found and text.startswith("v2.4.0")


def test_guard_refuses_low_ram_and_a_live_job(exported, openmvs, monkeypatch, tmp_path):
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 17.0)
    # no project: the highest peak measured for the stage
    with pytest.raises(mesh.ResourceBusy, match=r"predicted peak 52.1 GiB .*needs 57.3 GiB"):
        mesh.guard("mesh_refine")
    with pytest.raises(mesh.ResourceBusy, match=r"predicted peak 31.0 GiB.* 17.0 GiB free"):
        mesh.guard("mesh_texture")
    mesh.guard("mesh_import")  # 0.55 GiB needed: fine
    mesh.guard("mesh_densify", exported, mesh.params_for(exported))  # few views: 12.5 x 1.1
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 13.0)
    with pytest.raises(mesh.ResourceBusy, match=r"predicted peak 12.5 GiB.* 13.7 GiB free"):
        mesh.guard("mesh_densify", exported, mesh.params_for(exported))
    mesh.guard("mesh_densify", exported, mesh.params_for(exported, ram_margin=1.0))  # override
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 1000.0)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        rec = {"pid": other.pid, "pid_start_ticks": mesh.pid_start_ticks(other.pid),
               "stage": "mesh_texture", "project": "/elsewhere", "started": "now"}  # fmt: skip
        (tmp_path / "machine").mkdir(exist_ok=True)
        (tmp_path / "machine" / f"{other.pid}.mesh_texture.json").write_text(json.dumps(rec))
        with pytest.raises(mesh.ResourceBusy, match="another OpenMVS stage is running"):
            mesh.guard("mesh_import")
    finally:
        other.kill()
        other.wait()
    mesh.guard("mesh_import")  # the dead entry no longer blocks


def test_detached_job_waits_for_ram_then_runs(exported, openmvs, monkeypatch):
    """--detach: short of RAM, the stage waits (status "waiting for RAM"), then runs."""
    free = iter([1.0, 1.0] + [1000.0] * 1000)
    states = []
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: next(free))
    monkeypatch.setattr(mesh, "RAM_POLL_S", 0.01)

    def sleep(_s):
        states.extend(r["state"] for r in mesh.running_records(exported))

    monkeypatch.setattr(mesh.time, "sleep", sleep)
    res = mesh.run(exported, wait_for_ram=True)
    assert "waiting for RAM" in states
    assert res[-1].stage == "mesh_scale" and not list(mesh.running_dir(exported).glob("*.json"))


def test_detached_job_gives_up_after_the_wait(exported, openmvs, monkeypatch):
    """Still short of RAM when the wait runs out: the stage fails, its record says why."""
    import types

    clock = {"t": 0.0}

    def sleep(s):
        clock["t"] += 31 * 60  # each re-check moves the clock past half the 30-minute wait

    monkeypatch.setattr(mesh, "time", types.SimpleNamespace(monotonic=lambda: clock["t"],
                                                            sleep=sleep))  # fmt: skip
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 1.0)
    with pytest.raises(mesh.ResourceBusy, match=r"waited 30 m 0 s"):
        mesh.run(exported, wait_for_ram=True)
    recs = mesh.running_records(exported)
    assert recs[0]["state"] == "failed" and "waited 30 m 0 s" in recs[0]["error"]


def test_foreground_job_fails_at_once_when_short_of_ram(exported, openmvs, monkeypatch):
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 1.0)
    want = (
        r"mesh_densify: predicted peak 12.5 GiB \(\d+.0 views\), "
        r"needs 13.7 GiB free with the 10 % margin, 1.0 GiB free"
    )
    with pytest.raises(mesh.ResourceBusy, match=want):
        mesh.run(exported)  # import (0.55 GiB) runs; densify is refused at once, no waiting


def test_status_running_died_failed(exported, openmvs, tmp_path):
    d = mesh.running_dir(exported)
    d.mkdir(parents=True, exist_ok=True)  # earlier stages' records leave the folder
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    try:
        for stage, pid in (("mesh_densify", alive.pid), ("mesh_reconstruct", gone.pid)):
            rec = {"stage": stage, "unit": "nearest", "pid": pid, "status": "running",
                   "pid_start_ticks": mesh.pid_start_ticks(alive.pid) if pid == alive.pid else 1,
                   "started": "t", "log": "x"}  # fmt: skip
            (d / f"{stage}.nearest.json").write_text(json.dumps(rec))
        (d / "mesh_texture.nearest.json").write_text(json.dumps(
            {"stage": "mesh_texture", "unit": "nearest", "pid": 1, "status": "failed",
             "started": "t", "log": "x", "error": "boom"}))  # fmt: skip
        states = {r["stage"]: r["state"] for r in mesh.running_records(exported)}
        assert states == {"mesh_densify": "running", "mesh_reconstruct": "died",
                          "mesh_texture": "failed"}  # fmt: skip
    finally:
        alive.kill()
        alive.wait()


def test_killed_tool_takes_its_child_with_it(tmp_path):
    """A killed job leaves no OpenMVS process behind (PR_SET_PDEATHSIG)."""
    script = tmp_path / "job.py"
    out = tmp_path / "child.pid"
    src = str(mesh.Path(mesh.__file__).parents[2])
    script.write_text(
        "import subprocess, sys\n"
        f"sys.path.insert(0, {src!r})\n"
        "from turntable2mesh.stages.mesh import _die_with_parent\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
        " preexec_fn=_die_with_parent)\n"
        f"open({str(out)!r}, 'w').write(str(p.pid)); p.wait()\n"
    )
    job = subprocess.Popen([sys.executable, str(script)])
    for _ in range(100):
        if out.exists() and out.read_text():
            break
        time.sleep(0.05)
    child = int(out.read_text())
    os.kill(job.pid, signal.SIGKILL)
    job.wait()
    for _ in range(100):
        if mesh.pid_start_ticks(child) is None:
            break
        try:
            os.waitpid(child, os.WNOHANG)
        except ChildProcessError:
            pass
        time.sleep(0.05)
    st = mesh.Path(f"/proc/{child}/stat")
    assert not st.exists() or st.read_text().split(") ")[1][0] == "Z"


def test_densify_defaults_to_3600_px(exported, openmvs):  # noqa: F811
    assert mesh.MeshParams().max_resolution == 3600
    mesh.run(exported)
    args = (mesh.out_dir(exported, "nearest") / "args.DensifyPointCloud.txt").read_text()
    assert "--max-resolution 3600" in args


R2_VIEWS = [(9504, 6336)] * 213  # 60.2 MP each


def test_ram_figures_scale_with_input_size(monkeypatch):
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: R2_VIEWS)
    faces = {"n": None}
    monkeypatch.setattr(mesh, "ram_faces", lambda stage, project, p: faces["n"])
    proj, p = object(), mesh.MeshParams(refine_resolution_level=2)
    peak = lambda stage, q=p: mesh.predicted_peak(stage, proj, q)[0]  # noqa: E731
    mp = 213 * 9504 * 6336 / 1e6
    # faces unknown: the most measured (16.7 M refine, 12.0 M texture); the basis says so
    assert peak("mesh_refine") == pytest.approx(0.002383 * mp + 0.0962 * 16.7)
    assert "the most measured" in mesh.predicted_peak("mesh_refine", proj, p)[1]
    faces["n"] = 16.7  # R2: 32.6 GiB measured at level 2
    assert peak("mesh_refine") == pytest.approx(32.6, rel=0.05)
    assert peak("mesh_refine", p.model_copy(update={"refine_resolution_level": 1})) > 100
    l3, l4 = (p.model_copy(update={"refine_resolution_level": k}) for k in (3, 4))
    faces["n"] = 11.02  # RadeonHD3870: 25,609 MP, 20.9 GiB measured at level 3
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: [(9504, 6336)] * 425)
    assert peak("mesh_refine", l3) == pytest.approx(20.9, rel=0.08)
    assert peak("mesh_refine", l4) == peak("mesh_refine", l3)  # unmeasured: level 3's figures
    faces["n"] = 0.1  # a tiny mesh on a small set: level 3's floor
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: [(6000, 4000)] * 30)
    assert peak("mesh_refine", l3) == 4.0
    # texture: every view as loaded (capped at 4096) plus the faces; the wallet measured 31.0
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: [(9504, 6336)] * 583)
    faces["n"] = 1.327
    assert peak("mesh_texture") == pytest.approx(31.0, rel=0.1)
    assert peak("mesh_texture", p.model_copy(update={"texture_max_image_px": 0})) > 70
    # densify at 3600 px: the central fit; any other setting keeps the old highest ratio
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: R2_VIEWS)
    assert peak("mesh_densify") == pytest.approx(12.45 + 0.01505 * 213)
    assert peak("mesh_densify", p.model_copy(update={"max_resolution": 2560})) == 24.6
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: R2_VIEWS * 2)
    assert peak("mesh_densify", p.model_copy(update={"max_resolution": 2560})) == (
        pytest.approx(0.096 * 426)
    )
    monkeypatch.setattr(mesh, "ram_size", lambda stage, project, p: 23.6)
    assert peak("mesh_reconstruct") == pytest.approx(2.28 + 1.117 * 23.6)
    assert mesh.predicted_peak("mesh_reconstruct", proj, p)[1] == "23.6 M dense points"


def test_only_misses_since_the_fit_raise_the_rate(monkeypatch):
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: R2_VIEWS)
    monkeypatch.setattr(mesh, "ram_faces", lambda stage, project, p: 16.7)
    proj, p = object(), mesh.MeshParams(refine_resolution_level=2)
    before = mesh.predicted_peak("mesh_refine", proj, p)[0]
    log = mesh.cache_root() / mesh.RAM_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    fig = mesh._figures("mesh_refine", p)
    r = {"stage": "mesh_refine", "variant": "level 2", "fit": mesh.RAM_FIT, "figures": fig,
         "faces_m": 5.0, "fixed_gib": 0.0962 * 5.0}  # fmt: skip
    rows = [
        r | {"size": 10000, "peak_gib": 25.0},  # within the margin of its prediction (24.3)
        r | {"size": 100, "peak_gib": 90.0},  # too small to count
        r | {"variant": "level 1", "size": 10000, "peak_gib": 99.0},  # another variant
        {k: v for k, v in r.items() if k != "fit"} | {"size": 10000, "peak_gib": 90.0},
    ]  # old
    log.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
    assert mesh.predicted_peak("mesh_refine", proj, p)[0] == before
    with open(log, "a") as fh:  # a miss: 40 GiB where 24.3 x 1.1 was allowed for
        fh.write(json.dumps(r | {"size": 10000, "peak_gib": 40.0}) + "\n")
    k = (40.0 / 1.1 - 0.0962 * 5.0) / 10000
    assert mesh.predicted_peak("mesh_refine", proj, p)[0] == pytest.approx(
        k * 213 * 9504 * 6336 / 1e6 + 0.0962 * 16.7
    )


def test_finished_stages_record_their_peak(exported, openmvs):
    mesh.run(exported)
    rows = [json.loads(ln) for ln in (mesh.cache_root() / mesh.RAM_LOG).read_text().splitlines()]
    assert [r["stage"] for r in rows] == list(mesh.STAGES)
    refine = rows[3]
    assert refine["variant"] == "level 3" and refine["size"] > 0 and "peak_gib" in refine
    assert rows[2]["unit"] == "M dense points" and rows[2]["size"] > 0
    assert all(r["fit"] == mesh.RAM_FIT for r in rows) and rows[3]["faces_m"] > 0
    assert rows[4]["fixed_gib"] > 0  # texture: base, largest view and faces
    # the margin used and the prediction are in each stage's summary
    m = json.loads((exported.root / "manifests" / "mesh_refine.nearest.json").read_text())
    assert m["summary"]["ram_margin"] == 1.1 and m["summary"]["ram_predicted_gib"] > 0


def test_mesh_ram_margin_option_reaches_the_guard(exported, openmvs, monkeypatch):
    from typer.testing import CliRunner

    from turntable2mesh.cli import app

    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 13.0)  # densify needs 12.5 x margin
    r = CliRunner().invoke(app, ["mesh", str(exported.root)])
    assert r.exit_code != 0 and "13.7 GiB free with the 10 % margin" in r.output
    r = CliRunner().invoke(app, ["mesh", str(exported.root), "--ram-margin", "1.0"])
    assert r.exit_code == 0, r.output


def test_openmvs_own_logs_go_to_the_projects_logs_not_the_export_folder(tmp_path):
    """OpenMVS 2.4 writes <program>-<timestamp>.log into its working folder (the export folder);
    run_tool moves the new ones to 50_reports/logs/openmvs, on success and on failure, and
    leaves older ones alone."""
    import stat

    from turntable2mesh.stages import mesh as ME

    d, work, logs = tmp_path / "bin", tmp_path / "export", tmp_path / "reports" / "logs"
    for x in (d, work, logs):
        x.mkdir(parents=True)
    for tool, code in (("TextureMesh", 0), ("RefineMesh", 3)):
        f = d / tool
        f.write_text(f'#!/bin/sh\necho banner > "$PWD/{tool}-2612011200ABCD.log"\nexit {code}\n')
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    (work / "TextureMesh-old.log").write_text("from before")
    ME.run_tool(d, "TextureMesh", [], work, logs / "mesh.log")
    assert (logs / "openmvs" / "TextureMesh-2612011200ABCD.log").read_text() == "banner\n"
    assert sorted(x.name for x in work.iterdir()) == ["TextureMesh-old.log"]
    with pytest.raises(RuntimeError, match="RefineMesh failed"):
        ME.run_tool(d, "RefineMesh", [], work, logs / "mesh.log")
    assert (logs / "openmvs" / "RefineMesh-2612011200ABCD.log").exists()
    assert not list(work.glob("RefineMesh-*.log"))
