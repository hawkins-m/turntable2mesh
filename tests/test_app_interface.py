"""The app interface: --events JSON lines, status --json, SIGTERM
cancel, and `set`. Synthetic projects and a fake OpenMVS only."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_mesh import FAKE, exported, openmvs  # noqa: F401 (fixtures)
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import cancel, events, settings, tomledit
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, manifest_path, run_cached
from turntable2mesh.stages import ingest

SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(autouse=True)
def clean_interface_state():
    yield
    events.close()
    os.environ.pop(events.ENV, None)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def lines(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames = [ingest.Frame(stem=f"IMG_{i:04d}", kind="raw", lens_group="g", proxy_size=(300, 200),
                           focal_px=600.0,
                           exif=ingest.ExifInfo(camera="Cam X", lens="Lens 50", focal_mm=50.0))
              for i in range(3)]  # fmt: skip
    ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                           exposure_scale=1, exposure_stat=0, lens_groups={},
                           warning_counts={}, frames=frames)  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    return proj


# --- events ------------------------------------------------------------------------------


class P(ingest.IngestParams):
    pass


def test_run_cached_events_start_finish_cached_error(project, tmp_path):
    f = tmp_path / "ev.jsonl"
    events.configure(str(f))
    out = project.root / "o.txt"
    out.write_text("x")
    spec = CacheSpec("demo", 1, P(), {"i": "1"}, {}, unit="u1")
    run_cached(project, spec, lambda: UnitOutput([out]))
    run_cached(project, spec, lambda: UnitOutput([out]))

    def boom():
        raise RuntimeError("bad input")

    with pytest.raises(RuntimeError):
        run_cached(project, spec, boom, force=True)
    ev = lines(f)
    assert [(e["event"], e.get("status")) for e in ev] == [
        ("start", None), ("finish", "done"), ("finish", "cached"), ("start", None),
        ("error", None)]  # fmt: skip
    assert list(ev[0])[:6] == ["v", "t", "pid", "event", "stage", "unit"]
    assert all(e["v"] == 1 and e["stage"] == "demo" and e["unit"] == "u1" for e in ev)
    assert ev[-1]["kind"] == "RuntimeError" and ev[-1]["msg"] == "bad input"
    assert ev[1]["t"].endswith(("+00:00", "-08:00", "-07:00")) or "T" in ev[1]["t"]


def test_progress_is_throttled_but_the_last_one_always_comes(tmp_path):
    f = tmp_path / "ev.jsonl"
    events.configure(str(f))
    for i in range(50):
        events.progress("mask", None, i, 50, "ring")
    events.progress("mask", None, 50, 50, "done")
    ev = lines(f)
    assert 1 <= len(ev) <= 3 and ev[-1]["done"] == 50 and ev[-1]["msg"] == "done"


def test_cli_events_to_a_file_leave_stdout_unchanged(project, tmp_path):
    plain = run("status", project.root)
    f = tmp_path / "ev.jsonl"
    withev = run("--events", f, "status", project.root)
    assert plain.exit_code == withev.exit_code == 0
    assert plain.output == withev.output  # the human output doesn't change
    ev = lines(f)
    assert ev[0]["event"] == "command" and ev[0]["command"] == "status"
    assert not (tmp_path / "unused.jsonl").exists()


def test_cli_events_to_stdout_move_human_output_to_stderr(project):
    env = {**os.environ, "PYTHONPATH": SRC}
    env.pop(events.ENV, None)
    r = subprocess.run([sys.executable, "-m", "turntable2mesh.cli", "--events", "-", "version"],
                       capture_output=True, text=True, env=env, timeout=60)  # fmt: skip
    assert r.returncode == 0
    out = [json.loads(ln) for ln in r.stdout.splitlines()]  # stdout: events only
    assert out and out[0]["event"] == "command" and out[0]["command"] == "version"
    assert "0.0.1" in r.stderr


def test_command_errors_become_events(tmp_path, isolated_config):
    f = tmp_path / "ev.jsonl"
    r = run("--events", f, "set", tmp_path / "nope", "turntable.diameter", "19 cm")
    assert r.exit_code != 0
    err = [e for e in lines(f) if e["event"] == "error"]
    assert err and err[0]["kind"] == "command" and err[0]["exit_code"] == r.exit_code


# --- status --json -----------------------------------------------------------------------


def test_status_json(project):
    out = project.root / "o.txt"
    out.write_text("x")
    run_cached(project, CacheSpec("demo", 1, P(), {}, {}, unit="u"), lambda: UnitOutput([out]))
    (project.manifests_dir / "broken.json").write_text("{")
    r = run("status", project.root, "--json")
    assert r.exit_code == 0, r.output
    st = json.loads(r.output)
    assert st["format"] == 1 and st["project"] == "proj" and st["frames"] == 3
    assert st["grouping"] == {"state": "missing"}
    demo = next(u for u in st["units"] if u["stage"] == "demo")
    assert demo["unit"] == "u" and demo["state"] == "done" and demo["checked"] is False
    assert {"finished", "duration_s", "warnings"} <= set(demo)
    assert any(u["state"] == "unreadable" for u in st["units"])


def test_status_without_json_is_the_old_table(project):
    r = run("status", project.root)
    assert r.exit_code == 0 and not r.output.lstrip().startswith("{")
    assert r.output.splitlines()[0].startswith("ingest")


def _unit(project, stage, unit=None, inputs=None, name=None) -> str:
    """A finished synthetic unit with one output file; returns its output digest."""
    from turntable2mesh.core.stage import load_manifest

    out = project.root / f"{name or stage}.{unit}.out"
    out.write_text(f"{stage} {unit} {inputs}")
    run_cached(project, CacheSpec(stage, 1, P(), inputs or {}, {}, unit=unit),
               lambda: UnitOutput([out]))  # fmt: skip
    return load_manifest(project, stage, unit).output_digest


def _chain(project) -> None:
    """ingest -> solve -> validate -> export[colmap] -> export[fullres] -> mesh_* and splat."""
    ing = _unit(project, "ingest")
    sol = _unit(project, "solve", inputs={"ingest": ing})
    val = _unit(project, "validate", inputs={"solve": sol})
    col = _unit(project, "export", "colmap", {"solve": sol, "validate": val})
    full = _unit(project, "export", "fullres", {"colmap_export": col, "ingest": ing})
    _unit(project, "splat", "rgba", {"fullres": full})
    imp = _unit(project, "mesh_import", "nearest", {"fullres": full})
    den = _unit(project, "mesh_densify", "nearest", {"import": imp})
    rec = _unit(project, "mesh_reconstruct", "nearest", {"densify": den})
    _unit(project, "mesh_texture", "nearest", {"densify": den, "mesh": rec, "import": imp})


def _states(project, monkeypatch, checks):
    from turntable2mesh.core import status

    monkeypatch.setattr(status, "_key_checks", lambda proj, manifests: dict(checks))
    return status.unit_states(project)


def test_staleness_flows_downstream(project, monkeypatch):
    """A stale solve (e.g. after a focal override) makes validate, both exports, the splat and
    every mesh stage stale, each naming its upstream unit and where it starts; ingest stays done."""
    _chain(project)
    fresh = _states(project, monkeypatch, {("ingest", None): "done", ("solve", None): "done"})
    assert {s.state for s in fresh.values()} == {"done"}
    st = _states(project, monkeypatch, {("ingest", None): "done", ("solve", None): "stale"})
    assert st[("ingest", None)].state == "done"
    assert st[("solve", None)].state == "stale" and st[("solve", None)].root == ("solve", None)
    for k in [("validate", None), ("export", "colmap"), ("export", "fullres"), ("splat", "rgba"),
              ("mesh_import", "nearest"), ("mesh_densify", "nearest"),
              ("mesh_reconstruct", "nearest"), ("mesh_texture", "nearest")]:  # fmt: skip
        assert st[k].state == "stale" and st[k].root == ("solve", None), k
    assert st[("validate", None)].reason == "upstream solve is stale (inputs changed)"
    assert st[("mesh_import", "nearest")].reason == (
        "upstream export[fullres] is stale; starts at solve (inputs changed)"
    )
    # the JSON and the plain table say the same
    r = run("status", project.root, "--json")
    units = {(u["stage"], u["unit"]): u for u in json.loads(r.output)["units"]}
    assert units[("export", "fullres")]["state"] == "stale"
    assert units[("export", "fullres")]["reason"] == (
        "upstream export[colmap] is stale; starts at solve (inputs changed)"
    )
    assert units[("export", "fullres")]["stale_from"] == "solve"
    assert units[("ingest", None)]["state"] == "done" and "reason" not in units[("ingest", None)]
    from turntable2mesh.stages import mesh

    mesh.out_dir(project, "nearest").mkdir(parents=True)  # the table lists modes with a folder
    plain = run("status", project.root).output
    assert "mesh_texture[nearest]" in plain
    row = next(ln for ln in plain.splitlines() if ln.startswith("mesh_texture[nearest]"))
    assert row.split()[1] == "stale" and "starts at solve (inputs changed)" in row


def test_staleness_from_missing_rerun_or_running_upstream(project, monkeypatch):
    from turntable2mesh.core.stage import manifest_path
    from turntable2mesh.stages import mesh

    _chain(project)
    ok = {("ingest", None): "done", ("solve", None): "done"}
    # an upstream unit that is not done (manifest gone)
    manifest_path(project, "mesh_densify", "nearest").unlink()
    st = _states(project, monkeypatch, ok)
    rec = st[("mesh_reconstruct", "nearest")]
    assert rec.reason == "upstream mesh_densify[nearest] is not done"
    assert st[("mesh_texture", "nearest")].state == "stale"
    assert st[("mesh_import", "nearest")].state == "done"
    # an upstream unit re-run since (its output digest no longer what the unit recorded)
    _unit(project, "export", "fullres", {"x": "changed"})
    st = _states(project, monkeypatch, ok)
    assert st[("splat", "rgba")].reason == (
        "inputs changed: upstream export[fullres] was re-run since"
    )
    assert st[("mesh_import", "nearest")].state == "stale"
    # an upstream unit with a live running record
    _chain(project)
    rd = mesh.running_dir(project)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "mesh_densify.nearest.json").write_text(json.dumps(
        {"stage": "mesh_densify", "unit": "nearest", "pid": os.getpid(), "started": "now",
         "pid_start_ticks": mesh.pid_start_ticks(os.getpid()), "log": "x.log"}))  # fmt: skip
    st = _states(project, monkeypatch, ok)
    assert st[("mesh_densify", "nearest")].state == "done"  # the record is applied on top
    rec = st[("mesh_reconstruct", "nearest")]
    assert rec.reason == "upstream mesh_densify[nearest] is running"


def test_status_key_checks_on_a_fresh_chain_cost_little(project):
    """The real-key pass runs on every status; a project whose specs can't be built (no
    grouping, no tools) leaves units unchecked instead of failing."""
    from turntable2mesh.core import status

    _chain(project)
    t0 = time.monotonic()
    st = status.unit_states(project)
    assert time.monotonic() - t0 < 2.0
    assert len(st) == 10  # every unit has a state; which keys are checkable depends on the host
    assert all(s.state == "done" or s.reason for s in st.values())


def _solve_key(project, monkeypatch) -> str:
    from types import SimpleNamespace

    from turntable2mesh.stages import group, solve

    ring = group.Ring(id="A", frames=["IMG_0000", "IMG_0001"])
    monkeypatch.setattr(solve, "load_grouping", lambda p: SimpleNamespace(rings=[ring]))
    monkeypatch.setattr(solve, "upstream_digest", lambda *a: "d")
    return solve.cache_spec(Project.open(project.root), solve.SolveParams(), "4.1").key


def test_label_only_camera_override_keeps_the_solve_key(project, monkeypatch):
    from turntable2mesh.stages import solve

    assert solve.SOLVE_CAMERA_KEYS == ("focal_mm",)
    before = _solve_key(project, monkeypatch)
    r = run("set", project.root, "camera.model", "Other body")
    assert r.exit_code == 0 and "stale" not in r.output
    assert run("set", project.root, "camera.lens", "Other lens").exit_code == 0
    assert _solve_key(project, monkeypatch) == before
    assert solve._override_inputs(Project.open(project.root)) == {}


def test_focal_override_changes_the_solve_key(project, monkeypatch):
    before = _solve_key(project, monkeypatch)
    r = run("set", project.root, "camera.focal_mm", "70")
    assert r.exit_code == 0 and "now stale" in r.output
    after = _solve_key(project, monkeypatch)
    assert after != before
    assert run("set", project.root, "camera.lens", "Other lens").exit_code == 0
    assert _solve_key(project, monkeypatch) == after  # a label next to it changes nothing
    assert run("set", project.root, "camera.focal_mm", "--unset").exit_code == 0
    assert _solve_key(project, monkeypatch) == before


# --- cancel ------------------------------------------------------------------------------


def _sigterm_after(seconds: float) -> threading.Timer:
    t = threading.Timer(seconds, lambda: os.kill(os.getpid(), signal.SIGTERM))
    t.start()
    return t


def test_cancel_writes_no_manifest_keeps_outputs_and_can_rerun(project, tmp_path):
    f = tmp_path / "ev.jsonl"
    events.configure(str(f))
    cancel.install()
    out = project.root / "o.txt"
    out.write_text("first")
    spec = CacheSpec("slow", 1, P(), {}, {})
    run_cached(project, spec, lambda: UnitOutput([out]))

    def slow():
        for _ in range(200):
            time.sleep(0.02)
        out.write_text("second")
        return UnitOutput([out])

    _sigterm_after(0.3)
    with pytest.raises(cancel.Cancelled) as e:
        run_cached(project, spec, slow, force=True)
    assert e.value.code == 143
    assert not manifest_path(project, "slow").exists()  # no finished manifest
    assert out.read_text() == "first"  # the previous output is untouched
    ev = [x["event"] for x in lines(f)]
    assert ev[-2:] == ["cancelled", "cancelled"]  # the command's and the unit's
    cancel.install()
    assert run_cached(project, spec, lambda: UnitOutput([out])).status == "done"  # re-runs


def _sleeping_openmvs(d: Path) -> None:
    script = FAKE.format(py=sys.executable).split("\n", 1)
    wait = ("import os, sys, time\n"
            "if os.environ.get('T2M_FAKE_SLEEP') and sys.argv[0].endswith('DensifyPointCloud'):\n"
            "    time.sleep(120)\n")  # fmt: skip
    (d / "DensifyPointCloud").write_text(script[0] + "\n" + wait + script[1])


def test_cancelled_mesh_job_end_to_end(exported, openmvs, tmp_path):  # noqa: F811
    """A real process: SIGTERM by PID during densify -> exit 143, the running record says
    cancelled, no densify manifest, the previous dense.ply untouched; a re-run finishes."""
    from turntable2mesh.stages import mesh

    mesh.run(exported)  # first, complete build (fast fake)
    od = mesh.out_dir(exported, "nearest")
    before = (od / "dense.ply").read_bytes()
    _sleeping_openmvs(openmvs)
    home = tmp_path / "home"
    home.mkdir()
    f = tmp_path / "ev.jsonl"
    env = {**os.environ, "PYTHONPATH": SRC, "HOME": str(home), "T2M_FAKE_SLEEP": "1",
           mesh.ENV: str(openmvs)}  # fmt: skip
    env.pop(events.ENV, None)
    p = subprocess.Popen([sys.executable, "-m", "turntable2mesh.cli", "--events", str(f), "mesh",
                          str(exported.root), "--force"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)  # fmt: skip
    t0 = time.monotonic()
    while time.monotonic() - t0 < 60:
        if f.exists() and any(e["event"] == "start" and e["stage"] == "mesh_densify"
                              for e in lines(f)):  # fmt: skip
            break
        time.sleep(0.2)
    time.sleep(1.0)  # the fake DensifyPointCloud is sleeping
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 143, out
    assert not manifest_path(exported, "mesh_densify", "nearest").exists()
    assert (od / "dense.ply").read_bytes() == before
    rec = json.loads((mesh.running_dir(exported) / "mesh_densify.nearest.json").read_text())
    assert rec["status"] == "cancelled" and mesh.record_state(rec) == "cancelled"
    ev = lines(f)
    assert [e["event"] for e in ev if e["stage"] == "mesh_densify"][-2:] == ["start", "cancelled"]
    assert "Traceback" not in out
    res = mesh.run(Project.open(exported.root))  # re-run, no sleep (in-process: no env)
    assert [r.stage for r in res][1] == "mesh_densify" and res[1].status == "done"


# --- set ---------------------------------------------------------------------------------


def test_tomledit_keeps_comments_and_other_lines():
    text = ('# my project\n[project]\nname = "p"\n\n[turntable]\n'
            'diameter = "19 cm"  # ruler, 2026-11-17\n\n[params.mask]\nx = 1\n')  # fmt: skip
    out = tomledit.set_key(text, "turntable", "diameter", "190 mm")
    assert out == text.replace('"19 cm"', '"190 mm"')
    out2 = tomledit.set_key(out, "object", "dimensions", ["205 mm"])
    assert out2.startswith(out.rstrip("\n")) and tomllib.loads(out2)["object"]["dimensions"] == [
        "205 mm"]  # fmt: skip
    assert tomledit.set_key(out2, "object", "dimensions", None).count("dimensions") == 0
    out3 = tomledit.set_key(text, "params.mask", "y", 2)
    assert "x = 1\ny = 2\n" in out3 and "# my project" in out3


def test_set_validates_and_keeps_comments(project):
    toml = project.project_toml
    toml.write_text(toml.read_text() + '\n# owner note\n[turntable]\ndiameter = "19 cm"  # ruler\n')
    r = run("set", project.root, "turntable.diameter", "7.5 in")
    assert r.exit_code == 0, r.output
    t = toml.read_text()
    assert 'diameter = "7.5 in"  # ruler' in t and "# owner note" in t
    assert run("set", project.root, "turntable.diameter", "19").exit_code != 0  # no unit
    assert toml.read_text() == t  # a refused value never touches the file
    assert run("set", project.root, "object.dimensions", "205 mm", "112 mm").exit_code == 0
    assert run("set", project.root, "object.dimensions", "1 m", "2 m", "3 m", "4 m").exit_code != 0
    assert run("set", project.root, "no.such", "1").exit_code != 0
    assert run("set", project.root, "object.dimensions", "--unset").exit_code == 0
    assert "dimensions" not in toml.read_text()


def test_camera_override_keeps_exif_and_changes_the_solve(project):
    from turntable2mesh.stages import solve

    assert solve._override_inputs(project) == {}
    before = solve.lens_groups(project, ["IMG_0000", "IMG_0001"])[0].focal_px
    r = run("set", project.root, "camera.focal_mm", "70 mm", "--json")
    assert r.exit_code == 0, r.output
    w = json.loads(r.output)
    assert w["camera.focal_mm"] == 70.0
    assert w["camera.exif"] == {"model": "Cam X", "lens": "Lens 50", "focal_mm": 50.0}
    proj = Project.open(project.root)
    meta = tomllib.loads(proj.project_toml.read_text())
    assert meta["camera"]["focal_mm"] == 70.0 and meta["camera"]["exif"]["focal_mm"] == 50.0
    assert settings.camera_overrides(proj) == {"focal_mm": 70.0}
    assert "camera_overrides" in solve._override_inputs(proj)  # the solve key changes
    after = solve.lens_groups(proj, ["IMG_0000", "IMG_0001"])[0].focal_px
    assert after == pytest.approx(before * 70 / 50)
    # a second override keeps the recorded originals
    assert run("set", project.root, "camera.lens", "Other lens").exit_code == 0
    meta2 = tomllib.loads(proj.project_toml.read_text())
    assert meta2["camera"]["exif"] == meta["camera"]["exif"]
    assert run("set", project.root, "camera.focal_mm", "-5").exit_code != 0


def test_set_lists_settings(project):
    r = run("set", project.root, "--json")
    assert r.exit_code == 0
    cur = json.loads(r.output)
    assert set(settings.SETTINGS) <= set(cur) and cur["turntable.diameter"] is None


# --- durations, confirmed grouping ---------------------------------------------------------


@pytest.mark.parametrize(
    ("sec", "text"),
    [(0, "0 s"), (0.4, "0 s"), (42, "42 s"), (59.4, "59 s"), (59.6, "1 m 0 s"), (60, "1 m 0 s"),
     (144, "2 m 24 s"), (3599, "59 m 59 s"), (3600, "1 h 0 m"), (4260, "1 h 11 m"),
     (4289, "1 h 11 m"), (90061, "25 h 1 m"), (None, ""), (-1, ""), (float("nan"), "")],
)  # fmt: skip
def test_fmt_duration(sec, text):
    from turntable2mesh.core.durations import fmt_duration

    assert fmt_duration(sec) == text


def test_report_line_uses_the_duration_formatter(capsys):
    from turntable2mesh.cli import _report
    from turntable2mesh.core.stage import StageResult

    _report(StageResult(stage="mesh_densify", unit="nearest", status="done", key="k",
                        output_digest="d", duration_s=1967.98))  # fmt: skip
    out = capsys.readouterr().out
    assert "done in 32 m 48 s" in out and "1968" not in out


def test_confirmed_group_with_only_rule_changes_reads_done(project, monkeypatch):
    """A group whose key changed only with the grouping code / rules, grouping.toml confirmed and
    inputs + outputs unchanged: done, "confirmed, rules changed"; not stale, nothing downstream."""
    from types import SimpleNamespace

    from turntable2mesh.core import status
    from turntable2mesh.stages import group

    ing = _unit(project, "ingest")
    _unit(project, "group", inputs={"ingest": ing})
    _unit(project, "mask", "A", {"ring": "r"})
    checks = {("group", None): "stale"}
    monkeypatch.setattr(status, "_key_checks", lambda proj, manifests: dict(checks))
    spec_inputs = {"ingest": ing}
    monkeypatch.setattr(group, "cache_spec",
                        lambda proj, p: SimpleNamespace(inputs=dict(spec_inputs)))  # fmt: skip
    monkeypatch.setattr(group, "params_for", lambda proj: None)
    confirmed, unassigned = [True], []
    monkeypatch.setattr(group, "load_grouping",
                        lambda proj: SimpleNamespace(confirmed=confirmed[0], rings=[],
                                                     unassigned=unassigned))  # fmt: skip
    st = status.unit_states(project)[("group", None)]
    assert st.state == "done" and st.note == "confirmed, rules changed"
    r = json.loads(run("status", project.root, "--json").output)
    gu = next(u for u in r["units"] if u["stage"] == "group")
    assert gu["state"] == "done" and gu["note"] == "confirmed, rules changed"
    confirmed[0] = False  # not confirmed: stale as before
    assert status.unit_states(project)[("group", None)].state == "stale"
    confirmed[0] = True
    # an input changed too (an ingest re-run): the confirmed rings stay, so done (owner, 18:32)
    spec_inputs["backdrop"] = "new"
    st = status.unit_states(project)[("group", None)]
    assert st.state == "done" and st.note.startswith("confirmed; its inputs changed")
    unassigned.append("IMG_0099")  # a photo the rings don't account for: the rings changed
    assert status.unit_states(project)[("group", None)].state == "stale"


def test_aids_after_an_ingest_rerun_reads_done_under_confirmed_rings(project, monkeypatch):
    """The Radeon after the bright-ring ingest re-run: aids read "stale: inputs changed" though
    the grouping was confirmed and unchanged (owner, 18:32). Without a marker layout the aids
    results only feed the grouping proposal: done, with a note; geometry follows it."""
    from types import SimpleNamespace

    from turntable2mesh.core import status
    from turntable2mesh.stages import group

    ing = _unit(project, "ingest")
    aid = _unit(project, "aids", inputs={"ingest": ing})
    _unit(project, "geometry", "A", {"aids": aid})
    _unit(project, "ingest", inputs={"photos": "decoded again"})  # re-run: new output digest
    from turntable2mesh.core.stage import load_manifest

    assert load_manifest(project, "aids").inputs["ingest"] != (
        load_manifest(project, "ingest").output_digest
    )
    monkeypatch.setattr(status, "_key_checks", lambda proj, manifests: {})
    grouping = SimpleNamespace(confirmed=True, rings=[], unassigned=[])
    monkeypatch.setattr(group, "load_grouping", lambda proj: grouping)
    layout = [False]
    monkeypatch.setattr(status, "_marker_layout", lambda proj: layout[0])
    st = status.unit_states(project)
    assert st[("aids", None)].state == "done" and "no marker layout" in st[("aids", None)].note
    assert st[("geometry", "A")].state == "done"
    layout[0] = True  # markers feed the geometry fits: stale as before
    st = status.unit_states(project)
    assert st[("aids", None)].state == "stale" and st[("geometry", "A")].state == "stale"
    layout[0], grouping.confirmed = False, False  # not confirmed: stale
    assert status.unit_states(project)[("aids", None)].state == "stale"


# --- reason kinds: inputs / code / upstream ------------------------------------------------


class P2(ingest.IngestParams):
    extra: int = 7


def _built(project, spec):
    from turntable2mesh.core.stage import load_manifest

    out = project.root / f"{spec.stage}.out"
    out.write_text("x")
    run_cached(project, spec, lambda: UnitOutput([out]))
    return load_manifest(project, spec.stage, spec.unit)


def test_classify_code_vs_inputs(project):
    from turntable2mesh.core.status import classify

    m = _built(project, CacheSpec("demo", 1, P(), {"up": "a"}, {"tool": "1"}))
    may = "built with older code, output may change"
    kind, eff, why = classify(project, m, CacheSpec("demo", 2, P(), {"up": "a"}, {"tool": "1"}))
    assert (kind, eff) == ("code", "may")  # an undeclared bump may change output
    assert why == f"{may}: stage version 1 → 2 (v2 effect not declared)"
    kind, eff, why = classify(project, m, CacheSpec("demo", 1, P(), {"up": "a"}, {"tool": "2"}))
    assert (kind, eff, why) == ("code", "may", f"{may}: tool versions: tool")
    kind, eff, why = classify(project, m, CacheSpec("demo", 1, P2(), {"up": "a"}, {"tool": "1"}))
    assert (kind, eff, why) == ("code", "may", f"{may}: new settings at their defaults: extra")
    spec = CacheSpec("demo", 1, P2(extra=9), {"up": "a"}, {"tool": "1"})
    assert classify(project, m, spec) == ("inputs", "", "settings changed: extra")
    spec = CacheSpec("demo", 2, P(), {"up": "b"}, {"tool": "1"})
    assert classify(project, m, spec) == ("inputs", "", "inputs changed: up")
    (project.root / "demo.out").write_text("edited")
    spec = CacheSpec("demo", 2, P(), {"up": "a"}, {"tool": "1"})
    assert classify(project, m, spec) == ("inputs", "", "its output files changed on disk")


def test_reason_kinds_in_status_and_note(project, monkeypatch):
    """A fullres export built with older code reads "older code" and nothing downstream is
    stale because of it; a declared code fix reads stale with kind "code", and downstream units
    are "upstream" with where it starts and that kind, in JSON and in the plain table."""
    _chain(project)
    older = ("stale", "code", "none", "built with older code, no output change expected: v1 → 3")
    checks = {("ingest", None): "done", ("solve", None): "done", ("export", "fullres"): older}
    st = _states(project, monkeypatch, checks)
    f = st[("export", "fullres")]
    assert (f.state, f.kind, f.effect) == ("older code", "code", "none")
    assert st[("mesh_import", "nearest")].state == "done"
    assert st[("splat", "rgba")].state == "done"
    units = {(u["stage"], u["unit"]): u for u in
             json.loads(run("status", project.root, "--json").output)["units"]}  # fmt: skip
    assert units[("export", "fullres")]["state"] == "older code"
    assert units[("export", "fullres")]["reason_kind"] == "code"
    assert units[("export", "fullres")]["code_effect"] == "none"
    assert units[("splat", "rgba")]["state"] == "done"
    fix = ("stale", "code", "fix", "code fix, re-runs: v3 → 4 (v4 fixes: gains dropped)")
    checks[("export", "fullres")] = fix
    st = _states(project, monkeypatch, checks)
    f = st[("export", "fullres")]
    assert (f.state, f.kind, f.root_kind) == ("stale", "code", "code")
    imp = st[("mesh_import", "nearest")]
    assert (imp.kind, imp.root, imp.root_kind) == ("upstream", ("export", "fullres"), "code")
    assert imp.reason == "upstream export[fullres] is stale (code fix)"
    assert imp.root_effect == "fix" and f.effect == "fix"
    tex = st[("mesh_texture", "nearest")]
    assert tex.reason == ("upstream mesh_densify[nearest] is stale; starts at export[fullres] "
                          "(code fix)")  # fmt: skip
    assert st[("export", "colmap")].state == "done"
    units = {(u["stage"], u["unit"]): u for u in
             json.loads(run("status", project.root, "--json").output)["units"]}  # fmt: skip
    assert units[("export", "fullres")]["reason_kind"] == "code"
    assert units[("splat", "rgba")]["reason_kind"] == "upstream"
    assert units[("splat", "rgba")]["stale_from"] == "export[fullres]"
    assert units[("splat", "rgba")]["stale_from_kind"] == "code"
    assert units[("splat", "rgba")]["stale_from_effect"] == "fix"
    assert units[("export", "fullres")]["code_effect"] == "fix"
    # inputs at the root
    checks[("export", "fullres")] = ("stale", "inputs", "inputs changed: colmap_export")
    st = _states(project, monkeypatch, checks)
    assert st[("mesh_import", "nearest")].root_kind == "inputs"
    assert st[("mesh_import", "nearest")].reason.endswith("(inputs changed)")
    # a unit whose upstream was re-run since (no key check): inputs, at itself
    checks.pop(("export", "fullres"))
    _unit(project, "export", "fullres", {"x": "changed"})
    s = _states(project, monkeypatch, checks)[("splat", "rgba")]
    assert (s.kind, s.root) == ("inputs", ("splat", "rgba"))
    assert s.reason == "inputs changed: upstream export[fullres] was re-run since"


def test_set_stage_settings_like_run_set(project):
    """params.<section>.<key>: validated by the same models as run --set, stored in
    [params.<section>] with the file's comments kept, removable with --unset."""
    before = project.project_toml.read_text()
    r = run("set", project.root, "params.mesh.refine", "false")
    assert r.exit_code == 0, r.output
    text = project.project_toml.read_text()
    assert "[params.mesh]" in text and "refine = false" in text
    assert all(ln in text for ln in before.splitlines() if ln.startswith("#"))
    r = run("set", project.root, "params.mesh.reduced_for_ram", "refine off: level 2 needs 73 GiB")
    assert r.exit_code == 0, r.output
    from turntable2mesh.stages.mesh import params_for

    p = params_for(Project.open(project.root))
    assert p.refine is False and p.reduced_for_ram.startswith("refine off")
    assert run("set", project.root, "params.mesh.refine_resolution_level", "two").exit_code != 0
    assert run("set", project.root, "params.mesh.no_such_key", "1").exit_code != 0
    assert run("set", project.root, "params.nothing.refine", "1").exit_code != 0
    r = run("set", project.root)
    assert "params.mesh.refine" in r.output
    assert run("set", project.root, "params.mesh.refine", "--unset").exit_code == 0
    assert params_for(Project.open(project.root)).refine is True


def test_a_mesh_reduced_for_ram_says_so_in_its_summary(project):
    from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
    from turntable2mesh.stages import mesh

    out = project.root / "60_exports" / "mesh-openmvs" / "nearest"
    out.mkdir(parents=True)
    (out / "textured.obj").write_text("o x\n")

    def body():
        return UnitOutput([out / "textured.obj"], summary={
            "mesh_file": "60_exports/mesh-openmvs/nearest/textured.obj",
            "reduced_for_ram": "refine off: level 2 needs 73 GiB free"})  # fmt: skip

    p = mesh.MeshParams()
    run_cached(project, CacheSpec("mesh_texture", 1, p, {}, {}, unit="nearest"), body)
    s = mesh.summary_for(project, "nearest")
    assert s["reduced_for_ram"] == "refine off: level 2 needs 73 GiB free"
    assert "reduced_for_ram" not in mesh._key_params(
        mesh.MeshParams(reduced_for_ram="x"), "mesh_texture"
    )  # a label, in no key


def test_status_rechecks_validates_key(project, monkeypatch):
    """A turn = "part" mark changes only validate's key: status shows validate stale (and what
    follows it), not done (owner, 18:32: confirm only validate onward re-runs)."""
    from turntable2mesh.core import status
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import validate

    ing = _unit(project, "ingest")
    sol = _unit(project, "solve", inputs={"ingest": ing})
    val = _unit(project, "validate", inputs={"solve": sol})
    _unit(project, "export", "colmap", {"solve": sol, "validate": val})
    m = load_manifest(project, "validate")
    spec = CacheSpec("validate", 1, P(), dict(m.inputs), {})
    monkeypatch.setattr(validate, "cache_spec", lambda proj, p: spec)
    monkeypatch.setattr(validate, "params_for", lambda proj: None)
    assert status.unit_states(project)[("validate", None)].state == "done"
    spec.inputs["turn"] = "H_mid"
    st = status.unit_states(project)
    assert st[("validate", None)].state == "stale" and st[("validate", None)].checked
    assert st[("export", "colmap")].state == "stale" and st[("solve", None)].state == "done"
