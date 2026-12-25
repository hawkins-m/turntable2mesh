"""T1: targets and presets. Settings resolve repo defaults < preset < project.toml < --set, each
value recording its layer; `run` without the new options behaves exactly as before (COLMAP export
only, same console output); the example preset is neutral. Synthetic; the stages are fakes."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import targets as T
from turntable2mesh.core.stage import StageResult

REPO = Path(__file__).resolve().parents[1]


def _preset(text: str, name: str = "p") -> T.Preset:
    return T.parse_preset(name, text)


def test_precedence_default_preset_project_command_line():
    pr = _preset('targets = ["photocatch"]\n[settings.photocatch]\nfmt = "jpeg"\nquality = 90\n'
                 "black_floor = 5\n")  # fmt: skip
    project = {"photocatch": {"quality": 80, "black_floor": 4}}
    res = T.resolve(project, None, pr, {"photocatch": {"black_floor": 6}})
    s = res.settings["photocatch"]
    assert res.targets == ["photocatch"] and res.targets_from == "preset" and res.preset == "p"
    assert s["fmt"] == {"value": "jpeg", "from": "preset"}  # preset over the default (png)
    assert s["quality"] == {"value": 80, "from": "project"}  # project over the preset
    assert s["black_floor"] == {"value": 6, "from": "command line"}  # command line over all
    res = T.resolve({}, ["photocatch"], None, {})
    assert res.settings["photocatch"]["fmt"] == {"value": "png", "from": "default"}
    assert res.targets_from == "command line"
    # --targets overrides the preset's list
    assert T.resolve({}, ["colmap"], pr, {}).targets == ["colmap"]
    lines = T.resolve(project, None, pr, {}).describe()
    assert lines[0] == "targets: photocatch (from preset p)"
    assert "fmt='jpeg' (preset)" in lines[1] and "quality=80 (project)" in lines[1]


def test_no_options_means_the_colmap_export_only():
    res = T.resolve({"photocatch": {"fmt": "jpeg"}}, None, None, {})
    assert res.targets == ["colmap"] and res.targets_from == "default"
    assert res.settings == {"colmap": {}}
    assert "photocatch" not in res.targets  # never a default target


def test_bad_names_and_values_are_refused_with_the_valid_ones():
    with pytest.raises(T.TargetError, match="unknown target 'meshy'.*colmap, mesh"):
        T.resolve({}, ["meshy"], None, {})
    with pytest.raises(T.TargetError, match="postshot is listed but not built"):
        T.resolve({}, ["postshot"], None, {})
    with pytest.raises(T.TargetError, match="unknown setting.*'colour'.*fmt"):
        T.resolve({}, ["photocatch"], None, {"photocatch": {"colour": 1}})
    with pytest.raises(T.TargetError, match="not one of this run's targets"):
        T.resolve({}, ["colmap"], None, {"photocatch": {"fmt": "png"}})
    with pytest.raises(T.TargetError, match="photocatch"):
        T.resolve({}, ["photocatch"], None, {"photocatch": {"fmt": "tiff"}})
    with pytest.raises(T.TargetError, match="unknown keys"):
        _preset("targets = []\nsteps = 3\n")
    with pytest.raises(T.TargetError, match="target.key=value"):
        T.parse_sets(["fmt=png"])
    assert T.parse_sets(["photocatch.fmt=jpeg", "photocatch.quality=90", "mesh.refine=true"]) == {
        "photocatch": {"fmt": "jpeg", "quality": 90}, "mesh": {"refine": True}}  # fmt: skip


def test_presets_load_from_the_user_config_folder(isolated_config):
    d = T.presets_dir()
    assert d == isolated_config.parent / "presets"
    assert T.list_presets() == []
    with pytest.raises(T.TargetError, match="no preset 'a'"):
        T.load_preset("a")
    with pytest.raises(T.TargetError, match="plain name"):
        T.load_preset("../a")
    d.mkdir()
    (d / "a.toml").write_text('description = "x"\ntargets = ["colmap", "splat"]\n')
    p = T.load_preset("a")
    assert p.targets == ["colmap", "splat"] and p.path == d / "a.toml"
    assert T.list_presets() == ["a"]
    r = CliRunner().invoke(app, ["presets"])
    assert r.exit_code == 0 and "a: colmap, splat  x" in r.output and "photocatch:" in r.output


def test_apply_is_in_memory_and_never_saved(tmp_path, isolated_config):
    from turntable2mesh.core.project import Project
    from turntable2mesh.exporters import photocatch

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    before = proj.root.joinpath("project.toml").read_text()
    res = T.resolve(proj.project_params(), ["photocatch"], None, {"photocatch": {"fmt": "jpeg"}})
    T.apply(proj, res)
    assert photocatch.params_for(proj).fmt == "jpeg"  # the stage reads the resolved value
    proj.set_turntable_diameter("19 cm")  # something else saves project.toml meanwhile
    assert "jpeg" not in proj.root.joinpath("project.toml").read_text()
    assert "photocatch" not in proj.root.joinpath("project.toml").read_text()
    assert before != proj.root.joinpath("project.toml").read_text()  # the diameter was saved
    path = T.record_run(proj, res)
    rec = __import__("json").loads(path.read_text())
    assert rec["settings"]["photocatch"]["fmt"] == {"value": "jpeg", "from": "command line"}
    assert path.parent == proj.reports_dir / "logs"


def test_example_preset_is_neutral():
    f = REPO / "examples" / "presets" / "colmap-and-mesh.toml"
    p = T.parse_preset(f.stem, f.read_text(), f)
    res = T.resolve({}, None, p, {})
    assert res.targets == ["colmap", "mesh"]
    text = f.read_text()
    assert "/home" not in text and "~/scans" not in text  # no paths of anyone's


# --- the run command, with fake stages -----------------------------------------------------------


def _result(stage, unit=None, summary=None):
    return StageResult(stage=stage, unit=unit, status="cached", key="k", output_digest="d",
                       warnings=[], summary=summary or {})  # fmt: skip


@pytest.fixture
def fake_run(tmp_path, isolated_config, monkeypatch):
    """`run` on an empty project with every stage replaced by a fake that logs its call."""
    from turntable2mesh import cli
    from turntable2mesh.core import prompts
    from turntable2mesh.core.project import Project
    from turntable2mesh.exporters import colmap, fullres, photocatch
    from turntable2mesh.qa import mask_changes
    from turntable2mesh.stages import audit, autofix, flags, group, mask, solve, validate

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    calls: list = []
    g = type("G", (), {"confirmed": True, "rings": [type("R", (), {"id": "A"})()]})()
    monkeypatch.setattr(group, "load_grouping", lambda p, *a: g)
    monkeypatch.setattr(prompts, "missing", lambda p, rings: [])
    monkeypatch.setattr(cli, "_gpu", lambda p, gpu: 0)
    monkeypatch.setattr(mask_changes, "snapshot", lambda p, rings: None)
    monkeypatch.setattr(mask_changes, "report", lambda p, rings, ml: {})
    monkeypatch.setattr(mask_changes, "describe", lambda mc: "none")
    monkeypatch.setattr(mask, "frame_index", lambda p: {})
    monkeypatch.setattr(mask, "run", lambda p, gpu, force=False: calls.append("mask") or [
        _result("mask", "A", {"flag_a": 0, "flag_b": 0})])  # fmt: skip
    for mod, name in ((solve, "solve"), (audit, "audit"), (colmap, "export"), (flags, "flags")):
        monkeypatch.setattr(mod, "run", lambda p, force=False, n=name: calls.append(n)
                            or _result(n))  # fmt: skip
    monkeypatch.setattr(validate, "run", lambda p, force=False: calls.append("validate")
                        or _result("validate", None, {"gate": {"pass": True}}))  # fmt: skip
    monkeypatch.setattr(autofix, "run", lambda p, gpu, force=False: calls.append("autofix")
                        or _result("autofix"))  # fmt: skip
    monkeypatch.setattr(fullres, "run", lambda p, force=False: calls.append("fullres")
                        or _result("export", "fullres"))  # fmt: skip

    def fake_pc(p, params=None, force=False, workers=None):
        calls.append(("photocatch", photocatch.params_for(p).model_dump()))
        return _result("export", "photocatch")

    monkeypatch.setattr(photocatch, "run_project", fake_pc)
    return proj, calls


def test_run_without_the_new_options_is_unchanged(fake_run):
    proj, calls = fake_run
    r = CliRunner().invoke(app, ["run", str(proj.root)])
    assert r.exit_code == 0, r.output
    # today's order, the COLMAP export last, nothing else
    assert [c for c in calls if c != "validate"] == ["mask", "solve", "audit", "autofix",
                                                     "export"]  # fmt: skip
    assert "targets" not in r.output.lower()  # no new console lines
    lines = [ln for ln in r.output.splitlines() if not ln.startswith("wall clock")]
    assert lines[0].startswith("turntable diameter:") and lines[-2:] == ["mask changes: none",
                                                                       "gate passed"]  # fmt: skip
    # the same as asking for the COLMAP export explicitly, minus the one line that says so
    calls.clear()
    r2 = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "colmap"])
    lines2 = [ln for ln in r2.output.splitlines() if not ln.startswith("wall clock")]
    assert lines2 == [lines[0], "targets: colmap (from command line)", *lines[1:]]
    assert "wall clock: mask" in r.output and "photocatch" not in r.output
    recs = [f.read_text() for f in (proj.reports_dir / "logs").glob("run-targets-*.json")]
    assert len(recs) == 2  # one per run, recorded all the same
    assert sum('"targets_from": "default"' in r for r in recs) == 1


def test_run_with_targets_preset_and_set(fake_run, isolated_config):
    proj, calls = fake_run
    d = isolated_config.parent / "presets"
    d.mkdir()
    (d / "pc.toml").write_text('targets = ["colmap", "photocatch"]\n[settings.photocatch]\n'
                               "quality = 90\n")  # fmt: skip
    (proj.root / "project.toml").write_text(
        (proj.root / "project.toml").read_text() + "\n[params.photocatch]\nquality = 85\n"
    )
    r = CliRunner().invoke(app, ["run", str(proj.root), "--preset", "pc", "--set",
                                 "photocatch.fmt=jpeg"])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "targets: colmap, photocatch (from preset pc)" in r.output
    assert "fmt='jpeg' (command line)" in r.output and "quality=85 (project)" in r.output
    order = [c if isinstance(c, str) else c[0] for c in calls if c != "validate"]
    assert order == ["mask", "solve", "audit", "autofix", "export", "fullres", "flags",
                     "photocatch"]  # fmt: skip
    pc = next(c for c in calls if isinstance(c, tuple))[1]
    assert pc["fmt"] == "jpeg" and pc["quality"] == 85
    assert "quality = 85" in (proj.root / "project.toml").read_text()  # project.toml untouched
    assert "jpeg" not in (proj.root / "project.toml").read_text()
    # targets without colmap: no COLMAP export; an unknown target refused before any stage
    calls.clear()
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "photocatch"])
    assert r.exit_code == 0 and "export" not in calls
    calls.clear()
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "colmap,nope"])
    assert r.exit_code == 1 and "unknown target 'nope'" in r.output and calls == []


def test_targets_skipped_when_the_gate_fails(fake_run, monkeypatch):
    from turntable2mesh.stages import validate

    proj, calls = fake_run
    monkeypatch.setattr(validate, "run", lambda p, force=False:
                        _result("validate", None, {"gate": {"pass": False}}))  # fmt: skip
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "colmap,photocatch"])
    assert r.exit_code == 2 and "targets skipped (the gate failed): photocatch" in r.output
    assert "export" in calls and "fullres" not in calls


# --- the finished asset as a target --------------------------------------------------------------


def test_finish_target_resolves_and_brings_the_mesh_first():
    from turntable2mesh.stages.finish import FinishParams

    assert T.settings_model("finish") is FinishParams and T.TARGETS["finish"].section == "finish"
    res = T.resolve({"finish": {"normal_map": False}}, ["colmap", "finish"], None,
                    {"finish": {"watertight": True, "texture_level": 2}})  # fmt: skip
    assert res.targets == ["colmap", "mesh", "finish"]  # the mesh is made first anyway
    s = res.settings["finish"]
    assert s["watertight"] == {"value": True, "from": "command line"}
    assert s["texture_level"] == {"value": 2, "from": "command line"}
    assert s["normal_map"] == {"value": False, "from": "project"}
    assert T.resolve({}, ["finish", "mesh"], None, {}).targets == ["mesh", "finish"]
    assert T.resolve({}, ["finish"], None, {"mesh": {"refine": True}}).targets == ["mesh", "finish"]
    with pytest.raises(T.TargetError, match="finish"):
        T.resolve({}, ["finish"], None, {"finish": {"texture_level": "fine"}})
    with pytest.raises(T.TargetError, match="unknown setting"):
        T.resolve({}, ["finish"], None, {"finish": {"level": 2}})


@pytest.fixture
def fake_finish(fake_run, monkeypatch):
    """fake_run plus a mesh and a finish stage that record their calls (finish: its params)."""
    import json

    import turntable2mesh.finish as extra
    from turntable2mesh.stages import finish, mesh

    monkeypatch.setattr(extra, "missing_libs", lambda: [])  # the same with or without the extra
    proj, calls = fake_run
    monkeypatch.setattr(mesh, "run", lambda p, params, force=False, **kw: calls.append("mesh")
                        or [])  # fmt: skip

    def fake_fin(p, params=None, mode=None, force=False, logfile=None):
        calls.append(("finish", params, mode, force))
        return [_result("finish_bake", "nearest")]

    od = proj.root / "60_exports" / "finish" / "nearest"
    od.mkdir(parents=True)
    (od / "summary.json").write_text(json.dumps({"files": {"mesh": {"file": "x/asset.obj"}}}))
    monkeypatch.setattr(finish, "run", fake_fin)
    monkeypatch.setattr(finish, "summary_text", lambda s: ["summary line"])
    return proj, calls


def test_run_finish_target_makes_the_same_call_as_the_finish_command(fake_finish):
    proj, calls = fake_finish
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "colmap,finish",
                                 "--set", "finish.watertight=true",
                                 "--set", "finish.texture_level=2",
                                 "--set", "finish.ram_target_gib=40"])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "targets: colmap, mesh, finish (from command line)" in r.output
    order = [c if isinstance(c, str) else c[0] for c in calls if c != "validate"]
    assert order == ["mask", "solve", "audit", "autofix", "export", "fullres", "flags", "mesh",
                     "finish"]  # fmt: skip
    assert "summary line" in r.output and f"asset: {proj.root / 'x/asset.obj'}" in r.output
    _, run_p, run_mode, run_force = next(c for c in calls if isinstance(c, tuple))
    calls.clear()
    r = CliRunner().invoke(app, ["finish", str(proj.root), "--level", "2", "--watertight",
                                 "--ram-target", "40"])  # fmt: skip
    assert r.exit_code == 0, r.output
    ((_, cmd_p, cmd_mode, cmd_force),) = calls
    assert run_p == cmd_p and (run_mode, run_force) == (cmd_mode, cmd_force) == (None, False)
    assert run_p.watertight and run_p.texture_level == 2 and run_p.ram_target_gib == 40
    # the same through project.toml [params.finish]
    (proj.root / "project.toml").write_text((proj.root / "project.toml").read_text()
                                            + "\n[params.finish]\ntexture_level = 3\n")  # fmt: skip
    calls.clear()
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "finish"])
    assert r.exit_code == 0, r.output
    assert next(c for c in calls if isinstance(c, tuple))[1].texture_level == 3


def test_run_finish_target_failure_is_reported(fake_finish, monkeypatch):
    from turntable2mesh.stages import finish

    proj, calls = fake_finish

    def boom(*a, **kw):
        raise ImportError("the finish extra is not installed")

    monkeypatch.setattr(finish, "run", boom)
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "finish"])
    assert r.exit_code == 1 and "the finish extra is not installed" in r.output


def test_run_without_the_finish_extra_stops_before_any_stage(fake_finish, monkeypatch):
    import turntable2mesh.finish as extra
    from turntable2mesh.app import outcome

    proj, calls = fake_finish
    monkeypatch.setattr(extra, "missing_libs", lambda: ["open3d", "xatlas"])
    r = CliRunner().invoke(app, ["run", str(proj.root), "--targets", "colmap,finish"])
    assert r.exit_code == 1 and calls == []
    assert "open3d, xatlas not installed" in r.output and "uv sync --extra finish" in r.output
    said = r.output.strip().splitlines()[-1]
    b = outcome.explain(None, ["run"], "", outcome.FAILED, 1, [said], None)
    assert b.fix == outcome.SETUP  # the window sends the user to Check setup, which lists it
    # a run without the finished asset doesn't need the extra
    assert CliRunner().invoke(app, ["run", str(proj.root), "--targets", "mesh"]).exit_code == 0
