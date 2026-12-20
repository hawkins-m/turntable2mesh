"""Code-only staleness: declared bump effects, the
wording, "built with older code" left alone by Process whatever the effect, and declared fixes
re-run."""

from __future__ import annotations

import os

import pytest
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import effects
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CODE_CHANGES_ENV,
    CacheSpec,
    UnitOutput,
    default_code_changes,
    load_manifest,
    needs_run,
    run_cached,
    set_code_changes,
)
from turntable2mesh.stages.ingest import IngestParams

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # before pytest-qt makes the QApplication


class P(IngestParams):
    pass


@pytest.fixture
def project(tmp_path, isolated_config, monkeypatch) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    monkeypatch.setitem(effects.CONDITIONS, "has_cuts", (lambda p: CUTS[0], "per-frame cuts"))
    return proj


CUTS = [False]


@pytest.fixture(autouse=True)
def no_cuts():
    CUTS[0] = False
    yield


def _unit(project, stage, unit, version, data=b"x"):
    out = project.root / f"{stage}.{unit}.out"
    out.write_bytes(data)
    return run_cached(project, CacheSpec(stage, version, P(), {}, {}, unit=unit),
                      lambda: UnitOutput([out]))  # fmt: skip


def test_declared_effects_of_the_existing_bumps(project):
    assert effects.declared("export", "fullres", 2).kind == "may_when"
    assert effects.declared("export", "fullres", 3).when == "has_cuts"
    assert effects.declared("splat", "rgba", 2).kind == "may"
    assert effects.declared("mask", "A_high", 5).kind == "may"  # not declared: unproven
    kind, notes = effects.bump_effect(project, "export", "fullres", 1, 3)
    assert kind == "none" and notes == ["v2 only with guided or conservative mask upsampling",
                                        "v3 only with per-frame cuts"]  # fmt: skip
    CUTS[0] = True  # the GTX 1060 set has 9 cuts
    kind, notes = effects.bump_effect(project, "export", "fullres", 2, 3)
    assert kind == "may" and notes == ["v3 changes output with per-frame cuts, which this "
                                       "project has"]  # fmt: skip
    CUTS[0] = False
    project.project_toml.write_text(project.project_toml.read_text()
                                    + '\n[params.export]\nmask_upsample = "guided"\n')  # fmt: skip
    kind, _ = effects.bump_effect(Project.open(project.root), "export", "fullres", 1, 2)
    assert kind == "may"
    assert effects.bump_effect(project, "splat", "rgba", 1, 2) == ("may", ["v2 not yet proven"])
    assert effects.bump_effect(project, "mask", "A", 4, 5)[0] == "may"
    assert effects.bump_effect(project, "export", "fullres", 3, 2)[0] == "may"  # went down


def test_status_says_which_kind_of_code_change(project):
    from turntable2mesh.core.status import classify

    _unit(project, "export", "fullres", 1)
    m = load_manifest(project, "export", "fullres")
    kind, eff, why = classify(project, m, CacheSpec("export", 3, P(), {}, {}, unit="fullres"))
    assert (kind, eff) == ("code", "none")
    assert why == (
        "built with older code, no output change expected: stage version 1 → 3 (v2 only with "
        "guided or conservative mask upsampling; v3 only with per-frame cuts)"
    )
    _unit(project, "splat", "rgba", 1)
    m = load_manifest(project, "splat", "rgba")
    kind, eff, why = classify(project, m, CacheSpec("splat", 2, P(), {}, {}, unit="rgba"))
    assert (kind, eff) == ("code", "may")
    assert why == (
        "built with older code, output may change: stage version 1 → 2 (v2 not yet proven)"
    )


def test_process_leaves_older_code_alone_whatever_the_effect(project):
    _unit(project, "export", "fullres", 1)
    _unit(project, "splat", "rgba", 1)
    # single stage commands (default "run"): re-run as before
    assert _unit(project, "export", "fullres", 3).status == "done"
    _unit(project, "export", "fullres", 1)  # back to the old version for the next checks
    set_code_changes("skip")
    res = _unit(project, "export", "fullres", 3)
    assert (
        res.status == "skipped" and load_manifest(project, "export", "fullres").stage_version == 1
    )
    assert not needs_run(project, CacheSpec("export", 3, P(), {}, {}, unit="fullres"))
    assert _unit(project, "splat", "rgba", 2).status == "skipped"  # "may": waits too now
    CUTS[0] = True
    assert _unit(project, "export", "fullres", 3).status == "skipped"  # may_when hit: waits
    CUTS[0] = False
    set_code_changes("skip", ["export[fullres]"])  # the Process screen's tick
    assert _unit(project, "export", "fullres", 3).status == "done"
    set_code_changes("skip", ["splat"])  # a whole stage
    assert _unit(project, "splat", "rgba", 2).status == "done"


def test_a_declared_fix_reruns_under_process(project, monkeypatch):
    gains = [False]
    monkeypatch.setitem(effects.CONDITIONS, "has_exposure_gains",
                        (lambda p: gains[0], "frames decoded with an exposure gain"))  # fmt: skip
    _unit(project, "export", "fullres", 3)
    set_code_changes("skip")
    assert _unit(project, "export", "fullres", 4).status == "skipped"  # no gains: not a fix here
    gains[0] = True
    kind, notes = effects.bump_effect(project, "export", "fullres", 3, 4)
    assert kind == "fix" and notes[0].startswith("v4 fixes: version 3 dropped each frame's")
    from turntable2mesh.core.status import classify

    m = load_manifest(project, "export", "fullres")
    k, eff, why = classify(project, m, CacheSpec("export", 4, P(), {}, {}, unit="fullres"))
    assert (k, eff) == ("code", "fix") and why.startswith("code fix, re-runs: stage version 3 → 4")
    assert _unit(project, "export", "fullres", 4).status == "done"


def test_a_fix_needs_a_reason():
    with pytest.raises(ValueError, match="reason"):
        effects.Effect("fix", "", "evidence only")
    assert effects.Effect("fix", reason="the old masks dropped the hat").kind == "fix"
    for key, e in effects.EFFECTS.items():  # every declared fix says what was wrong
        assert e.kind != "fix" or len(e.reason) > 20, key


def test_older_code_reads_older_and_does_not_spread(project, monkeypatch):
    from turntable2mesh.core import status

    up = project.root / "up.out"
    up.write_bytes(b"u")
    run_cached(project, CacheSpec("solve", 1, P(), {}, {}), lambda: UnitOutput([up]))
    m = load_manifest(project, "solve")
    from turntable2mesh.core.stage import data_digest

    down = project.root / "down.out"
    down.write_bytes(b"d")
    run_cached(project, CacheSpec("validate", 1, P(), {"solve": data_digest(project, m)}, {}),
               lambda: UnitOutput([down]))  # fmt: skip
    why = "built with older code, output may change: stage version 1 → 2"
    monkeypatch.setattr(status, "_key_checks",
                        lambda p, ms: {("solve", None): ("stale", "code", "may", why)})  # fmt: skip
    st = status.unit_states(project)
    assert st[("solve", None)].state == "older code"
    assert st[("validate", None)].state == "done"  # its input, the solve's output, is unchanged
    js = {(u["stage"], u["unit"]): u for u in status.project_status(project.root)["units"]}
    assert js[("solve", None)]["state"] == "older code"
    assert js[("solve", None)]["reason"] == why and js[("solve", None)]["code_effect"] == "may"
    fix = "code fix, re-runs: stage version 1 → 2 (v2 fixes: wrong)"
    monkeypatch.setattr(status, "_key_checks",
                        lambda p, ms: {("solve", None): ("stale", "code", "fix", fix)})  # fmt: skip
    st = status.unit_states(project)
    assert st[("solve", None)].state == "stale" and st[("validate", None)].state == "stale"


def test_skip_never_hides_an_inputs_change(project):
    _unit(project, "export", "fullres", 1)
    (project.root / "export.fullres.out").write_bytes(b"edited")  # output changed on disk
    set_code_changes("skip")
    assert needs_run(project, CacheSpec("export", 3, P(), {}, {}, unit="fullres"))


def test_cli_code_changes_option_and_run_default(project):
    r = CliRunner().invoke(app, ["--code-changes", "skip", "--include", "export[fullres]",
                                 "status", str(project.root)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert os.environ[CODE_CHANGES_ENV] == "skip"
    assert CliRunner().invoke(app, ["--code-changes", "maybe", "status",
                                    str(project.root)]).exit_code == 1  # fmt: skip
    os.environ.pop(CODE_CHANGES_ENV)
    default_code_changes("skip")  # what `run` does when no --code-changes is given
    assert os.environ[CODE_CHANGES_ENV] == "skip"
    os.environ[CODE_CHANGES_ENV] = "run"
    default_code_changes("skip")  # an explicit --code-changes run wins
    assert os.environ[CODE_CHANGES_ENV] == "run"


def test_skippable_units_come_from_status(project, monkeypatch):
    from turntable2mesh.app import jobs as J
    from turntable2mesh.core import status

    _unit(project, "export", "fullres", 1)
    _unit(project, "splat", "rgba", 1)
    none = ("stale", "code", "none", "built with older code, no output change expected: v1 → 3")
    may = ("stale", "code", "may", "built with older code, output may change: v1 → 2")
    monkeypatch.setattr(status, "_key_checks", lambda p, m: {("export", "fullres"): none,
                                                             ("splat", "rgba"): may})  # fmt: skip
    assert J.skippable_units(project.root) == [("export[fullres]", none[3]),
                                               ("splat[rgba]", may[3])]  # fmt: skip
    assert J.fix_units(project.root) == []
    assert J.process_options(["export[fullres]"]) == ["--code-changes", "skip", "--include",
                                                      "export[fullres]"]  # fmt: skip
    fix = ("stale", "code", "fix", "code fix, re-runs: v3 → 4 (v4 fixes: gains dropped)")
    monkeypatch.setattr(status, "_key_checks", lambda p, m: {("export", "fullres"): fix})
    assert J.fix_units(project.root) == [("export[fullres]", fix[3])]


def test_rerun_cost_counts_the_unit_and_everything_after_it(project):
    from turntable2mesh.app import jobs as J
    from turntable2mesh.core.status import UnitState

    states = {("mask", "A"): UnitState("older code"),
              ("solve", None): UnitState("done", upstream=[("masks", ("mask", "A"))]),
              ("validate", None): UnitState("done", upstream=[("solve", ("solve", None))]),
              ("mask", "B"): UnitState("done")}  # fmt: skip
    import json

    for (stage, unit), secs in {("mask", "A"): 40.0, ("solve", None): 6000.0,
                                ("validate", None): 2.0, ("mask", "B"): 30.0}.items():  # fmt: skip
        out = project.root / f"{stage}.{unit}.o"
        out.write_bytes(b"x")
        run_cached(
            project, CacheSpec(stage, 1, P(), {}, {}, unit=unit), lambda o=out: UnitOutput([o])
        )
        mp = project.manifests_dir / (f"{stage}.json" if unit is None else f"{stage}.{unit}.json")
        d = json.loads(mp.read_text())
        d["duration_s"] = secs
        mp.write_text(json.dumps(d))
    assert J.rerun_cost(project.root, states, [("mask", "A")]) == (6042.0, 3)
    words = J.cost_words(project.root, states, [("mask", "A")])
    assert words == "about 1 h 41 min with the 2 steps after it, at the last run times"  # "min"


def test_process_screen_lists_skipped_units_with_a_tick(qtbot, project, monkeypatch):
    pytest.importorskip("pytestqt")
    from PySide6.QtCore import Qt

    from turntable2mesh.app import jobs as J
    from turntable2mesh.app.main import build

    why = "built with older code, no output change expected: stage version 1 → 3"
    monkeypatch.setattr(J, "skippable_units", lambda root, states=None: [("export[fullres]", why)])
    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    ps = win.process_screen
    assert ps.skipped.count() == 1 and ps.skipped.item(0).text().startswith("export[fullres]")
    assert ps.included() == []
    seen = {}
    monkeypatch.setattr(win.runner, "start", lambda root, cmd, gpu=0, options=None:
                        seen.update(cmd=cmd, options=options))  # fmt: skip
    ps.start_step()  # one step on its own; Start processing passes the same options
    assert seen["options"] == ["--code-changes", "skip"]
    ps.skipped.item(0).setCheckState(Qt.CheckState.Checked)
    ps.start_step()
    assert seen["options"] == ["--code-changes", "skip", "--include", "export[fullres]"]


def test_a_setting_back_at_its_default_is_a_settings_change(project):
    """finish's frame subset, sharpening and watertight join its keys only when set. Set back to
    the default, the entry leaves the key: a settings change that re-runs, not older code
    (last-fixes 2026-12-15: Frames back on All, Make outputs kept the list's texture)."""
    from turntable2mesh.core.status import classify
    from turntable2mesh.stages.finish import _key

    out = project.root / "finish_texture.nearest.out"
    out.write_bytes(b"x")
    made = _key(level=0, seam_leveling=True, frames=["DSC1", "DSC3"], sharpness_weight=0.0)
    run_cached(project, CacheSpec("finish_texture", 1, made, {}, {}, unit="nearest"),
               lambda: UnitOutput([out]))  # fmt: skip
    m = load_manifest(project, "finish_texture", "nearest")
    back = CacheSpec("finish_texture", 1, _key(level=0, seam_leveling=True), {}, {},
                     unit="nearest")  # fmt: skip
    kind, eff, why = classify(project, m, back)
    assert (kind, why) == ("inputs", "settings changed: frames, sharpness_weight")
    # an entry not declared WHEN_SET still reads as a code change (a setting the code dropped)
    dropped = _key(level=0, frames=["DSC1", "DSC3"], sharpness_weight=0.0)
    gone = CacheSpec("finish_texture", 1, dropped, {}, {}, unit="nearest")
    kind, eff, why = classify(project, m, gone)
    assert kind == "code" and "settings removed: seam_leveling" in why
