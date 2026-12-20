"""The Process screen (owner, 2026-11-21): outputs as tick boxes with their settings, a preset
picker, every setting with the layer it came from, the skip list, and one large "Start processing"
button that says what blocks it and links to the screen that fixes it. Offscreen."""

from __future__ import annotations

import os

import pytest
from test_masks_screen import project  # noqa: F401 (fixture)

from turntable2mesh.core import prompts as P

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PRESET = """description = "COLMAP and a mesh at 2560 px"
targets = ["colmap", "mesh"]
[settings.mesh]
max_resolution = 2560
"""


def _anchors(proj) -> None:
    for ring in ("A_high", "B_high"):
        P.save(proj, P.RingPrompts(ring=ring, anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)])]))


def _window(qtbot, proj):
    from turntable2mesh.app.main import build

    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    return win


def test_missing_anchors_block_and_link_to_fix_on_that_ring(qtbot, project):  # noqa: F811
    from turntable2mesh.app.steps import NAMES

    win = _window(qtbot, project)
    ps = win.process_screen
    assert ps.start_btn.text() == "Make outputs" and not ps.start_btn.isEnabled()
    assert ps.why.text() == "2 rings need anchors. Click them on Fix."
    assert ps.fix_btn.isVisibleTo(ps) and ps.fix_btn.text() == "Open Fix"
    assert "A_high" in ps.fix_btn.toolTip()
    seen = {}
    win.runner.start = lambda *a, **k: seen.setdefault("started", True)
    assert ps.start() == "2 rings need anchors. Click them on Fix."
    assert not seen  # nothing started
    ps.fix_btn.click()
    assert win.steps.currentRow() == NAMES.index("Fix") and win.fix_target == ("A_high", 0)


def test_unconfirmed_rings_link_to_groups(qtbot, project):  # noqa: F811
    from turntable2mesh.app.steps import NAMES

    text = project.grouping_toml.read_text().replace("confirmed = true", "confirmed = false")
    project.grouping_toml.write_text(text)
    win = _window(qtbot, project)
    ps = win.process_screen
    assert (
        ps.why.text() == "Rings not confirmed. Confirm them on Groups."
        and ps.fix_btn.text() == "Open Groups"
    )
    ps.fix_btn.click()
    assert win.steps.currentRow() == NAMES.index("Groups")


def test_preset_fills_ticks_and_layers_and_start_runs_exactly_that(
    qtbot,
    project,  # noqa: F811
    isolated_config,
):
    from PySide6.QtWidgets import QSpinBox

    _anchors(project)
    (isolated_config.parent / "presets").mkdir()
    (isolated_config.parent / "presets" / "test.toml").write_text(PRESET)
    project.meta.setdefault("params", {})["mesh"] = {"texture_max_image_px": 2048}
    project.save_meta()
    win = _window(qtbot, project)
    ps = win.process_screen
    assert ps.targets() == ["colmap", "finish"]  # no preset: the window's default
    assert ps.start_btn.isEnabled() and ps.why.text() == "1 flagged frame to fix."  # a note only
    ps.load_presets()
    ps.preset.setCurrentText("test")
    assert ps.targets() == ["colmap", "mesh"]
    assert "2560 px" in ps.preset_note.text()
    mesh = ps.boxes["mesh"]
    assert mesh.toggle.isEnabled()
    layer = {k: lab.text() for k, lab in mesh.layers.items()}
    assert layer["max_resolution"] == "preset"
    assert layer["texture_max_image_px"] == "this project"
    assert layer["seam_leveling"] == "default"
    w = mesh.editors["number_views"][0]
    assert isinstance(w, QSpinBox)
    w.setValue(7)
    assert mesh.layers["number_views"].text() == "changed here"
    assert ps.command_line() == ["run", "--targets", "colmap,mesh", "--preset", "test",
                                 "--set", "mesh.number_views=7"]  # fmt: skip
    seen = {}
    win.runner.start = lambda root, cmd, gpu=0, options=None: seen.update(
        cmd=cmd, gpu=gpu, options=options
    )
    ps.gpu.setCurrentIndex(1)
    assert ps.start() is None
    assert seen["cmd"] == ["run", str(project.root), "--targets", "colmap,mesh", "--preset",
                           "test", "--set", "mesh.number_views=7"]  # fmt: skip
    assert seen["gpu"] == 1 and seen["options"] == ["--code-changes", "skip"]
    ps.preset.setCurrentText(ps.preset.itemText(0))  # back to no preset: edits dropped
    assert ps.targets() == ["colmap", "finish"] and not mesh.edited


def test_target_labels_nothing_ticked_and_bad_preset_settings(
    qtbot,
    project,  # noqa: F811
    isolated_config,
):
    _anchors(project)
    win = _window(qtbot, project)
    ps = win.process_screen
    assert "postshot" not in ps.boxes  # features that aren't built don't appear
    assert all("not available" not in b.check.text() for b in ps.boxes.values())
    assert ps.boxes["realityscan"].unverified is not None  # a dim "unverified" beside the name
    ps.boxes["colmap"].check.setChecked(False)
    ps.boxes["finish"].check.setChecked(False)
    assert not ps.start_btn.isEnabled() and ps.why.text() == "Nothing ticked. Tick an output."
    assert not ps.fix_btn.isVisibleTo(ps)
    (isolated_config.parent / "presets").mkdir()
    (isolated_config.parent / "presets" / "bad.toml").write_text(
        'targets = ["mesh"]\n[settings.mesh]\nno_such_setting = 1\n'
    )
    ps.load_presets()
    ps.preset.setCurrentText("bad")
    assert not ps.start_btn.isEnabled()
    assert ps.why.text() == "A setting isn't valid. Hover here for why."
    assert "no_such_setting" in ps.why.toolTip()


def test_plain_summary_hidden_empty_skip_list_and_up_to_date(qtbot, project, monkeypatch):  # noqa: F811
    from turntable2mesh.app import jobs
    from turntable2mesh.core.status import UnitState

    _anchors(project)
    win = _window(qtbot, project)
    ps = win.process_screen
    # the window's default: the finished asset (and the mesh it needs) with COLMAP
    assert (
        ps.summary.text()
        == "COLMAP export\nOpenMVS textured mesh\nFinished asset\nDefault settings"
    )
    ps.boxes["finish"].check.setChecked(False)
    assert ps.summary.text() == "COLMAP export\nDefault settings"
    assert not ps.skipped.isVisibleTo(ps) and not ps.skip_head.isVisibleTo(ps)
    ps.boxes["mesh"].check.setChecked(True)
    ps.boxes["mesh"].form.setVisible(True)
    key = next(iter(ps.boxes["mesh"].editors))
    w, _ = ps.boxes["mesh"].editors[key]
    ps.boxes["mesh"]._edit(key)
    ps._changed()
    assert ps.summary.text().endswith("1 setting changed")
    ps.boxes["mesh"].reset_edits()
    ps.boxes["mesh"].check.setChecked(False)
    ps._changed()
    # every unit done and COLMAP exported: nothing ticked would run
    done = {("group", None): UnitState("done"), ("export", "colmap"): UnitState("done")}
    monkeypatch.setattr(jobs, "project_states", lambda root: done)
    ps.load_skipped()
    assert ps.summary.text() == "All up to date"
    assert ps.start_btn.text() == "Up to date" and not ps.start_btn.isEnabled()
    ps.boxes["mesh"].check.setChecked(True)  # no mesh made yet: it would run
    assert ps.start_btn.text() == "Make outputs" and ps.start_btn.isEnabled()
    ps.boxes["mesh"].check.setChecked(False)
    stale = dict(done)
    stale[("solve", None)] = UnitState("stale", kind="inputs")
    monkeypatch.setattr(jobs, "project_states", lambda root: stale)
    ps.load_skipped()
    assert ps.start_btn.text() == "Make outputs" and ps.summary.text().startswith("COLMAP export")
    skip = dict(done)
    skip[("audit", None)] = UnitState("older code", kind="code", effect="may",
                                      reason="built with older code")  # fmt: skip
    monkeypatch.setattr(jobs, "project_states", lambda root: skip)
    ps.load_skipped()
    assert ps.skipped.isVisibleTo(ps) and ps.start_btn.text() == "Up to date"


def test_finished_asset_is_ticked_with_its_settings_in_view(qtbot, project):  # noqa: F811
    """Stage 3 (owner, 2026-12-11): the finished asset is a default tick with COLMAP; Watertight
    and Texture level in view, the rest under Advanced; Auto reads "Auto"; settings follow the
    tick; Start runs exactly that."""
    from PySide6.QtWidgets import QCheckBox

    _anchors(project)
    win = _window(qtbot, project)
    win.resize(1920, 1080)
    win.show()
    ps = win.process_screen
    names = list(ps.boxes)
    assert names[:2] == ["colmap", "finish"]  # the defaults first
    b = ps.boxes["finish"]
    assert b.check.isChecked() and b.form.isEnabled()
    shown = [b.grid.itemAtPosition(r, 0).widget().text() for r in range(b.grid.rowCount())
             if b.grid.itemAtPosition(r, 0)]  # fmt: skip
    adv = [b.adv_grid.itemAtPosition(r, 0).widget().text() for r in range(b.adv_grid.rowCount())
           if b.adv_grid.itemAtPosition(r, 0)]  # fmt: skip
    assert shown == ["Watertight", "Texture level"]
    assert adv == ["Normal map", "Face count", "Sharpening", "Frames", "Memory target (GiB)"]
    assert b.section.head.text() == "Advanced" and not b.section.head.isChecked()  # folded
    tl, _ = b.editors["texture_level"]
    ram, _ = b.editors["ram_target_gib"]
    assert tl.text() == "Auto" and ram.text() == "Auto"  # the defaults read Auto
    assert isinstance(b.editors["watertight"][0], QCheckBox)
    assert "Closes every hole" in b.editors["watertight"][0].toolTip()
    b.check.setChecked(False)
    assert not b.form.isEnabled()  # settings follow the tick
    b.check.setChecked(True)
    assert b.form.isEnabled()
    tl.setValue(1)
    assert b.layers["texture_level"].text() == "changed here"
    assert ps.command_line() == ["run", "--targets", "colmap,finish",
                                 "--set", "finish.texture_level=1"]  # fmt: skip
    seen = {}
    win.runner.start = lambda root, cmd, gpu=0, options=None: seen.update(cmd=cmd)
    assert ps.start() is None
    assert seen["cmd"] == ["run", str(project.root), "--targets", "colmap,finish",
                           "--set", "finish.texture_level=1"]  # fmt: skip
    tl.setValue(-1)
    assert tl.text() == "Auto"


def test_a_preset_tick_enables_the_finished_asset_settings(qtbot, project, isolated_config):  # noqa: F811
    _anchors(project)
    (isolated_config.parent / "presets").mkdir()
    (isolated_config.parent / "presets" / "fin.toml").write_text('targets = ["finish"]\n')
    (isolated_config.parent / "presets" / "col.toml").write_text('targets = ["colmap"]\n')
    win = _window(qtbot, project)
    ps = win.process_screen
    ps.load_presets()
    ps.preset.setCurrentText("col")
    assert not ps.boxes["finish"].check.isChecked() and not ps.boxes["finish"].form.isEnabled()
    ps.preset.setCurrentText("fin")
    assert ps.boxes["finish"].check.isChecked() and ps.boxes["finish"].form.isEnabled()


def test_ticks_and_settings_never_read_the_project(qtbot, project, monkeypatch):  # noqa: F811
    """ui2-7 A: a tick or a setting shows at once; the Project panel's slow read (every mask's
    state) runs in a background thread when the project or its files change, never on a click."""
    import threading
    import time

    from turntable2mesh.app import process as PS

    real = PS.project_values
    calls: list[str] = []

    def slow(root):
        calls.append(threading.current_thread().name)
        time.sleep(0.3)  # a slow read: the click must not wait for it
        return real(root)

    monkeypatch.setattr(PS, "project_values", slow)
    win = _window(qtbot, project)
    ps = win.process_screen
    qtbot.waitUntil(lambda: ps.project_vals["Photos"].text() != "–", timeout=10_000)
    assert calls and all(n == "process-project-panel" for n in calls)
    calls.clear()
    b = ps.boxes["mesh"]
    for _ in range(4):
        t = time.perf_counter()
        b.check.click()
        assert time.perf_counter() - t < 0.2
    tl, _ = ps.boxes["finish"].editors["texture_level"]
    t = time.perf_counter()
    tl.setValue(tl.value() + 1)
    assert time.perf_counter() - t < 0.2
    assert calls == []  # no click read the project
    ps.load_skipped()  # files changed (a job ended): read again, in the background
    qtbot.waitUntil(lambda: bool(calls), timeout=5_000)
    qtbot.waitUntil(lambda: not ps._panel_reading, timeout=10_000)


@pytest.mark.parametrize("which", ["A", "B", "C"])
def test_outputs_spacing_is_one_line(qtbot, monkeypatch, which):
    """ui2-7 F: the Outputs list's spacing is chosen by process.OUTPUT_SPACING alone."""
    from turntable2mesh.app import process as PS

    monkeypatch.setattr(PS, "OUTPUT_SPACING", which)
    b = PS.TargetBox("colmap")
    qtbot.addWidget(b)
    m = b.layout().contentsMargins()
    assert (m.left(), m.top(), m.right(), m.bottom()) == PS.SPACINGS[which]["margins"]
    assert (b.frameShape() != PS.QFrame.Shape.NoFrame) == PS.SPACINGS[which]["card"]
