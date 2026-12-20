"""ui3-1: Sharpening and Frames under the finished asset's Advanced (finish --sharpness 0,
finish --frames FILE). Untouched, the window runs what it ran before; set as the approved wallet
was made, it starts the terminal's command and `run` hands finish the same params as
`finish --watertight --level 0 --frames F --sharpness 0`. Clicks show at once. Offscreen."""

from __future__ import annotations

import os
import time

import pytest
from test_masks_screen import project  # noqa: F401 (fixture)
from test_process_screen import _anchors, _window

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SCENE = ["DSC0001.jpg", "DSC0002.jpg", "DSC0003.jpg", "DSC0004.jpg"]


def _screen(qtbot, project, monkeypatch, scene=SCENE):  # noqa: F811
    from turntable2mesh.app import process as PS

    monkeypatch.setattr(PS, "scene_names", lambda root: list(scene) if scene else None)
    _anchors(project)
    win = _window(qtbot, project)
    win.resize(1280, 800)
    win.show()
    ps = win.process_screen
    b = ps.boxes["finish"]
    b.section.set_open(True)
    if scene:
        want = f"{len(scene)} of {len(scene)}"
        qtbot.waitUntil(lambda: b.frames.count.text() == want, timeout=5000)
    return win, ps, b


def _list(tmp_path, names, how="# picked by hand: the embossed face"):
    f = tmp_path / "frames.txt"
    f.write_text(how + "\n" + "\n".join(names) + "\n")
    return f


def _pick(monkeypatch, path):
    from turntable2mesh.app import process as PS

    monkeypatch.setattr(PS, "pick_frames_file", lambda parent, start: str(path) if path else None)


def _choose(fe, label):
    i = fe.combo.findText(label)
    fe.combo.setCurrentIndex(i)
    fe.combo.activated.emit(i)


def test_advanced_holds_sharpening_and_frames_and_shown_stays_two(qtbot, project, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QCheckBox

    win, ps, b = _screen(qtbot, project, monkeypatch)
    shown = [b.grid.itemAtPosition(r, 0).widget().text() for r in range(b.grid.rowCount())
             if b.grid.itemAtPosition(r, 0)]  # fmt: skip
    adv = [b.adv_grid.itemAtPosition(r, 0).widget().text() for r in range(b.adv_grid.rowCount())
           if b.adv_grid.itemAtPosition(r, 0)]  # fmt: skip
    assert shown == ["Watertight", "Texture level"]  # still the only two in view
    assert adv == ["Normal map", "Face count", "Sharpening", "Frames", "Memory target (GiB)"]
    sh, _ = b.editors["sharpness_weight"]
    assert isinstance(sh, QCheckBox) and sh.isChecked()  # on: today's default
    assert b.frames.combo.currentText() == "All" and b.frames.count.text() == "4 of 4"
    assert b.layers["sharpness_weight"].text() == "default"


def test_untouched_controls_start_the_command_main_starts(qtbot, project, monkeypatch):  # noqa: F811
    """C2: no change here, no --set: the same command as before the controls existed."""
    win, ps, b = _screen(qtbot, project, monkeypatch)
    assert ps.command_line() == ["run", "--targets", "colmap,finish"]
    seen = {}
    win.runner.start = lambda root, cmd, gpu=0, options=None: seen.update(cmd=cmd)
    ps.refresh()
    assert ps.block is None or "flag list" in ps.block[0]


def test_sharpening_tick_sets_weight_zero_and_back(qtbot, project, monkeypatch):  # noqa: F811
    win, ps, b = _screen(qtbot, project, monkeypatch)
    sh, _ = b.editors["sharpness_weight"]
    t = time.perf_counter()
    sh.click()
    took = time.perf_counter() - t
    assert took < 0.2, took
    assert b.layers["sharpness_weight"].text() == "changed here"
    assert ps.command_line() == ["run", "--targets", "colmap,finish",
                                 "--set", "finish.sharpness_weight=0"]  # fmt: skip
    assert "1 setting changed" in ps.summary.text()
    sh.click()  # on again: back to the default, nothing set here
    assert b.layers["sharpness_weight"].text() == "default"
    assert ps.command_line() == ["run", "--targets", "colmap,finish"]


def test_frames_list_file_counts_and_sets(qtbot, project, monkeypatch, tmp_path):  # noqa: F811
    win, ps, b = _screen(qtbot, project, monkeypatch)
    fe = b.frames
    f = _list(tmp_path, ["DSC0001", "DSC0003"])
    _pick(monkeypatch, f)
    t = time.perf_counter()
    _choose(fe, "List file…")
    took = time.perf_counter() - t
    assert took < 0.2, took
    assert fe.combo.currentText() == "frames.txt" and fe.count.text() == "2 of 4"
    assert fe.combo.toolTip() == str(f.resolve())
    assert "picked by hand" in fe.count.toolTip()  # how they were chosen, one hover away
    assert b.layers["texture_frames"].text() == "changed here"
    assert ps.command_line() == ["run", "--targets", "colmap,finish",
                                 "--set", f"finish.texture_frames={f.resolve()}"]  # fmt: skip
    _pick(monkeypatch, None)  # cancelled dialog: the choice stays
    _choose(fe, "List file…")
    assert fe.combo.currentText() == "frames.txt"
    _choose(fe, "All")
    assert ps.command_line() == ["run", "--targets", "colmap,finish"]
    assert b.layers["texture_frames"].text() == "default" and fe.count.text() == "4 of 4"
    _choose(fe, "frames.txt")  # the file stays in the list
    assert fe.count.text() == "2 of 4"


def test_a_long_list_name_is_shortened_to_fit(qtbot, project, monkeypatch, tmp_path):  # noqa: F811
    win, ps, b = _screen(qtbot, project, monkeypatch)
    long = tmp_path / "texture_frames_for_the_embossed_face_and_the_spine.txt"
    long.write_text("DSC0001\n")
    _pick(monkeypatch, long)
    _choose(b.frames, "List file…")
    shown = b.frames.combo.currentText()
    assert "…" in shown and shown.startswith("tex") and shown.endswith(".txt")  # the middle goes
    assert (
        b.frames.combo.fontMetrics().horizontalAdvance(shown) <= b.frames.combo.maximumWidth() - 30
    )
    assert b.frames.value() == str(long.resolve())
    assert ps.command_line()[-1] == f"finish.texture_frames={long.resolve()}"


def test_frames_not_in_the_mesh_block_make_outputs(qtbot, project, monkeypatch, tmp_path):  # noqa: F811
    from turntable2mesh.app.wording import breaks

    win, ps, b = _screen(qtbot, project, monkeypatch)
    _pick(monkeypatch, _list(tmp_path, ["DSC0001", "DSC0099", "IMG7"]))
    _choose(b.frames, "List file…")
    assert b.frames.count.text() == "2 not in the mesh"
    assert "DSC0099" in b.frames.count.toolTip()
    ps.refresh()
    assert ps.block and ps.block[0] == "Frames: 2 not in the mesh. Change the list."
    assert breaks(ps.block[0], "problem") is None
    assert not ps.start_btn.isEnabled()


def test_frames_before_any_mesh_count_the_list(qtbot, project, monkeypatch, tmp_path):  # noqa: F811
    win, ps, b = _screen(qtbot, project, monkeypatch, scene=None)
    assert b.frames.count.text() == ""
    _pick(monkeypatch, _list(tmp_path, ["DSC0001", "DSC0003", "DSC0003"]))
    _choose(b.frames, "List file…")
    assert b.frames.count.text() == "2 frames"  # repeats count once, as finish reads it


def test_scene_is_read_in_a_thread_never_on_a_click(qtbot, project, monkeypatch, tmp_path):  # noqa: F811
    import threading

    from turntable2mesh.app import process as PS

    calls: list[str] = []

    def slow(root):
        calls.append(threading.current_thread().name)
        time.sleep(0.3)
        return list(SCENE)

    monkeypatch.setattr(PS, "scene_names", slow)
    _anchors(project)
    win = _window(qtbot, project)
    ps = win.process_screen
    b = ps.boxes["finish"]
    qtbot.waitUntil(lambda: b.frames.count.text() == "4 of 4", timeout=5000)
    assert calls and all(n == "process-scene-read" for n in calls)
    calls.clear()
    sh, _ = b.editors["sharpness_weight"]
    _pick(monkeypatch, _list(tmp_path, ["DSC0002"]))
    for act in (sh.click, lambda: _choose(b.frames, "List file…"), sh.click):
        t = time.perf_counter()
        act()
        assert time.perf_counter() - t < 0.2
    assert calls == []


def test_scene_names_reads_the_mesh_scene(project):  # noqa: F811
    from turntable2mesh.app.process import scene_names
    from turntable2mesh.stages import mesh as M

    assert scene_names(project.root) is None  # no mesh yet
    d = M.out_dir(project, M.params_for(project).mask_mode) / "colmap" / "sparse"
    d.mkdir(parents=True)
    rows = ["# IMAGE_ID QW ... NAME", "# POINTS2D"]
    for i, n in enumerate(["DSC1.jpg", "DSC2.jpg"], 1):
        rows += [f"{i} 1 0 0 0 0 0 0 1 {n}", "1.0 2.0 -1 3.0 4.0 7 5 6 -1 8 9 -1"]
    (d / "images.txt").write_text("\n".join(rows) + "\n")
    assert scene_names(project.root) == ["DSC1.jpg", "DSC2.jpg"]


def test_window_settings_reach_finish_as_terminal_options(qtbot, project, monkeypatch, tmp_path):  # noqa: F811
    """C1 (the half a test can show): set as the approved wallet was made, the window's command
    is the terminal's, and `run` hands finish the params `finish --watertight --level 0
    --frames F --sharpness 0` resolves."""
    from turntable2mesh import cli
    from turntable2mesh.core import targets as T
    from turntable2mesh.core.project import Project

    win, ps, b = _screen(qtbot, project, monkeypatch)
    f = _list(tmp_path, ["DSC0001", "DSC0003"])
    b.editors["watertight"][0].click()
    b.editors["texture_level"][0].setValue(0)
    b.editors["sharpness_weight"][0].click()
    _pick(monkeypatch, f)
    _choose(b.frames, "List file…")
    ps.boxes["colmap"].check.click()  # the finished asset alone
    cmd = ps.command_line()
    assert cmd == ["run", "--targets", "finish", "--set", "finish.watertight=true",
                   "--set", "finish.texture_level=0", "--set", "finish.sharpness_weight=0",
                   "--set", f"finish.texture_frames={f.resolve()}"]  # fmt: skip
    # as `run` reads them (cli.py: parse_sets, resolve, apply, then _finish_params(proj))
    sets = T.parse_sets([cmd[i + 1] for i, a in enumerate(cmd) if a == "--set"])
    proj = Project.open(project.root)
    T.apply(proj, T.resolve(proj.project_params(), ["finish"], None, sets))
    via_run = cli._finish_params(proj)
    via_finish = cli._finish_params(Project.open(project.root), 0, True, None, f, 0)
    assert via_run.model_dump() == via_finish.model_dump()
    assert via_run.sharpness_weight == 0 and via_run.texture_frames == str(f.resolve())


def test_folding_any_process_panel_leaves_no_empty_band(qtbot, project, monkeypatch):  # noqa: F811
    """W2: with the new rows in Advanced, folding or opening any panel of Process (Advanced, the
    other outputs' settings, Outputs, the side panels) leaves no band taller than a row between
    panels in the same column."""
    from turntable2mesh.app.panels import Section

    win, ps, b = _screen(qtbot, project, monkeypatch)
    for size in ((1280, 800), (1920, 1080)):
        win.resize(*size)
        secs = [s for s in ps.findChildren(Section) if s.isVisible()]
        for s in secs:
            for open_ in (not s.is_open(), s.is_open()):
                s.set_open(open_)
                qtbot.wait(20)
                shown = [x for x in ps.findChildren(Section) if x.isVisible()]
                for a in shown:
                    col = [x for x in shown if x is not a and x.parentWidget() is a.parentWidget()]
                    below = [x for x in col if x.mapTo(ps, x.rect().topLeft()).y()
                             > a.mapTo(ps, a.rect().topLeft()).y()]  # fmt: skip
                    if not below:
                        continue
                    nxt = min(below, key=lambda x: x.mapTo(ps, x.rect().topLeft()).y())
                    last = a.frame if a.is_open() else a.head
                    gap = (nxt.mapTo(ps, nxt.rect().topLeft()).y()
                           - last.mapTo(ps, last.rect().bottomLeft()).y())  # fmt: skip
                    assert gap <= a.head.height(), (size, s.head.text(), a.head.text(), gap)
