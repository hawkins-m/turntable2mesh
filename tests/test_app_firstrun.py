"""ui-batch-1 stage 6, first run: the quick check and its banner, the Check setup window (doctor in
plain words, Fetch models), the projects folder asked once, and the config line shown once in the
log pane. Offscreen; fake probe and fetch programs, no downloads, no real doctor run."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest
from fixtures.waits import JOB_MS
from test_import_screen import _fake_exif, _photos

from turntable2mesh.app import firstrun as F
from turntable2mesh.core import exif

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = str(Path(__file__).resolve().parents[1] / "src")


def _exe(path: Path) -> str:
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """A config naming fake COLMAP and ExifTool programs and a model folder with every model at
    its right size (sparse files): nothing missing. Tests delete what they want missing."""
    from turntable2mesh.core import config
    from turntable2mesh.ml import registry

    bin_ = tmp_path / "bin"
    bin_.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[binaries]\ncolmap = "{_exe(bin_ / "colmap")}"\nexiftool = "{_exe(bin_ / "exiftool")}"\n'
        f'[paths]\nmodel_cache = "{models}"\n'
    )
    monkeypatch.setattr(config, "CONFIG_PATH", cfg_path)
    cfg = config.load_config()
    for name, mf in registry.MODELS.items():
        p = registry.weights_path(cfg, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(mf.size)
    return {"bin": bin_, "cfg": cfg_path, "models": models}


# --- no Qt -------------------------------------------------------------------------------------


def test_quick_check_finds_nothing_missing_then_each_missing_thing(tools):
    from turntable2mesh.core.config import load_config
    from turntable2mesh.ml import registry

    assert F.quick_missing(load_config()) == []
    (tools["bin"] / "colmap").unlink()
    gone = F.quick_missing(load_config())
    assert [i.name for i in gone] == ["COLMAP"]
    assert gone[0].state == F.MISSING and gone[0].action == F.GUIDE
    assert "install guide" in gone[0].how and "section 3" in gone[0].how
    assert "[binaries] colmap" in gone[0].more  # the full advice: the row's tooltip
    (tools["bin"] / "exiftool").unlink()
    name = next(iter(registry.MODELS))
    registry.weights_path(load_config(), name).unlink()
    gone = F.quick_missing(load_config())
    assert [i.name for i in gone] == ["COLMAP", "ExifTool", "Masking models"]
    assert "libimage-exiftool-perl" in gone[1].how
    assert gone[2].action == F.FETCH and "Fetch models" in gone[2].how and name in gone[2].detail
    text = F.banner_text(gone)
    assert text == "3 things missing. Press Check setup."  # names: over six words
    assert F.banner_text(gone[:1]) == "COLMAP missing. Press Check setup."
    assert "COLMAP, ExifTool, Masking models are missing" in F.banner_tip(gone)
    assert "is missing" in F.banner_tip(gone[:1]) and "get it" in F.banner_tip(gone[:1])


def test_plain_checks_say_what_each_thing_is_for_and_how_to_get_it():
    checks = [
        {"name": "config", "ok": True, "detail": "/x/config.toml", "hint": "",
         "affects_exit": True},
        {"name": "COLMAP", "ok": False, "detail": "'colmap' not found", "hint": "build it",
         "affects_exit": True},
        {"name": "weights sam2.1_hiera_large", "ok": False,
         "detail": "weights missing (/m/x.pt); run `turntable2mesh models fetch`",
         "hint": "turntable2mesh models fetch", "affects_exit": True},
        {"name": "Brush", "ok": False, "detail": "not found: /b", "hint": "set it",
         "affects_exit": False},
        {"name": "OpenMVS", "ok": False, "detail": "not found (meshes only)", "hint": "build",
         "affects_exit": False, "absent": True},
        {"name": "Something new", "ok": False, "detail": "?", "hint": "", "affects_exit": True},
        {"name": "GPU1 2-D past 524,288 rows (rocblas)", "ok": False, "detail": "12 wrong rows",
         "hint": "", "affects_exit": False},
        {"name": "GPU visible to torch", "ok": False, "detail": "no device visible", "hint": "x",
         "affects_exit": True},
        {"name": "COLMAP version", "ok": True, "detail": "4.1.0", "hint": "", "affects_exit": True},
    ]  # fmt: skip
    items = F.plain_checks(checks)
    assert [i.state for i in items[:3]] == [F.MISSING] * 3  # missing first
    by: dict = {}
    for i in items:  # the first of each name (the missing one comes first)
        by.setdefault(i.name, i)
    assert by["COLMAP"].how == F.COLMAP_HOW and by["COLMAP"].action == F.GUIDE
    w = by["Masking models (sam2.1_hiera_large)"]
    assert w.action == F.FETCH and w.how == F.WEIGHTS_HOW
    assert w.detail == "weights missing (/m/x.pt)"
    assert "Brush" not in by  # out of the first release (owner, 2026-12-11)
    # optional and absent: no tick, not required, the guide section to build it (2026-12-15)
    o = by["OpenMVS"]
    assert o.state == F.WARN and o.how == F.OPENMVS_HOW and not o.required
    assert by["Settings file"].state == F.OK
    assert by["Something new"].action == F.NONE  # unknown: shown, no made-up advice
    g = by["GPU 1 self-test"]
    assert g.state == F.WARN and g.detail == "GPU1 2-D past 524,288 rows (rocblas): 12 wrong rows"
    assert by["Graphics card seen"].how == F.GPU_HOW
    assert [i.detail for i in items if i.name == "COLMAP" and i.state == F.OK] == [
        "COLMAP version: 4.1.0"]  # fmt: skip
    for i in items:  # no command lines in the advice
        assert "turntable2mesh " not in i.how and "sudo" not in i.how


def test_projects_folder_asked_once_and_the_config_wins(tmp_path, isolated_config):
    from turntable2mesh.core.config import load_config

    assert F.projects_folder({}) is None
    F.remember_projects_folder(tmp_path / "mine")
    assert F.projects_folder({}) == (tmp_path / "mine").resolve()
    assert F.settings_path().is_file()  # in the state folder (tests: a temp one)
    assert F.projects_folder(load_config()) == tmp_path / "projects"  # the config's wins
    cfg = F.config_with_projects_folder({"paths": {}})
    assert cfg["paths"]["projects_root"] == str((tmp_path / "mine").resolve())


def test_doctor_probe_parse():
    from turntable2mesh.app.doctor_probe import parse

    assert parse('noise\nDOCTOR{"checks": [{"name": "COLMAP"}]}\n') == {
        "checks": [{"name": "COLMAP"}]}  # fmt: skip
    assert "no result" in parse("Traceback: boom")["error"]


# --- the window --------------------------------------------------------------------------------


def _build(qtbot):
    from turntable2mesh.app.main import build

    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    return win


def test_banner_shows_what_is_missing_and_check_setup_lists_how(qtbot, tools, monkeypatch):
    (tools["bin"] / "colmap").unlink()
    win = _build(qtbot)
    banner = win.import_screen.setup_banner
    assert banner.isVisible() and banner.text.text() == "COLMAP missing. Press Check setup."
    assert "COLMAP is missing" in banner.toolTip()
    assert banner.button.objectName() != "primary"  # one primary button per screen
    assert not win.import_screen.check_btn.isVisible()  # the banner's button is the one
    from turntable2mesh.app import setupcheck

    monkeypatch.setattr(setupcheck.SetupCheckDialog, "start_full", lambda self: None)
    banner.button.click()
    dlg = win.setup_dialog
    assert dlg is not None and dlg.isVisible()
    assert [r.item.name for r in dlg.rows] == ["COLMAP"]
    assert dlg.rows[0].how.text() == F.COLMAP_HOW and dlg.rows[0].how.isVisible()
    assert dlg.rows[0].how.toolTip() == F.MORE[F.COLMAP_HOW]
    assert "about a minute" in dlg.status.text()
    assert not dlg.fetch_btn.isVisible()
    _exe(tools["bin"] / "colmap")  # installed: closing re-checks, the banner goes
    dlg.accept()
    assert not banner.isVisible()


def test_nothing_missing_no_banner(qtbot, tools):
    win = _build(qtbot)
    assert not win.import_screen.setup_banner.isVisible()
    assert win.import_screen.check_btn.isVisible()


def test_full_check_runs_in_a_child_and_fetch_models_rechecks(qtbot, tools, tmp_path,
                                                              monkeypatch):  # fmt: skip
    monkeypatch.setenv("PYTHONPATH", SRC)
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json\n"
        "print('DOCTOR' + json.dumps({'checks': ["
        "{'name': 'COLMAP', 'ok': True, 'detail': '4.1', 'hint': '', 'affects_exit': True},"
        "{'name': 'weights sam2', 'ok': False, 'detail': 'missing', 'hint': 'x',"
        " 'affects_exit': True},"
        "{'name': 'Brush', 'ok': False, 'detail': 'stock', 'hint': 'x', 'affects_exit': False}"
        "]}))\n"
    )
    fetch = tmp_path / "fetch.py"
    fetch.write_text("print('sam2: downloaded and checked')\n")
    from turntable2mesh.app.setupcheck import SetupCheckDialog

    monkeypatch.setattr(SetupCheckDialog, "PROBE_CMD", [sys.executable, str(probe)])
    monkeypatch.setattr(SetupCheckDialog, "FETCH_CMD", [sys.executable, str(fetch)])
    win = _build(qtbot)
    win.open_setup_check()  # the quick result at once, then the full check in a child
    dlg = win.setup_dialog
    qtbot.waitUntil(lambda: dlg.proc is None and dlg.full_done, timeout=JOB_MS)
    names = [r.item.name for r in dlg.rows]
    assert names[0] == "Masking models (sam2)" and "COLMAP" in names and "Brush" not in names
    assert dlg.status.text().startswith("1 missing")
    assert dlg.fetch_btn.isVisible()
    dlg.full_done = False
    dlg.fetch_btn.click()
    assert "Downloading" in dlg.status.text() and dlg.output.isVisible()
    qtbot.waitUntil(lambda: dlg.full_done and dlg.proc is None, timeout=JOB_MS)
    assert "downloaded and checked" in dlg.output.toPlainText()
    # a failed download says so, its last line one hover away (and in the output pane)
    fetch.write_text("import sys\nprint('sam2: network unreachable')\nsys.exit(1)\n")
    dlg.fetch_btn.click()
    qtbot.waitUntil(lambda: dlg.proc is None and "Download failed" in dlg.status.text(),
                    timeout=JOB_MS)  # fmt: skip
    assert "network unreachable" in dlg.status.toolTip()


def test_probe_error_is_shown_in_words(qtbot, tools):
    win = _build(qtbot)
    from turntable2mesh.app.setupcheck import SetupCheckDialog

    dlg = SetupCheckDialog(win.colours, win)
    dlg.show_result({"error": "the setup check gave no result"})
    assert dlg.status.text() == "Check failed. See log."
    assert "gave no result" in dlg.status.toolTip()
    dlg.show_result({"checks": []})
    assert dlg.status.text() == "All installed."


def test_projects_folder_asked_once_in_the_new_project_panel(qtbot, tmp_path, monkeypatch, tools):
    good = exif.ExifInfo(camera="Canon EOS R8", lens="RF50mm", focal_mm=50.0)
    _fake_exif(monkeypatch, [good])
    photos = _photos(tmp_path / "shoot", sub=False)
    win = _build(qtbot)
    panel = win.import_screen.new_panel
    panel.load(photos)
    assert panel.where_btn.isVisible() and not panel.prepare_btn.isEnabled()
    assert panel.message.text() == "Choose projects folder. Asked once."
    assert panel.message.toolTip().startswith("Choose where new projects go")
    assert "projects_root" not in panel.message.text()  # no config key names on screen
    panel.choose_projects_folder(tmp_path / "work")
    assert panel.root.text() == str((tmp_path / "work").resolve() / "shoot")
    assert panel.prepare_btn.isEnabled() and not panel.where_btn.isVisible()
    # the next start: not asked again
    win2 = _build(qtbot)
    p2 = win2.import_screen.new_panel
    p2.load(_photos(tmp_path / "second", sub=False))
    assert p2.root.text() == str((tmp_path / "work").resolve() / "second")
    assert not p2.where_btn.isVisible() and p2.prepare_btn.isEnabled()


def test_the_no_config_line_shows_once_in_the_log_pane(qtbot, tools):
    win = _build(qtbot)
    lg = logging.getLogger("turntable2mesh.core.config")
    before = win.log_view.toPlainText().count("using defaults at the test")
    for _ in range(5):
        lg.info("no user config at /x; using defaults at the test")
    assert win.log_view.toPlainText().count("using defaults at the test") == before + 1
    other = logging.getLogger("turntable2mesh.app.test")
    other.info("repeat me")
    other.info("repeat me")
    assert win.log_view.toPlainText().count("repeat me") == 2  # other loggers unchanged
