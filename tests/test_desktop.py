"""The desktop launcher (install-desktop / uninstall-desktop), the recent-projects list, the app log
and the startup error path. The XDG folders point at temp folders (conftest), never ~/.local."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

from turntable2mesh.core import desktop, recent
from turntable2mesh.core.project import Project

HAND_WRITTEN = """[Desktop Entry]
Type=Application
Name=turntable2mesh
Exec=/somewhere/.venv/bin/turntable2mesh app
Icon=applications-graphics
Terminal=false
"""


def _prog(tmp_path: Path, name: str = "turntable2mesh") -> list[str]:
    b = tmp_path / "bin dir" / name  # a space: Exec must quote it
    b.parent.mkdir(parents=True, exist_ok=True)
    b.write_text("#!/bin/sh\n")
    b.chmod(0o755)
    return [str(b)]


def _fields(text: str) -> dict[str, str]:
    return dict(ln.split("=", 1) for ln in text.splitlines() if "=" in ln)


def test_folders_follow_xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "s"))
    assert desktop.entry_path() == tmp_path / "d/applications/turntable2mesh.desktop"
    assert desktop.icon_path() == tmp_path / "d/icons/hicolor/scalable/apps/turntable2mesh.svg"
    assert desktop.state_home() == tmp_path / "s/turntable2mesh"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert desktop.data_home() == Path("~/.local/share").expanduser()


def test_icon_ships_and_is_svg():
    src = desktop.icon_source()
    assert src.is_file()
    root = ElementTree.parse(src).getroot()
    assert root.tag.endswith("svg") and root.get("viewBox") == "0 0 256 256"
    assert "<text" not in src.read_text()  # no name or lettering in the icon


def test_install_writes_entry_and_icon(tmp_path):
    prog = _prog(tmp_path)
    r = desktop.install(prog)
    f = _fields(r.entry.read_text())
    assert f["Exec"] == f'"{prog[0]}" app' and f["TryExec"] == prog[0]
    assert f["Icon"] == "turntable2mesh" and f["Terminal"] == "false"
    assert f["Type"] == "Application" and f[desktop.MARKER] == "true"
    assert f["StartupWMClass"] == "turntable2mesh"
    assert r.icon.read_bytes() == desktop.icon_source().read_bytes()
    assert r.png == desktop.png_path()
    rel = r.png.relative_to(desktop.data_home()).as_posix()
    assert rel == "icons/hicolor/256x256/apps/turntable2mesh.png"
    from PIL import Image

    with Image.open(r.png) as im:
        assert im.size == (256, 256) and im.mode == "RGBA"
        assert im.getpixel((128, 128))[3] == 255 and im.getpixel((0, 0))[3] == 0  # rounded corner
    assert r.replaced is None and r.kept_copy is None
    assert os.access(r.entry, os.X_OK)
    assert not list(r.entry.parent.glob("*.tmp"))


def test_install_replaces_hand_written_entry_and_keeps_its_text(tmp_path):
    desktop.entry_path().parent.mkdir(parents=True)
    desktop.entry_path().write_text(HAND_WRITTEN)
    r = desktop.install(_prog(tmp_path))
    assert r.replaced == "hand-written"
    assert r.kept_copy.read_text() == HAND_WRITTEN
    assert r.kept_copy.parent == desktop.state_home()
    assert desktop.is_ours(r.entry.read_text())
    r2 = desktop.install(_prog(tmp_path))  # again: ours, nothing kept
    assert r2.replaced == "ours" and r2.kept_copy is None


def test_running_program_is_the_console_script(tmp_path, monkeypatch):
    prog = _prog(tmp_path)
    monkeypatch.setattr(sys, "argv", [prog[0], "install-desktop"])
    assert desktop.running_program() == prog
    monkeypatch.setattr(sys, "argv", ["/x/cli.py", "install-desktop"])  # python -m: the module
    assert desktop.running_program() == [os.path.abspath(sys.executable), "-m",
                                         "turntable2mesh.cli"]  # fmt: skip


def test_exec_quoting_per_spec():
    assert desktop._exec_quote("/a/b") == "/a/b"
    assert desktop._exec_quote("/a b/c") == '"/a b/c"'
    assert desktop._exec_quote('/a"$`\\') == '"/a\\"\\$\\`\\\\"'


def test_uninstall_removes_only_ours(tmp_path):
    desktop.install(_prog(tmp_path))
    r = desktop.uninstall()
    assert set(r.removed) == {desktop.entry_path(), desktop.icon_path(), desktop.png_path()}
    assert not desktop.png_path().exists()
    assert not desktop.entry_path().exists() and not desktop.icon_path().exists()
    desktop.entry_path().write_text(HAND_WRITTEN)
    r = desktop.uninstall()
    assert r.removed == [] and desktop.entry_path().exists() and "--force" in r.notes[0]
    r = desktop.uninstall(force=True)
    assert r.removed == [desktop.entry_path()]


def test_cli_install_and_uninstall(tmp_path):
    # a subprocess (as the real command runs): no CLI log handler left on this test process
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    def cli(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "turntable2mesh.cli", *a], env=env,
                              capture_output=True, text=True, timeout=120)  # fmt: skip

    desktop.entry_path().parent.mkdir(parents=True)
    desktop.entry_path().write_text(HAND_WRITTEN)
    r = cli("install-desktop")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "menu entry:" in r.stdout and "replaced the entry that was there" in r.stdout
    assert f"Exec={os.path.abspath(sys.executable)} -m turntable2mesh.cli app" in r.stdout
    assert "app log:" in r.stdout
    r = cli("uninstall-desktop")
    assert r.returncode == 0 and r.stdout.count("removed ") == 3  # entry, SVG, PNG
    r = cli("uninstall-desktop")
    assert "nothing to remove" in r.stdout


def _proj(tmp_path: Path, name: str) -> Path:
    (tmp_path / "photos").mkdir(exist_ok=True)
    return Project.create(tmp_path / name, tmp_path / "photos").root


def test_recent_newest_first_unique_limited_and_pruned(tmp_path):
    ps = [_proj(tmp_path, f"p{i}") for i in range(12)]
    for p in ps:
        recent.add(p)
    recent.add(ps[3])
    got = recent.load()
    assert got[0] == ps[3].resolve() and len(got) == recent.LIMIT
    assert len(set(got)) == len(got)
    (ps[11] / "project.toml").unlink()  # gone: not shown, dropped at the next write
    assert ps[11].resolve() not in recent.load()
    recent.add(ps[0])
    assert str(ps[11].resolve()) not in recent.path().read_text()
    recent.forget(ps[0])
    assert ps[0].resolve() not in recent.load()


def test_recent_unreadable_file_starts_over(tmp_path):
    recent.path().parent.mkdir(parents=True, exist_ok=True)
    recent.path().write_text("{not json")
    assert recent.load() == []
    recent.add(_proj(tmp_path, "p"))
    assert len(recent.load()) == 1


def test_app_log_written_once(tmp_path):
    import logging

    p = desktop.start_app_log()
    assert desktop.start_app_log() == p  # a second call adds no second handler
    logging.getLogger("turntable2mesh.test").warning("hello from the test")
    for h in logging.getLogger("turntable2mesh").handlers:
        h.flush()
    text = p.read_text()
    assert "app start:" in text and "hello from the test" in text
    lg = logging.getLogger("turntable2mesh")
    for h in [h for h in lg.handlers if getattr(h, "_t2m_app_log", False)]:
        lg.removeHandler(h)
        h.close()


# --- the window: recent list on the start screen, startup failures --------------------------

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_start_screen_lists_recent_projects_and_opens_one(qtbot, tmp_path):
    pytest.importorskip("PySide6")
    from turntable2mesh.app.main import build

    a, b = _proj(tmp_path, "alpha"), _proj(tmp_path, "beta")
    recent.add(a)
    recent.add(b)
    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    lst = win.import_screen.recent_list
    assert not lst.isHidden() and lst.count() == 2
    assert lst.item(0).text().startswith("beta")
    lst.itemClicked.emit(lst.item(1))  # one click opens alpha
    assert win.root == a.resolve()
    assert [lst.item(i).text().split()[0] for i in range(lst.count())] == ["beta"]
    assert recent.load()[0] == a.resolve()


def test_start_screen_without_recent_projects_hides_the_list(qtbot):
    pytest.importorskip("PySide6")
    from turntable2mesh.app.main import build

    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    assert win.import_screen.recent_list.isHidden()
    assert win.import_screen.recent_title.isHidden()


def test_startup_failure_is_logged_and_reported(monkeypatch, capsys):
    pytest.importorskip("PySide6")
    import turntable2mesh.app.main as M

    def boom(*a, **k):
        raise RuntimeError("theme file broken")

    monkeypatch.setattr(M, "build", boom)
    assert M.run() == 1
    err = capsys.readouterr().err
    assert "didn't start" in err and "theme file broken" in err and "app.log" in err
    log = desktop.app_log_path().read_text()
    assert "the app didn't start" in log and "RuntimeError: theme file broken" in log
    lg = __import__("logging").getLogger("turntable2mesh")
    for h in [h for h in lg.handlers if getattr(h, "_t2m_app_log", False)]:
        lg.removeHandler(h)
        h.close()


def test_a_stale_icon_cache_that_cant_be_rebuilt_is_removed(tmp_path, monkeypatch):
    """Another app's icon whose name has a space makes gtk-update-icon-cache refuse to rebuild;
    the old cache would hide the new icon (the owner's generic launcher icon, 2026-11-26)."""
    cache = desktop.data_home() / "icons" / "hicolor" / "icon-theme.cache"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(b"old cache without our icon")
    real_which = shutil.which

    def fake_run(cmd, **kw):
        rc = 1 if cmd[0] == "gtk-update-icon-cache" else 0
        return subprocess.CompletedProcess(cmd, rc, "", "The generated cache was invalid.")

    monkeypatch.setattr(
        desktop.shutil,
        "which",
        lambda c: (
            "/usr/bin/" + c
            if c in ("gtk-update-icon-cache", "update-desktop-database")
            else real_which(c)
        ),
    )
    notes: list[str] = []
    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    desktop._refresh_caches(notes)
    assert not cache.exists()
    assert len(notes) == 1 and "removed the old cache" in notes[0]
