"""Stage 2 of the window build (owner, 2026-12-11): a status bar naming the mouse and keys,
denser type, folding panels, the log folded to one line, tooltips naming the key, the wording
rule on every screen, and every screen whole at 1280 x 800 and 1920 x 1080."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from test_masks_screen import project  # noqa: E402,F401 - the synthetic project fixture

# Texts kept longer than the rule, with the reason (mark 2a): (where, start of the text)
KEPT_LONGER: dict[str, str] = {}


def _win(qtbot, root, size=(1920, 1080)):
    from turntable2mesh.app.main import build

    _, win = build(root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(*size)
    win.show()
    qtbot.waitExposed(win)
    return win


def _screens(win):
    from turntable2mesh.app.steps import NAMES

    for i, name in enumerate(NAMES):
        win.steps.setCurrentRow(i)
        yield name, win.stack.currentWidget()


def test_log_folded_by_default_one_click_and_remembered(qtbot, project):  # noqa: F811
    win = _win(qtbot, project.root)
    assert win.log_btn.isVisible() and not win.log_view.isVisible()
    assert "Ctrl Space" in win.log_btn.toolTip()
    win.log_btn.click()  # one click
    assert win.log_view.isVisible()
    win.close()
    win2 = _win(qtbot, project.root)  # remembered across starts
    assert win2.log_view.isVisible()
    win2.show_log(False)
    assert not win2.log_view.isVisible() and not win2.log_btn.isChecked()


def test_every_screen_names_its_keys_in_the_status_bar(qtbot, project):  # noqa: F811
    win = _win(qtbot, project.root)
    for name, _ in _screens(win):
        texts = win.hint_bar.texts()
        assert texts, name
        assert any("Ctrl Space" in t for t in texts), (name, texts)
    win.steps.setCurrentRow(5)  # Process: start and results keys
    assert any("Ctrl Enter" in t for t in win.hint_bar.texts())


def test_panels_fold_and_remember(qtbot, project):  # noqa: F811
    from turntable2mesh.app.panels import Section

    win = _win(qtbot, project.root)
    win.steps.setCurrentRow(5)
    secs = [s for s in win.process_screen.findChildren(Section) if s.key]
    assert secs
    s = secs[0]
    was = s.is_open()
    s.head.click()
    assert s.is_open() != was
    win.close()
    win2 = _win(qtbot, project.root)
    again = [x for x in win2.process_screen.findChildren(Section) if x.key == s.key][0]
    assert again.is_open() != was


def test_tooltips_name_the_key(qtbot, project):  # noqa: F811
    win = _win(qtbot, project.root)
    assert "Ctrl Enter" in win.process_screen.start_btn.toolTip()
    assert "Ctrl S" in win.setup_screen.save_btn.toolTip()
    fp = win.fix_page
    for name, b in fp.tool_buttons.items():
        assert "<code>" in b.toolTip(), name


def test_time_reads_min():
    from turntable2mesh.app.widgets import duration

    assert duration(42) == "42 s"
    assert duration(144) == "2 min 24 s"
    assert duration(4260) == "1 h 11 min"


def test_wording_rule_checker():
    from turntable2mesh.app.wording import breaks

    assert breaks("Save", "button") is None
    assert breaks("Save the anchors now", "button")
    assert breaks("298 frames · 10 rings · 2 need you", "label") is None
    assert breaks("Masks are not made yet so this frame cannot be fixed here", "label")
    assert breaks("Rings not confirmed. Confirm them on Groups.", "problem") is None
    assert breaks("about 4 m 12 s left", "label") == "time reads min"
    assert breaks("<b>Autofix suggests another mask</b><br>+12 px, −3 px", "label") is None


def _wording_breaks(win) -> list[tuple[str, str, str, str]]:
    from turntable2mesh.app.wording import breaks, widget_texts

    out = []
    for name, screen in _screens(win):
        for kind, text, where in widget_texts(screen):
            why = breaks(text, kind)
            if why and not any(text.startswith(k) for k in KEPT_LONGER.values()):
                out.append((name, where, text, why))
    for kind, text, where in widget_texts(win.job_panel) + widget_texts(win.statusBar()):
        why = breaks(text, kind)
        if why:
            out.append(("window", where, text, why))
    return out


def _nothing_installed(monkeypatch, tmp_path):
    """This machine as a fresh one: no COLMAP, ExifTool, OpenMVS, Blender or Brush, no PyTorch or
    SAM 2, no models (2026-12-15: the release check's fresh machine showed a 7-word Import
    banner that this machine never shows, since nothing is missing here)."""
    import importlib.util

    from turntable2mesh.core import config as C

    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))
    cfg = Path(C.CONFIG_PATH)
    progs = ("colmap", "exiftool", "blender", "brush", "openmvs_dir")
    cfg.write_text(cfg.read_text() + f'model_cache = "{tmp_path / "no-models"}"\n[binaries]\n'
                   + "".join(f'{k} = "/nonexistent/{k}"\n' for k in progs))  # fmt: skip
    monkeypatch.delenv("TURNTABLE2MESH_OPENMVS", raising=False)
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name in ("torch", "sam2") else real(name, *a),
    )


@pytest.mark.parametrize("machine", ["this", "nothing installed"])
def test_no_on_screen_text_breaks_the_wording_rule(qtbot, project, machine, monkeypatch,  # noqa: F811
                                                    tmp_path):  # fmt: skip
    if machine == "nothing installed":
        _nothing_installed(monkeypatch, tmp_path)
    win = _win(qtbot, project.root)
    if machine == "nothing installed":  # every required thing is named missing
        names = [i.name for i in win.import_screen.setup_banner.missing]
        assert names == ["COLMAP", "ExifTool", "PyTorch", "Masking software", "Masking models"]
        assert win.import_screen.setup_banner.text.text()
    assert _wording_breaks(win) == []


def _cut_off(win) -> list[str]:
    """Visible text widgets narrower than their text, or outside the window."""
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QAbstractButton, QAbstractScrollArea, QLabel

    from turntable2mesh.app.widgets import ElidedLabel

    bad = []
    full = QRect(0, 0, win.width(), win.height())
    for w in win.findChildren(QLabel) + win.findChildren(QAbstractButton):
        if not w.isVisible() or isinstance(w, ElidedLabel) or not (w.text() or "").strip():
            continue
        p = w.parentWidget()
        in_scroll = False
        while p is not None and p is not win:
            if isinstance(p, QAbstractScrollArea):
                in_scroll = True
                break
            p = p.parentWidget()
        r = QRect(w.mapTo(win, w.rect().topLeft()), w.size())
        if not in_scroll and not full.contains(r):
            bad.append(f"outside: {w.objectName() or type(w).__name__} {w.text()[:30]!r}")
        if isinstance(w, QLabel) and w.wordWrap():
            continue
        if w.width() + 2 < w.minimumSizeHint().width():
            bad.append(f"narrow: {w.objectName() or type(w).__name__} {w.text()[:30]!r} "
                       f"{w.width()} < {w.minimumSizeHint().width()}")  # fmt: skip
    return bad


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
def test_every_screen_whole_at_size(qtbot, project, size):  # noqa: F811
    win = _win(qtbot, project.root, size)
    assert win.minimumSizeHint().width() <= size[0]
    assert win.minimumSizeHint().height() <= size[1]
    for name, _ in _screens(win):
        qtbot.wait(20)
        assert (win.width(), win.height()) == size, name
        assert _cut_off(win) == [], name
