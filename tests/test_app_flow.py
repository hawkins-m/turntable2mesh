"""App-wide wording and flow (owner, 2026-11-21): no internal slice names or developer terms on
screen, one plain step line at the top of every screen, at most one primary button per screen,
and the sidebar showing each step's state (done, needs you, next, waiting). Offscreen."""

from __future__ import annotations

import os
import re

import pytest
from test_masks_screen import project  # noqa: F401 (fixture)

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SLICE = re.compile(r"\bS\d{1,2}[ab]?\b")  # S6b, S10a, ...


def _texts(w):
    """Every visible string a widget tree shows: labels, buttons, menus, tooltips, table cells."""
    from PySide6.QtWidgets import QAbstractButton, QLabel, QListWidget, QTableWidget, QWidget

    out = []
    for c in [w, *w.findChildren(QWidget)]:
        out.append(c.toolTip())
        if isinstance(c, (QLabel, QAbstractButton)):
            out.append(c.text())
        menu = getattr(c, "menu", lambda: None)() if isinstance(c, QAbstractButton) else None
        if menu is not None:
            out += [t for a in menu.actions() for t in (a.text(), a.toolTip())]
        if isinstance(c, QListWidget):
            out += [c.item(i).text() for i in range(c.count())]
        if isinstance(c, QTableWidget):
            out += [c.horizontalHeaderItem(j).text() for j in range(c.columnCount())
                    if c.horizontalHeaderItem(j)]  # fmt: skip
    return [t for t in out if t]


def test_no_slice_names_step_lines_and_one_primary_button(qtbot, project):  # noqa: F811
    from PySide6.QtWidgets import QLabel, QPushButton

    from turntable2mesh.app.main import build
    from turntable2mesh.app.steps import LINES, NAMES

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    for i, name in enumerate(NAMES):
        win.steps.setCurrentRow(i)
        screen = win.stack.currentWidget()
        bad = [t for t in _texts(screen) if SLICE.search(t)]
        assert not bad, (name, bad)
        labels = screen.findChildren(QLabel)
        lines = [lab.text() for lab in labels if lab.objectName() == "stepline"]
        if name == "Fix":  # Layout 1 (2026-12-11): a header and the status bar's keys instead
            assert lines == [], name
        else:
            assert lines == [LINES[name]], name
            assert len(lines[0].split()) <= 6, lines  # owner's wording rule (2026-12-11)
        primary = [b for b in screen.findChildren(QPushButton)
                   if b.objectName() == "primary" and b.isVisible()]  # fmt: skip
        assert len(primary) <= 1, (name, [b.text() for b in primary])
    bad = [t for t in _texts(win.job_panel) + _texts(win.steps) if SLICE.search(t)]
    assert not bad
    assert LINES["Masks"] == "Check masks, fix flagged frames"


def test_import_has_one_primary_button_and_prepare_takes_over(qtbot):
    from turntable2mesh.app.main import build

    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    imp = win.import_screen
    assert imp.new_btn.text() == "Photo folder…" and imp.new_btn.objectName() == "primary"
    assert imp.open_btn.objectName() != "primary"
    imp.primary_to_prepare(True)  # a folder was chosen: Prepare is the one to press now
    assert imp.new_btn.objectName() != "primary"
    imp.new_panel.closed.emit()
    assert imp.new_btn.objectName() == "primary"


def test_sidebar_states(qtbot, project):  # noqa: F811
    from turntable2mesh.app import steps as ST
    from turntable2mesh.app.main import build
    from turntable2mesh.app.window import STATE_ROLE

    none = ST.states(None)
    assert none["Import"].state == ST.NEXT
    assert {none[n].state for n in ST.NAMES[1:]} == {ST.WAITING}
    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    st = win.step_states
    assert st["Import"].state == ST.DONE
    assert st["Setup"].state == ST.NEEDS and "diameter" in st["Setup"].why
    assert st["Masks"].state in (ST.NEEDS, ST.WAITING, ST.DONE)
    shown = [win.steps.item(i).data(STATE_ROLE).state for i in range(6)]
    assert shown == [st[n].state for n in ST.NAMES]
    assert win.steps.item(1).toolTip().startswith("Setup: needs you")
    project.set_turntable_diameter("19 cm")
    project.save_meta()
    win.refresh_steps()
    assert win.step_states["Setup"].state == ST.DONE
    win.grab()  # the delegate paints every row
