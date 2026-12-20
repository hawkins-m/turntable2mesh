"""ui2-7 D: a folded panel shrinks to its header and the open panels take the room; all folded,
the headers sit together at the top. A column of panels (stack) and a splitter with one panel
per pane (fold_split, the Masks screen). Offscreen."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _state_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _bottom(s) -> int:
    last = s.frame if s.is_open() else s.head
    return last.mapTo(s.window(), last.rect().bottomLeft()).y()


def _top(s) -> int:
    return s.mapTo(s.window(), s.rect().topLeft()).y()


def test_stack_closes_up_and_fills(qtbot):
    from PySide6.QtWidgets import QLabel, QListWidget, QVBoxLayout, QWidget

    from turntable2mesh.app.panels import Section, stack

    w = QWidget()
    lay = QVBoxLayout(w)
    secs = [Section("One", QLabel("a")), Section("List", QListWidget(), fill=True),
            Section("Three", QLabel("c"))]  # fmt: skip
    for s in secs:
        lay.addWidget(s)
    stack(lay, secs)
    qtbot.addWidget(w)
    w.resize(400, 700)
    w.show()
    qtbot.waitExposed(w)
    row = secs[0].head.height()

    def gaps():
        shown = sorted(secs, key=_top)
        between = [_top(b) - _bottom(a) for a, b in zip(shown, shown[1:], strict=False)]
        return between, w.height() - _bottom(shown[-1])

    for folded in ([], [0], [1], [2]):
        for i, s in enumerate(secs):
            s.set_open(i not in folded)
        qtbot.wait(20)
        between, below = gaps()
        assert max(between) <= row and below <= row, (folded, between, below)
    for s in secs:
        s.set_open(False)
    qtbot.wait(20)
    between, below = gaps()
    assert max(between) <= row and _top(secs[0]) <= row  # the headers together at the top
    assert below > 400


def test_masks_folded_panel_gives_its_room_to_the_other(qtbot, project):  # noqa: F811
    from turntable2mesh.app.main import build
    from turntable2mesh.app.steps import NAMES

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    win.steps.setCurrentRow(NAMES.index("Masks"))
    ms = win.masks_screen
    fl, al = ms.flag_section, ms.all_section
    qtbot.wait(50)
    top0 = _top(fl)
    fl.set_open(False)
    qtbot.wait(50)
    assert _top(al) - _bottom(fl) <= 2 * fl.head.height()  # All frames moved up under it
    al.set_open(False)
    qtbot.wait(50)
    assert abs(_top(fl) - top0) <= fl.head.height()  # all folded: still at the top
    assert _top(al) - _bottom(fl) <= 2 * fl.head.height()
    fl.set_open(True)
    al.set_open(True)
    qtbot.wait(50)
    assert _top(al) - _bottom(fl) <= 2 * fl.head.height()


from test_masks_screen import project  # noqa: E402, F401 (fixture)
