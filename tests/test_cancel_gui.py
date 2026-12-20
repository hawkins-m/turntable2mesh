"""cancel.gui: a SIGTERM that arrives while a picker window is still being built (before its
event loop runs) must still close it (2026-11-21: under heavy CPU load the app's Cancel was lost
and the picker stayed open)."""

from __future__ import annotations

import os

import pytest

from turntable2mesh.core import cancel

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_show_is_skipped_when_the_cancel_came_first(monkeypatch):
    import matplotlib.pyplot as plt

    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append("shown"))
    with pytest.raises(cancel.Cancelled):
        with cancel.gui():
            cancel.gui_cancelled = True  # what the handler sets before the window exists
            plt.show()  # the picker's run(): must not open (no loop that nobody can quit)
    assert calls == []
    # handled: the flag is cleared, so later Qt loops in this process aren't quit at once
    # (2026-11-21: left set, it failed 12 Qt tests later in the suite)
    assert cancel.gui_cancelled is False


# qapp.exec(), and every timer that can call exit() stopped before the test ends: exit() with no
# exec() running sets Qt's quit flag, which only exec() clears, and every later event loop in the
# suite (pytest-qt's waits) then returns at once (2026-11-21: a 5 s guard firing after this test
# failed 12 Qt tests later in the suite).


def test_the_wake_timer_quits_a_loop_started_after_the_cancel(qapp):
    from PySide6.QtCore import QTimer

    cancel.gui_cancelled = True  # handled just before the loop started: exit() was a no-op
    try:
        t = cancel.keep_python_awake(10)
        guard = QTimer()  # a hang would end here instead; stopped below, so it can't fire later
        guard.setSingleShot(True)
        guard.timeout.connect(lambda: qapp.exit(99))
        guard.start(5000)
        code = qapp.exec()
        guard.stop()
        t.stop()
    finally:
        cancel.gui_cancelled = False
    assert code == cancel.EXIT_CANCELLED


def test_the_wake_timer_does_nothing_without_a_cancel(qapp):
    from PySide6.QtCore import QTimer

    cancel.gui_cancelled = False
    t = cancel.keep_python_awake(10)
    end = QTimer()
    end.setSingleShot(True)
    end.timeout.connect(lambda: qapp.exit(7))
    end.start(200)
    assert qapp.exec() == 7
    end.stop()
    t.stop()
