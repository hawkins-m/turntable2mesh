"""Clean cancel on SIGTERM.

The CLI installs a handler: SIGTERM stops the process's child programs (OpenMVS, COLMAP, the GPU
worker) and raises `Cancelled` in the main thread. `Cancelled` is a SystemExit with code 143
(128 + SIGTERM), so a stage's `except Exception` doesn't swallow it and the process exits with
that code and no traceback. On the way out, `run_cached` writes no finished manifest (the unit
reads as stale, as after any interruption) and leaves the output files already on disk alone;
a mesh job marks its running record "cancelled". Send SIGTERM to the command's own PID, never
by a name match.
"""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)
EXIT_CANCELLED = 128 + signal.SIGTERM  # 143


class Cancelled(SystemExit):
    def __init__(self, why: str = "SIGTERM") -> None:
        super().__init__(EXIT_CANCELLED)
        self.why = why

    def __str__(self) -> str:
        return f"cancelled ({self.why})"


_cancelling = False
_deferred = 0  # inside deferred(): a SIGTERM waits until the block ends
_pending = False
_gui = False  # inside gui(): a SIGTERM quits the Qt event loop instead of raising
gui_cancelled = False


def children(pid: int) -> list[int]:
    """All descendants of `pid` (Linux /proc), deepest last."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for task in Path(f"/proc/{p}/task").glob("*"):
            try:
                kids = [int(c) for c in (task / "children").read_text().split()]
            except (OSError, ValueError):
                continue
            out += kids
            todo += kids
    return out


def stop_children() -> list[int]:
    """SIGTERM to every descendant of this process; returns their PIDs."""
    pids = children(os.getpid())
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return pids


def _on_sigterm(signum, frame) -> None:  # noqa: ARG001 - signal handler signature
    global _cancelling, _pending, gui_cancelled
    if _cancelling:  # a second SIGTERM while unwinding: keep unwinding
        return
    if _deferred:  # a save or undo is being written: finish it first (deferred())
        if not _pending:
            log.warning("SIGTERM: waiting for the save being written to finish")
        _pending = True
        return
    _cancelling = True
    from turntable2mesh.core import events

    stopped = stop_children()
    log.warning("SIGTERM: cancelling (stopped %d child process(es))", len(stopped))
    events.emit("cancelled", why="SIGTERM", children_stopped=len(stopped))
    if _gui:
        # A picker window: raising here would land in a Qt slot, which PySide reports and
        # swallows. Quit the event loop instead; gui() raises Cancelled once it has returned.
        gui_cancelled = True
        _quit_qt()
        return
    raise Cancelled("SIGTERM")


def _quit_qt() -> None:
    try:
        from PySide6.QtCore import QCoreApplication
    except ImportError:
        return
    app = QCoreApplication.instance()
    if app is not None:
        app.exit(EXIT_CANCELLED)


@contextmanager
def deferred() -> Iterator[None]:
    """Hold a SIGTERM until the block ends: a picker save or undo (snapshot, writes, record) is
    never cut off half way. The cancel then goes ahead as usual."""
    global _deferred, _pending
    _deferred += 1
    try:
        yield
    finally:
        _deferred -= 1
        if _deferred == 0 and _pending:
            _pending = False
            log.warning("SIGTERM: the save is written; cancelling now")
            _on_sigterm(signal.SIGTERM, None)


@contextmanager
def gui() -> Iterator[None]:
    """Run a picker window so that SIGTERM closes it: the event loop quits, unsaved edits in the
    window are dropped (nothing was written for them), a save being written finishes first
    (deferred()), and Cancelled (exit 143) is raised once the window has gone.

    Python runs a signal handler only when the main thread runs Python code, which a Qt event
    loop waiting for input doesn't; matplotlib wakes it for SIGINT only. So while inside, the
    first `plt.show()` starts a Qt timer whose no-op Python callback runs every 250 ms."""
    global _gui, gui_cancelled
    _gui, gui_cancelled = True, False
    restore = _wake_in_show()
    try:
        yield
    finally:
        _gui = False
        restore()
    if gui_cancelled:
        gui_cancelled = False  # handled: a later window in this process isn't cancelled
        raise Cancelled("SIGTERM")


def keep_python_awake(ms: int = 250):
    """A Qt timer whose Python callback runs every `ms`, so a pending signal handler runs, and
    which quits the event loop when a SIGTERM was handled before the loop was running (Qt
    ignores exit() then; 2026-11-21: a Cancel during a slow picker start was lost and the window
    stayed open). Needs a QApplication; returns the timer (keep a reference)."""
    from PySide6.QtCore import QTimer

    t = QTimer()
    t.setInterval(ms)
    t.timeout.connect(_quit_if_cancelled)
    t.start()
    return t


def _quit_if_cancelled() -> None:
    if gui_cancelled:
        _quit_qt()


def _wake_in_show():
    """Wrap matplotlib.pyplot.show to start keep_python_awake() before the window's loop runs;
    returns the function that puts the original back."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return lambda: None
    original = plt.show

    def show(*args, **kwargs):
        if gui_cancelled:  # SIGTERM came while the window was being built: don't open it
            return None
        timer = keep_python_awake()  # the figure exists, so the QApplication does
        try:
            return original(*args, **kwargs)
        finally:
            timer.stop()

    plt.show = show

    def restore() -> None:
        plt.show = original

    return restore


def install() -> None:
    """Install the SIGTERM handler (main thread only; the CLI calls this at start)."""
    global _cancelling
    _cancelling = False
    signal.signal(signal.SIGTERM, _on_sigterm)


def cancelling() -> bool:
    return _cancelling
