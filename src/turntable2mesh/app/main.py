"""Entry point for `turntable2mesh app [project]`, and offscreen screenshots of every screen.

Started from the desktop menu there is no terminal: the app logs to ~/.local/state/turntable2mesh/
app.log (core/desktop.start_app_log), a failure while starting shows a dialog with the log's path,
and an error raised later (in a slot) is logged and shown without closing the window."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path

log = logging.getLogger(__name__)


def _headless() -> bool:
    """No dialogs offscreen (tests, screenshots): they would wait for a click nobody makes."""
    return os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal")


def error_dialog(title: str, text: str, detail: str = "") -> None:
    """A modal error box (a QApplication is made if none exists); stderr when headless."""
    print(f"{title}: {text}\n{detail}", file=sys.stderr)
    if _headless():
        return
    from PySide6.QtWidgets import QApplication, QMessageBox

    _app = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841 - kept alive
    box = QMessageBox(QMessageBox.Icon.Critical, title, text)
    if detail:
        box.setDetailedText(detail)
    box.exec()


def _log_hint(log_path: Path | None) -> str:
    return f"\n\nThe log: {log_path}" if log_path else ""


def install_excepthook(log_path: Path | None) -> None:
    """Errors raised in Qt slots: logged with the traceback and shown; the window stays open."""
    shown = {"n": 0}

    def hook(etype, value, tb) -> None:
        detail = "".join(traceback.format_exception(etype, value, tb))
        log.error("unhandled error: %s", detail)
        if shown["n"] < 3:  # a fault that repeats on every repaint shouldn't bury the screen
            shown["n"] += 1
            text = f"{etype.__name__}: {value}" + _log_hint(log_path)
            error_dialog("turntable2mesh: error", text, detail)

    sys.excepthook = hook


def build(project: Path | None = None, use_user_theme: bool = True, user_theme: Path | None = None):
    """(QApplication, MainWindow), themed, with the project opened when given."""
    from turntable2mesh.core.logs import quiet_qt_logs

    quiet_qt_logs()  # before the QApplication; pickers started from the app inherit it
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from turntable2mesh.app import theme
    from turntable2mesh.app.window import MainWindow
    from turntable2mesh.core.desktop import APP_ID, icon_source

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_ID)
    app.setDesktopFileName(APP_ID)  # the launcher's entry: the dock groups the window under it
    app.setWindowIcon(QIcon(str(icon_source())))
    c = theme.tokens(user_theme, "dark", use_user_theme)
    theme.apply(app, c)
    win = MainWindow(c)
    if project is not None:
        win.open_project(project)
    return app, win


def screenshots(win, out: Path) -> list[Path]:
    """One PNG per screen (01_import.png …), rendered offscreen at the window's size."""
    from PySide6.QtWidgets import QApplication

    from turntable2mesh.app.steps import NAMES

    out.mkdir(parents=True, exist_ok=True)
    win.show()
    paths = []
    for i, name in enumerate(NAMES):
        win.steps.setCurrentRow(i)
        QApplication.processEvents()
        p = out / f"{i + 1:02d}_{name.lower()}.png"
        win.grab().save(str(p))
        paths.append(p)
    return paths


def run(project: Path | None = None, screenshot_dir: Path | None = None,
        default_theme: bool = False) -> int:  # fmt: skip
    from turntable2mesh.core.desktop import start_app_log

    log_path = start_app_log()
    try:
        app, win = build(project, use_user_theme=not default_theme)
    except Exception as e:  # noqa: BLE001 - every startup failure gets a dialog
        detail = traceback.format_exc()
        log.error("the app didn't start: %s", detail)
        text = f"{type(e).__name__}: {e}" + _log_hint(log_path)
        error_dialog("turntable2mesh didn't start", text, detail)
        return 1
    if screenshot_dir is not None:
        for p in screenshots(win, screenshot_dir):
            print(p)
        win.close()
        return 0
    install_excepthook(log_path)
    win.show()
    code = app.exec()
    log.info("app closed (exit %s)", code)
    return code
