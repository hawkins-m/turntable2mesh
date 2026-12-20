"""Logging setup: console for the CLI, plus a log file per command in the project."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_console(verbose: bool = False) -> None:
    root = logging.getLogger()
    if any(getattr(h, "_t2m_console", False) for h in root.handlers):
        return
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(levelname)-7s %(message)s"))
    h._t2m_console = True  # type: ignore[attr-defined]
    root.addHandler(h)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)


def add_project_log(reports_dir: Path, command: str) -> Path:
    """Log everything (DEBUG) for this command to 50_reports/logs/<command>-<time>.log."""
    d = reports_dir / "logs"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{command}-{datetime.now():%Y%m%d-%H%M%S}.log"
    h = logging.FileHandler(path)
    h.setFormatter(logging.Formatter(FMT))
    h.setLevel(logging.DEBUG)
    root = logging.getLogger()
    root.addHandler(h)
    if root.level > logging.DEBUG:
        for other in root.handlers:
            if getattr(other, "_t2m_console", False):
                other.setLevel(root.level)
        root.setLevel(logging.DEBUG)
    return path


# Qt prints "qt.qpa.wayland.textinput ... disableSurface" on every focus change under Wayland
# (harmless; owner, 2026-11-20). Rules the user already set come first, so theirs still apply.
QT_QUIET_RULES = ("qt.qpa.wayland.textinput=false",)


def quiet_qt_logs(env: dict[str, str] | None = None) -> None:
    """Turn off Qt's harmless Wayland text-input lines. Call before the first QApplication
    (the picker's matplotlib QtAgg window, the app); child processes inherit it."""
    import os

    env = os.environ if env is None else env
    have = [r for r in env.get("QT_LOGGING_RULES", "").split(";") if r.strip()]
    add = [r for r in QT_QUIET_RULES if r.split("=")[0] not in {h.split("=")[0] for h in have}]
    if add:
        env["QT_LOGGING_RULES"] = ";".join(add + have)
