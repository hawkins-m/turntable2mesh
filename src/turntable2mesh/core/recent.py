"""Recently opened projects, newest first, for the app's start screen. Kept in the user state folder
(core/desktop.state_home: ~/.local/state/turntable2mesh/recent.json), never in a project."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from turntable2mesh.core.desktop import state_home

log = logging.getLogger(__name__)

LIMIT = 10


def path() -> Path:
    return state_home() / "recent.json"


def _read() -> list[str]:
    try:
        d = json.loads(path().read_text())
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        log.warning("recent projects list unreadable (%s): starting a new one", e)
        return []
    items = d.get("projects", []) if isinstance(d, dict) else []
    return [str(p) for p in items if isinstance(p, str)]


def load(existing_only: bool = True) -> list[Path]:
    """The recent project folders, newest first; ones that are gone (or no longer projects) are
    left out of the list shown, and stay out once the list is next written."""
    out = [Path(p) for p in _read()]
    if existing_only:
        out = [p for p in out if (p / "project.toml").is_file()]
    return out


def add(folder: Path) -> list[Path]:
    """Put `folder` first (once), drop missing folders, keep LIMIT; written atomically."""
    f = str(Path(folder).expanduser().resolve())
    items = [f] + [p for p in _read() if p != f and (Path(p) / "project.toml").is_file()]
    items = items[:LIMIT]
    p = path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"format": 1, "projects": items}, indent=1) + "\n")
        os.replace(tmp, p)
    except OSError as e:  # a read-only home never stops a project from opening
        log.warning("recent projects list not saved (%s)", e)
    return [Path(x) for x in items]


def forget(folder: Path) -> None:
    f = str(Path(folder).expanduser().resolve())
    items = [p for p in _read() if p != f]
    p = path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"format": 1, "projects": items}, indent=1) + "\n")
    except OSError as e:
        log.warning("recent projects list not saved (%s)", e)
