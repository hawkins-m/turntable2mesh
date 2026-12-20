"""Picker lock: one picker or per-frame cut per ring, seen by the app and the CLI alike (S7).

A picker window (`prompt`, `prompt --correct`, `prompt --frame-cut`) holds a running record
`manifests/running/picker.<ring>.json` for as long as it is open: PID with its start time, start,
ring, mode, command. It is removed when the command ends, however it ends (closed, saved, an
error, SIGTERM). The per-frame cut locks its ring. The anchor and correction pickers can move to
other rings (n / p), so they lock every ring (`picker.all.json`).

While a live record exists, the CLI and the app refuse a second picker or cut on that ring, and
any job that would write or read that ring's masks (`blocks_job`). A record whose PID is gone (or
is now another process: start time checked) is stale: reported and removed. Liveness is checked
by PID only, never by a process-name match.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from turntable2mesh.core.project import Project
from turntable2mesh.core.running import is_live, now, pid_start_ticks, running_dir

log = logging.getLogger(__name__)

STAGE = "picker"
ALL = "all"  # the record of a picker that can move between rings
MODE_NAMES = {"anchor": "anchor picker", "correct": "correction picker",
              "frame_cut": "per-frame cut"}  # fmt: skip
# jobs refused while a picker is open: `mask`, `autofix` and `review` may name rings (--ring);
# the rest read or write every ring's masks
RING_JOBS = {"mask", "autofix", "review"}
# group-edit moves rings' frames and remaps their clicks, so no picker may hold them meanwhile
PROJECT_JOBS = {"add", "backdrop", "previews", "run", "export", "fullres", "mesh", "splat", "cull",
                "flags", "audit", "solve", "prepare", "ingest", "group-edit",
                "convert-clicks"}  # fmt: skip


class PickerBusy(RuntimeError):
    pass


def lock_ring(mode: str, ring: str | None) -> str:
    """What a picker of `mode` locks: its ring for the per-frame cut, else every ring."""
    return ring if mode == "frame_cut" and ring else ALL


def record_path(project: Project, key: str) -> Path:
    return running_dir(project) / f"{STAGE}.{key}.json"


def scan(project: Project) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(live records, stale records). Stale ones are removed from disk and logged."""
    live, stale = [], []
    d = running_dir(project)
    for f in sorted(d.glob(f"{STAGE}.*.json")) if d.is_dir() else []:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            rec = {"ring": f.stem.split(".", 1)[1], "pid": None, "mode": "?"}
        if rec.get("pid") and is_live(rec):
            live.append(rec)
            continue
        stale.append(rec)
        f.unlink(missing_ok=True)
        log.warning("stale picker record cleared: %s on %s, PID %s is gone (started %s)",
                    MODE_NAMES.get(rec.get("mode"), rec.get("mode")), rec.get("ring"),
                    rec.get("pid"), rec.get("started", "?"))  # fmt: skip
    return live, stale


def open_rings(project: Project) -> set[str]:
    """Rings with a live picker ("all" for one that can move between rings)."""
    return {r["ring"] for r in scan(project)[0]}


def describe(rec: dict[str, Any]) -> str:
    where = "every ring" if rec.get("ring") == ALL else rec.get("ring")
    return (f"the {MODE_NAMES.get(rec.get('mode'), 'picker')} is open on {where} (PID "
            f"{rec.get('pid')}, since {rec.get('started', '?')})")  # fmt: skip


def refused(project: Project, key: str) -> str | None:
    """Why a picker locking `key` (a ring, or "all") can't open now, or None."""
    for rec in scan(project)[0]:
        if key == ALL or rec["ring"] in (key, ALL):
            return f"{describe(rec)}: one picker or cut per ring at a time"
    return None


def job_rings(command: list[str]) -> set[str] | None:
    """The rings a mask-type job names with --ring; None = every ring."""
    rings = {command[i + 1] for i, a in enumerate(command[:-1]) if a == "--ring"}
    return rings or None


def blocks_job(command: list[str], rings_open: set[str]) -> str | None:
    """Why `command` (CLI arguments, command name first) can't start while pickers are open on
    `rings_open` ("all" = every ring), or None."""
    if not command or not rings_open:
        return None
    name = command[0]
    shown = "every ring" if ALL in rings_open else ", ".join(sorted(rings_open))
    if name == "prompt" and "--undo" in command:
        return f"a picker is open on {shown}: close it before undoing a save"
    if name in RING_JOBS:
        rings = job_rings(command)
        hit = rings is None or ALL in rings_open or bool(rings & rings_open)
        if hit:
            on = (
                shown
                if rings is None or ALL in rings_open
                else ", ".join(sorted(rings & rings_open))
            )
            return f"a picker is open on {on}: close it before running {name} on that ring"
    if name == "group-edit":
        return (f"a picker is open on {shown}: close it before changing the rings (an edit "
                "moves frames and their clicks)")  # fmt: skip
    if name in PROJECT_JOBS:
        return (f"a picker is open on {shown}: {name} reads every ring's masks, so it waits "
                "until the picker is closed")  # fmt: skip
    return None


def check_job(project: Project, command: list[str]) -> str | None:
    """The CLI's check before a job: why it can't run now (a live picker), or None. Stale
    records are cleared on the way."""
    rings = open_rings(project)
    return blocks_job(command, rings) if rings else None


def acquire(project: Project, mode: str, ring: str | None) -> Path:
    """Take the lock for a picker that isn't a `with` block (the app's edit canvas, S10a):
    raises PickerBusy like hold(); give it back with release()."""
    cm = hold(project, mode, ring)
    path = cm.__enter__()
    _held[path] = cm
    return path


def release(path: Path) -> None:
    cm = _held.pop(path, None)
    if cm is not None:
        cm.__exit__(None, None, None)


_held: dict[Path, Any] = {}


@contextmanager
def hold(project: Project, mode: str, ring: str | None) -> Iterator[Path]:
    """The record of an open picker: refused when one already holds that ring, written on
    enter, removed on exit however the picker ends."""
    key = lock_ring(mode, ring)
    why = refused(project, key)
    if why:
        raise PickerBusy(why)
    pid = os.getpid()
    path = record_path(project, key)
    rec = {"stage": STAGE, "unit": key, "ring": key, "mode": mode, "pid": pid,
           "pid_start_ticks": pid_start_ticks(pid), "started": now(),
           "command": " ".join(sys.argv[1:])[:500], "status": "running",
           "project": str(project.root)}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    try:  # created only if absent: two pickers started at once on one ring can't both win
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        why = refused(project, key)  # clears it if stale
        if why:
            raise PickerBusy(why) from None
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f, indent=1)
    try:
        yield path
    finally:
        try:
            cur = json.loads(path.read_text())
        except (OSError, ValueError):
            cur = None
        if cur is not None and cur.get("pid") == pid:  # never remove another picker's record
            path.unlink(missing_ok=True)
