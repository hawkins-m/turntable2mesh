"""Running records: one JSON file per stage unit while it runs.

`manifests/running/<stage>[.<unit>].json` holds the PID (with its start time, so a reused PID
isn't mistaken for the job), start time, current step, log path, events file and command. It is
removed when the unit finishes; on failure it stays with status "failed" (or "cancelled" after
SIGTERM) and "finished". `run_cached` writes one for every stage; the mesh stages write their own
richer one (RAM wait, machine-wide copy for the OpenMVS one-at-a-time guard, stages/mesh.py).

Only Linux /proc is used to read process start times. No Qt here.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)

_stack: list[UnitRecord] = []  # the records this process has open, innermost last


def running_dir(project: Project) -> Path:
    return project.root / "manifests" / "running"


def record_path(project: Project, stage: str, unit: str | None) -> Path:
    return running_dir(project) / (f"{stage}.{unit}.json" if unit else f"{stage}.json")


def pid_start_ticks(pid: int) -> int | None:
    """Process start time (clock ticks since boot, /proc/<pid>/stat field 22), so a reused PID
    isn't mistaken for the job; None if the process doesn't exist."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return int(stat[stat.rindex(")") + 2 :].split()[19])


def _zombie(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] == "Z"  # exited, not yet reaped by its parent


def is_live(rec: dict) -> bool:
    pid = int(rec.get("pid", -1))
    t = pid_start_ticks(pid)
    return t is not None and t == rec.get("pid_start_ticks") and not _zombie(pid)


def record_state(rec: dict) -> str:
    """running / waiting for RAM / died / failed / cancelled for a running record."""
    if rec.get("status") in ("failed", "cancelled"):
        return rec["status"]
    if not is_live(rec):
        return "died"
    return "waiting for RAM" if rec.get("status") == "waiting for RAM" else "running"


def running_records(project: Project) -> list[dict]:
    """Every record in the project, each with its "state"."""
    d = running_dir(project)
    out = []
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.append(rec | {"state": record_state(rec)})
    return out


def stdout_log() -> str | None:
    """The file this process's stdout goes to, when it is a regular file (the app starts jobs
    that way, app/launch.py); None for a terminal or a pipe."""
    try:
        target = os.readlink("/proc/self/fd/1")
    except OSError:
        return None
    return target if os.path.isfile(target) else None


def _where(project: Project, path: str | None) -> str | None:
    """Project-relative when inside the project (as the mesh records), else absolute."""
    if not path:
        return None
    try:
        return project.rel(Path(path))
    except ValueError:
        return path


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class UnitRecord:
    """The running record of one unit for `with`: written on enter, step() updates it, removed
    on success, kept as failed / cancelled on an exception."""

    def __init__(self, project: Project, stage: str, unit: str | None = None,
                 log_path: str | None = None) -> None:  # fmt: skip
        from turntable2mesh.core import events

        pid = os.getpid()
        t = now()
        self.project, self.stage, self.unit = project, stage, unit
        self.path = record_path(project, stage, unit)
        self.rec: dict[str, Any] = {
            "stage": stage, "unit": unit, "pid": pid, "pid_start_ticks": pid_start_ticks(pid),
            "started": t, "step": stage if unit is None else f"{stage}[{unit}]",
            "step_started": t, "log": _where(project, log_path or stdout_log()),
            "events": events.path(), "command": " ".join(sys.argv[1:])[:500],
            "status": "running", "project": str(project.root),
        }  # fmt: skip

    def write(self) -> None:
        try:
            atomic_write_json(self.path, self.rec)
        except OSError as e:  # a read-only project still runs; it just can't be followed
            log.debug("running record %s: %s", self.path, e)

    def __enter__(self) -> UnitRecord:
        self.write()
        _stack.append(self)
        return self

    def step(self, step: str) -> None:
        self.rec["step"], self.rec["step_started"] = step, now()
        self.write()

    def __exit__(self, et, e, tb) -> bool:
        from turntable2mesh.core.cancel import Cancelled

        if self in _stack:
            _stack.remove(self)
        if et is None:
            self.path.unlink(missing_ok=True)
            return False
        if issubclass(et, Cancelled | KeyboardInterrupt):
            self.rec |= {"status": "cancelled", "finished": now()}
        else:
            self.rec |= {"status": "failed", "error": f"{et.__name__}: {e}"[:500],
                         "finished": now()}  # fmt: skip
        self.write()
        return False


def note_step(stage: str | None, unit: str | None, msg: str) -> None:
    """A progress message becomes the current step of the innermost open record of that stage
    (events.progress calls this; already throttled to one a second)."""
    for r in reversed(_stack):
        if r.stage == stage and (unit is None or r.unit == unit):
            r.step(msg)
            return
