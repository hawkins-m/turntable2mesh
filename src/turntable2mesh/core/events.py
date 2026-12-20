"""Machine-readable events for the app and scripts: JSON lines.

Off unless asked for: `turntable2mesh --events FILE <command>` appends to FILE, `--events -`
writes to stdout (the command's own output then goes to stderr, so stdout carries only events),
and the environment variable TURNTABLE2MESH_EVENTS=FILE does the same as `--events FILE` (a
detached job inherits it). With no target nothing is written and no output changes.

One object per line, keys in this order: v, t, pid, event, stage, unit, then the event's own
fields. Events: command, start, progress, finish, error, cancelled.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime
from typing import IO, Any

FORMAT = 1
ENV = "TURNTABLE2MESH_EVENTS"
PROGRESS_EVERY_S = 1.0  # progress lines per unit at most this often (the last one always)

_lock = threading.Lock()
_stream: IO[str] | None = None
_target: str | None = None
_last_progress: dict[tuple[str | None, str | None], float] = {}


def configure(target: str | None) -> None:
    """Start writing events to `target` ("-" = stdout, else a file path, appended); None reads
    TURNTABLE2MESH_EVENTS, and does nothing when that isn't set either."""
    global _stream, _target
    target = target or os.environ.get(ENV) or None
    if not target or _target == target:
        return
    close()
    if target == "-":
        # events keep the real stdout; everything else written to fd 1 (our prints, child
        # processes' output) goes to stderr from here on
        fd = os.dup(1)
        sys.stdout.flush()
        os.dup2(2, 1)
        _stream = os.fdopen(fd, "w", buffering=1)
    else:
        path = os.path.abspath(target)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        _stream = open(path, "a", buffering=1)  # noqa: SIM115 - kept open for the run
        os.environ[ENV] = path  # child commands (a detached mesh job) report to the same file
    _target = target


def close() -> None:
    global _stream, _target
    if _stream is not None:
        try:
            _stream.close()
        except OSError:
            pass
    _stream, _target = None, None
    _last_progress.clear()


def enabled() -> bool:
    return _stream is not None


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def emit(event: str, stage: str | None = None, unit: str | None = None, **fields: Any) -> None:
    """Write one event line (a no-op when events are off). Never raises: a broken event pipe
    must not stop a stage."""
    if _stream is None:
        return
    rec = {"v": FORMAT, "t": now(), "pid": os.getpid(), "event": event, "stage": stage,
           "unit": unit, **fields}  # fmt: skip
    line = json.dumps(rec, default=str, separators=(",", ":"))
    with _lock:
        try:
            _stream.write(line + "\n")
            _stream.flush()
        except (OSError, ValueError):
            pass


def path() -> str | None:
    """The events file in use (absolute), or None when events are off or go to stdout."""
    return None if _target in (None, "-") else os.path.abspath(_target)


def progress(stage: str, unit: str | None, done: int, total: int, msg: str = "") -> None:
    """A progress event, at most once a second per unit (the final done == total always). The
    message also becomes the current step of the unit's running record (core/running.py), with
    or without events."""
    key = (stage, unit)
    t = time.monotonic()
    if done < total and t - _last_progress.get(key, 0.0) < PROGRESS_EVERY_S:
        return
    _last_progress[key] = t
    if msg:
        from turntable2mesh.core import running

        running.note_step(stage, unit, msg)
    if _stream is None:
        return
    fields: dict[str, Any] = {"done": done, "total": total}
    if msg:
        fields["msg"] = msg
    emit("progress", stage, unit, **fields)
