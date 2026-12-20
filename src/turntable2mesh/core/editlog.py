"""Edit log: what the user did by hand, one JSON object per line.

Both pickers write 50_reports/logs/picker-<time>.jsonl: session start and end, and every
click, lasso, cut, preview, save and cancel (plus undo, clear, anchor moves and candidate
decisions), with time, ring and frame, and the save ID where there is one. `turntable2mesh review`
writes one line per decision to 50_reports/logs/review-<time>.jsonl in the same format.
Counts of manual prompts and of time spent by hand come from these files, not estimates.

Line format: {"t": ISO time (ms), "tool": ..., "event": ..., "ring": ..., "frame": ..., ...}.
`frame` is the frame's index in its ring (as everywhere in the picker). The file is created
on the first event, so a command that does nothing writes nothing.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def logs_dir(reports_dir: Path) -> Path:
    return reports_dir / "logs"


class EditLog:
    def __init__(self, reports_dir: Path, tool: str, prefix: str = "picker") -> None:
        self.tool = tool
        self.prefix = prefix
        self.dir = logs_dir(reports_dir)
        self.path: Path | None = None
        self.events = 0

    def _open(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = self.dir / f"{self.prefix}-{stamp}.jsonl"
        k = 2
        while path.exists():  # two sessions in one second
            path = self.dir / f"{self.prefix}-{stamp}-{k}.jsonl"
            k += 1
        path.touch()
        return path

    def event(
        self, event: str, ring: str | None = None, frame: int | None = None, **data: Any
    ) -> None:
        rec: dict[str, Any] = {
            "t": datetime.now().isoformat(timespec="milliseconds"),
            "tool": self.tool,
            "event": event,
        }
        if ring is not None:
            rec["ring"] = ring
        if frame is not None:
            rec["frame"] = int(frame)
        rec |= {k: v for k, v in data.items() if v is not None}
        try:
            if self.path is None:
                self.path = self._open()
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            self.events += 1
        except OSError as e:  # the log must never stop an edit
            log.warning("edit log: %s", e)


class NullLog:
    """Stands in where no log is wanted (objects built without __init__ in tests)."""

    path = None
    events = 0

    def event(self, *a: Any, **k: Any) -> None:
        pass


NULL_LOG = NullLog()


def read(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def all_logs(reports_dir: Path, prefix: str = "picker") -> list[Path]:
    return sorted(logs_dir(reports_dir).glob(f"{prefix}-*.jsonl"))
