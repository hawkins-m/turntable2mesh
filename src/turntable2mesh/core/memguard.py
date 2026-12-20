"""One memory guard for stages that run side by side (DESIGN.md §5).

A run with both the mesh and the splat trains the splat (GPU) while the mesh stages (CPU) run.
Each guarded stage (every OpenMVS stage, every splat variant) starts only when

    MemAvailable >= its predicted peak x 1.10 + what the other running guarded stages may
                    still grow to

where a running stage "may still grow" by its predicted peak minus the resident memory of its
process tree now (never below 0). A stage that has just started counts in full; one near its
peak counts for little, since MemAvailable already holds what it uses.

While a stage runs it holds a **reservation**: one JSON file in `<user cache>/reservations/`
with its PID (and start time, so a reused PID isn't taken for it), its predicted peak, and the
subtrees its PID's tree leaves out (a run's mesh stages run in the run's process, whose tree also
holds the splat branch's child process). The check and the reservation are taken under one file
lock, so two branches can't both start on the same free RAM. A reservation whose process is gone
is removed by the next reader.

Short of RAM while another guarded stage is running: the stage waits (logs why, re-checks every
`POLL_OTHERS_S`) and starts when there is room, at the latest when the other stage ends. Short
with nothing else running: the caller's own rule (a mesh stage refuses at once, or a detached
job waits up to `ram_wait_minutes`). Waiting stages hold no reservation, so two branches can't
wait on each other.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from turntable2mesh.core.resources import EXCLUDE, tree_rss_gib
from turntable2mesh.core.running import is_live, pid_start_ticks

log = logging.getLogger(__name__)

MARGIN = 1.10
POLL_OTHERS_S = 15  # short of RAM because of another running stage: re-check this often


def cache_root() -> Path:
    """The user cache (machine-wide job and running records). T2M_CACHE_DIR moves it: the test
    suite points it at a temp folder, so tests never see this machine's real jobs."""
    return Path(os.environ.get("T2M_CACHE_DIR") or "~/.cache/turntable2mesh").expanduser()


def reservations_dir() -> Path:
    return cache_root() / "reservations"


@contextmanager
def _locked() -> Iterator[None]:
    d = reservations_dir()
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ".lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def live() -> list[dict]:
    """Every live reservation on this machine, each with "growth_gib" (what it may still grow
    to) and "rss_gib" (its tree's resident memory now). Dead ones are removed."""
    d = reservations_dir()
    out = []
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not is_live(rec):
            f.unlink(missing_ok=True)
            continue
        rss = tree_rss_gib(int(rec["pid"]), frozenset(rec.get("exclude", [])))
        rec |= {"file": f.name, "rss_gib": round(rss, 2),
                "growth_gib": round(max(0.0, float(rec["predicted_gib"]) - rss), 2)}  # fmt: skip
        out.append(rec)
    return out


@dataclass
class Check:
    ok: bool
    peak: float
    need: float  # peak x MARGIN + growth
    free: float
    growth: float  # what the other running guarded stages may still grow to
    others: list[dict] = field(default_factory=list)
    margin: float = MARGIN

    @property
    def margin_text(self) -> str:
        return f"the {round((self.margin - 1) * 100)} % margin"

    def text(self, name: str, basis: str) -> str:
        """Why the stage can't start (the mesh guard's wording, plus the other stages)."""
        if not self.others or self.growth <= 0:
            return (f"{name}: predicted peak {self.peak:.1f} GiB ({basis}), needs "
                    f"{self.need:.1f} GiB free with {self.margin_text}, {self.free:.1f} GiB free; "
                    "close other programs or wait")  # fmt: skip
        names = ", ".join(f"{o['name']} {o['growth_gib']:.1f}" for o in self.others
                          if o["growth_gib"] > 0)  # fmt: skip
        return (f"{name}: predicted peak {self.peak:.1f} GiB ({basis}), needs "
                f"{self.need:.1f} GiB free with {self.margin_text} and what the running stages may "
                f"still use ({names} GiB), {self.free:.1f} GiB free; waiting for them")  # fmt: skip


class Reservation:
    """A guarded stage's hold on memory: `try_take` checks and, when there is room, writes the
    reservation; `release` removes it."""

    def __init__(self, name: str, project: str = "", pid: int | None = None) -> None:
        self.name = name
        self.project = project
        self.pid = pid or os.getpid()
        self.path = reservations_dir() / f"{self.pid}.{name.replace('/', '_')}.json"
        self.held = False

    def try_take(self, peak: float, free: Callable[[], float], margin: float = MARGIN) -> Check:
        with _locked():
            others = [o for o in live() if o["file"] != self.path.name]
            growth = sum(o["growth_gib"] for o in others)
            need = peak * margin + growth
            got = free()
            chk = Check(got >= need, peak, need, got, growth, others, margin)
            if chk.ok:
                rec = {"name": self.name, "project": self.project, "pid": self.pid,
                       "pid_start_ticks": pid_start_ticks(self.pid),
                       "predicted_gib": round(peak, 2), "exclude": sorted(EXCLUDE),
                       "started": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec))
                tmp.replace(self.path)
                self.held = True
        return chk

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False


class ResourceBusy(RuntimeError):
    """Not enough free RAM (or another OpenMVS job) for a stage to start."""


def wait_for_room(res: Reservation, peak_basis: Callable[[], tuple[float, str]],
                  free: Callable[[], float], stage: str, unit: str | None = None,
                  sleep: Callable[[float], None] | None = None) -> Check:  # fmt: skip
    """Take `res` when there is room. Short of RAM while other guarded stages run: wait for
    them, re-checking every POLL_OTHERS_S (a "waiting" event and the unit's step say why).
    Short with nothing else running: ResourceBusy at once."""
    import time

    from turntable2mesh.core import events, running

    sleep = sleep or time.sleep
    waited = False
    while True:
        peak, basis = peak_basis()
        chk = res.try_take(peak, free)
        if chk.ok:
            if waited:
                events.emit("waiting", stage, unit, msg="room now", over=True)
                running.note_step(stage, unit, f"{stage}[{unit}]" if unit else stage)
            also = f", others may still use {chk.growth:.1f}" if chk.growth > 0 else ""
            log.info("%s: predicted peak %.1f GiB (%s), %.1f GiB free%s", res.name, peak, basis,
                     chk.free, also)  # fmt: skip
            return chk
        text = chk.text(res.name, basis)
        if not chk.others:
            raise ResourceBusy(text)
        waited = True
        events.emit("waiting", stage, unit, msg=text)
        running.note_step(stage, unit, "waiting for RAM")
        log.warning("%s; re-checking in %d s", text, POLL_OTHERS_S)
        sleep(POLL_OTHERS_S)
