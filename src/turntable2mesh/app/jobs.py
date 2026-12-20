"""Jobs the app starts and follows (slice S2). No Qt here.

A job is one CLI command run as its own process: `python -m turntable2mesh.cli --events FILE
<command> …`, started detached (app/launch.py) so it keeps running when the app closes. The app
writes a job file `~/.cache/turntable2mesh/jobs/<pid>.json` (PID and its start time, project,
command, GPU, events file, log file); on reopen it finds the job there, checks the PID is still
the same process, and replays the events file. Jobs started outside the app (`mesh --detach`, a
terminal) are found through the project's running records, which name their events file and log.

Status and cancel go by PID only (project rule: never a name match).
"""

from __future__ import annotations

import json
import logging
import os
import signal
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from turntable2mesh.core.running import is_live, pid_start_ticks, running_records

log = logging.getLogger(__name__)

# commands that load a GPU, many cores or lots of RAM: one at a time on this machine
HEAVY = {"prepare", "ingest", "backdrop", "previews", "mask", "solve", "autofix", "fullres",
         "splat", "mesh", "run", "export", "audit", "flags", "aids", "cull"}  # fmt: skip
GPU_OPTION = {"prepare", "backdrop", "previews", "mask", "autofix", "run", "splat"}  # take --gpu
EXIT_CANCELLED = 143
EXIT_NEEDS_INPUT = 3  # the CLI stopped for the user (grouping to confirm, prompts to place)


def jobs_dir() -> Path:
    from turntable2mesh.stages.mesh import cache_root

    return cache_root() / "jobs"


def logs_dir(project_root: Path) -> Path:
    return project_root / "50_reports" / "logs" / "app"


@dataclass
class Job:
    pid: int
    pid_start_ticks: int | None
    project: str
    args: list[str]  # the CLI arguments after `--events FILE`
    started: str
    events: str | None
    log: str | None
    gpu: int | None = None
    heavy: bool = True
    external: bool = False  # found through a running record, not started by this app
    options: list[str] = field(default_factory=list)  # global CLI options before the command

    @property
    def command(self) -> str:
        return self.args[0] if self.args else "?"

    def live(self) -> bool:
        return is_live({"pid": self.pid, "pid_start_ticks": self.pid_start_ticks})

    def path(self) -> Path:
        return jobs_dir() / f"{self.pid}.json"

    def save(self) -> None:
        from turntable2mesh.core.hashing import atomic_write_json

        atomic_write_json(self.path(), asdict(self))

    def forget(self) -> None:
        if not self.external:
            self.path().unlink(missing_ok=True)

    def cancel(self) -> bool:
        """SIGTERM to the job's PID, only while it is still the same process."""
        if not self.live():
            return False
        try:
            os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            return False
        log.info("cancel: SIGTERM sent to PID %d (%s)", self.pid, self.command)
        return True


def app_jobs() -> list[Job]:
    out = []
    d = jobs_dir()
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out.append(Job(**json.loads(f.read_text())))
        except (OSError, ValueError, TypeError) as e:
            log.debug("job file %s: %s", f, e)
    return out


def project_jobs(root: Path) -> list[Job]:
    """This project's jobs, newest first: the app's job files (live or not: a finished one is
    shown once, then forgotten), plus live jobs from running records that no job file covers."""
    root = root.resolve()
    mine = [j for j in app_jobs() if Path(j.project).resolve() == root]
    pids = {j.pid for j in mine}
    try:
        from turntable2mesh.core.project import Project

        recs = running_records(Project.open(root))
    except Exception as e:  # noqa: BLE001
        log.debug("running records: %s", e)
        recs = []
    for r in recs:
        if r["state"] not in ("running", "waiting for RAM") or r["pid"] in pids:
            continue
        if r.get("stage") == "picker":  # a picker window: the picker runner's (core/picker_lock)
            continue
        pids.add(r["pid"])
        lg = r.get("log")
        mine.append(Job(pid=r["pid"], pid_start_ticks=r.get("pid_start_ticks"),
                        project=str(root), args=(r.get("command") or r["stage"]).split(),
                        started=r.get("started", ""), events=r.get("events"),
                        log=str(root / lg) if lg and not os.path.isabs(lg) else lg,
                        external=True))  # fmt: skip
    return sorted(mine, key=lambda j: j.started, reverse=True)


def live_heavy_jobs() -> list[Job | dict]:
    """Live heavy jobs on this machine: the app's, and the OpenMVS stages' machine-wide records
    (a `mesh --detach` from a terminal)."""
    out: list[Job | dict] = [j for j in app_jobs() if j.heavy and j.live()]
    try:
        from turntable2mesh.stages import mesh

        pids = {j.pid for j in out}
        out += [r for r in mesh.live_openmvs_jobs() if r["pid"] not in pids]
    except Exception as e:  # noqa: BLE001
        log.debug("machine records: %s", e)
    return out


def ram_preflight(args: list[str]) -> str | None:
    """Why a job can't start for lack of RAM (the mesh RAM guard), or None. The CLI checks
    every OpenMVS stage again before it starts; this only avoids starting a job that would be
    refused at once."""
    if not args or args[0] != "mesh":
        return None
    from turntable2mesh.stages import mesh

    return mesh.ram_shortfall("mesh_densify")


def build_args(command: list[str], gpu: int | None) -> list[str]:
    if gpu is not None and command and command[0] in GPU_OPTION and "--gpu" not in command:
        return [*command, "--gpu", str(gpu)]
    return list(command)


def new_paths(root: Path, command: str) -> tuple[Path, Path]:
    """Log and events files in the project; before the project exists (`prepare`), in the
    user cache next to the job files."""
    d = logs_dir(root) if (root / "project.toml").exists() else jobs_dir().parent / "job-logs"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return d / f"{stamp}-{command}.log", d / f"{stamp}-{command}.events.jsonl"


def make_job(pid: int, root: Path, args: list[str], events: Path, logf: Path,
             gpu: int | None, options: list[str] | None = None) -> Job:  # fmt: skip
    return Job(pid=pid, pid_start_ticks=pid_start_ticks(pid), project=str(root.resolve()),
               args=args, started=datetime.now().isoformat(timespec="seconds"),
               events=str(events), log=str(logf), gpu=gpu,
               heavy=bool(args) and args[0] in HEAVY, options=list(options or []))  # fmt: skip


def process_options(include: list[str]) -> list[str]:
    """The Process screen's global options: leave units built with older code as they are,
    except the units ticked to include."""
    out = ["--code-changes", "skip"]
    for u in include:
        out += ["--include", u]
    return out


def camera_override_pending(root: Path) -> bool:
    """The solve is stale because of a [camera] focal-length override (Setup): Process will
    re-run the solve and everything after it."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.status import unit_states

    try:
        s = unit_states(Project.open(root)).get(("solve", None))
    except Exception as e:  # noqa: BLE001
        log.debug("unit states: %s", e)
        return False
    return s is not None and s.state == "stale" and "camera_overrides" in s.reason


def project_states(root: Path) -> dict | None:
    """Every unit's state (core/status.py), or None when it can't be worked out."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.status import unit_states

    try:
        return unit_states(Project.open(root))
    except Exception as e:  # noqa: BLE001
        log.debug("unit states: %s", e)
        return None


def _skippable(s) -> bool:
    from turntable2mesh.core.status import OLDER

    return s.state == OLDER


def _fix(s) -> bool:
    return s.state == "stale" and s.kind == "code" and s.effect == "fix"


def rerun_cost(root: Path, states: dict, units: list[tuple[str, str | None]]
               ) -> tuple[float, int]:  # fmt: skip
    """(seconds, steps) to re-run `units` and every unit downstream of them, from the last
    durations in the manifests (a lower bound: steps never run before count nothing)."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.status import load_manifests

    try:
        manifests, _ = load_manifests(Project.open(root))
    except Exception as e:  # noqa: BLE001
        log.debug("manifests: %s", e)
        manifests = {}
    down: dict = {}
    for k, s in states.items():
        for _, up in s.upstream:
            down.setdefault(up, set()).add(k)
    seen, todo = set(), list(units)
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        todo += sorted(down.get(k, ()), key=str)
    secs = sum((manifests[k].duration_s or 0.0) for k in seen if k in manifests)
    return secs, len(seen)


def cost_words(root: Path, states: dict, units: list[tuple[str, str | None]]) -> str:
    from turntable2mesh.app.widgets import duration

    secs, n = rerun_cost(root, states, units)
    after = n - len(units)
    tail = f" with the {after} step{'s' if after != 1 else ''} after it" if after else ""
    return f"about {duration(secs)}{tail}, at the last run times"


def skippable_units(root: Path, states: dict | None = None) -> list[tuple[str, str]]:
    """(unit label, reason) of the units Process leaves as they are: built with older code
    (status "older code": inputs and outputs unchanged, not a declared fix; core/effects.py)."""
    from turntable2mesh.core.status import label

    states = project_states(root) if states is None else states
    units = sorted((states or {}).items(), key=lambda x: str(x[0]))
    return [(label(k), s.reason) for k, s in units if _skippable(s)]


def fix_units(root: Path, states: dict | None = None) -> list[tuple[str, str]]:
    """(unit label, reason) of the units a declared code fix makes Process re-run."""
    from turntable2mesh.core.status import label

    states = project_states(root) if states is None else states
    units = sorted((states or {}).items(), key=lambda x: str(x[0]))
    return [(label(k), s.reason) for k, s in units if _fix(s)]


def unit_key(lbl: str) -> tuple[str, str | None]:
    if lbl.endswith("]") and "[" in lbl:
        stage, unit = lbl[:-1].split("[", 1)
        return stage, unit
    return lbl, None


# the units whose manifests show a target was made (the last step of each)
TARGET_UNITS = {"colmap": ("export", "colmap"), "mesh": ("mesh_texture", None),
                "splat": ("splat", None), "photocatch": ("export", "photocatch"),
                "realityscan": ("export", "realityscan"),
                "finish": ("finish_texture", None)}  # fmt: skip


def up_to_date(states: dict | None, targets: list[str]) -> bool:
    """True when `run --targets` would do nothing: every unit of the project is done (or only
    skippable) and each ticked target's last step exists. Unknown states count as not up to
    date, so the screen never says "up to date" when the run would do something."""
    if not states or not targets:
        return False
    if any(s.state != "done" and not _skippable(s) for s in states.values()):
        return False
    for t in targets:
        stage, unit = TARGET_UNITS.get(t, (None, None))
        if stage is None:
            return False
        if not any(k[0] == stage and (unit is None or k[1] == unit) for k in states):
            return False
    return True


class TailReader:
    """New complete lines of a growing file, from where the last read stopped."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.offset = 0
        self.partial = b""

    def read(self) -> list[str]:
        if self.path is None:
            return []
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return []
        self.offset += len(data)
        data = self.partial + data
        *lines, self.partial = data.split(b"\n")
        return [ln.decode("utf-8", "replace") for ln in lines]


def _epoch(t: Any) -> float:
    """An event's local time with offset (core/events.py) as epoch seconds; now if unreadable."""
    import time

    try:
        return datetime.fromisoformat(str(t)).timestamp()
    except ValueError:
        return time.time()


@dataclass
class JobState:
    """What the events say so far."""

    unit: str = ""  # stage[unit] last started
    step: str = ""  # last progress message
    done: int = 0
    total: int = 0
    units_done: int = 0
    errors: list[str] = field(default_factory=list)
    cancelled: bool = False
    exit_code: int | None = None
    events_seen: int = 0
    pid: int | None = None  # the job's own process (its "command" event); a child's exit is not
    # units started and not yet ended, label -> its last step: two at once when the splat trains
    # beside the mesh (a child process writing to the same events file)
    live: dict[str, str] = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)  # `run`'s outputs (its "targets" event)
    # (stage, unit, epoch seconds) of each unit the job's own process started, in order: the
    # overall progress (app/progress.py); the splat branch beside the mesh isn't in it
    timeline: list[tuple[str, str | None, float]] = field(default_factory=list)

    def apply(self, ev: dict[str, Any]) -> None:
        self.events_seen += 1
        kind, stage, unit = ev.get("event"), ev.get("stage"), ev.get("unit")
        label = stage if not unit else f"{stage}[{unit}]"
        if kind == "command" and self.pid is None:
            self.pid = ev.get("pid")
        elif kind == "start":
            self.unit, self.step, self.done, self.total = label, "", 0, 0
            self.live[label] = ""
            if self.pid is None or ev.get("pid") in (None, self.pid):
                self.timeline.append((stage, unit, _epoch(ev.get("t"))))
        elif kind == "targets" and (self.pid is None or ev.get("pid") in (None, self.pid)):
            self.targets = [str(t) for t in ev.get("targets") or []]
        elif kind == "progress":
            self.done, self.total = int(ev.get("done", 0)), int(ev.get("total", 0))
            self.step = ev.get("msg", self.step)
            if not self.unit:
                self.unit = label
        elif kind == "waiting":  # short of RAM until the stage beside it has room
            over = bool(ev.get("over"))
            self.live[label] = "" if over else "waiting for RAM"
            self.unit, self.step = label, "" if over else "waiting for RAM"
        elif kind == "finish":
            self.units_done += 1
            self.live.pop(label, None)
        elif kind == "error":
            self.errors.append(str(ev.get("msg", ""))[:300])
            self.live.pop(label, None)
        elif kind == "cancelled":
            self.cancelled = True
            self.live.pop(label, None)
        elif kind == "exit" and (self.pid is None or ev.get("pid") == self.pid):
            self.exit_code = ev.get("exit_code")

    def side_by_side(self) -> str:
        """ "a · b" when more than one unit runs at once (the splat beside the mesh), else ""."""
        if len(self.live) < 2:
            return ""
        return " · ".join(f"{k} ({v})" if v else k for k, v in self.live.items())

    def apply_lines(self, lines: list[str]) -> None:
        for ln in lines:
            try:
                self.apply(json.loads(ln))
            except ValueError:
                continue

    def outcome(self, alive: bool) -> str:
        """running while the process lives; then done / needs input / cancelled / failed /
        died."""
        if alive:
            return "running"
        if self.exit_code == 0:
            return "done"
        if self.exit_code == EXIT_CANCELLED or self.cancelled:
            return "cancelled"
        if self.exit_code == EXIT_NEEDS_INPUT:
            return "needs input"
        if self.exit_code is not None:
            return "failed"
        return "died"  # gone without saying how (killed, crashed)
