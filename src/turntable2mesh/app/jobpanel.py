"""The job runner and its panel (slice S2): start a CLI command as a detached QProcess with
`--events` to a file, follow its events and log, cancel it with SIGTERM by PID, and pick a job
up again when the app reopens. Logic without Qt lives in app/jobs.py."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QProcess, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QWidget,
)

from turntable2mesh.app import jobs as J
from turntable2mesh.app.widgets import duration as fmt_duration  # time reads "min" in the app
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)
POLL_MS = 300
LOG_TAIL_BYTES = 64_000  # on pick-up, show the end of the log, not all of it


class JobRunner(QObject):
    changed = Signal()
    line = Signal(str)  # a new line of the job's log

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # what runs after `launch LOG --`; tests put a fake long stage here
        self.cli: list[str] = [sys.executable, "-m", "turntable2mesh.cli"]
        self.job: J.Job | None = None
        # (project, command) -> why it can't start, or None: the window refuses mask, export
        # and mesh jobs on a ring with an open picker (S7, app/pickers.py)
        self.guard = None
        self.state = J.JobState()
        self.outcome = ""  # running / done / cancelled / failed / died
        self.cancel_requested = False
        self._events = J.TailReader(None)
        self._log = J.TailReader(None)
        self._t0 = time.monotonic()
        self.final_s: float | None = None  # the job's time once it settled
        # the job's steps with their expected times (app/progress.py), made when the job is
        # attached and again once `run` says which outputs it makes
        self.plan: list = []
        self._plan_key: tuple | None = None
        self._estimating: list | None = None  # [key, steps, ready] while the estimate runs
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.poll)

    # --- starting -------------------------------------------------------------------------

    def busy(self) -> bool:
        return self.job is not None and self.outcome == "running"

    def start(self, root: Path, command: list[str], gpu: int | None = 0,
              options: list[str] | None = None) -> str | None:  # fmt: skip
        """Start `turntable2mesh <command>` for the project; None when started, else why not."""
        if self.busy():
            log.info("a job is already running (PID %d, %s)", self.job.pid, self.job.command)
            return "A job is running. Wait."
        if self.guard is not None:
            why = self.guard(root, command)
            if why:
                return why
        if command and command[0] in J.HEAVY:
            others = J.live_heavy_jobs()
            if others:
                o = others[0]
                what = o.command if isinstance(o, J.Job) else o.get("stage", "?")
                log.info("another heavy job is running (PID %s, %s): one at a time",
                         getattr(o, "pid", None) or o["pid"], what)  # fmt: skip
                return "Heavy job running. Wait."
        short = J.ram_preflight(command)
        if short:
            return short
        args = J.build_args(command, gpu)
        logf, evf = J.new_paths(root, command[0] if command else "job")
        logf.touch()
        argv = [sys.executable, "-m", "turntable2mesh.app.launch", str(logf), "--", *self.cli,
                "--events", str(evf), *(options or []), *args]  # fmt: skip
        _package_first_on_path()
        cwd = next(d for d in (root, *root.parents) if d.is_dir())  # prepare: not made yet
        ok, pid = QProcess.startDetached(argv[0], argv[1:], str(cwd))
        if not ok or not pid:
            log.warning("could not start turntable2mesh %s", " ".join(args))
            return f"Couldn't start {job_name(args)}. See log."
        job = J.make_job(pid, root, args, evf, logf, gpu, options)
        job.save()
        log.info("job started: PID %d, turntable2mesh %s (log %s)", pid, " ".join(args), logf)
        self.attach(job, from_start=True)
        return None

    # --- following ------------------------------------------------------------------------

    def attach(self, job: J.Job, from_start: bool = False) -> None:
        self.job = job
        self.state = J.JobState()
        self.outcome = "running"
        self.final_s = None
        self.cancel_requested = False
        self._events = J.TailReader(job.events)
        self._log = J.TailReader(job.log)
        if not from_start and job.log:
            try:
                size = os.path.getsize(job.log)
                self._log.offset = max(0, size - LOG_TAIL_BYTES)
            except OSError:
                pass
        self._t0 = time.monotonic() - _age_s(job.started)
        self.plan, self._plan_key, self._estimating = [], None, None
        self.poll()
        if self.outcome == "running":
            self.timer.start()

    def pick_up(self, root: Path) -> bool:
        """On opening a project: follow its newest job (live, or finished while the app was
        closed: shown once, then forgotten). True when there was one."""
        found = list(J.project_jobs(root))
        for older in found[1:]:
            if not older.live():
                older.forget()
        if not found:
            return False
        j = found[0]
        log.info("job %s: PID %d, turntable2mesh %s", "running" if j.live() else "finished",
                 j.pid, " ".join(j.args))  # fmt: skip
        self.attach(j)
        return True

    def poll(self) -> None:
        if self.job is None:
            return
        alive = self.job.live()
        self.state.apply_lines(self._events.read())
        self._replan()
        for ln in self._log.read():
            self.line.emit(ln)
        if not alive:  # read what was written after the last poll, then settle
            self.state.apply_lines(self._events.read())
            for ln in self._log.read():
                self.line.emit(ln)
            self.outcome = self.state.outcome(False)
            if self.outcome == "died" and self.cancel_requested:
                self.outcome = "cancelled"  # SIGTERM came before the job installed its handler
            self.timer.stop()
            self.final_s = self.elapsed_s()
            log.info("job %s: PID %d, turntable2mesh %s", self.outcome, self.job.pid,
                     " ".join(self.job.args))  # fmt: skip
            self.job.forget()
        self.changed.emit()

    def _replan(self) -> None:
        """The steps (at once) and their expected times (in a background thread: reading every
        unit's state takes seconds on a big project), once per command line and outputs list."""
        import threading

        from turntable2mesh.app import progress as PG

        job = self.job
        key = (tuple(job.args), tuple(self.state.targets))
        if self._estimating is not None and self._estimating[0] == key and \
                self._estimating[2]:  # fmt: skip
            self.plan = self._estimating[1]  # the estimate is ready
            self._estimating = None
        if key == self._plan_key:
            return
        self._plan_key = key
        steps = PG.steps_for(job.args, self.state.targets)
        self.plan = [PG.Step(s.name, s.units) for s in steps]  # no times until estimated
        root = Path(job.project)
        if not steps or not (root / "project.toml").exists():
            return
        holder: list = [key, steps, False]
        self._estimating = holder

        def work() -> None:
            try:
                PG.estimate(root, steps)
            except Exception:  # noqa: BLE001 - progress is a hint
                log.debug("progress estimate", exc_info=True)
            holder[2] = True

        threading.Thread(target=work, name="progress-estimate", daemon=True).start()

    def overall(self) -> str:
        """ "step 4 of 9 · about 40 min left" while the job runs, else ""."""
        from turntable2mesh.app import progress as PG

        if not self.busy():
            return ""
        if self._estimating is not None and self._estimating[2]:
            self._replan()  # the background estimate finished since the last poll
        if not self.plan:
            return ""
        return PG.overall(self.plan, self.state.timeline, estimating=self._estimating is not None)

    def elapsed_s(self) -> float:
        return time.monotonic() - self._t0

    def alive(self) -> bool:
        """The job is running: its PID is checked on every poll (POLL_MS), not only when a
        progress event arrives."""
        return self.busy() and self.timer.isActive()

    def cancel(self) -> bool:
        if not self.busy():
            return False
        self.cancel_requested = self.job.cancel()
        self.changed.emit()
        return self.cancel_requested

    def detach(self) -> None:
        """The app is closing: stop following; the job keeps running."""
        self.timer.stop()
        if self.busy():
            log.info("app closing: job PID %d keeps running (reopen the project to follow it)",
                     self.job.pid)  # fmt: skip


def _package_first_on_path() -> None:
    """The launcher and the job import the same turntable2mesh as this app (a worktree's app
    must not start the main checkout's CLI). Only children see the environment change."""
    import turntable2mesh

    parent = str(Path(turntable2mesh.__file__).resolve().parents[1])
    cur = os.environ.get("PYTHONPATH", "")
    if cur.split(os.pathsep)[0] != parent:
        os.environ["PYTHONPATH"] = parent + (os.pathsep + cur if cur else "")


def _age_s(started: str) -> float:
    from datetime import datetime

    try:
        return max(0.0, (datetime.now() - datetime.fromisoformat(started)).total_seconds())
    except ValueError:
        return 0.0


# plain names for the job bar (the command itself is in the tooltip)
JOB_NAMES = {"prepare": "Preparing", "run": "Processing", "ingest": "Reading photos",
             "backdrop": "Backdrop masks", "aids": "Capture aids", "group": "Checking rings",
             "group-edit": "Changing rings",
             "previews": "Previews", "cull": "Sorting soft frames", "mask": "Making masks",
             "solve": "Camera positions", "validate": "Checking solve",
             "audit": "Checking masks", "autofix": "Fixing masks", "flags": "Flagging frames",
             "export": "Export", "fullres": "Full-size export", "splat": "Splat",
             "mesh": "Mesh", "scale": "Scale"}  # fmt: skip
# the state word shown; the runner's outcome names stay as they are
STATE_WORDS = {"needs input": "needs you"}
END_GLYPH = {"done": "\N{CHECK MARK}", "failed": "\N{BALLOT X}", "died": "\N{BALLOT X}",
             "cancelled": "\N{BLACK SQUARE}", "needs input": "\N{BLACK CIRCLE}"}  # fmt: skip


def job_name(args: list[str]) -> str:
    if not args:
        return "Job"
    name = JOB_NAMES.get(args[0], args[0])
    if args[0] == "export" and "--target" in args:
        name += " (" + args[args.index("--target") + 1] + ")"
    return name


class JobPanel(QWidget):
    """One line above the log: a retro running indicator (a spinning |/-\\ glyph, owner
    2026-11-21), the job's name, GPU, state, progress, current step, time, Cancel. The glyph and
    the time move on their own UI timer while the runner's PID check says the job is alive, so a
    long step with no progress events still shows it is working; when it ends, the glyph becomes
    ✓ done, ✗ failed or ■ cancelled."""

    def __init__(self, runner: JobRunner, colours: dict[str, Any]) -> None:
        super().__init__()
        from turntable2mesh.app.widgets import Spinner

        self.setObjectName("jobpanel")
        self.runner, self.colours = runner, colours
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        self.glyph = QLabel("")
        self.glyph.setObjectName("spinner")
        self.glyph.setFixedWidth(18)
        self.glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spinner = Spinner(runner.alive, self)
        self.spinner.tick.connect(self._tick)
        lay.addWidget(self.glyph)
        self.command = QLabel("No job")
        self.command.setObjectName("jobcmd")
        self.gpu = QLabel("")
        self.gpu.setObjectName("dim")
        self.state = QLabel("")
        self.bar = QProgressBar()
        self.bar.setFixedWidth(220)
        self.bar.setTextVisible(True)
        self.overall = QLabel("")  # step i of n · about X left (stage 8, app/progress.py)
        self.overall.setObjectName("overall")
        self.step = QLabel("")
        self.step.setObjectName("dim")
        self.time = QLabel("")
        self.time.setObjectName("dim")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip(tip("Cancel", "Stop the job; finished steps are kept"))
        self.cancel_btn.clicked.connect(runner.cancel)
        for w in (self.command, self.gpu, self.state, self.overall, self.bar):
            lay.addWidget(w)
        lay.addWidget(self.step, 1)
        lay.addWidget(self.time)
        lay.addWidget(self.cancel_btn)
        runner.changed.connect(self.refresh)
        self.refresh()

    def _tick(self, glyph: str) -> None:
        self.glyph.setText(glyph)
        self.time.setText(fmt_duration(self.runner.elapsed_s()))
        self.overall.setText(self.runner.overall())
        self.overall.setVisible(bool(self.overall.text()))

    def refresh(self) -> None:
        r, j = self.runner, self.runner.job
        if j is None:
            self.spinner.stop()
            self.command.setText("No job")
            for w in (self.glyph, self.gpu, self.state, self.overall, self.step, self.time):
                w.setText("")
            self.bar.hide()
            self.cancel_btn.hide()
            return
        self.command.setText(job_name(j.args))
        self.gpu.setText("" if j.gpu is None else f"GPU {j.gpu}")
        st = r.outcome
        if st == "running" and r.cancel_requested:
            st = "cancelling"
        colour = {
            "running": "warm",
            "cancelling": "warn",
            "done": "ok",
            "cancelled": "warn",
            "needs input": "warn",
            "failed": "error",
            "died": "error",
        }.get(st, "text")
        self.state.setText(STATE_WORDS.get(st, st))
        self.state.setStyleSheet(f"color: {self.colours[colour]}; font-weight: 600;")
        self.glyph.setStyleSheet(f"color: {self.colours[colour]}; font-weight: 600;")
        if st in ("running", "cancelling"):
            if not self.spinner.running():
                self.spinner.start()
        else:
            self.spinner.stop()
            self.glyph.setText(END_GLYPH.get(st, ""))
        s = r.state
        self.bar.setVisible(st in ("running", "cancelling"))
        self.overall.setText(self.runner.overall())
        self.overall.setVisible(bool(self.overall.text()))
        if s.total:
            self.bar.setRange(0, s.total)
            self.bar.setValue(min(s.done, s.total))
            self.bar.setFormat(f"{s.done} / {s.total}")
        else:
            self.bar.setRange(0, 0)  # busy, no count yet
        step = s.side_by_side() or " · ".join(x for x in (s.unit, s.step) if x)
        if s.errors and st != "running":
            step = s.errors[-1]
        # a long error stays one hover away (and in the log): the line shows its start
        words = step.split()
        self.step.setText(step if len(words) <= 10 else " ".join(words[:10]) + "…")
        if st in ("running", "cancelling"):
            self.time.setText(fmt_duration(r.elapsed_s()))
        else:
            self.time.setText(f"after {fmt_duration(r.final_s)}" if r.final_s else "")
        self.cancel_btn.setVisible(st == "running")
        self.cancel_btn.setEnabled(not r.cancel_requested)
        self.command.setToolTip(f"turntable2mesh {' '.join(j.args)}\nPID {j.pid}\nlog {j.log}\n"
                                f"events {j.events}")  # fmt: skip
        self.step.setToolTip(step if len(step.split()) > 6 else "")
        self.command.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
