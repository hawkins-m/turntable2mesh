"""Slice S2, the job runner: running records for every stage, the app's detached jobs (start,
progress, log, cancel by SIGTERM, reopen while running), one heavy job at a time, the RAM guard
and the GPU choice. Offscreen (pytest-qt), with a fake long stage; no GPU, no real project."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fixtures.waits import JOB_MS

from turntable2mesh.core import cancel, events, running
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, manifest_path, run_cached
from turntable2mesh.stages.ingest import IngestParams

SRC = str(Path(__file__).resolve().parents[1] / "src")

# A stage that takes a while: `FAKE --events F fake <project> <steps> <seconds per step>`.
FAKE = """
import sys, time
from pathlib import Path
from turntable2mesh.core import cancel, events
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
from turntable2mesh.stages.ingest import IngestParams

a = sys.argv[1:]
for opt in ("--code-changes", "--include"):  # global options the Process screen adds
    while opt in a:
        i = a.index(opt)
        del a[i:i + 2]
events.configure(a[1])
cancel.install()
events.emit("command", command=a[2], argv=a)
proj, n, dt = Project.open(Path(a[3])), int(a[4]), float(a[5])


def body():
    for i in range(n):
        events.progress("fake", None, i + 1, n, f"step {i + 1} of {n}")
        print(f"fake step {i + 1}", flush=True)
        time.sleep(dt)
    out = proj.root / "fake.out"
    out.write_text("x")
    return UnitOutput([out])


try:
    run_cached(proj, CacheSpec("fake", 1, IngestParams(), {}, {}), body, force=True)
except SystemExit as e:
    events.emit("exit", exit_code=e.code)
    raise
events.emit("exit", exit_code=0)
"""


@pytest.fixture(autouse=True)
def clean_interface_state():
    yield
    events.close()
    os.environ.pop(events.ENV, None)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


# --- running records for every stage (no Qt) -------------------------------------------------


class P(IngestParams):
    pass


def test_every_stage_writes_a_running_record_and_clears_it(project, tmp_path):
    events.configure(str(tmp_path / "ev.jsonl"))
    out = project.root / "o.txt"
    seen = {}

    def body():
        seen["rec"] = json.loads(running.record_path(project, "demo", "u").read_text())
        events.progress("demo", "u", 1, 2, "half way")
        seen["step"] = json.loads(running.record_path(project, "demo", "u").read_text())["step"]
        out.write_text("x")
        return UnitOutput([out])

    run_cached(project, CacheSpec("demo", 1, P(), {}, {}, unit="u"), body)
    rec = seen["rec"]
    assert rec["pid"] == os.getpid() and rec["status"] == "running"
    assert rec["pid_start_ticks"] == running.pid_start_ticks(os.getpid())
    assert rec["stage"] == "demo" and rec["unit"] == "u" and rec["step"] == "demo[u]"
    assert rec["events"] == str(tmp_path / "ev.jsonl") and "started" in rec and "log" in rec
    assert seen["step"] == "half way"  # a progress message becomes the current step
    assert not running.record_path(project, "demo", "u").exists()  # cleared when done


def test_failed_and_cancelled_units_keep_their_record(project):
    def boom():
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        run_cached(project, CacheSpec("demo", 1, P(), {}, {}), boom)
    rec = json.loads(running.record_path(project, "demo", None).read_text())
    assert rec["status"] == "failed" and "bad input" in rec["error"] and "finished" in rec
    assert running.record_state(rec) == "failed"

    def stop():
        raise cancel.Cancelled()

    with pytest.raises(cancel.Cancelled):
        run_cached(project, CacheSpec("other", 1, P(), {}, {}), stop)
    rec = json.loads(running.record_path(project, "other", None).read_text())
    assert rec["status"] == "cancelled" and running.record_state(rec) == "cancelled"
    # a later successful run of the unit clears the old record
    out = project.root / "o.txt"
    out.write_text("x")
    run_cached(project, CacheSpec("demo", 1, P(), {}, {}), lambda: UnitOutput([out]))
    assert not running.record_path(project, "demo", None).exists()


def test_status_json_shows_any_stage_running(project, tmp_path):
    from turntable2mesh.core.status import project_status

    holder = {}

    def body():
        holder["st"] = project_status(project.root)
        out = project.root / "o.txt"
        out.write_text("x")
        return UnitOutput([out])

    run_cached(project, CacheSpec("solve", 1, P(), {}, {}), body)
    u = next(u for u in holder["st"]["units"] if u["stage"] == "solve")
    assert u["state"] == "running" and u["running"]["pid"] == os.getpid()


def test_cli_ends_with_an_exit_event(project, tmp_path):
    env = {**os.environ, "PYTHONPATH": SRC}
    env.pop(events.ENV, None)
    for args, code in ((["status", str(project.root)], 0), (["status", str(tmp_path)], 1)):
        f = tmp_path / f"ev{code}.jsonl"
        r = subprocess.run([sys.executable, "-m", "turntable2mesh.cli", "--events", str(f), *args],
                           capture_output=True, text=True, env=env, timeout=120)  # fmt: skip
        assert r.returncode == code, r.stderr[-1000:]
        last = json.loads(f.read_text().splitlines()[-1])
        assert last["event"] == "exit" and last["exit_code"] == code


def test_zombie_is_not_live():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    ticks = None
    for _ in range(50):
        ticks = running.pid_start_ticks(p.pid) or ticks
        time.sleep(0.02)
    rec = {"pid": p.pid, "pid_start_ticks": ticks}
    assert not running.is_live(rec)  # exited, not yet reaped
    p.wait()


# --- job logic (no Qt) -----------------------------------------------------------------------


def test_job_state_and_tail_reader(tmp_path):
    from turntable2mesh.app import jobs as J

    f = tmp_path / "ev.jsonl"
    f.write_text('{"event":"start","stage":"mesh_densify","unit":"nearest"}\n{"event":"prog')
    r, s = J.TailReader(f), J.JobState()
    s.apply_lines(r.read())
    assert s.unit == "mesh_densify[nearest]" and s.events_seen == 1
    with open(f, "a") as fh:
        fh.write('ress","stage":"mesh","unit":"nearest","done":2,"total":5,"msg":"x"}\n')
    s.apply_lines(r.read())
    assert (s.done, s.total, s.step) == (2, 5, "x")
    assert s.outcome(True) == "running" and s.outcome(False) == "died"
    s.apply({"event": "exit", "exit_code": 0})
    assert s.outcome(False) == "done"
    s.apply({"event": "exit", "exit_code": 143})
    assert s.outcome(False) == "cancelled"
    s.apply({"event": "exit", "exit_code": 2})
    assert s.outcome(False) == "failed"


def test_gpu_option_defaults_and_only_where_taken(tmp_path):
    from turntable2mesh.app import jobs as J

    assert J.build_args(["mask", "p"], 0) == ["mask", "p", "--gpu", "0"]
    assert J.build_args(["splat", "p"], 1) == ["splat", "p", "--gpu", "1"]
    assert J.build_args(["mesh", "p"], 0) == ["mesh", "p"]  # OpenMVS here runs on the CPU
    assert J.build_args(["mask", "p", "--gpu", "1"], 0) == ["mask", "p", "--gpu", "1"]


# --- the app (pytest-qt, offscreen) ----------------------------------------------------------

qt = pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    """Jobs folder in tmp; the fake stage instead of the CLI; the job imports this checkout."""
    from turntable2mesh.app import jobpanel
    from turntable2mesh.app import jobs as J

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    monkeypatch.setenv("PYTHONPATH", SRC)
    script = tmp_path / "fake_stage.py"
    script.write_text(FAKE)
    started: list = []
    orig = jobpanel.JobRunner.start

    def start(self, root, command, gpu=0, options=None):
        self.cli = [sys.executable, str(script)]
        why = orig(self, root, command, gpu, options)
        if self.job is not None:
            started.append(self.job.pid)
        return why

    monkeypatch.setattr(jobpanel.JobRunner, "start", start)
    yield started
    for pid in started:  # never leave a fake job behind
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _window(qtbot, project=None):
    from turntable2mesh.app.main import build

    _, win = build(project.root if project else None, use_user_theme=False)
    qtbot.addWidget(win)
    return win


def test_job_runs_to_done_with_progress_and_log(qtbot, project, app_env):
    from turntable2mesh.app import jobs as J

    win = _window(qtbot, project)
    r = win.runner
    assert r.start(project.root, ["fake", str(project.root), "3", "0.3"]) is None
    pid = r.job.pid
    assert r.job.path().exists() and r.job.gpu == 0
    assert win.job_panel.gpu.text() == "GPU 0" and win.job_panel.state.text() == "running"
    qtbot.waitUntil(lambda: r.outcome == "done", timeout=JOB_MS)
    assert r.state.units_done == 1 and r.state.exit_code == 0
    assert "fake step 3" in win.log_view.toPlainText()
    assert not (J.jobs_dir() / f"{pid}.json").exists()  # forgotten once settled
    assert manifest_path(project, "fake", None).exists()
    assert not running.record_path(project, "fake", None).exists()
    assert win.job_panel.state.text() == "done" and win.job_panel.cancel_btn.isHidden()
    assert win.job_panel.glyph.text() == "\N{CHECK MARK}" and not win.job_panel.spinner.running()
    assert win.job_panel.time.text().startswith("after ")
    stages = [win.import_screen.table.item(i, 0).text()
              for i in range(win.import_screen.table.rowCount())]  # fmt: skip
    assert "fake" in stages  # the overview was refreshed


def test_cancel_sends_sigterm_and_writes_no_manifest(qtbot, project, app_env):
    win = _window(qtbot, project)
    r = win.runner
    assert r.start(project.root, ["fake", str(project.root), "200", "0.2"]) is None
    rec_path = running.record_path(project, "fake", None)
    qtbot.waitUntil(lambda: rec_path.exists() and r.state.done >= 1, timeout=JOB_MS)
    rec = json.loads(rec_path.read_text())
    assert rec["pid"] == r.job.pid and rec["events"] == r.job.events
    assert rec["log"] and r.job.log.endswith(Path(rec["log"]).name)
    win.job_panel.cancel_btn.click()
    assert win.job_panel.state.text() == "cancelling"
    qtbot.waitUntil(lambda: r.outcome == "cancelled", timeout=JOB_MS)
    assert win.job_panel.glyph.text() == "\N{BLACK SQUARE}" and not win.job_panel.spinner.running()
    assert r.state.exit_code == 143
    assert json.loads(rec_path.read_text())["status"] == "cancelled"
    assert not manifest_path(project, "fake", None).exists()


def test_job_survives_the_app_and_is_picked_up_on_reopen(qtbot, project, app_env):
    from turntable2mesh.app import jobs as J

    win = _window(qtbot, project)
    assert win.runner.start(project.root, ["fake", str(project.root), "200", "0.2"]) is None
    job = win.runner.job
    qtbot.waitUntil(lambda: win.runner.state.done >= 1, timeout=JOB_MS)
    win.close()
    time.sleep(1.0)
    assert job.live()  # the app closed; the job didn't
    assert (J.jobs_dir() / f"{job.pid}.json").exists()
    win2 = _window(qtbot, project)  # reopen: picked up from the job file + events file
    r2 = win2.runner
    assert r2.job is not None and r2.job.pid == job.pid and r2.outcome == "running"
    assert r2.state.unit == "fake" and r2.state.done >= 1  # replayed from the events file
    before = r2.state.done
    qtbot.waitUntil(lambda: r2.state.done > before, timeout=JOB_MS)  # and still following
    assert win2.job_panel.command.text() == "fake"  # a plain name; the command is the tooltip
    assert "turntable2mesh fake" in win2.job_panel.command.toolTip()
    assert win2.job_panel.spinner.running()  # a picked-up job shows it is alive too
    assert r2.cancel()
    qtbot.waitUntil(lambda: r2.outcome == "cancelled", timeout=JOB_MS)


def test_a_job_started_outside_the_app_is_picked_up_from_its_running_record(
    qtbot, project, app_env, tmp_path
):
    script = tmp_path / "fake_stage.py"
    ev, lg = tmp_path / "ext.jsonl", tmp_path / "ext.log"
    with open(lg, "w") as out:
        env = {**os.environ, "PYTHONPATH": SRC}
        p = subprocess.Popen([sys.executable, str(script), "--events", str(ev), "fake",
                              str(project.root), "200", "0.2"], stdout=out,
                             stderr=subprocess.STDOUT, env=env)  # fmt: skip
    reaper = threading.Thread(target=p.wait, daemon=True)  # we're its parent: reap it
    reaper.start()
    app_env.append(p.pid)
    rec_path = running.record_path(project, "fake", None)
    t0 = time.monotonic()
    while not rec_path.exists() and time.monotonic() - t0 < 30:
        time.sleep(0.1)
    win = _window(qtbot, project)
    r = win.runner
    assert r.job is not None and r.job.external and r.job.pid == p.pid
    assert r.job.events == str(ev) and r.job.log == str(lg)
    qtbot.waitUntil(lambda: r.state.done >= 1, timeout=JOB_MS)
    assert r.cancel()
    qtbot.waitUntil(lambda: r.outcome == "cancelled", timeout=JOB_MS)


def test_one_heavy_job_at_a_time_and_the_ram_guard(qtbot, project, app_env, monkeypatch):
    from turntable2mesh.app import jobs as J
    from turntable2mesh.stages import mesh

    monkeypatch.setattr(J, "HEAVY", {"fake", "mesh"})
    win = _window(qtbot, project)
    assert win.runner.start(project.root, ["fake", str(project.root), "200", "0.2"]) is None
    assert win.runner.start(project.root, ["fake", str(project.root)]) == "A job is running. Wait."
    other = Project.create(project.root.parent / "proj2", project.root.parent / "photos")
    win2 = _window(qtbot, other)
    why = win2.runner.start(other.root, ["fake", str(other.root), "3", "0.1"])
    assert why == "Heavy job running. Wait." and win2.runner.job is None
    assert win.runner.cancel()  # possibly before the job installed its SIGTERM handler
    qtbot.waitUntil(lambda: win.runner.outcome == "cancelled", timeout=JOB_MS)
    monkeypatch.setattr(mesh, "ram_shortfall", lambda stage, key=None: f"{stage}: short of RAM")
    why = win2.runner.start(other.root, ["mesh", str(other.root)])
    assert why == "mesh_densify: short of RAM" and win2.runner.job is None


def test_process_screen_gpu_defaults_to_gpu0_and_starts_a_job(qtbot, project, app_env):
    win = _window(qtbot, project)
    ps = win.process_screen
    assert ps.gpu.currentText() == "GPU 0" and ps.step_btn.isEnabled()
    ps.COMMANDS = [("fake", ["fake"])]  # the fake stage takes <project> <steps> <seconds>
    ps.command.clear()
    ps.command.addItem("fake")
    orig = win.runner.start

    def start(root, cmd, gpu=0, options=None):
        return orig(root, [*cmd, "3", "0.1"], gpu, options)

    win.runner.start = start
    assert ps.start_step() is None
    assert win.runner.job.options == ["--code-changes", "skip"]  # Process skips code-only
    assert not ps.step_btn.isEnabled() and not ps.start_btn.isEnabled()  # one job at a time
    assert "A job is running" in ps.why.text()
    qtbot.waitUntil(lambda: win.runner.outcome == "done", timeout=JOB_MS)
    assert ps.step_btn.isEnabled()


def test_overview_times_and_columns(qtbot, project):
    from PySide6.QtWidgets import QHeaderView

    from turntable2mesh.core.stage import Manifest

    m = Manifest(stage="mesh_densify", unit="nearest", stage_version=1, key="k", params={},
                 inputs={}, tools={}, outputs={}, output_digest="d", started="2026-11-20T00:00:00",
                 finished="2026-11-20T00:33:00", duration_s=1967.98)  # fmt: skip
    project.manifests_dir.mkdir(exist_ok=True)
    (project.manifests_dir / "mesh_densify.nearest.json").write_text(m.model_dump_json())
    win = _window(qtbot, project)
    t = win.import_screen.table
    heads = [t.horizontalHeaderItem(i).text() for i in range(t.columnCount())]
    assert heads == ["Stage", "Unit", "State", "Finished", "Time", "Warnings", "Note"]
    assert t.item(0, 4).text() == "32 min 48 s"
    hdr = t.horizontalHeader()
    assert hdr.sectionResizeMode(0) == QHeaderView.ResizeMode.ResizeToContents
    assert hdr.stretchLastSection()
    from turntable2mesh.app.steps import LINES

    assert LINES["Groups"] == "Check and confirm the rings"


def test_running_indicator_moves_without_progress_events(qtbot, project, app_env):
    """The job bar's |/-\\ glyph and time move on a UI timer while the PID is alive, even when a
    step sends no progress for seconds (owner, 2026-11-21)."""
    from turntable2mesh.app.widgets import SPIN

    win = _window(qtbot, project)
    r, panel = win.runner, win.job_panel
    # 10-minute steps: no progress can arrive while the glyph is watched, however slow the
    # machine (the job is cancelled below)
    assert r.start(project.root, ["fake", str(project.root), "2", "600"]) is None
    qtbot.waitUntil(lambda: r.state.unit == "fake", timeout=JOB_MS)
    done, seen, times = r.state.done, set(), set()
    deadline = time.monotonic() + 30  # a busy machine fires the UI timer less often
    while len(seen) < 3 and time.monotonic() < deadline:
        qtbot.wait(130)
        seen.add(panel.glyph.text())
        times.add(panel.time.text())
    assert r.state.done == done  # no progress arrived meanwhile
    assert len(seen) >= 3 and seen <= set(SPIN) and panel.spinner.running()
    assert panel.step.text().startswith("fake")  # the current step from the events stream
    assert r.cancel()
    qtbot.waitUntil(lambda: r.outcome == "cancelled", timeout=JOB_MS)
    assert not panel.spinner.running() and panel.state.text() == "cancelled"
