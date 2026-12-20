"""ui-batch-1 stage 8, overall progress: "Step 4 of 9 · about 40 min left" in the job line. The
steps of each command, the estimate from the last run (up-to-date units count nothing, never-run
steps make it "at least"), the text as stages start, and a real job's job line. Offscreen."""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fixtures.waits import JOB_MS

from turntable2mesh.app import progress as PG
from turntable2mesh.app.jobs import JobState
from turntable2mesh.core.project import Project

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _names(steps):
    return [s.name for s in steps]


def test_steps_of_each_command():
    run = PG.steps_for(["run", "/p", "--targets", "colmap,mesh,splat", "--gpu", "0"])
    assert _names(run) == ["Masks", "Camera positions", "Checking cameras",
                           "Checking masks", "Fixing masks", "COLMAP export",
                           "Full-size export", "Flagging frames", "Mesh",
                           "Splat"]  # fmt: skip
    assert len(PG.steps_for(["run", "/p"])) == 6  # COLMAP only, the default
    assert _names(PG.steps_for(["run", "/p"], ["photocatch"]))[-3:] == [
        "Full-size export", "Flagging frames", "PhotoCatch"]  # fmt: skip
    assert "COLMAP export" not in _names(PG.steps_for(["run", "/p"], ["photocatch"]))
    assert len(PG.steps_for(["mesh", "/p"])) == 6
    assert _names(PG.steps_for(["prepare", "/f", "--project", "/p"]))[0] == "Reading photos"
    assert _names(PG.steps_for(["export", "/p", "--target", "realityscan"])) == [
        "Export (realityscan)"]  # fmt: skip
    assert _names(PG.steps_for(["autofix", "/p", "--force"])) == ["Fixing masks"]
    assert PG.steps_for(["group-edit", "/p", "merge"]) == [] and PG.steps_for([]) == []


def test_which_units_a_step_covers():
    mesh = PG.Step("Mesh", ("mesh_*",))
    assert mesh.covers("mesh_densify", "nearest") and not mesh.covers("mask", "A")
    exp = PG.Step("COLMAP export", ("export[colmap]",))
    assert exp.covers("export", "colmap") and not exp.covers("export", "fullres")
    masks = PG.Step("Masks", ("mask",))
    assert masks.covers("mask", "A_low") and masks.covers("mask", None)
    assert not masks.covers(None, None)


def test_estimate_from_the_last_run(tmp_path, monkeypatch, isolated_config):
    from turntable2mesh.app import jobs
    from turntable2mesh.core import status

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")

    def m(d):
        return SimpleNamespace(duration_s=d)

    manifests = {("mask", "A"): m(60), ("mask", "B"): m(90), ("solve", None): m(600),
                 ("export", "colmap"): m(30), ("export", "fullres"): m(300),
                 ("mesh_densify", "nearest"): m(1000), ("mesh_texture", "nearest"): m(500),
                 ("mesh_densify", "conservative"): m(400)}  # fmt: skip
    states = {("mask", "A"): SimpleNamespace(state="done"),
              ("mask", "B"): SimpleNamespace(state="stale"),
              ("export", "colmap"): SimpleNamespace(state="older code")}  # fmt: skip
    monkeypatch.setattr(status, "load_manifests", lambda p: (manifests, []))
    monkeypatch.setattr(jobs, "project_states", lambda root: states)
    steps = PG.estimate(proj.root, PG.steps_for(["run", "/p", "--targets", "colmap,mesh"]))
    est = {s.name: s.est_s for s in steps}
    assert est["Masks"] == 90  # A is up to date: skipped
    assert est["Camera positions"] == 600
    assert est["COLMAP export"] == 0  # built with older code: left as it is
    assert est["Checking masks"] is None  # never run: unknown
    assert est["Mesh"] == 1500  # the costliest mask mode, not both
    assert est["Full-size export"] == 300


def test_overall_text_as_stages_start():
    steps = [PG.Step("Masks", ("mask",), 600), PG.Step("Camera positions", ("solve",), 1800),
             PG.Step("Fixing masks", ("autofix",), 600)]  # fmt: skip
    assert PG.overall(steps, [], now=0) == "Step 1 of 3 · about 50 min left"
    tl = [("mask", "A", 100.0), ("mask", "B", 200.0)]
    assert PG.overall(steps, tl, now=400) == "Step 1 of 3 · about 45 min left"  # 5 min in
    tl.append(("solve", None, 700.0))
    assert PG.overall(steps, tl, now=1300) == "Step 2 of 3 · about 30 min left"
    assert PG.overall(steps, tl, now=9000) == "Step 2 of 3 · about 10 min left"  # overran
    tl.append(("autofix", None, 9000.0))
    assert PG.overall(steps, tl, now=9590) == "Step 3 of 3 · almost done"
    tl.append(("validate", None, 9595.0))  # a stage of no step (or an earlier one) changes nothing
    assert PG.overall(steps, tl, now=9590) == "Step 3 of 3 · almost done"
    steps[2].est_s = None  # never run before
    assert PG.overall(steps, tl[:3], now=1300) == "Step 2 of 3 · at least 20 min left"
    assert PG.overall(steps, tl, now=9590) == "Step 3 of 3 · time unknown"
    assert PG.overall([PG.Step("Mesh", ("mesh_*",), 4300)], [], now=0) == "about 1 h 12 min left"
    assert PG.left_words(2964, True) == "about 49 min left"  # whole minutes, no seconds
    assert PG.left_words(80, False) == "at least 1 min left"
    assert PG.overall([], [], now=0) == ""
    busy = PG.overall(steps, [], now=0, estimating=True)
    assert busy == "Step 1 of 3 · estimating…"


def test_job_state_keeps_the_outputs_and_its_own_starts():
    s = JobState()
    s.apply({"event": "command", "pid": 10, "command": "run"})
    s.apply({"event": "targets", "pid": 10, "targets": ["colmap", "mesh"]})
    s.apply({"event": "start", "pid": 10, "stage": "mask", "unit": "A",
             "t": "2026-12-11T01:00:00.000-08:00"})  # fmt: skip
    s.apply({"event": "start", "pid": 11, "stage": "splat", "unit": "rgba",
             "t": "2026-12-11T01:00:05.000-08:00"})  # the splat branch beside the mesh  # fmt: skip
    s.apply({"event": "start", "pid": 10, "stage": "solve", "unit": None, "t": "garbled"})
    assert s.targets == ["colmap", "mesh"]
    assert [(a, b) for a, b, _ in s.timeline] == [("mask", "A"), ("solve", None)]
    assert s.timeline[0][2] == pytest.approx(1796979600.0)


# --- the job line, with a real job -------------------------------------------------------------

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# `FAKE --events F [options] run <project> ... `: says its outputs, then starts mask, solve and
# autofix units, and ends cleanly. Each unit finishes when the test creates go<n> in $FAKE_GATE,
# so the test sees every step however busy the machine is.
FAKE = r"""
import os, sys, time
from pathlib import Path
from turntable2mesh.core import events

a = sys.argv[1:]
events.configure(a[1])
events.emit("command", command="run", argv=a)
events.emit("targets", targets=["colmap"], targets_from="default", preset=None,
            preset_path=None, settings={})
gate = Path(os.environ["FAKE_GATE"])
units = (("mask", "A"), ("mask", "B"), ("solve", None), ("autofix", None))
for n, (stage, unit) in enumerate(units, 1):
    events.emit("start", stage=stage, unit=unit, key="k")
    t0 = time.monotonic()
    while not (gate / f"go{n}").exists() and time.monotonic() - t0 < 300:
        time.sleep(0.05)
    events.emit("finish", stage=stage, unit=unit, status="done", duration_s=1.2, warnings=0)
events.emit("exit", exit_code=0)
"""


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def test_the_job_line_shows_the_step_and_time_left(qtbot, project, tmp_path, monkeypatch):
    from turntable2mesh.app import jobpanel
    from turntable2mesh.app import jobs as J
    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    monkeypatch.setenv("PYTHONPATH", SRC)
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    monkeypatch.setenv("FAKE_GATE", str(tmp_path))
    import threading

    release, est_done = threading.Event(), threading.Event()

    def est(root, steps):  # the last run's times (the estimate itself is tested above)
        release.wait(60)  # slow, as on a big project, until the test lets it finish
        for s, secs in zip(steps, (600, 1800, 60, 60, 600, 30), strict=False):
            s.est_s = secs
        est_done.set()
        return steps

    def go(*ns):  # let the fake job's units n finish
        for n in ns:
            (tmp_path / f"go{n}").touch()

    monkeypatch.setattr(PG, "estimate", est)
    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.show()
    r = win.runner
    r.cli = [sys.executable, str(script)]
    started = []
    try:
        orig = jobpanel.JobRunner.start
        assert orig(r, project.root, ["run", str(project.root)], 0) is None
        assert not est_done.is_set()  # the estimate runs beside the window: start didn't wait
        started.append(r.job.pid)
        panel = win.job_panel
        qtbot.waitUntil(lambda: panel.overall.text().startswith("Step 1 of 6 · "),
                        timeout=JOB_MS)  # fmt: skip
        assert panel.overall.isVisible()
        assert panel.overall.text().endswith("estimating…")
        release.set()
        qtbot.waitUntil(lambda: "about" in panel.overall.text(), timeout=JOB_MS)  # estimated
        assert panel.overall.isVisible()
        go(1, 2)  # both mask units: Masks is step 1, Camera positions step 2
        qtbot.waitUntil(lambda: panel.overall.text().startswith("Step 2 of 6 · about "),
                        timeout=JOB_MS)  # fmt: skip
        go(3)  # solve done: the next unit is autofix, Fixing masks (step 5)
        qtbot.waitUntil(lambda: panel.overall.text().startswith("Step 5 of 6 · about "),
                        timeout=JOB_MS)  # fmt: skip
        go(4)
        qtbot.waitUntil(lambda: r.outcome == "done", timeout=JOB_MS)
        assert panel.overall.text() == "" and not panel.overall.isVisible()
    finally:
        for pid in started:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
