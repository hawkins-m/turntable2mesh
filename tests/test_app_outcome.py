"""ui-batch-1 stage 5, outcome banners: a job that ended badly shows what happened in plain words,
with a button to the fix and one to the log. The four failure states (failed, needs input, gate
failed, autofix out of time) are reached by real detached jobs (a fake CLI that exits the way
the real one does); the words are checked without Qt too. Offscreen."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fixtures.waits import JOB_MS

from turntable2mesh.app import outcome as O
from turntable2mesh.core.project import Project

SRC = str(Path(__file__).resolve().parents[1] / "src")

# `FAKE --events F [global options] <command> <project> <exit code> <message> [--autofix-time]
# [--gpu N]`: emits the events the CLI would and exits with the code; --autofix-time (and any
# `autofix` command) writes an autofix report that stopped at its time limit, as a real autofix
# would during the job.
FAKE = r"""
import json, sys, time
from pathlib import Path
from turntable2mesh.core import events

a = sys.argv[1:]
events.configure(a[1])
a = a[2:]
for opt in ("--code-changes", "--include"):
    while opt in a:
        i = a.index(opt)
        del a[i:i + 2]
cmd, project = a[0], Path(a[1])
given = len(a) > 3 and a[2].isdigit()  # `autofix <project> --force --gpu 0`: a clean exit
code, msg = (int(a[2]), a[3]) if given else (0, "")
events.emit("command", command=cmd, argv=a)
events.emit("start", stage="fake", unit=None, key="k")
time.sleep(0.3)
if "--autofix-time" in a or cmd == "autofix":
    d = project / "50_reports" / "autofix"
    d.mkdir(parents=True, exist_ok=True)
    (d / "autofix.json").write_text(json.dumps({
        "stop": "round 2 would take about 1 h 10 m; 25 m left of the 90 m limit: not started",
        "time_limit": {"limit_s": 5400, "elapsed_s": 5300, "stopped": True}}))
if code:
    print(msg, file=sys.stderr, flush=True)
    events.emit("error", stage=None, unit=None, kind="command", msg=msg, exit_code=code)
else:
    events.emit("finish", stage="fake", unit=None, status="done", duration_s=0.3, warnings=0)
events.emit("exit", exit_code=code)
sys.exit(code)
"""


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def _write_gate(root: Path, gate: dict, **extra) -> None:
    d = root / "50_reports"
    d.mkdir(parents=True, exist_ok=True)
    body = {"params": {"min_registered_ratio": 0.95, "max_mean_reproj_px": 1.0}, "gate": gate}
    (d / "gate.json").write_text(json.dumps(body | extra))


# --- the words (no Qt) -------------------------------------------------------------------------


def test_no_banner_for_running_cancelled_or_clean_jobs(tmp_path):
    for outcome in ("running", "cancelled", "done"):
        assert O.explain(tmp_path, ["run"], "2026-12-11T01:00:00", outcome, 0, [], None) is None
    # the grouping commands answer "needs input" until the rings are confirmed: no banner
    for cmd in ("group", "group-edit"):
        assert O.explain(tmp_path, [cmd], "", "needs input", 3, ["confirm"], None) is None


def test_failed_says_what_it_said_and_the_advice_by_kind(tmp_path):
    b = O.explain(tmp_path, ["run"], "", "failed", 1, ["mapper crashed (exit -11)"], "/l.log")
    assert b.kind == O.FAILED and b.title == "Processing stopped: error"
    assert "It said: mapper crashed (exit -11)" in b.detail
    assert "finished steps are kept" in b.detail
    assert b.fix == "Process" and b.log == "/l.log"
    b = O.explain(tmp_path, ["mesh"], "", "failed", 1, ["OpenMVS not found: set openmvs_dir"],
                  None)  # fmt: skip
    assert b.title == "Mesh: tool missing" and b.fix == O.SETUP
    assert b.fix_label == "Check setup"
    b = O.explain(tmp_path, ["mesh"], "", "failed", 1, ["predicted peak 61 GiB over free RAM"],
                  None)  # fmt: skip
    assert b.title == "Mesh: out of memory" and b.fix == "Process"
    b = O.explain(tmp_path, ["run"], "", "failed", 1, [], None)
    assert "gave no message" in b.detail
    b = O.explain(tmp_path, ["run"], "", "died", None, [], "/l.log")
    assert b.kind == O.DIED and "stopped unexpectedly" in b.title and b.fix == "Process"


def test_gate_reasons_in_plain_words(tmp_path):
    _write_gate(tmp_path, {"one_model": False, "registered_ok": False, "circularity_ok": False,
                           "reproj_ok": False, "turn_ok": False, "left_out_ok": False,
                           "blocks_ok": False, "starts_ok": False, "pass": False},
                well_registered_pct=81.5, bad_rings=["B_low"], mean_reproj_px=1.37,
                turn_failed=["C_mid"], left_out_share=0.12)  # fmt: skip
    r = O.gate_reasons(tmp_path)
    assert len(r) == 8
    assert "Only 81.5 % placed (95 % needed)." in r
    assert "Camera path not round: B_low." in r
    assert "Camera error 1.37 px (max 1.0)." in r
    assert "12 % of photos left out." in r
    _write_gate(tmp_path, {"pass": False, "reason": "no model"})
    assert O.gate_reasons(tmp_path) == ["No camera positions found."]
    (tmp_path / "50_reports" / "gate.json").unlink()
    assert O.gate_reasons(tmp_path) == ["Reason unknown. See log."]
    _write_gate(tmp_path, {"one_model": True, "reproj_ok": False, "pass": False},
                mean_reproj_px=1.2)  # fmt: skip
    b = O.explain(tmp_path, ["run"], "", "failed", 2, ["gate FAILED: {...}"], None)
    assert b.kind == O.GATE and b.fix == "Masks"
    assert b.title == "Cameras didn't pass the checks"
    assert "Camera error 1.20 px" in b.detail and "COLMAP export was still written" in b.detail
    assert "gate FAILED" not in b.detail  # the command's own wording isn't repeated


def test_out_of_time_only_when_autofix_stopped_during_this_job(tmp_path):
    d = tmp_path / "50_reports" / "autofix"
    d.mkdir(parents=True)
    rep = {"stop": "round 1 would take about 1 h 35 m: not started",
           "time_limit": {"limit_s": 5400, "elapsed_s": 4000, "stopped": True}}  # fmt: skip
    (d / "autofix.json").write_text(json.dumps(rep))
    now = datetime.now()
    before = (now - timedelta(minutes=5)).isoformat(timespec="seconds")
    after = (now + timedelta(minutes=5)).isoformat(timespec="seconds")
    b = O.explain(tmp_path, ["run"], before, "done", 0, [], None)
    assert b.kind == O.OUT_OF_TIME and b.fix == O.MORE_TIME and b.minutes == 90
    assert "round 1 would take about 1 h 35 m" in b.detail and b.fix_label == "More time"
    assert "More time sets the limit to 180 min and runs it again." in b.detail
    assert O.explain(tmp_path, ["run"], after, "done", 0, [], None) is None  # an older report
    assert O.explain(tmp_path, ["export"], before, "done", 0, [], None) is None
    b = O.explain(tmp_path, ["run"], before, "failed", 2, [], None)  # and then the gate failed
    assert b.kind == O.OUT_OF_TIME and "failed the quality check" in b.detail
    rep["time_limit"]["stopped"] = False
    (d / "autofix.json").write_text(json.dumps(rep))
    assert O.explain(tmp_path, ["run"], before, "done", 0, [], None) is None
    assert O.more_time_default(90) == 180 and O.more_time_default(120) == 240
    assert O.more_time_default(None) == 180


def test_needs_input_goes_to_the_screen_that_fixes_it(project):
    b = O.explain(project.root, ["run"], "", "needs input", 3, ["grouping not confirmed"], None)
    assert b.kind == O.NEEDS_INPUT and b.title == "Processing needs you"
    assert b.fix == "Import" and b.fix_label == "Go to Import"  # nothing grouped yet
    assert "finished steps are kept" in b.detail


# --- the window: real jobs ---------------------------------------------------------------------

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def fake_jobs(tmp_path, monkeypatch):
    from turntable2mesh.app import jobpanel
    from turntable2mesh.app import jobs as J

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    monkeypatch.setenv("PYTHONPATH", SRC)
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE)
    started: list[int] = []
    orig = jobpanel.JobRunner.start

    def start(self, root, command, gpu=0, options=None):
        self.cli = [sys.executable, str(script)]
        why = orig(self, root, command, gpu, options)
        if self.job is not None:
            started.append(self.job.pid)
        return why

    monkeypatch.setattr(jobpanel.JobRunner, "start", start)
    yield started
    for pid in started:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _window(qtbot, project):
    from turntable2mesh.app.main import build

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    return win


def _run(qtbot, win, project, command, code, msg, *extra):
    r = win.runner
    assert r.start(project.root, [command, str(project.root), str(code), msg, *extra]) is None
    qtbot.waitUntil(lambda: r.outcome not in ("", "running"), timeout=JOB_MS)
    return win.outcome_banner


def _plain(banner):
    """No banner says only the word "failed"."""
    assert banner.isVisible()
    assert banner.title.text().strip().lower() not in ("failed", "")
    assert banner.text.text() and banner.fix_btn.text()
    assert len(banner.toolTip()) > 30  # the full explanation, one hover away
    # the line shown: what is wrong, then the fix, ten words at most
    assert len(f"{banner.title.text()} {banner.text.text()}".split()) <= 10
    assert banner.log_btn.isVisible()


def test_failed_job_shows_its_banner_and_opens_the_log(qtbot, project, fake_jobs, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "run", 1, "mapper crashed (exit -11)")
    _plain(b)
    assert b.title.text() == "Processing stopped: error"
    assert "mapper crashed (exit -11)" in b.toolTip()
    assert win.runner.outcome == "failed" and win.job_panel.state.text() == "failed"
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    b.log_btn.click()
    assert opened and opened[0].toLocalFile() == win.runner.job.log
    b.fix_btn.click()
    assert win.stack.currentWidget() is win.process_screen
    b.close_btn.click()
    assert not b.isVisible()


def test_failed_for_a_missing_tool_offers_check_setup(qtbot, project, fake_jobs, monkeypatch):
    from turntable2mesh.app import setupcheck

    monkeypatch.setattr(setupcheck.SetupCheckDialog, "start_full", lambda self: None)
    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "mesh", 1, "OpenMVS not found: set [binaries] openmvs_dir")
    _plain(b)
    assert b.fix_btn.text() == "Check setup"
    b.fix_btn.click()
    assert win.setup_dialog is not None and win.setup_dialog.isVisible()


def test_needs_input_job_shows_its_banner(qtbot, project, fake_jobs):
    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "run", 3, "grouping not confirmed or anchors missing")
    _plain(b)
    assert win.runner.outcome == "needs input"
    assert b.title.text() == "Processing needs you"
    assert b.fix_btn.text() == "Go to Import"
    win.steps.setCurrentRow(5)
    b.fix_btn.click()
    assert win.stack.currentWidget() is win.import_screen


def test_gate_failed_job_shows_its_banner(qtbot, project, fake_jobs):
    _write_gate(project.root, {"one_model": True, "registered_ok": False, "pass": False},
                well_registered_pct=88.0)  # fmt: skip
    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "run", 2, "gate FAILED (see 50_reports/gate.json)")
    _plain(b)
    assert b.title.text() == "Cameras didn't pass the checks"
    assert "Only 88.0 % placed" in b.toolTip()
    b.fix_btn.click()
    assert win.stack.currentWidget() is win.masks_screen


def test_autofix_out_of_time_shows_its_banner_and_allows_more_time(qtbot, project, fake_jobs,
                                                                   monkeypatch):  # fmt: skip
    from PySide6.QtGui import QDesktopServices

    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "run", 0, "", "--autofix-time")
    _plain(b)
    assert win.runner.outcome == "done"
    assert b.title.text() == "Mask fixing ran out of time"
    assert "25 m left of the 90 m limit" in b.toolTip()
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    pid = win.runner.job.pid
    b.fix_btn.click()  # one click: the new limit written with `set`, then autofix again
    assert not opened  # no settings file to edit by hand
    toml = (project.root / "project.toml").read_text()
    assert "[params.autofix]" in toml and "time_limit_minutes = 180" in toml
    assert win.runner.job.pid != pid
    assert win.runner.job.args[:3] == ["autofix", str(project.root), "--force"]
    assert win.statusBar().currentMessage() == "Limit now 180 min. Running again."
    qtbot.waitUntil(lambda: win.runner.outcome not in ("", "running"), timeout=JOB_MS)
    # the new run's report again says it stopped (the fake always does): a new banner
    assert b.isVisible() and b.title.text() == "Mask fixing ran out of time"


def test_more_time_not_saved_starts_nothing(qtbot, project, fake_jobs, monkeypatch):
    from turntable2mesh.app import lengths

    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "run", 0, "", "--autofix-time")
    monkeypatch.setattr(lengths, "cli_set", lambda root, key, values: (False, "disk full"))
    pid = win.runner.job.pid
    b.fix_btn.click()
    assert win.runner.job.pid == pid  # nothing started
    assert win.statusBar().currentMessage() == "Time limit not saved: disk full"


def test_a_new_job_clears_the_old_banner(qtbot, project, fake_jobs):
    win = _window(qtbot, project)
    b = _run(qtbot, win, project, "run", 1, "boom")
    assert b.isVisible()
    r = win.runner
    assert r.start(project.root, ["run", str(project.root), "0", ""]) is None
    assert not b.isVisible()
    qtbot.waitUntil(lambda: r.outcome == "done", timeout=JOB_MS)
    time.sleep(0.1)
    assert not b.isVisible()  # a clean job: no banner
