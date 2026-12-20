"""Stage 4 (owner, 2026-12-11): Check, then Make outputs. The phase from the files (no flag list:
Check; flagged frames not fixed: Fix; else Make outputs), the Process screen's two buttons, and
the window after a check job: nothing to fix starts Make outputs by itself, frames to fix open the
first one on Fix. Offscreen."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
from fixtures.waits import JOB_MS
from test_app_outcome import FAKE
from test_masks_screen import project  # noqa: F401 (fixture)

from turntable2mesh.core import prompts as P

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = str(Path(__file__).resolve().parents[1] / "src")


def _anchors(proj) -> None:
    for ring in ("A_high", "B_high"):
        P.save(proj, P.RingPrompts(ring=ring, anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)])]))


def _flags(proj, frames: list[dict] | None) -> Path:
    """Write the flag list (None: remove it)."""
    from turntable2mesh.app import checkflow as CF

    f = CF.flags_path(proj.root)
    if frames is None:
        f.unlink(missing_ok=True)
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"frames": frames}))
    return f


def _flag(proj, ring: str, frame: int, cls: str = "A") -> dict:
    from turntable2mesh.app import masks as M

    ref = next(r for r in M.load(proj.root).frames if r.ring == ring and r.index == frame)
    why = {"a3": {"points": 24}, "untrusted": False} if cls == "A" else {"hits": 3}
    return {"ring": ring, "frame": frame, "stem": ref.stem, cls: why}


def _fix_by_hand(proj, ring: str, frame: int, after: Path) -> None:
    """A user correction on the frame, and its mask saved after the flag list."""
    from turntable2mesh.app import masks as M

    rp = P.load(proj, ring)
    rp.corrections.append(P.Correction(frame=frame, pos=[(0.4, 0.4)]))
    P.save(proj, rp)
    ref = next(r for r in M.load(proj.root).frames if r.ring == ring and r.index == frame)
    t = after.stat().st_mtime + 5
    os.utime(ref.final, (t, t))


def test_phase_from_the_files(project):  # noqa: F811
    from turntable2mesh.app import checkflow as CF

    _anchors(project)
    _flags(project, None)
    assert CF.phase(project.root).next == CF.CHECK  # no flag list: Check
    f = _flags(project, [_flag(project, "A_high", 1), _flag(project, "A_high", 2, "C")])
    ph = CF.phase(project.root)
    assert ph.next == CF.FIX and ph.flagged == 1 and ph.unfixed == [("A_high", 1)]
    rp = P.load(project, "A_high")  # autofix's own correction doesn't count as fixed
    rp.corrections.append(P.Correction(frame=1, pos=[(0.4, 0.4)], source="auto:1"))
    P.save(project, rp)
    assert CF.phase(project.root).next == CF.FIX
    _fix_by_hand(project, "A_high", 1, f)
    ph = CF.phase(project.root)
    assert ph.next == CF.MAKE and ph.unfixed == [] and ph.flagged == 1
    _flags(project, [])  # a flag list with nothing flagged
    assert CF.phase(project.root).next == CF.MAKE
    assert CF.is_check(["run", "/p", "--check"]) and not CF.is_check(["run", "/p"])


def _window(qtbot, proj):
    from turntable2mesh.app.main import build

    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1920, 1080)
    win.show()
    return win


def test_process_shows_check_then_make_outputs(qtbot, project):  # noqa: F811
    from turntable2mesh.app import steps as S

    _anchors(project)
    _flags(project, None)
    win = _window(qtbot, project)
    ps = win.process_screen
    # no flag list: Check is the next press; Make outputs waits for it
    assert ps.check_btn.objectName() == "primary" and ps.check_btn.isEnabled()
    assert ps.start_btn.objectName() == "" and not ps.start_btn.isEnabled()
    assert ps.why.text() == "No flag list yet. Press Check."
    st = S.states(project.root)
    assert st["Masks"].state != S.DONE and st["Fix"].state != S.DONE  # never done without it
    seen = []
    win.runner.start = lambda root, cmd, gpu=0, options=None: seen.append(cmd)
    assert ps.primary() is None and seen[-1] == ["run", str(project.root), "--check"]
    # flagged frames: a note and Open Fix on the first; Make outputs is one press
    f = _flags(project, [_flag(project, "A_high", 1)])
    ps.load_skipped()
    assert ps.start_btn.objectName() == "primary" and ps.start_btn.isEnabled()
    assert ps.why.text() == "1 flagged frame to fix." and ps.fix_btn.text() == "Open Fix"
    ps.fix_btn.click()
    assert win.fix_target == ("A_high", 1)
    assert S.states(project.root)["Fix"].state == S.NEEDS
    _fix_by_hand(project, "A_high", 1, f)
    ps.load_skipped()
    assert ps.why.text() == "" and not ps.why_row.isVisibleTo(ps)
    assert S.states(project.root)["Fix"].state == S.DONE
    assert ps.primary() is None and seen[-1][:3] == ["run", str(project.root), "--targets"]


def test_after_check_routes_to_make_or_fix(qtbot, project):  # noqa: F811
    _anchors(project)
    win = _window(qtbot, project)
    ps = win.process_screen
    seen = []
    win.runner.start = lambda root, cmd, gpu=0, options=None: seen.append(cmd)
    _flags(project, None)
    ps.load_skipped()
    assert ps.start_check() is None
    _flags(project, [])  # the check made a clean flag list
    assert ps.after_check(True) == "make"
    assert seen[-1] == ["run", str(project.root), "--targets", "colmap,finish"]
    assert ps.start_check() is None
    _flags(project, [_flag(project, "B_high", 2)])  # this time a frame needs a human
    n = len(seen)
    assert ps.after_check(True) == "fix" and len(seen) == n  # nothing else started
    assert win.fix_target == ("B_high", 2)
    assert ps.start_check() is None
    n = len(seen)
    assert ps.after_check(False) == "" and len(seen) == n  # a failed check: no next step
    assert ps.after_check(True) == ""  # not started here (already handled): nothing


@pytest.fixture
def fake_jobs(tmp_path, monkeypatch):
    from turntable2mesh.app import jobpanel
    from turntable2mesh.app import jobs as J

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    monkeypatch.setenv("PYTHONPATH", SRC)
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE)
    started: list[list[str]] = []
    pids: list[int] = []
    orig = jobpanel.JobRunner.start

    def start(self, root, command, gpu=0, options=None):
        self.cli = [sys.executable, str(script)]
        why = orig(self, root, command, gpu, options)
        if self.job is not None:
            started.append(list(command))
            pids.append(self.job.pid)
        return why

    monkeypatch.setattr(jobpanel.JobRunner, "start", start)
    yield started
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_one_press_from_check_to_outputs(qtbot, project, fake_jobs):  # noqa: F811
    """4a in small: a check job that ends cleanly with nothing flagged starts Make outputs by
    itself; no second press."""
    _anchors(project)
    _flags(project, None)
    win = _window(qtbot, project)
    ps = win.process_screen
    _flags(project, [])  # what the (fake) check leaves: a flag list, nothing flagged
    assert ps.check_btn.objectName() == "primary"  # read before the list appeared
    ps.check_btn.click()
    qtbot.waitUntil(lambda: len(fake_jobs) == 2, timeout=JOB_MS)
    assert fake_jobs[0] == ["run", str(project.root), "--check"]
    assert fake_jobs[1][:3] == ["run", str(project.root), "--targets"]
    qtbot.waitUntil(lambda: win.runner.outcome == "done", timeout=JOB_MS)
    time.sleep(0.2)
    assert len(fake_jobs) == 2  # the outputs job doesn't start anything after it


def test_check_with_flagged_frames_lands_on_the_first(qtbot, project, fake_jobs):  # noqa: F811
    """4b in small: frames flagged by the check: Fix opens on the first; Make outputs is then
    one press."""
    from turntable2mesh.app.steps import NAMES

    _anchors(project)
    _flags(project, None)
    win = _window(qtbot, project)
    _flags(project, [_flag(project, "B_high", 3), _flag(project, "A_high", 1)])
    win.process_screen.check_btn.click()
    qtbot.waitUntil(lambda: win.fix_target == ("A_high", 1), timeout=JOB_MS)  # list order
    assert win.steps.currentRow() == NAMES.index("Fix")
    assert len(fake_jobs) == 1  # no outputs job


def test_a_per_frame_cut_fixes_a_flagged_frame(project):  # noqa: F811
    """ui2-7: a per-frame cut saved on a flagged frame (prompts/<ring>.cuts.json) counts as its
    fix, as a correction does; the window said "2 flagged frames to fix" after both were cut."""
    from turntable2mesh.app import checkflow as CF
    from turntable2mesh.app import masks as M
    from turntable2mesh.core import frame_cuts as FC

    _anchors(project)
    f = _flags(project, [_flag(project, "A_high", 1)])
    assert CF.phase(project.root).unfixed == [("A_high", 1)]
    ref = next(r for r in M.load(project.root).frames if r.ring == "A_high" and r.index == 1)
    cut = FC.FrameCut(id="c1", frame=1, stem=ref.stem, polygons=[[(0, 0), (9, 0), (9, 9)]],
                      full_size=(100, 100), removed_frac=0.004)  # fmt: skip
    FC.save(project, FC.RingCuts(ring="A_high", cuts=[cut]))
    assert CF.phase(project.root).unfixed == [("A_high", 1)]  # the mask isn't saved after yet
    t = f.stat().st_mtime + 5
    os.utime(ref.final, (t, t))
    ph = CF.phase(project.root)
    assert ph.next == CF.MAKE and ph.unfixed == []
