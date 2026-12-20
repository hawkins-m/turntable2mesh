"""The picker lock (core/picker_lock.py): a picker or per-frame cut holds a running record for
its ring, from the app or a terminal alike; the app and the CLI refuse a second picker and any
job on that ring meanwhile; a stale record (PID gone) is reported and cleared. The real per-frame
cut window, offscreen, on a synthetic project."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest
from test_fix_page import SRC
from test_mask import setup as mask_setup  # noqa: F401 (fixture)
from typer.testing import CliRunner

from turntable2mesh.app import jobs as J
from turntable2mesh.cli import app
from turntable2mesh.core import picker_lock as L

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PYTHONPATH", SRC)
    monkeypatch.setenv("HOME", str(home))  # pickers started here read no real user config
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return tmp_path


def _cli(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def _wait_record(proj, key, timeout=60.0):
    path = L.record_path(proj, key)
    t0 = time.monotonic()
    while not path.exists() and time.monotonic() - t0 < timeout:
        time.sleep(0.1)
    assert path.exists(), f"no picker record {path.name}"
    time.sleep(1.5)  # into the window's event loop
    return path


def test_hold_writes_and_always_removes_its_record(mask_setup):  # noqa: F811
    proj, _ = mask_setup
    with L.hold(proj, "frame_cut", "A_mid") as path:
        rec = json.loads(path.read_text())
        assert path.name == "picker.A_mid.json" and rec["pid"] == os.getpid()
        assert rec["ring"] == "A_mid" and rec["mode"] == "frame_cut"
        with pytest.raises(L.PickerBusy, match="per-frame cut is open on A_mid"):
            with L.hold(proj, "frame_cut", "A_mid"):
                pass
        with pytest.raises(L.PickerBusy):  # a correction picker needs every ring
            with L.hold(proj, "correct", "B"):
                pass
    assert not path.exists()
    with pytest.raises(RuntimeError):
        with L.hold(proj, "correct", "A_mid") as path:
            assert path.name == "picker.all.json"
            raise RuntimeError("the window failed")
    assert not path.exists()  # removed however it ends


def test_stale_record_is_reported_and_cleared(mask_setup, caplog):  # noqa: F811
    proj, _ = mask_setup
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    path = L.record_path(proj, "A_mid")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": "picker", "ring": "A_mid", "mode": "frame_cut",
                                "pid": gone.pid, "pid_start_ticks": 1,
                                "started": "2026-11-20T10:00:00"}))  # fmt: skip
    # reused PID protection: a live PID with another start time is stale too
    other = L.record_path(proj, "B")
    other.write_text(json.dumps({"stage": "picker", "ring": "B", "mode": "frame_cut",
                                 "pid": os.getpid(), "pid_start_ticks": -5}))  # fmt: skip
    live, stale = L.scan(proj)
    assert live == [] and {s["ring"] for s in stale} == {"A_mid", "B"}
    assert not path.exists() and not other.exists()
    assert "stale picker record cleared" in caplog.text and str(gone.pid) in caplog.text
    # the CLI clears one on its way and goes on (no refusal)
    path.write_text(json.dumps({"stage": "picker", "ring": "A_mid", "mode": "frame_cut",
                                "pid": gone.pid, "pid_start_ticks": 1}))  # fmt: skip
    assert L.check_job(proj, ["mask", "--ring", "A_mid"]) is None and not path.exists()
    path.write_text("{broken")
    assert L.open_rings(proj) == set() and not path.exists()
