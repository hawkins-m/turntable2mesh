"""Find and run the COLMAP binary."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from contextvars import ContextVar
from pathlib import Path

from turntable2mesh.core.config import binary

log = logging.getLogger(__name__)

MIN_VERSION = (4, 1)
# peak RSS (MiB) of each COLMAP run, appended when a list is set for this thread (the solve's
# multi-start measures each start's programs: colmap/memory.py). The program's own high-water mark
# (VmHWM), sampled while it runs: wait4's ru_maxrss also counts the parent's RSS at the fork/exec,
# so a large solve process made every program look large (2026-12-05: 17.5 GiB recorded for MSI
# starts whose biggest program used 2.3 GiB).
peaks: ContextVar[list[float] | None] = ContextVar("colmap_peaks", default=None)


class ColmapError(RuntimeError):
    """COLMAP is missing, too old, or a command failed; the message is meant for the user."""


def colmap_binary(cfg: dict) -> str:
    return binary(cfg, "colmap")


def version(colmap: str) -> str:
    """'4.1.1 (a0d785f, without CUDA)'. Raises ColmapError if missing or older than 4.1."""
    try:
        out = subprocess.run([colmap, "help"], capture_output=True, text=True, timeout=30).stdout
    except FileNotFoundError as e:
        raise ColmapError(
            f"COLMAP not found ('{colmap}'); set [binaries] colmap in the user config"
        ) from e
    m = re.search(r"COLMAP (\d+)\.(\d+)(?:\.(\d+))?(?: \(Commit (\w+))?", out)
    if not m:
        raise ColmapError(f"couldn't read a version from `{colmap} help`")
    ver = tuple(int(x) for x in m.groups()[:3] if x is not None)
    if ver[:2] < MIN_VERSION:
        raise ColmapError(f"COLMAP {'.'.join(map(str, ver))} is too old; need >= 4.1")
    cuda = "with CUDA" if "with CUDA" in out else "without CUDA"
    commit = f"{m.group(4)}, " if m.group(4) else ""
    return f"{'.'.join(map(str, ver))} ({commit}{cuda})"


def _hwm_kib(pid: int) -> int:
    """The process's own peak RSS so far (VmHWM, KiB); 0 once it has exited or can't be read."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def _wait_with_peak(pid: int) -> tuple[int, int]:
    """Wait for pid; returns (wait status, its own peak RSS in KiB). Popen returns only after the
    exec, so every sample is the program's, never the parent's. Polls from 10 ms, backing off to
    0.5 s: a short program costs no wait, and growth in its last half second can be missed (a
    peak held that briefly is rare, and the planner's margin covers it)."""
    peak, delay = 0, 0.01
    while True:
        done, status, _ru = os.wait4(pid, os.WNOHANG)
        if done == pid:
            return status, peak
        peak = max(peak, _hwm_kib(pid))
        time.sleep(delay)
        delay = min(delay * 2, 0.5)


def run(colmap: str, args: list[str], log_file: Path) -> float:
    """Run `colmap <args>`, output to log_file. Returns seconds; raises ColmapError on failure."""
    from turntable2mesh.core import cancel

    if cancel.cancelling():  # a start's thread mustn't launch anything once a cancel began
        raise cancel.Cancelled("SIGTERM")
    cmd = [colmap, *args]
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log.info("colmap %s", args[0])
    log.debug("%s", " ".join(cmd))
    t = time.monotonic()
    with open(log_file, "w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        try:
            status, peak_kib = _wait_with_peak(p.pid)
        except BaseException:
            p.kill()
            p.wait()
            raise
        p.returncode = os.waitstatus_to_exitcode(status)
    dt = time.monotonic() - t
    sink = peaks.get()
    if sink is not None:
        sink.append(peak_kib / 1024)
    if p.returncode != 0:
        tail = log_file.read_text(errors="replace").strip().splitlines()[-5:]
        raise ColmapError(
            f"colmap {args[0]} failed (exit {p.returncode}); see {log_file}\n" + "\n".join(tail)
        )
    return dt


def output(colmap: str, args: list[str]) -> str:
    """Run a quick command and return stdout + stderr (model_analyzer logs to stderr)."""
    r = subprocess.run([colmap, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise ColmapError(f"colmap {args[0]} failed (exit {r.returncode}): {r.stderr[-500:]}")
    return r.stdout + r.stderr
