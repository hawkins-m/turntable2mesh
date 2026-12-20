"""Peak memory and wall time of a stage, for its manifest's `summary.resources` (owner,
2026-11-20: the RAM upgrade decision needs per-stage peaks).

A thread samples the resident memory (VmRSS from /proc) of this process and every descendant
(COLMAP, OpenMVS, GPU workers, ProcessPool workers) every `interval` seconds while the stage
runs. Fields (MiB, seconds):

- peak_rss_total_mib: the largest sum over the process tree at one sample (what the machine
  had to hold for this stage);
- peak_rss_self_mib: this Python process alone;
- peak_rss_child_mib, peak_child: the largest single descendant and its program name;
- wall_s: the stage's wall time; samples, interval_s: how it was measured.

Sampling misses spikes shorter than `interval`; Linux only (elsewhere the field is omitted).

A run that trains the splat beside the mesh (core/memguard.py) starts the splat branch as a child
process and adds its PID to `EXCLUDE`: the mesh stages' samples then leave that subtree out, so
each stage's peak is its own (the splat branch samples itself in its own process).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PROC = Path("/proc")
EXCLUDE: set[int] = set()  # subtrees this process's samples leave out (a parallel branch)


MEMINFO = Path("/proc/meminfo")
SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_FS = Path("/sys/fs/cgroup")
GIB = 2**30


def _meminfo_gb(key: str) -> float:
    for line in MEMINFO.read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 2**20
    return 0.0


def _read_int(path: Path) -> int | None:
    """A number from a cgroup file; None when missing, unreadable or "max" (no limit)."""
    try:
        v = path.read_text().strip()
    except OSError:
        return None
    return int(v) if v.isdigit() else None


def _stat(path: Path, key: str) -> int:
    try:
        for line in path.read_text().splitlines():
            k, _, v = line.partition(" ")
            if k == key and v.strip().isdigit():
                return int(v)
    except OSError:
        pass
    return 0


def cgroup_limits() -> list[tuple[float, float]]:
    """(limit, free) in GiB for every cgroup above this process that sets a memory limit: a
    container's cap (podman/docker --memory) or a systemd MemoryMax. Free = the limit less what
    the group holds, counting its inactive page cache as free (the kernel drops that first, as
    MemAvailable does). cgroup v2 (each level's memory.max), else v1 (memory.limit_in_bytes,
    whose "no limit" is a huge number, so a limit past the machine's RAM is ignored). Empty
    when nothing is capped or the files can't be read."""
    out: list[tuple[float, float]] = []
    try:
        lines = SELF_CGROUP.read_text().splitlines()
    except OSError:
        return out
    v2 = next((ln.split(":", 2)[2] for ln in lines if ln.startswith("0::")), None)
    if v2 is not None:
        rel = Path(v2.lstrip("/"))
        dirs = [CGROUP_FS / rel, *(CGROUP_FS / q for q in rel.parents)]
        for d in dirs:  # this group, then each parent up to the mount's root
            limit = _read_int(d / "memory.max")
            if limit is None:
                continue
            used = (_read_int(d / "memory.current") or 0) - _stat(
                d / "memory.stat", "inactive_file"
            )
            out.append((limit / GIB, max(0, limit - max(0, used)) / GIB))
        return out
    for ln in lines:  # v1: "N:memory:/path"
        parts = ln.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            for d in (CGROUP_FS / "memory" / parts[2].lstrip("/"), CGROUP_FS / "memory"):
                limit = _read_int(d / "memory.limit_in_bytes")
                if limit is None or limit / GIB >= _meminfo_gb("MemTotal"):
                    continue
                used = (_read_int(d / "memory.usage_in_bytes") or 0) - _stat(
                    d / "memory.stat", "total_inactive_file"
                )
                out.append((limit / GIB, max(0, limit - max(0, used)) / GIB))
                break
    return out


def free_ram_gb() -> float:
    """RAM free for new work, in GiB: the lower of the machine's MemAvailable and what is left
    under any container or cgroup memory limit (release check 2026-12-15: in a container capped
    at 32 GB the tool read the host's 44 GiB free, started 23 SIFT threads and was killed).
    T2M_FAKE_FREE_RAM_GB replaces the reading (the test suite sets it, so the RAM guard's tests
    don't depend on what this machine is doing)."""
    fake = os.environ.get("T2M_FAKE_FREE_RAM_GB")
    if fake:
        return float(fake)
    return min([_meminfo_gb("MemAvailable"), *(f for _, f in cgroup_limits())])


def total_ram_gb() -> float:
    """The machine's RAM in GiB (MemTotal), or a container's or cgroup's memory limit when that
    is lower. T2M_FAKE_TOTAL_RAM_GB replaces the reading."""
    fake = os.environ.get("T2M_FAKE_TOTAL_RAM_GB")
    if fake:
        return float(fake)
    return min([_meminfo_gb("MemTotal"), *(lim for lim, _ in cgroup_limits())])


def _rss_kib(pid: int) -> int:
    try:
        with open(PROC / str(pid) / "status") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _children_map() -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for d in PROC.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d.name))
    return kids


def _name(pid: int) -> str:
    try:
        return (PROC / str(pid) / "comm").read_text().strip()
    except OSError:
        return "?"


def tree_sample(root: int, exclude: set[int] | frozenset[int] | None = None,
                ) -> tuple[int, int, int, str]:  # fmt: skip
    """(total KiB, self KiB, largest descendant KiB, its name) for `root`'s process tree,
    leaving out the subtrees of the PIDs in `exclude` (default: `EXCLUDE`)."""
    skip = EXCLUDE if exclude is None else exclude
    kids = _children_map()
    me = _rss_kib(root)
    total, big, big_name = me, 0, ""
    todo = [k for k in kids.get(root, []) if k not in skip]
    while todo:
        pid = todo.pop()
        r = _rss_kib(pid)
        total += r
        if r > big:
            big, big_name = r, _name(pid)
        todo.extend(k for k in kids.get(pid, []) if k not in skip)
    return total, me, big, big_name


def tree_rss_gib(root: int, exclude: set[int] | frozenset[int] | None = None) -> float:
    """Resident memory of `root`'s process tree in GiB (0 when it is gone)."""
    return tree_sample(root, exclude)[0] / 2**20


class ResourceSampler:
    """`with ResourceSampler() as rs: ...` then `rs.result()` (None off Linux)."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self.ok = PROC.is_dir() and (PROC / "self" / "status").exists()
        self.peak = [0, 0, 0]
        self.peak_child = ""
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self.wall_s = 0.0

    def _sample(self) -> None:
        tot, me, big, name = tree_sample(os.getpid())
        self.samples += 1
        self.peak[0] = max(self.peak[0], tot)
        self.peak[1] = max(self.peak[1], me)
        if big > self.peak[2]:
            self.peak[2], self.peak_child = big, name

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._sample()
            except Exception:  # noqa: BLE001 - measuring must never break a stage
                log.debug("resource sample failed", exc_info=True)

    def __enter__(self) -> ResourceSampler:
        self._t0 = time.monotonic()
        if self.ok:
            self._sample()
            self._thread = threading.Thread(target=self._loop, name="resources", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._stop.is_set():
            return  # already stopped (autofix stops it before writing its manifest)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            try:
                self._sample()
            except Exception:  # noqa: BLE001
                pass
        self.wall_s = time.monotonic() - self._t0

    def result(self) -> dict[str, Any] | None:
        if not self.ok:
            return None
        mib = lambda k: round(k / 1024, 1)  # noqa: E731
        return {
            "peak_rss_total_mib": mib(self.peak[0]),
            "peak_rss_self_mib": mib(self.peak[1]),
            "peak_rss_child_mib": mib(self.peak[2]),
            "peak_child": self.peak_child or None,
            "wall_s": round(self.wall_s, 2),
            "samples": self.samples,
            "interval_s": self.interval,
        }
