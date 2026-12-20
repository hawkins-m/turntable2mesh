"""RAM sizing inside a container (release check 2026-12-15): the tool sizes its work from the lower
of the machine's RAM and a container's (cgroup) memory limit. A stand-in /proc and /sys/fs/cgroup
are written in a temp folder, so these run the same on any machine."""

from __future__ import annotations

import pytest

from turntable2mesh.core import resources as R

G = 2**30


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A 64 GiB machine with 44 GiB available, this process in /user.slice/app.scope."""
    monkeypatch.delenv("T2M_FAKE_FREE_RAM_GB", raising=False)
    monkeypatch.delenv("T2M_FAKE_TOTAL_RAM_GB", raising=False)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {64 * 2**20} kB\nMemFree: 1 kB\nMemAvailable: {44 * 2**20} kB\n")
    cg = tmp_path / "cgroup"
    scope = cg / "user.slice" / "app.scope"
    scope.mkdir(parents=True)
    for d in (cg / "user.slice", scope):
        (d / "memory.max").write_text("max\n")
    (tmp_path / "self_cgroup").write_text("0::/user.slice/app.scope\n")
    monkeypatch.setattr(R, "MEMINFO", meminfo)
    monkeypatch.setattr(R, "SELF_CGROUP", tmp_path / "self_cgroup")
    monkeypatch.setattr(R, "CGROUP_FS", cg)
    return cg


def test_no_limit_reads_the_machine(machine):
    assert R.cgroup_limits() == []
    assert R.free_ram_gb() == pytest.approx(44)
    assert R.total_ram_gb() == pytest.approx(64)


def test_a_container_limit_below_the_machine_wins(machine):
    """The release check's container: a 32 GB cap, 6 GiB in use of which 1 GiB is page cache."""
    d = machine / "user.slice"
    (d / "memory.max").write_text(f"{32 * G}\n")
    (d / "memory.current").write_text(f"{6 * G}\n")
    (d / "memory.stat").write_text(f"anon {5 * G}\ninactive_file {1 * G}\n")
    assert R.total_ram_gb() == pytest.approx(32)
    assert R.free_ram_gb() == pytest.approx(32 - 5)  # under the cap, not the host's 44


def test_the_lowest_limit_in_the_chain_counts(machine):
    (machine / "user.slice" / "memory.max").write_text(f"{48 * G}\n")
    (machine / "user.slice" / "app.scope" / "memory.max").write_text(f"{20 * G}\n")
    assert R.total_ram_gb() == pytest.approx(20)
    assert R.free_ram_gb() == pytest.approx(20)


def test_a_limit_above_the_machine_changes_nothing(machine):
    (machine / "user.slice" / "memory.max").write_text(f"{128 * G}\n")
    assert R.total_ram_gb() == pytest.approx(64)
    assert R.free_ram_gb() == pytest.approx(44)


def test_container_root_cgroup(machine, monkeypatch, tmp_path):
    """Inside a container's cgroup namespace /proc/self/cgroup reads "0::/" and the limit is on
    the mount's root (podman: /sys/fs/cgroup/memory.max)."""
    (tmp_path / "self_cgroup").write_text("0::/\n")
    (machine / "memory.max").write_text(f"{32 * G}\n")
    (machine / "memory.current").write_text(f"{2 * G}\n")
    assert R.total_ram_gb() == pytest.approx(32)
    assert R.free_ram_gb() == pytest.approx(30)


def test_cgroup_v1_limit(machine, tmp_path):
    (tmp_path / "self_cgroup").write_text("4:memory:/docker/abc\n1:cpu:/docker/abc\n")
    d = machine / "memory" / "docker" / "abc"
    d.mkdir(parents=True)
    (d / "memory.limit_in_bytes").write_text(f"{16 * G}\n")
    (d / "memory.usage_in_bytes").write_text(f"{3 * G}\n")
    (d / "memory.stat").write_text(f"total_inactive_file {1 * G}\n")
    assert R.total_ram_gb() == pytest.approx(16)
    assert R.free_ram_gb() == pytest.approx(14)
    (d / "memory.limit_in_bytes").write_text("9223372036854771712\n")  # v1's "no limit"
    assert R.total_ram_gb() == pytest.approx(64)


def test_unreadable_cgroup_falls_back_to_the_machine(machine, tmp_path):
    (tmp_path / "self_cgroup").unlink()
    assert R.free_ram_gb() == pytest.approx(44) and R.total_ram_gb() == pytest.approx(64)


def test_the_planners_use_the_capped_reading(machine):
    """What the release check's run used: SIFT threads (solve) and the finish RAM target."""
    from turntable2mesh.colmap import memory
    from turntable2mesh.stages import finish

    uncapped = memory.plan_sift(7.7, R.free_ram_gb(), cores=32)
    d = machine / "user.slice"
    (d / "memory.max").write_text(f"{32 * G}\n")
    (d / "memory.current").write_text(f"{4 * G}\n")
    capped = memory.plan_sift(7.7, R.free_ram_gb(), cores=32)
    assert finish.total_ram_gb() == pytest.approx(32)
    assert capped.threads < uncapped.threads and capped.free_gib == pytest.approx(28, abs=0.1)
