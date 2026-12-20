"""The splat beside the mesh: one RAM guard across both branches (core/memguard.py), densify's
rate at 3600 px, the splat's figure, and `run` starting the splat branch beside the mesh."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest
from test_mesh import exported, fullres_project, openmvs  # noqa: F401 (fixtures)

from turntable2mesh.core import memguard, resources
from turntable2mesh.stages import mesh, splat

GIB = 2**20  # KiB


def _hold(name: str, peak: float, pid: int | None = None) -> memguard.Reservation:
    r = memguard.Reservation(name, "elsewhere", pid=pid)
    assert r.try_take(peak, lambda: 1000.0).ok
    return r


def test_a_running_stage_counts_what_it_may_still_grow_to(monkeypatch):
    rss = {"gib": 0.0}
    monkeypatch.setattr(memguard, "tree_rss_gib", lambda pid, ex=None: rss["gib"])
    other = _hold("splat[masks]", 12.0)
    me = memguard.Reservation("mesh_densify[nearest]")
    # just started: the other counts in full (12), plus 28.6 x 1.1 = 31.46
    chk = me.try_take(28.6, lambda: 40.0)
    assert not chk.ok and chk.growth == pytest.approx(12.0)
    assert chk.need == pytest.approx(28.6 * 1.1 + 12.0)
    assert "splat[masks] 12.0" in chk.text("mesh_densify", "420.0 views")
    assert "waiting for them" in chk.text("mesh_densify", "420.0 views")
    # near its peak it counts for little (free RAM already holds what it uses)
    rss["gib"] = 11.0
    chk = me.try_take(28.6, lambda: 40.0)
    assert chk.ok and chk.growth == pytest.approx(1.0) and me.path.exists()
    me.release()
    other.release()
    assert not list(memguard.reservations_dir().glob("*.json"))


def test_alone_the_wording_is_the_mesh_guards():
    chk = memguard.Reservation("x").try_take(24.6, lambda: 1.0)
    assert not chk.ok and not chk.others
    assert chk.text("mesh_densify", "3.0 views") == (
        "mesh_densify: predicted peak 24.6 GiB (3.0 views), needs 27.1 GiB free with the 10 % "
        "margin, 1.0 GiB free; close other programs or wait"
    )


def test_a_dead_reservation_is_removed():
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    _hold("splat[rgba]", 50.0, pid=gone.pid)
    assert memguard.live() == []
    assert memguard.Reservation("me").try_take(10.0, lambda: 11.5).ok


def test_the_excluded_subtree_is_left_out_of_a_tree():
    child = subprocess.Popen([sys.executable, "-c", "b = bytearray(300 * 2**20); "
                              "import time; time.sleep(30)"])  # fmt: skip
    try:
        time.sleep(1.0)
        import os

        with_child = resources.tree_sample(os.getpid(), frozenset())[0]
        without = resources.tree_sample(os.getpid(), frozenset({child.pid}))[0]
        assert with_child - without > 250 * 1024  # the child's 300 MiB
    finally:
        child.kill()
        child.wait()


# --- densify at 3600 px ---------------------------------------------------------------------

RADEON = [(9504, 6336)] * 420


def test_densify_has_its_own_fit_at_3600_px(monkeypatch):
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: RADEON)
    proj = object()
    peak = lambda **kw: mesh.predicted_peak("mesh_densify", proj, mesh.MeshParams(**kw))  # noqa: E731
    assert peak()[0] == pytest.approx(12.45 + 0.01505 * 420)  # 18.8 GiB (measured 16.4-19.1)
    assert peak(max_resolution=2560)[0] == pytest.approx(0.096 * 420)
    assert peak(resolution_level=2)[0] == pytest.approx(0.096 * 420)  # unmeasured: the highest
    monkeypatch.setattr(mesh, "_view_sizes", lambda project, p: [(9504, 6336)] * 213)
    assert peak(max_resolution=2560)[0] == 24.6
    p = mesh.MeshParams()
    assert mesh._ram_variant("mesh_densify", p) == "3600 px"
    assert mesh._ram_variant("mesh_densify", p.model_copy(update={"resolution_level": 2})) == (
        "3600 px, level 2"
    )


def test_the_margin_is_a_setting_and_named_in_the_refusal():
    chk = memguard.Reservation("x").try_take(10.0, lambda: 11.5, margin=1.25)
    assert not chk.ok and chk.need == pytest.approx(12.5)
    assert "with the 25 % margin" in chk.text("mesh_densify", "3.0 views")
    assert memguard.Reservation("y").try_take(10.0, lambda: 11.5, margin=1.0).ok
    with pytest.raises(ValueError):
        mesh.MeshParams(ram_margin=0.9)


# --- the splat's figure and guard -------------------------------------------------------------


def _views(proj, n: int) -> None:
    sp = splat.fullres.export_dir(proj) / "undistorted" / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    lines = ["# header"] + [f"{i} 1 0 0 0 0 0 0 1 f{i}.jpg\n" for i in range(n)]
    (sp / "images.txt").write_text("\n".join(lines))


def test_the_splat_figure_follows_the_views(fullres_project):  # noqa: F811
    project = fullres_project
    p = splat.SplatParams()
    assert splat.predicted_peak(project, p) == (9.4, "highest measured peak; views unknown")
    _views(project, 420)
    peak, basis = splat.predicted_peak(project, p)
    assert peak == pytest.approx(0.0287 * 420) and basis == "420 views at 3200 px"
    assert splat.predicted_peak(project, p.model_copy(update={"train_long_edge": 4800}))[0] == (
        pytest.approx(0.0287 * 420 * 2.25)
    )
    splat.record_peak(project, "masks", p, 0.035 * 420)  # a higher ratio raises the rate
    splat.record_peak(project, "rgba", p, 9.0)
    assert splat.predicted_peak(project, p)[0] == pytest.approx(0.035 * 420)


def test_the_splat_waits_for_a_running_mesh_stage_then_starts(fullres_project, monkeypatch):  # noqa: F811
    project = fullres_project
    _views(project, 420)  # 12.1 GiB predicted
    other = _hold("mesh_densify[nearest]", 28.6)
    monkeypatch.setattr(memguard, "tree_rss_gib", lambda pid, ex=None: 0.0)
    waits = []

    def sleep(_s):  # the mesh stage ends while the splat waits
        waits.append(1)
        other.release()

    res = memguard.Reservation("splat[masks]", project.root.name)
    chk = memguard.wait_for_room(res, lambda: splat.predicted_peak(project, splat.SplatParams()),
                                 lambda: 20.0, "splat", "masks", sleep=sleep)  # fmt: skip
    assert waits == [1] and chk.ok and res.path.exists()
    res.release()
    alone = memguard.Reservation("splat[rgba]")
    with pytest.raises(memguard.ResourceBusy, match="close other programs"):
        memguard.wait_for_room(alone, lambda: (12.1, "420 views"), lambda: 5.0, "splat", "rgba")


def test_a_mesh_stage_waits_for_the_splat_beside_it(exported, openmvs, monkeypatch):  # noqa: F811
    """Foreground mesh (no RAM wait of its own): short only because of the splat beside it,
    it waits for it instead of refusing, then runs."""
    monkeypatch.setattr(memguard, "tree_rss_gib", lambda pid, ex=None: 0.0)
    monkeypatch.setattr(mesh, "free_ram_gb", lambda: 20.0)  # densify's 12.5 x 1.1 fits alone
    other = _hold("splat[masks]", 12.0)
    states = []
    real_sleep = time.sleep

    def sleep(s):  # only the guard's poll (other threads sleep too)
        if s != memguard.POLL_OTHERS_S:
            return real_sleep(s)
        states.extend(r["state"] for r in mesh.running_records(exported))
        other.release()

    monkeypatch.setattr(mesh.time, "sleep", sleep)
    res = mesh.run(exported)
    assert "waiting for RAM" in states and res[-1].stage == "mesh_scale"
    assert not list(memguard.reservations_dir().glob("*.json"))


# --- run: the splat branch beside the mesh ------------------------------------------------------


def test_run_trains_the_splat_beside_the_mesh(fullres_project, monkeypatch, tmp_path):  # noqa: F811
    project = fullres_project
    from turntable2mesh import cli
    from turntable2mesh.core import targets as T
    from turntable2mesh.exporters import fullres
    from turntable2mesh.stages import flags

    started, seen = [], {}
    flag = tmp_path / "splat-done"
    real_popen = subprocess.Popen

    def popen(cmd, **kw):
        started.append(cmd)  # a stand-in branch: alive for a moment, then done
        return real_popen([sys.executable, "-c",
                           f"import time, pathlib; time.sleep(1.0); pathlib.Path({str(flag)!r})"
                           ".write_text('x')"])  # fmt: skip

    def mesh_run(proj, p, force=False, command=""):
        seen["splat_alive"] = started and not flag.exists()
        seen["excluded"] = set(resources.EXCLUDE)
        return []

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(fullres, "run", lambda proj, force=False: None)
    monkeypatch.setattr(flags, "run", lambda proj, force=False: None)
    monkeypatch.setattr(cli, "_report", lambda r: None)
    monkeypatch.setattr(mesh, "run", mesh_run)
    monkeypatch.setattr(splat, "run", lambda *a, **k: pytest.fail("splat ran in the run process"))
    res = T.resolve({}, ["colmap", "mesh", "splat"])
    project.run_overlay = {"mesh": {"mask_mode": "nearest"}}
    times = {}
    try:
        cli._run_targets(project, res, True, False, times)
        assert flag.exists()  # the run waited for the branch
    finally:
        resources.EXCLUDE.clear()
    cmd = started[0]
    assert cmd[1:4] == ["-m", "turntable2mesh.cli", "splat-branch"]
    assert json.loads(cmd[cmd.index("--overlay") + 1]) == project.run_overlay
    assert seen["splat_alive"] and len(seen["excluded"]) == 1
    assert "side by side (splat with the others)" in times


def test_no_overlap_runs_them_one_after_the_other(fullres_project, monkeypatch):  # noqa: F811
    project = fullres_project
    from turntable2mesh import cli
    from turntable2mesh.core import targets as T
    from turntable2mesh.exporters import fullres
    from turntable2mesh.stages import flags

    order = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a branch started"))
    monkeypatch.setattr(fullres, "run", lambda proj, force=False: None)
    monkeypatch.setattr(flags, "run", lambda proj, force=False: None)
    monkeypatch.setattr(cli, "_report", lambda r: None)
    monkeypatch.setattr(mesh, "run", lambda *a, **k: order.append("mesh") or [])
    monkeypatch.setattr(splat, "run", lambda proj, v, gpu, force=False: order.append(v))
    monkeypatch.setattr(splat, "default_variant", lambda proj: "both")
    res = T.resolve({}, ["mesh", "splat"])
    cli._run_targets(project, res, True, False, {}, overlap=False)
    assert order == ["mesh", "masks", "rgba"]
    order.clear()
    cli._run_targets(project, T.resolve({}, ["splat"]), True, False, {})  # splat alone: here
    assert order == ["masks", "rgba"]


def test_the_job_panel_shows_both_branches_and_the_jobs_own_exit():
    from turntable2mesh.app import jobs as J

    s = J.JobState()
    for ev in (
        {"event": "command", "pid": 10},
        {"event": "start", "pid": 10, "stage": "mesh_densify", "unit": "nearest"},
        {"event": "command", "pid": 11},
        {"event": "waiting", "pid": 11, "stage": "splat", "unit": "masks", "msg": "short"},
    ):
        s.apply(ev)
    assert s.side_by_side() == "mesh_densify[nearest] · splat[masks] (waiting for RAM)"
    s.apply({"event": "waiting", "pid": 11, "stage": "splat", "unit": "masks", "over": True})
    assert s.side_by_side() == "mesh_densify[nearest] · splat[masks]"
    s.apply({"event": "exit", "pid": 11, "exit_code": 0})  # the splat branch's own exit
    assert s.exit_code is None
    s.apply({"event": "finish", "pid": 10, "stage": "mesh_densify", "unit": "nearest"})
    assert s.side_by_side() == ""
    s.apply({"event": "exit", "pid": 10, "exit_code": 0})
    assert s.outcome(False) == "done"
