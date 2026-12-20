"""Autofix's time limit: a round starts only when it is expected to end within the limit (from the
last measured durations), judged before the round, before its re-solve and before the final
rollback pass. Uses test_autofix's fake world with a fake clock that the steps advance."""

from __future__ import annotations

import pytest
from test_autofix import World, auto_frames, fake_steps, prepare
from test_autofix import project as project  # noqa: F401 (fixture)

from turntable2mesh.stages import autofix
from turntable2mesh.stages.autofix import AutofixParams


@pytest.fixture
def clock(monkeypatch):
    """One fake clock for autofix and the stage manifests (their duration_s is the estimate)."""
    import time

    now = [0.0]
    monkeypatch.setattr(autofix, "_clock", lambda: now[0])
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    return now


def timed(steps, now, mask_s=60.0, solve_s=600.0, audit_s=30.0):
    def wrap(f, dt):
        def g(*a):
            now[0] += dt
            return f(*a)

        return g

    steps.mask = wrap(steps.mask, mask_s)
    steps.solve = wrap(steps.solve, solve_s)
    steps.audit = wrap(steps.audit, audit_s)
    return steps


def recorded(project, mask_s=60.0, solve_s=600.0, audit_s=30.0):
    """Give the pre-autofix manifests these durations (what the estimate before round 1 reads)."""
    import json

    from turntable2mesh.core.stage import manifest_path

    for stage, unit, dt in (("mask", "R", mask_s), ("solve", None, solve_s),
                            ("audit", None, audit_s)):  # fmt: skip
        mp = manifest_path(project, stage, unit)
        if mp.exists():
            m = json.loads(mp.read_text())
            m["duration_s"] = dt
            mp.write_text(json.dumps(m))


def run(project, steps, limit, **kw):
    autofix.run(project, 0, params=AutofixParams(stop_on_pattern=False, time_limit_minutes=limit,
                                                 **kw), steps=steps, force=True)  # fmt: skip
    return autofix.load_report(project)


def test_no_limit_hit_runs_as_before(project, clock):
    world = World(drop={1, 2, 3, 4, 5, 6}, fix_limit=2)
    steps = timed(fake_steps(world), clock)
    prepare(project, steps)
    rep = run(project, steps, 90)
    assert [r["n_flagged"] for r in rep["rounds"]] == [6, 4, 2]
    assert rep["stop"] == "round limit (2)"
    assert rep["time_limit"]["stopped"] is False


def test_round_that_would_overrun_is_not_started(project, clock):
    world = World(drop={1, 2, 3, 4, 5, 6}, fix_limit=2)
    steps = timed(fake_steps(world), clock, solve_s=3000)
    prepare(project, steps)
    recorded(project, solve_s=3000)
    rep = run(project, steps, 40)  # 50 min of re-solve doesn't fit 40
    assert rep["stop"].startswith("time limit (40 m 0 s): round 1 would take about")
    assert "not started" in rep["stop"] and "re-solve 50 m 0 s" in rep["stop"]
    assert [r["round"] for r in rep["rounds"]] == [0]
    assert auto_frames(project) == []  # nothing was changed
    assert world.calls["solve"] == 1  # only prepare's
    m = autofix.load_manifest(project, autofix.NAME)
    assert any("time limit" in w for w in m.warnings)
    assert m.summary["time_limit_stop"] is True


def test_second_round_stops_and_keeps_the_first(project, clock):
    world = World(drop={1, 2, 3, 4, 5, 6}, fix_limit=2)
    steps = timed(fake_steps(world), clock, solve_s=900)
    prepare(project, steps)
    recorded(project, solve_s=900)
    rep = run(project, steps, 25)  # round 1 (~16 min) fits; round 2 would end past 25
    assert [r["n_flagged"] for r in rep["rounds"]] == [6, 4]
    assert rep["stop"].startswith("time limit (25 m 0 s): round 2 would take")
    assert auto_frames(project, "auto:1") and not auto_frames(project, "auto:2")


def test_a_slow_remask_undoes_the_round_before_its_resolve(project, clock):
    world = World(drop={1, 2, 3, 4, 5, 6}, fix_limit=2)
    steps = timed(fake_steps(world), clock, mask_s=1, solve_s=600)
    prepare(project, steps)
    recorded(project, mask_s=1, solve_s=600)
    slow = steps.mask

    def mask_slow(*a):
        clock[0] += 1200  # this re-mask takes 20 min instead of the 1 s on record
        return slow(*a)

    steps.mask = mask_slow
    solves = world.calls["solve"]
    rep = run(project, steps, 25)
    assert "round 1's re-solve would take" in rep["stop"] and "round undone" in rep["stop"]
    assert world.calls["solve"] == solves  # no re-solve ran
    assert auto_frames(project) == []  # round 0's prompts restored


def test_final_rollback_pass_is_skipped_when_it_wont_fit(project, clock):
    world = World(drop={2, 3}, worse={3})
    steps = timed(fake_steps(world), clock, solve_s=500)
    prepare(project, steps)
    recorded(project, solve_s=500)
    rep = run(project, steps, 15, rounds=1)  # round 1 (~10 min) fits, the rollback (to ~20) not
    assert "the final rollback pass would take" in rep["stop"]
    assert rep["not_rolled_back"] == [{"ring": "R", "frame": 3, "correction_round": 1}]
    assert all(r["round"] != "final rollback" for r in rep["rounds"])


def test_zero_means_no_limit_and_the_limit_is_not_in_the_key(project, clock):
    world = World(drop={1, 2, 3, 4, 5, 6}, fix_limit=2)
    steps = timed(fake_steps(world), clock, solve_s=10_000)
    prepare(project, steps)
    rep = run(project, steps, 0)
    assert rep["stop"] == "round limit (2)"
    a, b = AutofixParams(time_limit_minutes=5), AutofixParams(time_limit_minutes=500)
    assert autofix.cache_spec(project, a).key == autofix.cache_spec(project, b).key
