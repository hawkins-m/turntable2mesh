"""Multi-start mapping (DESIGN.md §4.6): the escalation and ranking, the memory plan, the
per-thread seed, the per-program peak RSS. The solve end to end is in test_solve_export.py."""

from __future__ import annotations

import threading

import pytest

from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import memory, tool
from turntable2mesh.core import cancel
from turntable2mesh.stages import solve

P = solve.SolveParams()


def score(over=(), lost=(), rings=11, p=0, registered=576, reproj=0.65) -> dict:
    return {"over": list(over), "lost": list(lost), "turning_rings": rings, "P": p,
            "registered": registered, "reproj": reproj}  # fmt: skip


def rec(seed: int, sc: dict) -> dict:
    return {"seed": seed, "score": sc, "class": solve.classify_start(sc, P)}


def test_classes():
    assert solve.classify_start(score(), P) == "clean"
    assert solve.classify_start(score(over=["G_mid", "H_mid", "L_level"]), P) == "repairable"
    assert solve.classify_start(score(over=["a", "b", "c", "d"]), P) == "unusable"
    # a lost turning ring counts as one over
    assert solve.classify_start(score(over=["a", "b", "c"], lost=["d"]), P) == "unusable"
    assert solve.classify_start(score(lost=["d"]), P) == "repairable"
    # never more than the block share, even under the repairable count (3 of 4 rings)
    assert solve.classify_start(score(over=["a", "b", "c"], rings=4), P) == "unusable"
    assert solve.classify_start({"error": "no model"}, P) == "failed"


def _escalate(scores: dict[int, dict]):
    calls = []

    def run_batch(seeds):
        calls.append(seeds)
        return [rec(s, scores[s]) for s in seeds]

    return solve.escalate(P, run_batch), calls


BLOCK = score(over=list("abcdefg"), p=150)
REPAIR = score(over=["G_mid", "H_mid", "L_level"], p=100)


def test_the_escalation_stops_at_the_first_batch_with_a_clean_start():
    """The Radeon's recorded seeds: 0-3 block problems, 4, 6, 7 clean, 5 repairable."""
    scores = {s: BLOCK for s in range(4)} | {
        4: score(reproj=0.6494),
        5: REPAIR,
        6: score(reproj=0.6488),
        7: score(reproj=0.6492),
    }
    scores |= {s: REPAIR for s in range(8, 12)}
    ms, calls = _escalate(scores)
    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7]] and ms["batch_reached"] == 2
    assert ms["usable"] == [6, 7, 4, 5]  # ties on P and registered: the lower reprojection


def test_without_a_clean_start_the_best_repairable_one_is_kept():
    scores = {s: BLOCK for s in range(12)} | {5: REPAIR, 10: score(over=["L_level"], p=5)}
    ms, calls = _escalate(scores)
    assert len(calls) == 3 and ms["usable"] == [10, 5]


def test_nothing_usable_after_twelve_seeds():
    ms, calls = _escalate({s: BLOCK for s in range(12)})
    assert len(calls) == 3 and ms["usable"] == [] and len(ms["ranked"]) == 12


def test_batches_follow_the_settings():
    assert solve.start_batches(P) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    p = P.model_copy(update={"start_batch": 5, "start_max": 7})
    assert solve.start_batches(p) == [[0, 1, 2, 3, 4], [5, 6]]


def test_starts_at_once_fit_in_free_ram():
    per = memory.start_peak_gib(577, 0.0)
    assert per == pytest.approx(1.5 * 0.009 * 577 + 2.5)
    assert memory.plan_starts(577, 100.0, 4, rate=0.0).parallel == 4
    two = memory.plan_starts(577, 4.0 + per * 2.5, 4, rate=0.0)
    assert two.parallel == 2 and "capped by free RAM" in two.describe()
    with pytest.raises(memory.SolveMemoryShort):
        memory.plan_starts(577, per + 3.9, 4, rate=0.0)  # one start, but not the headroom


def test_measured_runs_fit_as_many_starts_as_they_used():
    """2026-12-05: the MSI (325 frames mapped) with 49 GiB free ran 4 starts at once at about
    3 GiB each (COLMAP 2.82 + Python under 1 a start). Per start 1.5 x 0.009 x 325 + 2.5 = 6.9 GiB:
    4 at once with 33 GiB free too; the Radeon (424, 8.2 GiB) 4 with 37 and more."""
    assert memory.plan_starts(325, 49.3, 4, rate=0.0).parallel == 4
    assert memory.plan_starts(325, 33.6, 4, rate=0.0).parallel == 4
    assert memory.plan_starts(424, 49.1, 4, rate=0.0).parallel == 4
    assert memory.plan_starts(424, 37.0, 4, rate=0.0).parallel == 4
    # a start's predicted RAM covers what was measured: its COLMAP peak with the margin, the solve's
    # Python (1.64 GiB a start at most, Radeon), and a pycolmap join's 4.4 GiB inside a start
    # (pruned MSI), which runs after the start's COLMAP programs, not alongside
    assert memory.start_peak_gib(325) >= 1.5 * 2.82 + 1.64
    assert memory.start_peak_gib(325) >= 4.4


def test_four_starts_by_default_fewer_on_a_busy_machine():
    """e (2026-12-05): 4 at once gave the most starts per hour on the MSI (0.80, 1.53, 2.21, 2.65
    for 1-4), so 4 stays the default; the plan still drops to what free RAM holds."""
    params = solve.SolveParams()
    assert params.start_parallel == 4 and params.start_batch == 4
    his = memory.start_peak_gib(589, 0.0)  # HIS run 3, the largest set: 10.45 GiB a start
    assert memory.plan_starts(589, 4 * his + 4.0, params.start_parallel, rate=0.0).parallel == 4
    assert memory.plan_starts(589, 4 * his + 3.9, params.start_parallel, rate=0.0).parallel == 3
    assert memory.plan_starts(589, 25.0, params.start_parallel, rate=0.0).parallel == 2


def test_a_start_over_80_percent_of_its_budget_is_warned_about():
    """Owner 2026-12-05: each start's use next to its budget; over 80 % warns, naming the set, the
    frame count and whether a join happened inside the start. The budget itself is unchanged."""
    budget = memory.start_peak_gib(325, 0.0)  # 6.89 GiB: COLMAP part 4.39, Python 2.5
    ok = memory.start_memory(2.82, 0.81, budget, "none")
    assert not ok["warn"] and ok["share"] == pytest.approx(3.63 / budget, abs=0.001)
    assert ok["colmap_budget_gib"] == pytest.approx(budget - 2.5, abs=0.01)
    edge = memory.start_memory(0.8 * budget - 1.0, 1.0, budget, "none")
    assert not edge["warn"]  # exactly 80 %: not over
    hot = memory.start_memory(2.82, 4.4, budget, "models joined")
    assert hot["warn"] and hot["used_gib"] == 7.22
    w = memory.start_memory_warning("MSI_RX2600XT_Diamond", 325, 3, hot, 4)
    assert w.startswith("memory: start s03 of MSI_RX2600XT_Diamond (325 frames) used 7.2 GiB")
    assert "a join happened (models joined)" in w and "shared over 4 at once" in w
    assert "no join" in memory.start_memory_warning(
        "x", 10, 0, memory.start_memory(5.0, 0.0, 5.0, "none"), 1
    )
    assert memory.start_peak_gib(325, 0.0) == budget  # the budget doesn't move


def test_a_start_s_join_is_named():
    assert solve._start_join({}) == "none"
    assert solve._start_join({"model_join": {"applied": False}}) == "none"
    assert solve._start_join({"model_join": {"applied": True}}) == "models joined"
    both = {"model_join": {"applied": True}, "silhouette_join": {"applied": True}}
    assert solve._start_join(both) == "models joined, parts joined"


def test_a_held_bundle_adjustment_s_peak_counts_for_its_start(tmp_path, monkeypatch):
    """The joint bundle adjustment runs in its own process (held_ba.py): its own peak goes into
    the start's COLMAP peaks like a COLMAP program's."""
    import sys

    from turntable2mesh.colmap import register as R

    script = tmp_path / "fake_held_ba.py"
    script.write_text("import json, time\nb = bytearray(64 * 2**20)\ntime.sleep(0.3)\n"
                      "print(json.dumps({'ok': True}))\n")  # fmt: skip
    real = R.subprocess.Popen
    monkeypatch.setattr(
        R.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script)], **kw)
    )
    sink: list[float] = []
    tool.peaks.set(sink)
    try:
        res, _dt = R.run_held_ba(tmp_path / "i", tmp_path / "o", set(), tmp_path / "ba.log")
    finally:
        tool.peaks.set(None)
    assert res == {"ok": True} and len(sink) == 1 and 60 < sink[0] < 400  # MiB, its own


def test_a_measured_start_peak_raises_the_rate(isolated_config, tmp_path, monkeypatch):
    monkeypatch.setenv("T2M_CACHE_DIR", str(tmp_path / "cache"))
    assert memory.learned_start_rate() == 0.0
    memory.record_start_peak(500, 2.0, "p")  # 0.004 per frame: below the built-in rate
    assert memory.plan_starts(500, 100.0, 4).rate == memory.START_COLMAP_GIB_PER_FRAME
    memory.record_start_peak(500, 6.0, "p")  # 0.012 per frame
    assert memory.learned_start_rate() == pytest.approx(0.012)
    assert memory.plan_starts(500, 100.0, 4).per_start_gib == pytest.approx(1.5 * 6.0 + 2.5)


def test_old_start_records_are_ignored_and_one_high_record_ages_out(isolated_config, tmp_path,
                                                                    monkeypatch):  # fmt: skip
    """Records from before the peak fix (stage solve_start) counted the solve's own RSS: 17.54
    GiB for 325 frames would set 0.054 GiB per frame. They don't count; and a high new record
    stops counting after LEARN_LAST newer ones."""
    import json

    monkeypatch.setenv("T2M_CACHE_DIR", str(tmp_path / "cache"))
    f = tmp_path / "cache" / "ram_peaks.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"stage": "solve_start", "size": 325, "peak_gib": 17.54}) + "\n")
    assert memory.learned_start_rate() == 0.0
    memory.record_start_peak(325, 6.5, "p")  # 0.02 per frame
    assert memory.learned_start_rate() == pytest.approx(0.02)
    for _ in range(memory.LEARN_LAST):
        memory.record_start_peak(325, 2.8, "p")
    assert memory.learned_start_rate() == pytest.approx(2.8 / 325)


def test_each_thread_maps_with_its_own_seed():
    seen = {}

    def worker(s):
        with C.using_seed(s):
            seen[s] = C.mapper("db", "im", "out")

    ts = [threading.Thread(target=worker, args=(s,)) for s in (3, 7)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for s, args in seen.items():
        assert args[args.index("--Mapper.random_seed") + 1] == str(s)
    main = C.image_registrator("db", "m", "o")
    assert main[main.index("--Mapper.random_seed") + 1] == C.SEED


def test_each_program_s_peak_is_measured(tmp_path):
    sink: list[float] = []
    tok = tool.peaks.set(sink)
    try:
        tool.run("/bin/sh", ["-c", "sleep 0.3"], tmp_path / "a.log")
        with pytest.raises(tool.ColmapError):
            tool.run("/bin/sh", ["-c", "sleep 0.3; exit 3"], tmp_path / "b.log")
    finally:
        tool.peaks.reset(tok)
    assert len(sink) == 2 and all(v > 0 for v in sink)


def test_a_program_s_peak_is_its_own_not_the_solve_s(tmp_path):
    """wait4's ru_maxrss counts the parent's RSS at the fork/exec: a 300 MiB solve process made a
    1 MiB `sleep` read 300+ MiB (the 2026-12-05 bug: 17.5 GiB for 2.3 GiB starts)."""
    big = bytearray(300 * 2**20)
    for i in range(0, len(big), 4096):
        big[i] = 1
    sink: list[float] = []
    tok = tool.peaks.set(sink)
    try:
        tool.run("/bin/sh", ["-c", "sleep 0.3"], tmp_path / "a.log")
    finally:
        tool.peaks.reset(tok)
    del big
    assert 0 < sink[0] < 50


def test_nothing_starts_once_a_cancel_began(tmp_path, monkeypatch):
    monkeypatch.setattr(cancel, "_cancelling", True)
    with pytest.raises(cancel.Cancelled):
        tool.run("/bin/sh", ["-c", "exit 0"], tmp_path / "a.log")
    assert not (tmp_path / "a.log").exists()
