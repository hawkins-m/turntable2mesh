"""Autofix stops before round 1 on one systematic pattern:
the statistic on synthetic audits (one pattern, scattered hits, one bad ring) and the stop path
with the fake world of test_autofix."""

from __future__ import annotations

import numpy as np
from test_autofix import World, fake_steps, prepare
from test_autofix import project as af_project  # noqa: F401 (fixture)

from turntable2mesh.stages import autofix
from turntable2mesh.stages.autofix import AutofixParams

P = AutofixParams()
H, W = 100, 100


def _final(ring: str, k: int) -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[10:90, 20:40] = True  # the object: rows 10-89
    return m


def _row(ring: str, k: int, y: int | None) -> dict:
    pts = [] if y is None else [[25 + i % 5, y + i // 5] for i in range(25)]
    cl = [{"hits": 25, "bbox": [25, y, 30, y + 5], "points": pts}] if pts else []
    return {"ring": ring, "frame": k, "stem": f"{ring}{k}", "pose_unreliable": False,
            "flag": bool(cl), "clusters": cl}  # fmt: skip


def _audit(spec: dict[str, list[int | None]]) -> dict:
    return {"frames": [_row(g, k, y) for g, ys in spec.items() for k, y in enumerate(ys)]}


def test_one_pattern_triggers():
    a = _audit({g: [85] * 8 + [None] * 2 for g in "ABCDE"})  # 80 % flagged, all at the bottom
    pat = autofix.systematic_pattern(a, _final, P)
    assert pat["trigger"] and pat["quarter"] == "bottom" and pat["rings_holding"] == list("ABCDE")
    assert "bottom quarter" in pat["note"] and pat["tests"]["median_dist_px"]["pass"]


def test_scattered_hits_one_bad_ring_and_few_flags_do_not():
    rng = np.random.default_rng(1)
    scattered = _audit({g: [int(y) for y in rng.integers(10, 85, 8)] + [None] * 2
                        for g in "ABCDE"})  # fmt: skip
    assert not autofix.systematic_pattern(scattered, _final, P)["trigger"]
    # two rings at the bottom, one with a couple of top hits: 91 % share, but 2 of 3 rings
    bad_ring = _audit({"A": [85] * 10, "B": [85] * 10, "C": [12, 12] + [None] * 8})
    pat = autofix.systematic_pattern(bad_ring, _final, P)
    assert pat["tests"]["quarter_share"]["pass"] and not pat["tests"]["rings_share"]["pass"]
    assert not pat["trigger"]
    few = _audit({g: [85] * 3 + [None] * 7 for g in "ABCDE"})  # 30 % flagged
    assert not autofix.systematic_pattern(few, _final, P)["trigger"]
    far = {"frames": [_row(g, k, 85) for g in "AB" for k in range(5)]}
    for r in far["frames"]:  # hits far from the object (55 px: over the 25 px guard)
        for c in r["clusters"]:
            c["points"] = [[95, y] for _, y in c["points"]]
    assert not autofix.systematic_pattern(far, _final, P)["tests"]["median_dist_px"]["pass"]


def test_stop_before_round_one_with_a_report(af_project):  # noqa: F811
    world = World(drop={1, 2, 3, 4, 5, 6, 7, 8})  # 8 of 12 frames lose the same part
    steps = fake_steps(world)
    prepare(af_project, steps)
    res = autofix.run(af_project, 0, steps=steps)
    rep = autofix.load_report(af_project)
    assert rep["stop"].startswith("systematic pattern: hits in the top quarter")
    assert world.calls == {"mask": 1, "solve": 1}  # no clicks, no re-mask, no re-solve
    assert [r["round"] for r in rep["rounds"]] == [0] and rep["pattern"]["trigger"]
    assert "ring by ring" in rep["advice"]
    assert not any(c.source.startswith("auto") for c in
                   autofix.P.load(af_project, "R").corrections)  # fmt: skip
    assert (af_project.reports_dir / "autofix" / "pattern_sheet.jpg").exists()
    assert res.summary["pattern_stop"] and any("before round 1" in w for w in res.warnings)
    # the owner can force the rounds
    autofix.run(af_project, 0, params=AutofixParams(stop_on_pattern=False), steps=steps,
                force=True)  # fmt: skip
    assert world.calls["solve"] > 1
