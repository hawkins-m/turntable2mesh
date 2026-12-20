"""The joint adjustment of a join across models runs after the staged registration, and join_guard
"report" keeps the adjusted model while recording the guard's verdict (the
wallet's adjustment had 19 links between its faces before the level ring was registered)."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest

from turntable2mesh.colmap import join as J
from turntable2mesh.colmap import model as M
from turntable2mesh.core import effects
from turntable2mesh.stages import solve


def test_the_joins_are_adjusted_after_the_staged_rings(monkeypatch, tmp_path):
    calls: list[str] = []
    pairs = [({"a.jpg"}, {"b.jpg"})]

    def join_models(*a, **k):
        calls.append("join_models")
        return {"applied": True, "joins": [{"model": "1"}], "_pairs": pairs}

    def join_sides(*a, **k):
        calls.append("join_sides")
        return {"applied": False}

    def staged_rings(*a, **k):
        calls.append("staged")
        return {"applied": True, "left_out": ["Z"]}

    def adjust_joins(project, work, colmap, params, summary, got):
        calls.append("adjust")
        assert got == pairs and "staged" in summary  # the staged rings are in by now
        return {"kept": True}

    for name, f in (("join_models", join_models), ("join_sides", join_sides),
                    ("staged_rings", staged_rings), ("adjust_joins", adjust_joins)):  # fmt: skip
        monkeypatch.setattr(solve, name, f)
    summary: dict = {}
    left = solve.after_mapping(None, tmp_path, "colmap", solve.SolveParams(), summary, [], [])
    # the silhouette join sees the adjusted model (as before version 12), not the unlinked parts
    assert calls == ["join_models", "staged", "adjust", "join_sides"]
    assert left == ["Z"]
    assert summary["model_join"]["joint_ba"] == {"kept": True}
    assert "_pairs" not in summary["model_join"]  # never written to the manifest


def test_no_join_no_adjustment(monkeypatch, tmp_path):
    monkeypatch.setattr(solve, "join_models", lambda *a, **k: {"applied": False})
    monkeypatch.setattr(solve, "join_sides", lambda *a, **k: {"applied": False})
    monkeypatch.setattr(solve, "staged_rings", lambda *a, **k: {"left_out": []})
    monkeypatch.setattr(solve, "adjust_joins", lambda *a, **k: pytest.fail("adjusted"))
    summary: dict = {}
    solve.after_mapping(None, tmp_path, "colmap", solve.SolveParams(), summary, [], [])
    assert "joint_ba" not in summary["model_join"] and "silhouette_join" in summary


def _image(i: int, name: str, pts: list[int]) -> M.Image:
    return M.Image(id=i, name=name, camera=1, R=np.eye(3), t=np.zeros(3), n_obs=len(pts),
                   xy=np.zeros((len(pts), 2)), p3d=np.array(pts, np.int64))  # fmt: skip


def test_cross_points_counts_the_links_between_and_around_the_parts():
    ims = {1: _image(1, "f1.jpg", [1, 2, 3, -1]), 2: _image(2, "m1.jpg", [1, 4, 5]),
           3: _image(3, "s1.jpg", [2, 4, 6]), 4: _image(4, "f2.jpg", [3, 7])}  # fmt: skip
    mod = M.Model({}, ims, np.zeros((7, 3)), np.zeros(7), np.full(7, 2),
                  np.arange(1, 8, dtype=np.int64))  # fmt: skip
    got = J.cross_points(mod, [({"f1.jpg", "f2.jpg"}, {"m1.jpg"})])
    # point 1: both parts; point 2: staged + fixed; point 4: staged + moved
    assert got == [{"both_parts": 1, "other_and_fixed": 1, "other_and_moved": 1}]


@pytest.mark.parametrize("guard,kept", [("block", False), ("report", True)])
def test_join_guard(monkeypatch, tmp_path, guard, kept):
    """The adjusted model misfits the masks beyond the limit: "block" keeps the joined model,
    "report" the adjusted one; both record the figures before and after and the verdict."""
    names = {"f.jpg", "m.jpg", "s.jpg"}
    mod = types.SimpleNamespace(images={i: types.SimpleNamespace(name=n)
                                        for i, n in enumerate(sorted(names))})  # fmt: skip
    figures = iter(
        [
            {"fixed_in_moved_outside_pct": 5.0, "moved_in_fixed_outside_pct": 1.0},
            {"fixed_in_moved_outside_pct": 7.0, "moved_in_fixed_outside_pct": 9.3},
        ]
    )
    kept_src: list[Path] = []
    monkeypatch.setattr(solve, "_main", lambda s: "0")
    monkeypatch.setattr(solve, "_mask_loader", lambda p: None)
    monkeypatch.setattr(solve.M, "read_txt", lambda p: mod)
    monkeypatch.setattr(solve, "_model_txt", lambda *a: mod)
    monkeypatch.setattr(J, "check", lambda *a, **k: next(figures))
    monkeypatch.setattr(J, "cross_points", lambda m, p: [{"both_parts": 19}])
    monkeypatch.setattr(
        solve, "_joint_adjust", lambda *a: (tmp_path / "joined", tmp_path / "ba", {"passes": []})
    )
    monkeypatch.setattr(solve, "_set_main", lambda c, w, main, src, s, tag: kept_src.append(src))
    params = solve.SolveParams(join_guard=guard)
    assert solve.SolveParams().join_guard == "block"  # off by default
    rec = solve.adjust_joins(None, tmp_path, "colmap", params, {}, [({"f.jpg"}, {"m.jpg"})])
    assert rec["guard"] == guard and rec["guard_passed"] is False and rec["kept"] is kept
    assert rec["checks_before"][0]["fixed_in_moved_outside_pct"] == 5.0
    assert rec["checks"][0]["moved_in_fixed_outside_pct"] == 9.3
    assert rec["shared_points"] == [{"both_parts": 19}] and rec["frames"] == 3
    assert kept_src == [tmp_path / ("ba" if kept else "joined")]


def test_the_v12_fix_applies_only_to_a_join_followed_by_staged_rings(monkeypatch):
    from turntable2mesh.core import stage

    e = effects.declared("solve", None, 12)
    assert e.kind == "fix" and e.when == "model_join_then_staged" and e.reason
    test, _words = effects.CONDITIONS[e.when]

    def with_summary(s):
        man = types.SimpleNamespace(summary=s)
        monkeypatch.setattr(stage, "load_manifest", lambda *a, **k: man)
        return test(None)

    staged = {"seed_rings": ["B", "E"], "registered_rings": ["B", "E", "A"]}
    assert with_summary({"model_join": {"applied": True}, "staged": staged})
    assert not with_summary({"model_join": {"applied": False}, "staged": staged})
    assert not with_summary(
        {
            "model_join": {"applied": True},
            "staged": {"seed_rings": ["B"], "registered_rings": ["B"]},
        }
    )
    assert not with_summary({})
