"""Gates (DESIGN.md §4.7) on synthetic camera rings."""

from __future__ import annotations

import numpy as np
import pytest

from turntable2mesh.colmap import model as M
from turntable2mesh.stages.group import Grouping, Ring
from turntable2mesh.stages.validate import (
    ValidateParams,
    arc_pieces,
    circle_fit,
    evaluate,
    placement_notes,
)


def look_at(center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera (R, t) for a camera at `center` looking at the origin."""
    z = -center / np.linalg.norm(center)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ center


def ring_images(prefix: str, n: int, height: float, n_obs: int = 200, start: int = 0, shift=None):
    imgs = {}
    for k in range(n):
        a = 2 * np.pi * k / n
        c = np.array([5 * np.cos(a), height, 5 * np.sin(a)])
        if shift is not None and k >= n // 2:
            c = c + shift
        R, t = look_at(c)
        i = start + k
        imgs[i] = M.Image(i, f"{prefix}{k:03d}.jpg", 1, R, t, n_obs)
    return imgs


def model(*parts: dict) -> M.Model:
    imgs: dict = {}
    for p in parts:
        imgs |= p
    return M.Model({}, imgs, np.zeros((0, 3)), np.zeros(0), np.zeros(0, int))


def grouping(n: int) -> Grouping:
    return Grouping(
        confirmed=True,
        rings=[
            Ring(id="A", frames=[f"A{k:03d}" for k in range(n)]),
            Ring(id="B", frames=[f"B{k:03d}" for k in range(n)]),
            Ring(id="X", frames=["X000"], solve=False),
        ],
        excluded={},
        unassigned=[],
    )


P = ValidateParams()
N = 24


def test_circle_fit_perfect_ring():
    cs = np.array([im.center for im in ring_images("A", N, 1.0).values()])
    c = circle_fit(cs)
    assert c["radius"] == pytest.approx(5, rel=1e-3) and c["worst_frame_rel"] < 1e-6


def test_perfect_rings_pass_and_unsolved_rings_dont_count():
    m = model(ring_images("A", N, 1.0), ring_images("B", N, 2.5, start=100))
    r = evaluate({"0": m}, {"0": 0.6}, grouping(N), P)
    assert r["gate"]["pass"], r["gate"]
    assert r["images"] == 2 * N and r["well_registered"] == 2 * N  # X is solve = false
    assert set(r["circularity"]) == {"A", "B"} and r["mean_reproj_px"] == 0.6


def test_half_ring_displaced_fails_circularity():
    m = model(
        ring_images("A", N, 1.0, shift=np.array([0, 1.5, 0])), ring_images("B", N, 2.5, start=100)
    )
    r = evaluate({"0": m}, {"0": 0.6}, grouping(N), P)
    assert not r["gate"]["circularity_ok"] and r["bad_rings"] == ["A"] and not r["gate"]["pass"]


def test_fragments_contained_ignored_split_fails():
    a, b = ring_images("A", N, 1.0), ring_images("B", N, 2.5, start=100)
    main = model(a, b)
    contained = model({k: a[k] for k in list(a)[:5]})
    r = evaluate({"0": main, "1": contained}, {"0": 0.6, "1": 0.4}, grouping(N), P)
    assert r["gate"]["pass"] and r["ignored_fragments"] == ["1"]
    split_main = model(a, {k: b[k] for k in list(b)[:20]})
    split = model({k: b[k] for k in list(b)[20:]})
    r = evaluate({"0": split_main, "1": split}, {}, grouping(N), P)
    assert r["split_models"] == ["1"] and not r["gate"]["one_model"]


def test_weak_frames_dont_count_and_reproj_limit():
    a = ring_images("A", N, 1.0)
    b = ring_images("B", N, 2.5, start=100)
    for k in list(b)[:4]:
        b[k].n_obs = 12
    r = evaluate({"0": model(a, b)}, {"0": 0.6}, grouping(N), P)
    # 44 of 48 well registered = 91.7 % < 95 %
    assert r["well_registered"] == 44 and not r["gate"]["registered_ok"]
    assert sorted(r["weakly_registered"]) == [f"B{k:03d}" for k in range(4)]
    r = evaluate({"0": model(a, ring_images("B", N, 2.5, start=100))}, {"0": 1.2}, grouping(N), P)
    assert not r["gate"]["reproj_ok"] and r["gate"]["registered_ok"]


def test_no_model_fails():
    assert evaluate({}, {}, grouping(N), P)["gate"]["pass"] is False


def _moved(shift: float) -> tuple[M.Model, Grouping]:
    a = ring_images("A", N, 1.0)
    b = {}
    for k in range(N):
        ang = 2 * np.pi * k / N
        R, t = look_at(np.array([5 * np.cos(ang) + shift, 2.0, 5 * np.sin(ang)]))
        b[100 + k] = M.Image(100 + k, f"B{k:03d}.jpg", 1, R, t, 200)
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-0.5, 0.5, (400, 3)) * [2.0, 0.2, 0.2]  # object 2 units long
    mod = M.Model({}, a | b, xyz, np.zeros(400), np.full(400, 3))
    g = Grouping(confirmed=True, excluded={}, unassigned=[], rings=[
        Ring(id="A", side="A", frames=[f"A{k:03d}" for k in range(N)]),
        Ring(id="B", side="B", continues="A", frames=[f"B{k:03d}" for k in range(N)]),
    ])  # fmt: skip
    return mod, g


def test_placement_note_uses_the_shift_only():
    mod, g = _moved(0.01)  # about 0.5 % of the object's length
    n = placement_notes(mod, g, P)
    assert len(n) == 1 and n[0]["rings"] == ["A", "B"] and n[0]["same_placement"]
    mod, g = _moved(0.12)  # about 6 %, as R2's second move
    n = placement_notes(mod, g, P)
    assert not n[0]["same_placement"] and "moved" in n[0]["note"]
    assert n[0]["shift_pct_of_length"] > P.merge_max_shift_pct


def test_placement_note_never_touches_the_gate():
    mod, g = _moved(0.12)
    r = evaluate({"0": mod}, {"0": 0.5}, g, P)
    assert r["gate"]["pass"] and r["placement_notes"][0]["same_placement"] is False
    g.rings[1].continues = ""
    assert "placement_notes" not in evaluate({"0": mod}, {"0": 0.5}, g, P)


# --- part turns (judged by an arc fit) ----------------------------------------------------


def arc(prefix: str, a0: float, a1: float, n: int, height: float, start: int = 0) -> dict:
    """n cameras on the radius-5 circle at `height`, from angle a0 to a1 (degrees)."""
    imgs = {}
    for k, a in enumerate(np.radians(np.linspace(a0, a1, n))):
        c = np.array([5 * np.cos(a), height, 5 * np.sin(a)])
        R, t = look_at(c)
        imgs[start + k] = M.Image(start + k, f"{prefix}{k:03d}.jpg", 1, R, t, 200)
    return imgs


def _part_grouping(n_h: int, turn: str) -> Grouping:
    g = grouping(N)
    g.rings.append(Ring(id="H", frames=[f"H{k:03d}" for k in range(n_h)], turn=turn))
    return g


def _two_placements() -> dict:
    """The Radeon's H_mid: 8 frames on one arc, then 12 seen from a placement 1.2 lower (the
    object turned over), each a part of the turn (about 70 and 110 degrees)."""
    first = arc("H", 35, 105, 8, -1.2, start=200)
    second = {k + 8: M.Image(k + 8, f"H{k + 8:03d}.jpg", 1, im.R, im.t, 200)
              for k, im in arc("X", 10, 120, 12, 1.0, start=0).items()}  # fmt: skip
    return first | {200 + k: im for k, im in second.items()}


def test_a_part_turn_holding_two_placements_fails_as_a_circle_passes_as_arcs():
    m = model(ring_images("A", N, 1.0), ring_images("B", N, 2.5, start=100), _two_placements())
    full = evaluate({"0": m}, {"0": 0.6}, _part_grouping(20, "full"), P)
    assert full["bad_rings"] == ["H"] and not full["gate"]["pass"]  # today's failure
    part = evaluate({"0": m}, {"0": 0.6}, _part_grouping(20, "part"), P)
    assert part["gate"]["pass"], part["gate"]
    h = part["circularity"]["H"]
    assert h["turn"] == "part" and h["placements"] == 2
    assert [(pc["first"], pc["last"]) for pc in h["pieces"]] == [(0, 7), (8, 19)]
    assert [pc["frames"] for pc in h["pieces"]] == [["H000", "H007"], ["H008", "H019"]]
    assert all(pc["judged"] and pc["radial_rel"] < 0.01 for pc in h["pieces"])
    assert part["ring_notes"][0]["ring"] == "H" and "2 placements" in part["ring_notes"][0]["note"]
    assert "A" in part["circularity"] and "radius" in part["circularity"]["A"]  # full: as before


def test_a_part_turn_that_wobbles_still_fails():
    imgs = arc("H", 0, 120, 12, 1.0, start=200)
    for k in range(200, 212, 2):  # every other camera 0.6 off the path: not a turntable arc
        im = imgs[k]
        c = im.center + np.array([0, 0.6, 0])
        R, t = look_at(c)
        imgs[k] = M.Image(k, im.name, 1, R, t, 200)
    m = model(ring_images("A", N, 1.0), ring_images("B", N, 2.5, start=100), imgs)
    r = evaluate({"0": m}, {"0": 0.6}, _part_grouping(12, "part"), P)
    assert r["bad_rings"] == ["H"] and not r["gate"]["pass"]


def test_short_arcs_are_judged_against_the_full_rings_radius():
    # a 20 degree arc with 2 % radial jitter: its own circle fit collapses (radius ~1 instead
    # of 5, as H_mid's 1.41 did), which blows the jitter up past the limit. Against the full
    # rings' radius the same jitter is what it is: 2 %.
    cs = np.array([im.center for im in arc("H", 0, 20, 8, 1.0).values()])
    cs[::2, [0, 2]] *= 1.02
    own, scaled = arc_pieces(cs, P, None)[0], arc_pieces(cs, P, 5.0)[0]
    assert own["radius"] < 2.5 and own["radial_rel"] > P.max_circ
    assert scaled["radial_rel"] < P.max_circ and scaled["scale"] == 5.0


def test_pieces_under_min_frames_are_reported_not_judged():
    cs = np.array([im.center for im in arc("H", 0, 60, 4, 1.0).values()])
    pcs = arc_pieces(cs, P, 5.0)
    assert len(pcs) == 1 and pcs[0]["n"] == 4 and not pcs[0]["judged"]


# --- turn coverage (catches folded rings) -----------------------------------------------------


def folded(prefix: str, n: int, height: float, start: int = 0) -> dict:
    """A full turn packed into half a circle: frame k sits at angle (360 k / n) mod 180, as the
    MSI's board-level rings came out of the full solve (one circle, so circularity passes)."""
    imgs = {}
    for k in range(n):
        a = np.radians((360.0 * k / n) % 180.0)
        c = np.array([5 * np.cos(a), height, 5 * np.sin(a)])
        R, t = look_at(c)
        imgs[start + k] = M.Image(start + k, f"{prefix}{k:03d}.jpg", 1, R, t, 200)
    return imgs


def test_turning_rings_pass_turn_coverage():
    res = evaluate({"0": model(ring_images("A", N, 1.0), ring_images("B", N, 2.5, start=100))},
                   {"0": 0.6}, grouping(N), P)  # fmt: skip
    assert res["gate"]["turn_ok"] and res["gate"]["pass"] and res["turn_failed"] == []
    for r in ("A", "B"):
        t = res["turn"][r]
        assert t["ok"] and t["fail"] == [] and t["warnings"] == []
        assert 330 <= t["net_turn_deg"] <= 360  # n frames, n - 1 steps


def test_a_folded_ring_passes_circularity_but_fails_turn_coverage():
    m = model(ring_images("A", N, 1.0), folded("B", N, 2.5, start=100))
    res = evaluate({"0": m}, {"0": 0.6}, grouping(N), P)
    assert res["gate"]["circularity_ok"] and res["bad_rings"] == []  # what let it through
    assert not res["gate"]["turn_ok"] and not res["gate"]["pass"]
    assert res["turn_failed"] == ["B"]
    t = res["turn"]["B"]
    assert [f["frame"] for f in t["fail"]] == ["B012"] and t["fail"][0]["why"] == "fold"
    assert t["fail"][0]["step_deg"] <= -90 and t["net_turn_deg"] < 200  # well short of a turn
    assert res["turn"]["A"]["ok"]


def test_turn_coverage_leaves_weak_frames_out():
    imgs = ring_images("A", N, 1.0)
    k = 5
    im = imgs[k]  # a weakly registered frame placed on the far side of the ring
    c = np.array([-im.center[0], im.center[1], -im.center[2]])
    R, t = look_at(c)
    imgs[k] = M.Image(k, im.name, 1, R, t, 20)
    res = evaluate({"0": model(imgs, ring_images("B", N, 2.5, start=100))}, {"0": 0.6},
                   grouping(N), P)  # fmt: skip
    assert res["gate"]["turn_ok"], res["turn"]["A"]


def test_a_short_full_turn_is_a_warning_and_a_part_turn_is_judged_on_its_arc():
    g = grouping(N)
    m = model(arc("A", 0, 200, N, 1.0), ring_images("B", N, 2.5, start=100))
    res = evaluate({"0": m}, {"0": 0.6}, g, P)
    assert res["turn"]["A"]["ok"] and "net turn 200 degrees" in res["turn"]["A"]["warnings"][0]
    two = model(ring_images("A", N, 1.0), ring_images("B", N, 2.5, start=100), _two_placements())
    part = evaluate({"0": two}, {"0": 0.6}, _part_grouping(20, "part"), P)
    h = part["turn"]["H"]
    assert h["ok"] and h["fail"] == [] and len(h["net_turn_deg"]) == 2  # one per placement
    assert part["gate"]["pass"]


def test_autofix_skips_a_turn_coverage_failure():
    from turntable2mesh.stages import autofix

    v = {"gate": {"pass": False, "circularity_ok": True, "turn_ok": False}, "bad_rings": [],
         "turn_failed": ["E_level", "F_level"]}  # fmt: skip
    why = autofix.masks_cant_fix(v)
    assert why == ["turn_ok"]
    assert "turn coverage" in autofix.skip_text(why, v) and "E_level, F_level" in autofix.skip_text(
        why, v
    )


def test_frames_the_solve_left_out_are_out_of_the_gate_and_their_gap_isnt_a_jump():
    """Five consecutive frames gone from ring A: as unregistered frames the gap is a jump and the
    ring fails turn coverage; as frames the solve left out and named (solve version 6) they are
    out of the gate's count and a step across them may be that much larger."""
    gone = range(5, 10)
    imgs = {k: im for k, im in ring_images("A", N, 1.0).items() if k not in gone}
    m = model(imgs, ring_images("B", N, 2.5, start=100))
    plain = evaluate({"0": m}, {"0": 0.6}, grouping(N), P)
    assert plain["turn_failed"] == ["A"] and plain["images"] == 2 * N
    lf = {f"A{k:03d}" for k in gone}
    res = evaluate({"0": m}, {"0": 0.6}, grouping(N), P, left_frames=lf)
    assert res["gate"]["turn_ok"] and res["gate"]["pass"], res["turn"]["A"]
    assert res["images"] == 2 * N - 5 and res["rings"]["A"]["frames"] == N - 5


def test_without_model_analyzers_number_the_gate_uses_its_measure():
    """No model_analyzer number in the solve summary: the gate falls back to the plain mean over
    points (what model_analyzer reports on COLMAP 4.1), not the track-weighted mean."""
    m = model(ring_images("A", N, 0.0), ring_images("B", N, 0.3))
    m.xyz, m.error, m.track = np.zeros((2, 3)), np.array([0.5, 1.0]), np.array([2, 6])
    assert m.mean_reproj() == pytest.approx(0.875)
    r = evaluate({"0": m}, {"0": None}, grouping(N), P)
    assert r["mean_reproj_px"] == 0.75
    assert evaluate({"0": m}, {"0": 0.6}, grouping(N), P)["mean_reproj_px"] == 0.6


def test_the_reprojection_fallback_change_applies_only_without_the_number(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from turntable2mesh.core import effects
    from turntable2mesh.core import stage as st

    def holds(summary):
        man = None if summary is None else SimpleNamespace(summary=summary)
        monkeypatch.setattr(st, "load_manifest", lambda p, n, unit=None: man)
        return effects._no_analyzer_reproj(None)

    assert not holds(None)
    assert not holds({"models": [{"model": "0", "images": 9, "mean_reproj_error_px": 0.45}]})
    assert holds({"models": [{"model": "0", "images": 9, "mean_reproj_error_px": None}]})
    assert holds(
        {
            "models": [
                {"model": "0", "images": 9},
                {"model": "1", "images": 2, "mean_reproj_error_px": 0.4},
            ]
        }
    )
