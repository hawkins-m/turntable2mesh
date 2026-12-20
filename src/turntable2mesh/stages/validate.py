"""Validate (DESIGN.md §4.7): the gates on the solve; writes 50_reports/gate.json.

- main model = the model with the most registered frames;
- fragments: another model whose frames are all in the main model is ignored; one with any
  frame missing from the main model is a split and fails the gate;
- >= min_registered_ratio of the solve's frames *well* registered (>= min_obs observed 3D
  points; weaker frames are listed, their poses are unreliable);
- ring circularity per video ring: plane + circle fit to the camera centres, off-plane and
  radial RMS each <= max_circ x radius (rings with < 5 registered frames are skipped);
- a ring marked turn = "part" (it doesn't close its turn) is judged by an arc fit instead,
  piece by piece (`arc_pieces`): its camera path is cut where a step jumps (> jump_steps x the
  median step), neighbouring pieces that lie on one circle are joined, and each resulting
  placement with >= min_ring_frames frames gets the same plane + circle test, its residuals
  relative to the full rings' median radius (a short arc's own radius is ill-determined). A
  part ring holding more than one placement (the object moved or was flipped mid-ring) is
  reported in `ring_notes`, never failed for it: splitting it is the user's call;
- mean reprojection error (COLMAP's model_analyzer number) below the limit for SIFT.

Report note, never part of the gate: for each ring that `continues` the one before it (a split
made by a camera height change alone), `placement_notes` compares the two rings' turntable axes
at the object. A shift of at most `merge_max_shift_pct` of the object's length says the object
stayed put and the two could be one placement; the tilt is reported but not used. Nothing is merged.
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from typing import Any

import numpy as np
from pydantic import BaseModel

from turntable2mesh.colmap import model as M
from turntable2mesh.core.hashing import atomic_write_json, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages import solve
from turntable2mesh.stages.group import Grouping, load_grouping

log = logging.getLogger(__name__)

NAME = "validate"
VERSION = 7  # 2: turn coverage (a turning ring folded into half a turn fails the gate); 3: rings
# the solve left out (strategy auto, summary left_out_rings) are judged as out of the solve;
# 4: so are frames it left out (summary left_out_frames, solve version 7)
# 5: the backstop: the gate fails when the frames the solve left out
# (frames and rings) pass max_left_out_share of the solve's frames, or when the solve names a
# block problem (summary block_problem.rings, solve version 9)
# 6: the gate fails when the solve's multi-start found no usable start (summary
# multi_start.failed, solve version 10; gate key starts_ok)
# 7: without model_analyzer's number in the solve summary, the gate's reprojection is the plain
# mean over points (Model.mean_point_error, what model_analyzer reports), not the track-weighted
# mean


class ValidateParams(BaseModel):
    min_registered_ratio: float = 0.95
    min_obs: int = 50
    max_circ: float = 0.05
    max_mean_reproj_px: float = 1.0  # SIFT (ALIKED would be 1.5; not used in Phase 1)
    min_ring_frames: int = 5
    merge_max_shift_pct: float = 2.0  # report note only: axis shift / object length
    jump_steps: float = 3.0  # part turns: a step this many times the median step cuts the path
    # turn coverage: cameras in shooting order go round one way
    turn_fold_deg: float = 90.0  # a step back this large is a fold (full and part turns)
    turn_back_deg: float = 10.0  # full turns: a larger step back fails
    turn_jump_deg: float = 45.0  # full turns: a larger step forward fails
    turn_min_full_deg: float = 300.0  # full turns: a smaller net turn is a warning only
    # the backstop, so leaving frames out can't hide a bad solve: frames the solve left out (P
    # frames and the frames of rings left out) may be at most this share of the solve's frames.
    # Good solves: at most 2.25 % (Radeon, misfit-ring repair, guard off); bad: 12.5 % (the
    # seed-0 Radeon's misplaced blocks), 31 % (the first MSI auto run)
    max_left_out_share: float = 0.05


def params_for(project: Project, **overrides) -> ValidateParams:
    cfg = project.config.get("colmap", {})
    base: dict[str, Any] = {}
    if "min_registered_ratio" in cfg:
        base["min_registered_ratio"] = cfg["min_registered_ratio"]
    if "min_obs" in cfg:
        base["min_obs"] = cfg["min_obs"]
    lim = cfg.get("max_mean_reproj_px")
    if isinstance(lim, dict) and "sift" in lim:
        base["max_mean_reproj_px"] = lim["sift"]
    elif isinstance(lim, int | float):
        base["max_mean_reproj_px"] = lim
    return ValidateParams(**(base | project.params(NAME) | overrides))


def turn_coverage(cs: np.ndarray, stems: list[str], full_turn: bool, p: ValidateParams,
                  apart: list[int] | None = None) -> dict[str, Any]:  # fmt: skip
    """Whether cameras in shooting order go round their turn one way.

    A plane and circle are fitted to the camera centres and each camera's angle around the circle
    is read; a turntable ring steps one way by a few degrees. A folded ring (the MSI's board-level
    rings: a full turn packed into half a circle) passes circularity but jumps back about 180
    degrees where it folds, and its net turn stays near 0. Fails on a step back of
    `turn_fold_deg` or more; full turns also on a step back of more than `turn_back_deg` or a step
    of more than `turn_jump_deg`. A full turn whose net turn is below `turn_min_full_deg` gets a
    warning only (a short turn, or a ring to mark part). Part turns are otherwise judged on their
    arc: irregular steps are listed, not failed. `apart[i]`: shooting-order positions from
    stems[i] to stems[i + 1] counting only frames the solve left out (1 when none is between):
    a step across k left-out frames may be up to (k + 1) x `turn_jump_deg`."""
    n = len(cs)
    if n < 3:
        return {"n": n, "ok": True, "fail": [], "reported": [], "warnings": []}
    c = cs.mean(0)
    _w, V = np.linalg.eigh(np.cov((cs - c).T))
    x, y = (cs - c) @ V[:, 2], (cs - c) @ V[:, 1]
    cx, cy, _k = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(n)], x * x + y * y, rcond=None)[0]
    az = np.degrees(np.arctan2(y - cy, x - cx))
    steps = (np.diff(az) + 540.0) % 360.0 - 180.0
    s = steps * (1.0 if np.median(steps) >= 0 else -1.0)

    def row(i: int, why: str) -> dict[str, Any]:
        return {"frame": stems[i + 1], "after": stems[i], "step_deg": round(float(s[i]), 1),
                "why": why}  # fmt: skip

    folds = [row(i, "fold") for i in range(len(s)) if s[i] <= -p.turn_fold_deg]
    ap = apart or [1] * len(s)
    odd = [row(i, "back" if s[i] < 0 else "jump") for i in range(len(s))
           if -p.turn_fold_deg < s[i] < -p.turn_back_deg or s[i] > p.turn_jump_deg * ap[i]
           ]  # fmt: skip
    net = float(s.sum())
    warnings = []
    if full_turn and net < p.turn_min_full_deg:
        warnings.append(f"net turn {net:.0f} degrees on a full turn (a short turn, or mark the "
                        "ring turn = \"part\")")  # fmt: skip
    fail = folds + (odd if full_turn else [])
    return {"n": n, "ok": not fail, "net_turn_deg": round(net, 1),
            "median_step_deg": round(float(np.median(s)), 2), "fail": fail,
            "reported": [] if full_turn else odd, "warnings": warnings}  # fmt: skip


def ring_turns(by_stem: dict[str, M.Image], grouping: Grouping, circ: dict[str, Any],
               p: ValidateParams, left: Collection[str] = ()
               ) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Turn coverage per turning ring, on its well registered frames. A part turn that holds
    several placements (validate's arc pieces) is judged piece by piece. `left`: frames the
    solve left out (a step across them may be larger)."""
    left = set(left)

    def apart(r, seg: list[str]) -> list[int] | None:
        if not left:
            return None
        k = {s: i for i, s in enumerate(r.frames)}
        return [1 + sum(1 for s in r.frames[k[a] + 1 : k[b]] if s in left)
                for a, b in zip(seg, seg[1:], strict=False)]  # fmt: skip

    out: dict[str, dict[str, Any]] = {}
    for r in grouping.rings:
        if not r.solve or r.mode != "video":
            continue
        well = [s for s in r.frames if s in by_stem and by_stem[s].n_obs >= p.min_obs]
        if len(well) < p.min_ring_frames:
            continue
        pieces = (circ.get(r.id) or {}).get("pieces") or []
        segs = [well]
        if r.turn == "part" and len(pieces) > 1:
            segs = []
            for pc in pieces:
                span = set(_span(r.frames, pc["frames"]))
                segs.append([s for s in well if s in span])
        res = [turn_coverage(np.array([by_stem[s].center for s in seg]), seg, r.turn != "part", p,
                             apart(r, seg))
               for seg in segs if len(seg) >= 3]  # fmt: skip
        out[r.id] = {
            "ok": all(x["ok"] for x in res),
            "turn": r.turn,
            "net_turn_deg": [x.get("net_turn_deg") for x in res]
            if len(res) > 1
            else (res[0].get("net_turn_deg") if res else None),
            "fail": [f for x in res for f in x["fail"]],
            "reported": [f for x in res for f in x["reported"]],
            "warnings": [w for x in res for w in x["warnings"]],
        }
    return out


def _span(frames: list[str], ends: list[str]) -> list[str]:
    """The frames from ends[0] to ends[1] in capture order."""
    i, j = frames.index(ends[0]), frames.index(ends[1])
    return frames[i : j + 1]


def circle_fit(cs: np.ndarray) -> dict[str, float]:
    """Plane + circle fit to camera centres; residuals relative to the radius."""
    m = cs.mean(0)
    _, _, vt = np.linalg.svd(cs - m)
    off = (cs - m) @ vt[2]
    p2 = np.stack([(cs - m) @ vt[0], (cs - m) @ vt[1]], 1)
    a = np.c_[p2, np.ones(len(p2))]  # x² + y² + D x + E y + F = 0
    (d, e, f), *_ = np.linalg.lstsq(a, -(p2**2).sum(1), rcond=None)
    c = np.array([-d / 2, -e / 2])
    r = float(np.sqrt(max(c @ c - f, 1e-12)))
    rad = np.linalg.norm(p2 - c, axis=1) - r
    return {
        "n": len(cs),
        "radius": round(r, 4),
        "off_plane_rel": round(float(np.sqrt((off**2).mean()) / r), 4),
        "radial_rel": round(float(np.sqrt((rad**2).mean()) / r), 4),
        "worst_frame_rel": round(float(np.max(np.hypot(off, rad)) / r), 4),
    }


def _fit_rel(cs: np.ndarray, scale: float | None) -> dict[str, float]:
    """circle_fit, with the residuals relative to `scale` when given (a short arc's own radius
    runs off to infinity, which would make any wobble look small)."""
    c = circle_fit(cs)
    if scale:
        k = c["radius"] / scale
        for key in ("off_plane_rel", "radial_rel", "worst_frame_rel"):
            c[key] = round(c[key] * k, 4)
        c["scale"] = round(scale, 4)
    return c


def arc_pieces(cs: np.ndarray, p: ValidateParams, scale: float | None) -> list[dict[str, Any]]:
    """A part turn's camera path (capture order) as placements: cut at jumps, then neighbouring
    pieces joined while their union still passes the circle test (module docstring). Each:
    {"first", "last" (indices), "n", fit numbers, "judged"}."""
    steps = np.linalg.norm(np.diff(cs, axis=0), axis=1)
    med = float(np.median(steps)) if len(steps) else 0.0
    cuts = [i + 1 for i, d in enumerate(steps) if med > 0 and d > p.jump_steps * med]
    bounds = [0, *cuts, len(cs)]
    pieces = [(a, b) for a, b in zip(bounds, bounds[1:], strict=False)]

    def ok(a: int, b: int) -> bool:
        if b - a < 3:
            return True
        c = _fit_rel(cs[a:b], scale)
        return c["off_plane_rel"] <= p.max_circ and c["radial_rel"] <= p.max_circ

    joined: list[tuple[int, int]] = []
    for a, b in pieces:
        if joined and ok(joined[-1][0], b):
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    out = []
    for a, b in joined:
        judged = b - a >= p.min_ring_frames
        fit = _fit_rel(cs[a:b], scale) if b - a >= 3 else {"n": b - a}
        out.append({"first": a, "last": b - 1, "n": b - a, "judged": judged} | fit)
    return out


def turn_axis(cs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turntable axis from a ring's camera centres: (a point on it, its unit direction)."""
    m = cs.mean(0)
    _, _, vt = np.linalg.svd(cs - m)
    p2 = np.stack([(cs - m) @ vt[0], (cs - m) @ vt[1]], 1)
    sol = np.linalg.lstsq(np.c_[2 * p2, np.ones(len(p2))], (p2**2).sum(1), rcond=None)[0]
    return m + sol[0] * vt[0] + sol[1] * vt[1], vt[2]


def axis_difference(a: tuple, b: tuple, at: np.ndarray) -> tuple[float, float]:
    """(tilt in degrees, shift between the two axes at the point `at`)."""
    (c1, n1), (c2, n2) = a, b
    if n1 @ n2 < 0:
        n2 = -n2
    tilt = np.degrees(np.arctan2(np.linalg.norm(np.cross(n1, n2)), n1 @ n2))
    return float(tilt), float(
        np.linalg.norm(c1 + n1 * ((at - c1) @ n1) - c2 - n2 * ((at - c2) @ n2))
    )


def placement_notes(mod: M.Model, grouping: Grouping, p: ValidateParams) -> list[dict[str, Any]]:
    """One note per height-change split: did the object stay put? (module docstring)"""
    pairs = [(r.continues, r) for r in grouping.rings if r.continues and r.solve]
    xyz = mod.xyz[mod.track >= 3]
    if not pairs or len(xyz) < 10:
        return []
    d = np.linalg.norm(xyz - np.median(xyz, 0), axis=1)
    core = xyz[d < np.percentile(d, 98)]
    at = core.mean(0)
    long_axis = np.linalg.svd(core - at, full_matrices=False)[2][0]
    length = float(np.ptp(np.percentile((core - at) @ long_axis, [0.2, 99.8])))
    by_stem = {im.name.removesuffix(".jpg"): im for im in mod.images.values()}
    rings = {r.id: r for r in grouping.rings}
    out = []
    for prev, r in pairs:
        if prev not in rings or length <= 0:
            continue
        cs = [np.array([by_stem[s].center for s in x.frames if s in by_stem])
              for x in (rings[prev], r)]  # fmt: skip
        if min(len(c) for c in cs) < max(p.min_ring_frames, 6):
            continue
        tilt, shift = axis_difference(turn_axis(cs[0]), turn_axis(cs[1]), at)
        pct = 100 * shift / length
        same = pct <= p.merge_max_shift_pct
        out.append({
            "rings": [prev, r.id],
            "shift_pct_of_length": round(pct, 2),
            "tilt_deg": round(tilt, 3),
            "limit_pct": p.merge_max_shift_pct,
            "same_placement": same,
            "note": (f"{prev} to {r.id}: the axis shifted {pct:.2f} % of the object's length "
                     f"(tilt {tilt:.3f} deg): "
                     + ("the object stayed put, these could be one placement" if same
                        else "the object moved, keep two placements")),
        })  # fmt: skip
    return out


def evaluate(
    models: dict[str, M.Model],
    colmap_reproj: dict[str, float | None],
    grouping: Grouping,
    p: ValidateParams,
    left_frames: Collection[str] = (),
) -> dict[str, Any]:
    """Gate result for the models of one solve (names <stem>.jpg). `left_frames`: frames the
    solve left out and named (solve summary left_out_frames), judged as out of the solve."""
    lf = set(left_frames)
    ring_of = {s: r for r in grouping.rings if r.solve for s in r.frames if s not in lf}
    n_images = len(ring_of)
    per_model = []
    for name, mod in models.items():
        names = sorted(im.name.removesuffix(".jpg") for im in mod.images.values())
        err = colmap_reproj.get(name)
        per_model.append(
            {
                "model": name,
                "registered": len(names),
                "stems": names,
                "mean_reproj_px": round(err if err is not None else mod.mean_point_error(), 4),
            }
        )
    per_model.sort(key=lambda m: -m["registered"])
    main = per_model[0] if per_model else None
    out: dict[str, Any] = {"images": n_images, "params": p.model_dump()}
    if main is None:
        out["gate"] = {"pass": False, "reason": "no model"}
        return out
    mod = models[main["model"]]
    by_stem = {im.name.removesuffix(".jpg"): im for im in mod.images.values()}
    weak = sorted(s for s, im in by_stem.items() if im.n_obs < p.min_obs)
    well = len(by_stem) - len(weak)
    unregistered = sorted(s for s in ring_of if s not in by_stem)
    circ, rings, ring_notes = {}, {}, []
    part_rings = []
    for r in grouping.rings:
        if not r.solve:
            continue
        reg = [s for s in r.frames if s in by_stem]
        rings[r.id] = {
            "frames": sum(s not in lf for s in r.frames),
            "registered": len(reg),
            "well_registered": sum(by_stem[s].n_obs >= p.min_obs for s in reg),
        }
        if r.mode == "video" and len(reg) >= p.min_ring_frames:
            if r.turn == "part":
                part_rings.append((r, reg))
            else:
                circ[r.id] = circle_fit(np.array([by_stem[s].center for s in reg]))
    bad_rings = [
        r
        for r, c in circ.items()
        if c["off_plane_rel"] > p.max_circ or c["radial_rel"] > p.max_circ
    ]
    scale = float(np.median([c["radius"] for c in circ.values()])) if circ else None
    for r, reg in part_rings:
        pcs = arc_pieces(np.array([by_stem[s].center for s in reg]), p, scale)
        for pc in pcs:
            pc["frames"] = [reg[pc["first"]], reg[pc["last"]]]
        circ[r.id] = {"turn": "part", "n": len(reg), "placements": len(pcs), "pieces": pcs}
        if any(pc["judged"] and (pc["off_plane_rel"] > p.max_circ
                                 or pc["radial_rel"] > p.max_circ) for pc in pcs):  # fmt: skip
            bad_rings.append(r.id)
        if len(pcs) > 1:
            where = ", ".join(f"frames {pc['first']}-{pc['last']}" for pc in pcs)
            ring_notes.append({
                "ring": r.id, "placements": len(pcs),
                "note": (f"{r.id} holds {len(pcs)} placements ({where}): the object moved or "
                         "was turned over mid-ring; each is judged as an arc. Splitting the "
                         "ring would make each its own (costs a re-mask and a re-solve)"),
            })  # fmt: skip
    turns = ring_turns(by_stem, grouping, circ, p, lf)
    turn_failed = [r for r, t in turns.items() if not t["ok"]]
    main_set = set(main["stems"])
    splits = [m["model"] for m in per_model[1:] if not set(m["stems"]) <= main_set]
    ignored = [m["model"] for m in per_model[1:] if set(m["stems"]) <= main_set]
    gate = {
        "one_model": not splits,
        "registered_ok": well >= p.min_registered_ratio * n_images,
        "circularity_ok": not bad_rings,
        "reproj_ok": main["mean_reproj_px"] < p.max_mean_reproj_px,
        "turn_ok": not turn_failed,
    }
    gate["pass"] = all(gate.values())
    out |= {
        "gate": gate,
        "main_model": main["model"],
        "registered": len(by_stem),
        "well_registered": well,
        "well_registered_pct": round(100 * well / max(n_images, 1), 1),
        "mean_reproj_px": main["mean_reproj_px"],
        "weakly_registered": {s: by_stem[s].n_obs for s in weak},
        "unregistered": unregistered,
        "bad_rings": bad_rings,
        "turn_failed": turn_failed,
        "split_models": splits,
        "ignored_fragments": ignored,
        "rings": rings,
        **({"placement_notes": n} if (n := placement_notes(mod, grouping, p)) else {}),
        **({"ring_notes": ring_notes} if ring_notes else {}),
        "circularity": circ,
        "turn": turns,
        "models": [{k: v for k, v in m.items() if k != "stems"} for m in per_model],
    }
    return out


def backstop(
    res: dict[str, Any],
    grouping: Grouping,
    left_rings: list[str],
    left_frames: Collection[str],
    block_problem: list[str] | None,
    p: ValidateParams,
    starts: dict | None = None,
) -> None:
    """The gate's backstop, in place on an evaluate() result: the frames
    the solve left out (named frames and the frames of named rings, counted once) as a share of
    the solve's frames, failing above max_left_out_share (gate key left_out_ok), and a block
    problem the solve couldn't fix (blocks_ok), and a multi-start that found no usable start
    (`starts`: the solve's summary multi_start; starts_ok). Each key is added only when the solve
    left something out, named a block problem or found no usable start, so other gates read as
    before."""
    if "gate" not in res or res["gate"].get("reason") == "no model":
        return
    gate = res["gate"]
    if left_rings or left_frames:
        allf = {s for r in grouping.rings if r.solve or r.id in left_rings for s in r.frames}
        out = set(left_frames) | {s for r in grouping.rings if r.id in left_rings
                                  for s in r.frames}  # fmt: skip
        share = len(out & allf) / max(len(allf), 1)
        res["left_out_share"] = round(share, 4)
        gate["left_out_ok"] = share <= p.max_left_out_share
    if block_problem:
        res["block_problem"] = sorted(block_problem)
        gate["blocks_ok"] = False
    if starts and starts.get("failed"):
        res["starts_failed"] = {f"s{r['seed']:02d}": r["class"] for r in starts.get("starts", [])}
        gate["starts_ok"] = False
    gate["pass"] = all(v for k, v in gate.items() if k != "pass")


def judge(project: Project, summary: dict, params: ValidateParams | None = None) -> dict[str, Any]:
    """The gate on the solve in project.colmap_dir with its `summary` (the solve's manifest
    summary, or the summary of a solve still running: multi-start checks each attempt before
    trying the next start)."""
    params = params or params_for(project)
    g = load_grouping(project)
    txt = project.colmap_dir / "txt"
    models = {d.name: M.read_txt(d) for d in sorted(txt.iterdir()) if d.is_dir()}
    reproj = {x["model"]: x.get("mean_reproj_error_px") for x in summary.get("models", [])}
    left = list(summary.get("left_out_rings") or [])
    lf = dict(summary.get("left_out_frames") or {})
    gs = g.model_copy(update={"rings": [r.model_copy(update={"solve": False})
                                        if r.id in left else r for r in g.rings]})  # fmt: skip
    res = evaluate(models, reproj, gs, params, left_frames=lf)
    backstop(res, g, left, lf, list((summary.get("block_problem") or {}).get("rings") or []),
             params, starts=summary.get("multi_start"))  # fmt: skip
    if lf:
        res["left_out_frames"] = lf
    if left:
        res["left_out_rings"] = {r: len(next(x for x in g.rings if x.id == r).frames)
                                 for r in left}  # fmt: skip
    return res


def block_problem(project: Project) -> list[str]:
    """Rings the solve left misfitting in a block problem it couldn't fix (solve version 9)."""
    m = load_manifest(project, solve.NAME)
    return list(((m.summary or {}).get("block_problem") or {}).get("rings") or []) if m else []


def left_out_rings(project: Project) -> list[str]:
    """Rings the solve left out and named (strategy auto; solve version 5 and later)."""
    m = load_manifest(project, solve.NAME)
    return list((m.summary or {}).get("left_out_rings") or []) if m else []


def left_out_frames(project: Project) -> dict[str, dict]:
    """stem -> record for the frames the solve left out and named (solve version 7 and later:
    the turntable registration couldn't pose them to fit their masks)."""
    m = load_manifest(project, solve.NAME)
    return dict((m.summary or {}).get("left_out_frames") or {}) if m else {}


def gate_path(project: Project):
    return project.reports_dir / "gate.json"


def load_models(project: Project) -> tuple[dict[str, M.Model], dict[str, float | None]]:
    txt = project.colmap_dir / "txt"
    models = {d.name: M.read_txt(d) for d in sorted(txt.iterdir()) if d.is_dir()}
    m = load_manifest(project, solve.NAME)
    reproj = {
        x["model"]: x.get("mean_reproj_error_px")
        for x in (m.summary if m else {}).get("models", [])
    }
    return models, reproj


def folded_rings(project: Project) -> list[str]:
    """Rings of the current solve that fail turn coverage (effects.py's "folded_ring" test)."""
    models, reproj = load_models(project)
    res = evaluate(models, reproj, load_grouping(project), params_for(project))
    return res.get("turn_failed", [])


def cache_spec(project: Project, params: ValidateParams) -> CacheSpec:
    g = load_grouping(project)
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        inputs={
            "solve": upstream_digest(project, solve.NAME),
            "rings": digest(
                [r.model_dump(include={"id", "frames", "mode", "solve"}) for r in g.rings]
            ),
            **(
                {"turn": digest([r.id for r in g.rings if r.turn == "part"])}
                if any(r.turn == "part" for r in g.rings)
                else {}
            ),
            **(
                {"continues": digest([[r.id, r.continues] for r in g.rings if r.continues])}
                if any(r.continues for r in g.rings)
                else {}
            ),
        },
        tools={},
    )


def run(project: Project, params: ValidateParams | None = None, force: bool = False) -> StageResult:
    params = params or params_for(project)
    spec = cache_spec(project, params)

    def body() -> UnitOutput:
        m = load_manifest(project, solve.NAME)
        summ = dict((m.summary if m else {}) or {}) | {
            "left_out_rings": left_out_rings(project), "left_out_frames": left_out_frames(project),
            "block_problem": {"rings": block_problem(project)}}  # fmt: skip
        res = judge(project, summ, params)
        left = list(res.get("left_out_rings") or {})
        lf = res.get("left_out_frames") or {}
        if res.get("gate", {}).get("left_out_ok") is False:
            log.warning("gate: the solve left out %.1f %% of the frames (limit %.1f %%)",
                        100 * res["left_out_share"], 100 * params.max_left_out_share)  # fmt: skip
        if res.get("block_problem"):
            log.warning("gate: block problem the solve couldn't fix: %s misfit their masks",
                        ", ".join(res["block_problem"]))  # fmt: skip
        if res.get("starts_failed"):
            log.warning("gate: the solve's multi-start found no usable start: %s",
                        res["starts_failed"])  # fmt: skip
        if lf:
            log.warning("gate: frames the solve left out (judged as out of the solve): %s",
                        ", ".join(sorted(lf)))  # fmt: skip
        if left:
            log.warning("gate: rings the solve left out (judged as out of the solve): %s",
                        res["left_out_rings"])  # fmt: skip
        path = gate_path(project)
        atomic_write_json(path, res)
        gt = res["gate"]
        log.info(
            "gate %s: %s/%s well registered (%s %%), %s px, bad rings %s, splits %s",
            "PASS" if gt["pass"] else "FAIL",
            res.get("well_registered"),
            res["images"],
            res.get("well_registered_pct"),
            res.get("mean_reproj_px"),
            res.get("bad_rings"),
            res.get("split_models"),
        )
        for r in res.get("turn_failed", []):
            t = res["turn"][r]
            where = ", ".join(f"{f['frame']} ({f['step_deg']:+.0f} degrees after {f['after']})"
                              for f in t["fail"])  # fmt: skip
            log.info("gate: %s folded or out of order: %s", r, where)
        for r, t in res.get("turn", {}).items():
            for w in t["warnings"]:
                log.info("turn: %s %s", r, w)
        for n in res.get("placement_notes", []) + res.get("ring_notes", []):
            log.info("placement: %s", n["note"])
        summary = {
            k: res.get(k)
            for k in (
                "gate",
                "main_model",
                "registered",
                "well_registered",
                "well_registered_pct",
                "mean_reproj_px",
                "bad_rings",
                "left_out_rings",
                "left_out_share",
                "block_problem",
                "starts_failed",
                "turn_failed",
                "split_models",
                "ignored_fragments",
                "ring_notes",
            )
        }
        if res.get("left_out_frames"):
            summary["left_out_frames"] = sorted(res["left_out_frames"])
        warnings = [] if gt["pass"] else [f"gate failed: {gt}"]
        return UnitOutput(
            paths=[path], summary=summary | {"images": res["images"]}, warnings=warnings
        )

    return run_cached(project, spec, body, force=force)
