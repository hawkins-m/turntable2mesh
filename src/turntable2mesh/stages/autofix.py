"""Autofix (DESIGN.md §4.7): audit -> automatic SAM 2 corrections -> re-solve.

Runs after any solve that has a main model. Per round (at most `rounds`):
  1. corrections from the audit (check c): every cluster of >= min_hits hits becomes up to
     max_clicks positive clicks on that frame (farthest-point spread over the cluster's hits),
     plus the ring's turntable clicks (anchor 0's negatives) where they fall on removed pixels
     and > neg_min_dist_px from a positive. Written to prompts/<ring>.json with
     source "auto:<round>". Frames carrying a human mask prompt (lasso/cut, anchor or user
     correction) get none: points would replace the mask input there;
  2. re-mask the affected rings. Corrections act only within the propagation window
     (mask.window_frames); frames outside it that would change are flagged, not changed;
  3. check (b) (and (a)) on each re-masked ring: a frame they newly flag (turntable pulled in,
     or a part dropped) rejects this round's correction nearest to it (among those whose
     window covers it); the ring is re-masked without it, repeated until no new flags or
     max_reject_passes. Only frames whose own mask
     changed count (> min_change_px): a dip on an unchanged frame next to corrected
     neighbours is an artefact of (b)'s neighbour comparison; (a) counts only when the
     turntable fit was usable before and after (restoring the figure's hat made B_mid's
     fit plausible, and every (a) flag looked new). Ignored flags are listed in the report;
  4. re-solve, validate: a failed gate restores the pre-correction masks and solve (round 0)
     and stops;
  5. re-audit: a corrected frame with more hits than before is "worse": its correction is
     rolled back in the next round, or in a final rollback pass (re-mask, re-solve) after the
     last round. A round that doesn't reduce the flagged frames is undone (previous round's
     masks and solve restored) and the loop stops.

Before round 1 (stop_on_pattern): when the first audit
shows one systematic pattern (`systematic_pattern`: at least half the frames flagged, 90 % of
them with most hits in the same quarter of the object's height, in 80 % of the rings, hits
hugging the mask's edge), autofix stops with a report instead of placing clicks frame by frame:
per-frame clicks can't fix what every frame shares, and each round costs a re-solve.
Snapshots (prompts, masks, solve, manifests, gate and audit reports) live in 70_autofix/ while
the stage runs. Report: 50_reports/autofix/{autofix.json, round<N>_sheet.jpg, rejected.jpg}.

Time limit (`time_limit_minutes`, default 90): a round (re-mask, re-solve, audit) starts only when
it is expected to end within the limit, judged again after the re-mask (before the re-solve) and
before the final rollback pass. The estimates are the last measured durations: the project's solve
and mask manifests before round 1, autofix's own re-solves and re-masks after. Every useful autofix
run on record ended within 71 min; the false alarms on a bare turntable took 4 h 50 m. Stopping
keeps the last kept round's masks and solve; the report says which step didn't fit and why.

Before anything: when the gate fails for a reason masks can't
change (`MASKS_CANT_FIX`: the solve split into models, too few frames registered, a ring's camera
path not a circle), autofix doesn't start: re-masking and re-solving would end the same way (the
Radeon's H_mid spent 2 h 14 m on it). It returns "skipped" with the reason and writes no
manifest, so once the user has resolved the gate failure the next run starts it.

Cancelled or failing mid-round (a SIGTERM from the job bar included), the loop restores its last
consistent snapshot before the exception goes on, so the project is never left with one round's
masks and a half-written solve.

The manifest is keyed on the *final* solve and masks, so a second `run` finds it up to date.
Re-running after a prompt edit audits the new solve with the existing automatic corrections
in place (remove them from the prompts files to start over).
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from turntable2mesh.core import prompts as P
from turntable2mesh.core.durations import fmt_duration
from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    digest_set,
    load_manifest,
    manifest_path,
    needs_run,
    upstream_digest,
    write_manifest,
)
from turntable2mesh.ml.sam2 import ring_distance
from turntable2mesh.qa import overlay
from turntable2mesh.stages import audit, mask, solve, validate
from turntable2mesh.stages.group import load_grouping

log = logging.getLogger(__name__)

NAME = "autofix"
VERSION = 3  # 2: rim-band guards (no clicks near the turntable rim; rim gains go to review);
# 3: stop before round 1 on one systematic pattern


class AutofixParams(BaseModel):
    rounds: int = 2
    min_hits: int = 20  # a cluster this big becomes clicks
    max_clicks: int = 3  # per cluster
    neg_min_dist_px: float = 25.0
    max_reject_passes: int = 10
    min_change_px: int = 200  # a frame "changed" when this many mask pixels (ML size) flip
    # Turntable rim band: from rim_inside_px inside the fitted turntable
    # region's edge to rim_outside_px outside it, in pixels of the solve proxy (3200 px).
    # No automatic click is placed in it (2a); a correction that adds more than
    # rim_gain_px (ML size) kept pixels in it is rolled back and sent to review (2b).
    rim_inside_px: float = 50.0
    rim_outside_px: float = 15.0
    rim_gain_px: int = 500
    keep_snapshots: bool = False
    # stop before round 1 on one systematic pattern
    stop_on_pattern: bool = True
    pattern_min_flagged: float = 0.5  # share of the audited frames flagged
    pattern_min_share: float = 0.9  # share of flagged frames in the same height quarter
    pattern_min_rings: float = 0.8  # share of rings (with flags) where that holds
    pattern_max_dist_px: float = 25.0  # median hit distance from the kept mask (ML px)
    # the wall-clock budget (minutes, 0 = none); not in the cache key (the report records it)
    time_limit_minutes: float = Field(90.0, exclude=True)


def params_for(project: Project, **overrides) -> AutofixParams:
    return AutofixParams(**(project.params(NAME) | overrides))


# --- corrections -----------------------------------------------------------------------


def spread(points: np.ndarray, k: int) -> np.ndarray:
    """Farthest-point sampling, starting from the point nearest the median."""
    if len(points) <= k:
        return points
    med = np.median(points, 0)
    chosen = [int(np.argmin(np.linalg.norm(points - med, axis=1)))]
    d = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < k:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return points[chosen]


def protected_frames(rp: P.RingPrompts) -> set[int]:
    """Frames that never get automatic clicks: those carrying a human mask prompt (lasso or
    cut, on an anchor or a user correction). Added clicks would replace the mask input
    there; on a click-only anchor they are added to the human's clicks (the figure's
    anchors are click-only, and frame 0 was flagged on most rings)."""
    out = {a.frame for a in rp.anchors if a.mask_prompt}
    out |= {c.frame for c in rp.corrections if c.source == "user" and c.mask_prompt}
    return out


def corrections_from_audit(
    rows: list[dict],
    rps: dict[str, P.RingPrompts],
    sizes: dict[str, tuple[int, int]],
    final_of: Callable[[str, int], np.ndarray],
    rnd: int,
    p: AutofixParams,
    skip: set[tuple[str, int]] = frozenset(),
    band: dict[str, np.ndarray | None] | None = None,
) -> tuple[dict[str, list[P.Correction]], list[dict], list[dict]]:
    """({ring: [Correction]}, skipped [{ring, frame, why}], review [...]) for the audit's
    flagged frames. Clicks that would land in the ring's turntable rim band are not placed;
    the frame goes to review instead (it keeps its clicks elsewhere)."""
    out: dict[str, list[P.Correction]] = {}
    skipped, review = [], []
    for r in rows:
        big = [c for c in r.get("clusters", []) if c["hits"] >= p.min_hits]
        if not r.get("flag") or not big or r["ring"] not in rps:
            continue
        ring, k = r["ring"], r["frame"]
        if k in protected_frames(rps[ring]):
            skipped.append({"ring": ring, "frame": k, "why": "human mask prompt (lasso/cut)"})
            continue
        if (ring, k) in skip:
            skipped.append({"ring": ring, "frame": k, "why": "rejected or rolled back before"})
            continue
        size = sizes[ring]
        pos: list = []
        for c in big:
            pos += spread(np.array(c["points"], float), p.max_clicks).tolist()
        rim = (band or {}).get(ring)
        if rim is not None:
            h, w = rim.shape
            near = [pt for pt in pos if rim[min(int(pt[1]), h - 1), min(int(pt[0]), w - 1)]]
            if near:
                pos = [pt for pt in pos if pt not in near]
                review.append(
                    {
                        "ring": ring,
                        "frame": k,
                        "kind": "clicks near turntable",
                        "clicks_not_placed": [[int(x), int(y)] for x, y in near],
                        "clicks_placed": len(pos),
                        "clusters": [c["hits"] for c in big],
                    }
                )
        if not pos:
            continue
        final = final_of(ring, k)
        neg = []
        for x, y in P.to_px(rps[ring].anchors[0].neg, size):
            xi, yi = int(x), int(y)
            if 0 <= yi < final.shape[0] and 0 <= xi < final.shape[1] and not final[yi, xi]:
                if min(np.hypot(x - a, y - b) for a, b in pos) > p.neg_min_dist_px:
                    neg.append([x, y])
        # clicks at pixel centres
        pos_px = [[x + 0.5, y + 0.5] for x, y in pos]
        out.setdefault(ring, []).append(
            P.Correction(
                frame=k,
                pos=P.to_frac(pos_px, size),
                neg=P.to_frac(neg, size),
                source=f"auto:{rnd}",
                note=f"audit clusters {[c['hits'] for c in big]} hits",
            )
        )
    return out, skipped, review


def rim_band(
    turntable: list[float] | None, shape: tuple[int, int], scale: float, p
) -> np.ndarray | None:
    """The turntable's rim band at ML size from a mask summary's fit (cx, cy, a, b, t, roll°);
    `scale` = ML px per proxy px."""
    from scipy import ndimage

    from turntable2mesh.qa.turntable import Turntable

    if not turntable:
        return None
    cx, cy, a, b, t, roll = turntable
    reg = Turntable(cx, cy, a, b, t, float(np.radians(roll))).region(shape)
    inside = max(1, round(p.rim_inside_px * scale))
    outside = max(1, round(p.rim_outside_px * scale))
    return ndimage.binary_dilation(reg, iterations=outside) & ~ndimage.binary_erosion(
        reg, iterations=inside
    )


# --- snapshots -------------------------------------------------------------------------


def _snap_dir(project: Project, name: str) -> Path:
    return project.root / "70_autofix" / name


def _copy(src: Path, dst: Path) -> None:
    """Copy with mtimes (the stage manifests record them), symlinks kept as links."""
    if not src.exists():
        return
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copy2)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _parts(project: Project) -> list[tuple[Path, str]]:
    """(path, name in the snapshot). Copies, not hard links: a stage that rewrote a file in
    place would change the snapshot too."""
    rep = project.reports_dir
    return [
        (project.prompts_dir, "prompts"),
        (project.masks_dir, "20_masks"),
        (project.colmap_dir, "40_colmap"),
        (project.manifests_dir, "manifests"),
        (rep / "gate.json", "gate.json"),
        (rep / "masks", "reports_masks"),
        (audit.report_dir(project), "reports_audit"),
    ]


def snapshot(project: Project, name: str) -> Path:
    d = _snap_dir(project, name)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for src, n in _parts(project):
        _copy(src, d / n)
    return d


def restore(project: Project, name: str) -> None:
    d = _snap_dir(project, name)
    for dst, n in _parts(project):
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        _copy(d / n, dst)
    log.info("autofix: restored snapshot %s", name)


# --- the loop --------------------------------------------------------------------------

# gate checks that masks can't change: a failure of any of them skips autofix
MASKS_CANT_FIX = {
    "one_model": "one model (the solve split)",
    "registered_ok": "registration (too few frames well registered)",
    "circularity_ok": "ring circularity (the camera path)",
    "turn_ok": "turn coverage (a ring folded or out of order)",
}


def masks_cant_fix(v: dict) -> list[str]:
    """The failed gate checks (validate summary) that re-masking can't change."""
    gate = v.get("gate") or {}
    if gate.get("pass", True):
        return []
    return [k for k in MASKS_CANT_FIX if gate.get(k) is False]


def skip_text(why: list[str], v: dict) -> str:
    rings = (v.get("bad_rings") or [] if "circularity_ok" in why else []) + (
        v.get("turn_failed") or [] if "turn_ok" in why else []
    )
    bad = f" ({', '.join(dict.fromkeys(rings))})" if rings else ""
    return (f"skipped: the gate failed on {', '.join(MASKS_CANT_FIX[k] for k in why)}{bad}, "
            "which masks can't change; re-masking and re-solving would end the same way. "
            "The gate failure is the owner's to resolve (50_reports/gate.json)")  # fmt: skip


GATE_CHECKS = {**MASKS_CANT_FIX, "reproj_ok": "reprojection error"}


def _failed(gate: dict) -> list[str]:
    return [k for k in GATE_CHECKS if gate.get(k) is False]


def as_of_now(
    summary: dict, warnings: list[str], gate_now: dict | None
) -> tuple[dict, list[str]] | None:
    """A cached autofix summary that stopped on a failed gate, when the gate has changed since
    without autofix (validate re-judged it, e.g. a ring marked turn = "part"): the summary and
    warnings saying what is true now, the old stop kept as `stop_then`. None when nothing
    changed."""
    stop = summary.get("stop_then") or summary.get("stop") or ""
    then = ((summary.get("final") or {}).get("gate") or {}).get("gate") or {}
    if "failed the gate" not in stop or not gate_now or not then:
        return None
    was, now = _failed(then), _failed(gate_now)
    if not gate_now.get("pass", False) and now == was:  # failing the same way: the stop is true
        if "stop_then" not in summary:
            return None
        old = {k: v for k, v in summary.items() if k not in ("stop_then", "gate_now")}
        keep = [w for w in warnings if not w.startswith("autofix: not run since")]
        return {**old, "stop": stop}, [*keep, f"autofix: {stop}; pre-correction masks restored"]
    on = ", ".join(GATE_CHECKS[k] for k in was) or "the gate"
    state = ("the gate passes now" if gate_now.get("pass")
             else f"the gate now fails on {', '.join(GATE_CHECKS[k] for k in now)}")  # fmt: skip
    text = (
        f"not run since it stopped ({stop}, on {on}; its masks were restored); "
        f"{state}, without autofix"
    )
    keep = [w for w in warnings if "failed the gate" not in w and "not run since" not in w]
    return {**summary, "stop": text, "stop_then": stop, "gate_now": gate_now}, [
        *keep,
        f"autofix: {text}",
    ]


_clock = time.monotonic  # autofix's clock (replaced by the time-limit tests and simulation)


class Budget:
    """The time limit: the elapsed time and the expected cost of the next step, from the last
    measured durations (the manifests before round 1, autofix's own steps after)."""

    def __init__(self, project: Project, limit_min: float, rings: list[str]):
        self.limit_s = max(0.0, limit_min) * 60
        self.t0 = _clock()
        m = load_manifest(project, solve.NAME)
        self.solve_s = m.duration_s if m else 0.0
        a = load_manifest(project, audit.NAME)
        self.audit_s = a.duration_s if a else 0.0
        self.mask_s: dict[str, float] = {}
        for r in rings:
            mm = load_manifest(project, mask.NAME, r)
            self.mask_s[r] = mm.duration_s if mm else 0.0

    def elapsed(self) -> float:
        return _clock() - self.t0

    def cost(self, rings: list[str], remask: bool = True) -> dict[str, float]:
        parts = {"solve_s": self.solve_s, "audit_s": self.audit_s}
        if remask:
            parts["mask_s"] = sum(self.mask_s.get(r, 0.0) for r in rings)
        return parts

    def over(self, parts: dict[str, float]) -> bool:
        return self.limit_s > 0 and self.elapsed() + sum(parts.values()) > self.limit_s

    def stop_text(self, what: str, parts: dict[str, float]) -> str:
        bits = [f"re-mask {fmt_duration(parts['mask_s'])}" if parts.get("mask_s") else "",
                f"re-solve {fmt_duration(parts['solve_s'])}",
                f"audit {fmt_duration(parts['audit_s'])}"]  # fmt: skip
        end = self.elapsed() + sum(parts.values())
        return (
            f"time limit ({fmt_duration(self.limit_s)}): {what} would take about "
            f"{fmt_duration(sum(parts.values()))} ({', '.join(b for b in bits if b)}, from the "
            f"last measured runs) and end at {fmt_duration(end)} of autofix, after "
            f"{fmt_duration(self.elapsed())} spent"
        )

    def record(self) -> dict[str, float]:
        return {"limit_s": self.limit_s, "elapsed_s": round(self.elapsed(), 1)}


@dataclass
class Steps:
    """The stages the loop drives (replaceable in tests)."""

    mask: Callable[[Project, list[str]], None]
    solve: Callable[[Project], None]
    validate: Callable[[Project], dict]  # -> validate summary (gate, ...)
    audit: Callable[[Project], dict]  # -> audit result {stats, frames}


def default_steps(gpu: int) -> Steps:
    def run_mask(project: Project, rings: list[str]) -> None:
        mask.run(project, gpu, rings=rings)

    def run_audit(project: Project) -> dict:
        audit.run(project)
        return audit.load(project) or {"frames": []}

    return Steps(
        mask=run_mask,
        solve=lambda project: solve.run(project) and None,
        validate=lambda project: validate.run(project).summary,
        audit=run_audit,
    )


@dataclass
class _State:
    rounds: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    rollbacks: list[dict] = field(default_factory=list)
    placed: list[dict] = field(default_factory=list)  # every correction made, as placed
    skipped: list[dict] = field(default_factory=list)
    ignored_flags: list[dict] = field(default_factory=list)
    review: list[dict] = field(default_factory=list)
    band: dict[str, np.ndarray | None] = field(default_factory=dict)
    no_retry: set[tuple[str, int]] = field(default_factory=set)
    tiles: dict[str, list[Image.Image]] = field(default_factory=dict)
    times: dict[str, float] = field(default_factory=dict)


def _mask_qa(project: Project, ring: str) -> dict:
    m = load_manifest(project, mask.NAME, ring)
    s = m.summary if m else {}
    return {
        "a": set(s.get("flag_a", [])),
        "b": {int(str(x).split(":")[0]) for x in s.get("flag_b", [])},
        "w": set(s.get("flag_w", [])),
        "a_available": bool(s.get("turntable_ok", True)),
    }


def _finals(project: Project, ring: str) -> list[np.ndarray]:
    return [_final(project, ring, k) for k in range(len(_ring_frames(project)[ring]))]


def _flagged(res: dict) -> dict[tuple[str, int], int]:
    return {(r["ring"], r["frame"]): r["red_hits"] for r in res.get("frames", []) if r["flag"]}


def _hits(res: dict) -> dict[tuple[str, int], int]:
    return {
        (r["ring"], r["frame"]): r["red_hits"]
        for r in res.get("frames", [])
        if not r["pose_unreliable"]
    }


def _by_ring(keys) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for ring, k in sorted(keys):
        out.setdefault(ring, []).append(k)
    return out


def _final(project: Project, ring: str, frame: int, root: Path | None = None) -> np.ndarray:
    stem = _ring_frames(project)[ring][frame]
    base = (root / "20_masks" / ring) if root else mask.ring_dir(project, ring)
    return np.asarray(Image.open(base / "final" / f"{stem}.png")) > 127


_RF: dict[Path, dict[str, list[str]]] = {}


def _ring_frames(project: Project) -> dict[str, list[str]]:
    if project.root not in _RF:
        _RF[project.root] = {r.id: list(r.frames) for r in load_grouping(project).rings}
    return _RF[project.root]


def _tile(
    project: Project,
    ring: str,
    frame: int,
    final: np.ndarray,
    text: str,
    clicks=None,
    hits: list | None = None,
    zoom: tuple[int, int, int, int] | None = None,
):
    """Three-colour overlay at 800 px, with audit hits (yellow) and clicks; `zoom` crops to
    a box (ML px) first, for the full-resolution look at the flagged region."""
    from PIL import ImageDraw

    from turntable2mesh.stages import backdrop

    fi = mask.frame_index(project)
    stem = _ring_frames(project)[ring][frame]
    rgb = np.asarray(Image.open(project.root / fi[stem].ml).convert("RGB"))
    fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{stem}.png"), np.float32) / 255
    pos, neg = clicks or ((), ())
    im = overlay.overlay(rgb, fg, final, pos=pos, neg=neg)
    d = ImageDraw.Draw(im)
    for x, y in hits or []:
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 255, 0))
    if zoom is not None:
        im = im.crop(zoom)
        im = im.resize((800, max(1, round(800 * im.height / im.width))), Image.NEAREST)
    else:
        im.thumbnail((800, 800))
    return overlay.label(im, text, size=18)


def _zoom_box(clusters: list[dict], size: tuple[int, int], pad: int = 40):
    if not clusters:
        return None
    x0 = min(c["bbox"][0] for c in clusters) - pad
    y0 = min(c["bbox"][1] for c in clusters) - pad
    x1 = max(c["bbox"][2] for c in clusters) + pad
    y1 = max(c["bbox"][3] for c in clusters) + pad
    w = max(x1 - x0, y1 - y0, 160) * 1.5  # 3:2 box at least 240 x 160 px
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = w, w / 1.5
    bx0 = int(min(max(cx - bw / 2, 0), size[0] - bw))
    by0 = int(min(max(cy - bh / 2, 0), size[1] - bh))
    return (max(bx0, 0), max(by0, 0), min(int(bx0 + bw), size[0]), min(int(by0 + bh), size[1]))


def _set_auto(project: Project, ring: str, keep: Callable[[P.Correction], bool], add=()) -> None:
    rp = P.load(project, ring)
    rp.corrections = [c for c in rp.corrections if keep(c)] + list(add)
    P.save(project, rp)


def _window(project: Project) -> int | None:
    return mask.params_for(project).window_frames


def _covers(frame: int, corrected: int, n: int, window: int | None) -> bool:
    return window is None or ring_distance(frame, corrected, n) <= window


def candidates_dir(project: Project) -> Path:
    return project.reports_dir / "autofix" / "candidates"


def _store_candidate(project, ring, frame, cand, gain, rnd, st: _State) -> None:
    """2b: keep the rejected correction's mask for this frame, for one-click review."""
    if any(r["ring"] == ring and r["frame"] == frame and r.get("candidate") for r in st.review):
        return  # the first candidate for a frame is the one that was rolled back
    stem = _ring_frames(project)[ring][frame]
    path = candidates_dir(project) / ring / f"{stem}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cand.astype(np.uint8) * 255).save(path)
    st.review.append(
        {
            "ring": ring,
            "frame": frame,
            "stem": stem,
            "kind": "possible turntable",
            "round": rnd,
            "rim_gain_px": gain,
            "candidate": project.rel(path),
            "corrections": None,  # the rejected corrections that covered it (filled in below)
            "status": "pending",
        }
    )
    log.info("autofix: %s f%d gained %d px in the turntable rim: needs review", ring, frame, gain)


def _remask_with_guard(
    project: Project, steps: Steps, rings: list[str], rnd: int, p: AutofixParams, st: _State
) -> None:
    """Re-mask `rings`; reject this round's corrections that make (a)/(b) newly flag a frame
    in their window, and re-mask without them."""
    before = {r: _mask_qa(project, r) for r in rings}
    before_masks = {r: _finals(project, r) for r in rings}
    todo = list(rings)
    window = _window(project)
    for _ in range(p.max_reject_passes):
        t = _clock()
        steps.mask(project, todo)
        st.times["mask_s"] = st.times.get("mask_s", 0) + _clock() - t
        again = []
        for ring in todo:
            after = _mask_qa(project, ring)
            raw = {k: sorted(after[k] - before[ring][k]) for k in ("a", "b")}
            # A new flag counts against a correction only on a frame whose own mask changed
            # (a dip next to corrected neighbours is theirs, not its), and for (a) only when
            # the turntable fit was usable before and after (a refit makes every flag "new").
            masks_now = _finals(project, ring)
            changed = {
                k
                for k, (m0, m1) in enumerate(zip(before_masks[ring], masks_now, strict=True))
                if int((m0 ^ m1).sum()) > p.min_change_px
            }
            a_ok = before[ring]["a_available"] and after["a_available"]
            new = {
                "a": [f for f in raw["a"] if f in changed] if a_ok else [],
                "b": [f for f in raw["b"] if f in changed],
                "rim": [],
            }
            rim = st.band.get(ring)
            if rim is not None:  # 2b: kept pixels gained in the turntable rim band
                for f in sorted(changed):
                    gain = int((masks_now[f] & ~before_masks[ring][f] & rim).sum())
                    if gain > p.rim_gain_px:
                        new["rim"].append(f)
                        _store_candidate(project, ring, f, masks_now[f], gain, rnd, st)
            ignored = {k: sorted(set(raw[k]) - set(new[k])) for k in raw}  # (a), (b) only
            if any(ignored.values()):
                st.ignored_flags.append(
                    {
                        "round": rnd,
                        "ring": ring,
                        "ignored": ignored,
                        "why": "frame unchanged" + ("" if a_ok else "; (a) refit / unavailable"),
                    }
                )
            bad = set(new["a"]) | set(new["b"]) | set(new["rim"])
            if not bad:
                continue
            n = len(_ring_frames(project)[ring])
            rp = P.load(project, ring)
            mine = [c for c in rp.corrections if c.source == f"auto:{rnd}"]
            # per newly flagged frame, blame the nearest correction(s) covering it; the next pass
            # re-masks without them and blames the next one if the flag stays
            drop = []
            for f in sorted(bad):
                cov = [c for c in mine if _covers(f, c.frame, n, window)]
                if cov:
                    dmin = min(ring_distance(f, c.frame, n) for c in cov)
                    drop += [c for c in cov if ring_distance(f, c.frame, n) == dmin]
            drop = list({c.frame: c for c in drop}.values())
            if not drop:
                continue
            # a candidate was made with every correction this pass drops that covers its
            # frame; accepting it restores all of them
            for r in st.review:
                if (
                    r["ring"] == ring
                    and r.get("kind") == "possible turntable"
                    and r.get("corrections") is None
                    and r["frame"] in bad
                ):
                    cov = [c for c in drop if _covers(r["frame"], c.frame, n, window)]
                    r["corrections"] = [c.model_dump(mode="json") for c in cov] or None
            for c in drop:
                why = {k: [f for f in v if _covers(f, c.frame, n, window)] for k, v in new.items()}
                st.rejected.append({"round": rnd, "ring": ring, "frame": c.frame, "new_flags": why})
                st.no_retry.add((ring, c.frame))
                log.info("autofix: rejected %s f%d: new QA flags %s", ring, c.frame, why)
            for f in sorted(bad):
                st.tiles.setdefault("rejected", []).append(
                    _tile(
                        project,
                        ring,
                        f,
                        _final(project, ring, f),
                        f"round {rnd} {ring} f{f}: new flag (a){new['a']} (b){new['b']}"
                        f" rim{new['rim']}",
                    )
                )
            dropped = {c.frame for c in drop}
            _set_auto(
                project,
                ring,
                lambda c, d=dropped: not (c.source == f"auto:{rnd}" and c.frame in d),
            )
            again.append(ring)
        if not again:
            return
        todo = again
    # The guard didn't settle (each rejection can make another frame gain). Every
    # remaining correction of this round in these rings is dropped, and the rings are
    # re-masked once more, so the masks always match the prompts files.
    log.warning("autofix: guard didn't settle on %s: dropping round %d's corrections", todo, rnd)
    for ring in todo:
        rp = P.load(project, ring)
        for c in [c for c in rp.corrections if c.source == f"auto:{rnd}"]:
            st.rejected.append(
                {"round": rnd, "ring": ring, "frame": c.frame, "new_flags": "guard didn't settle"}
            )
            st.no_retry.add((ring, c.frame))
        _set_auto(project, ring, lambda c: c.source != f"auto:{rnd}")
    t = _clock()
    steps.mask(project, todo)
    st.times["mask_s"] = st.times.get("mask_s", 0) + _clock() - t


def _solve_and_check(project: Project, steps: Steps, st: _State,
                     budget: Budget | None = None) -> tuple[dict, dict]:  # fmt: skip
    t = _clock()
    steps.solve(project)
    dt = _clock() - t
    st.times["solve_s"] = st.times.get("solve_s", 0) + dt
    t = _clock()
    v = steps.validate(project)
    audited = (v.get("gate") or {}).get("pass")
    res = steps.audit(project) if audited else {}
    da = _clock() - t
    st.times["audit_s"] = st.times.get("audit_s", 0) + da
    if budget is not None:
        budget.solve_s = dt
        if audited:
            budget.audit_s = da
    return v, res


def loop(project: Project, steps: Steps, p: AutofixParams, v0: dict, a0: dict,
         guard: dict | None = None) -> dict:  # fmt: skip
    """The autofix rounds on a solved project. Returns the report (also written to disk).
    `guard` tracks {"safe": last consistent snapshot, "dirty": project changed since}: the
    caller restores "safe" when the loop is interrupted while dirty."""
    st = _State()
    guard = guard if guard is not None else {}
    rings = _ring_frames(project)
    sizes = {
        r: Image.open(project.root / mask.frame_index(project)[fr[0]].ml).size
        for r, fr in rings.items()
    }
    for r, fr in rings.items():
        m = load_manifest(project, mask.NAME, r)
        tt = (m.summary if m else {}).get("turntable")
        if tt is None:
            st.band[r] = None
            continue
        fi0 = mask.frame_index(project)[fr[0]]
        shape = (sizes[r][1], sizes[r][0])
        st.band[r] = rim_band(tt, shape, sizes[r][0] / fi0.proxy_size[0], p)
    cur_v, cur_a = v0, a0
    budget = Budget(project, p.time_limit_minutes, list(rings))
    timed_out = False
    st.rounds.append(
        {
            "round": 0,
            "flagged": _by_ring(_flagged(a0)),
            "n_flagged": len(_flagged(a0)),
            "gate": _gate_numbers(v0),
        }
    )
    snapshot(project, "round0")
    guard |= {"safe": "round0", "dirty": False}
    pending_worse: list[tuple[str, int, int]] = []  # (ring, frame, round) to roll back
    stop = ""
    rnd = 0
    for rnd in range(1, p.rounds + 1):
        rps = {r: P.load(project, r) for r in rings}
        rps = {r: rp for r, rp in rps.items() if rp is not None}
        worse_keys = {(r, k) for r, k, _ in pending_worse}
        corr, skipped, review = corrections_from_audit(
            cur_a.get("frames", []),
            rps,
            sizes,
            lambda ring, k: _final(project, ring, k),
            rnd,
            p,
            skip=st.no_retry | worse_keys,
            band=st.band,
        )
        st.skipped += [s | {"round": rnd} for s in skipped]
        st.review += [r | {"round": rnd, "status": "pending"} for r in review]
        if not corr and not pending_worse:
            stop = "nothing to correct"
            break
        nxt = sorted(set(corr) | {r for r, _, _ in pending_worse})
        cost = budget.cost(nxt)
        if budget.over(cost):  # nothing changed yet this round: the last kept round stands
            stop = budget.stop_text(f"round {rnd}", cost) + "; not started"
            st.review = [x for x in st.review if x.get("round") != rnd]
            st.skipped = [x for x in st.skipped if x.get("round") != rnd]
            timed_out = True
            break
        if rnd > 1:
            snapshot(project, f"round{rnd - 1}")
            guard["safe"] = f"round{rnd - 1}"
        guard["dirty"] = True
        touched = set(corr)
        for ring, k, r0 in pending_worse:
            _set_auto(
                project, ring, lambda c, k=k, r0=r0: not (c.frame == k and c.source == f"auto:{r0}")
            )
            st.rollbacks.append({"round": rnd, "ring": ring, "frame": k, "correction_round": r0})
            st.no_retry.add((ring, k))
            touched.add(ring)
        undone_pending, pending_worse = pending_worse, []
        from turntable2mesh.core import ring_frames

        for ring, cs in corr.items():
            _set_auto(project, ring, lambda c: True, cs)
            frames = ring_frames.ring(project, ring) or []
            # each logged correction names its photo, so restoring it can't land on another one
            st.placed += [{"ring": ring, "round": rnd} | c.model_dump(mode="json")
                          | ({"stem": frames[c.frame]} if 0 <= c.frame < len(frames) else {})
                          for c in cs]  # fmt: skip
        log.info(
            "autofix round %d: %d corrections on %s",
            rnd,
            sum(len(v) for v in corr.values()),
            {r: len(v) for r, v in corr.items()},
        )
        m0 = st.times.get("mask_s", 0.0)
        _remask_with_guard(project, steps, sorted(touched), rnd, p, st)
        per_ring = (st.times.get("mask_s", 0.0) - m0) / max(1, len(touched))
        budget.mask_s |= {r: per_ring for r in touched}
        cost = budget.cost([], remask=False)
        if budget.over(cost):  # re-masked, but the re-solve wouldn't end in time: undo the round
            st.rounds.append({"round": rnd, "outcome": "re-masked, then stopped before the "
                              "re-solve (time limit): round undone"})  # fmt: skip
            restore(project, f"round{rnd - 1}")
            guard["dirty"] = False
            st.rollbacks = [x for x in st.rollbacks if x["round"] != rnd]
            st.review = [x for x in st.review if x.get("round") != rnd]
            pending_worse = undone_pending
            stop = budget.stop_text(f"round {rnd}'s re-solve", cost) + "; round undone"
            timed_out = True
            break
        kept = {
            (r, c.frame)
            for r in touched
            for c in P.load(project, r).corrections
            if c.source == f"auto:{rnd}"
        }
        v, a = _solve_and_check(project, steps, st, budget)
        gate_ok = (v.get("gate") or {}).get("pass")
        row = {
            "round": rnd,
            "corrections": _by_ring(kept),
            "rejected": [x for x in st.rejected if x["round"] == rnd],
            "rolled_back": [x for x in st.rollbacks if x["round"] == rnd],
            "window_flags": {r: sorted(_mask_qa(project, r)["w"]) for r in sorted(touched)},
            "gate": _gate_numbers(v),
        }
        if not gate_ok:
            row["outcome"] = "gate failed: restored the pre-correction masks and solve"
            st.rounds.append(row)
            restore(project, "round0")
            guard["dirty"] = False
            st.review = []  # every round's masks are gone: nothing of theirs to review
            cur_v, cur_a = v0, a0
            stop = f"round {rnd} failed the gate"
            break
        n_before, n_after = len(_flagged(cur_a)), len(_flagged(a))
        row |= {"flagged": _by_ring(_flagged(a)), "n_flagged": n_after}
        before_hits, after_hits = _hits(cur_a), _hits(a)
        worse = sorted(
            (r, k) for r, k in kept if after_hits.get((r, k), 0) > before_hits.get((r, k), 0)
        )
        row["worse"] = _by_ring(worse)
        st.tiles[f"round{rnd}"] = _before_after(project, f"round{rnd - 1}", kept, cur_a, a, rnd)
        # undo a round that raised the count, or added corrections that didn't lower it; a
        # rollback-only round that leaves the count level is kept (it undid a worse frame)
        if n_after > n_before or (n_after == n_before and kept):
            row["outcome"] = f"no improvement ({n_before} -> {n_after}): round undone"
            st.rounds.append(row)
            restore(project, f"round{rnd - 1}")
            guard["dirty"] = False
            st.rollbacks = [x for x in st.rollbacks if x["round"] != rnd]
            st.review = [x for x in st.review if x.get("round") != rnd]  # undone with it
            pending_worse = undone_pending  # still to roll back, in the final pass
            stop = f"round {rnd} didn't reduce the flagged frames"
            break
        row["outcome"] = f"kept ({n_before} -> {n_after} flagged)"
        guard["dirty"] = False  # masks, solve and manifests agree again
        st.rounds.append(row)
        cur_v, cur_a = v, a
        pending_worse = [(r, k, rnd) for r, k in worse]
        if n_after == n_before:
            stop = "no progress (rollbacks only)"
            break
    else:
        stop = f"round limit ({p.rounds})"
    not_rolled_back: list[dict] = []
    if pending_worse:
        cost = budget.cost(sorted({r for r, _, _ in pending_worse}))
        if budget.over(cost):  # leave the worse frames as they are and say so
            not_rolled_back = [{"ring": r, "frame": k, "correction_round": r0}
                               for r, k, r0 in pending_worse]  # fmt: skip
            text = (
                budget.stop_text("the final rollback pass", cost)
                + "; skipped, "
                + (f"{len(pending_worse)} worse frame(s) keep their correction")
            )
            stop = f"{stop}; {text}" if stop else text
            timed_out = True
            pending_worse = []
    if pending_worse:  # final rollback pass for the last round's worse frames
        snapshot(project, "before_final_rollback")
        guard |= {"safe": "before_final_rollback", "dirty": True}
        touched = set()
        for ring, k, r0 in pending_worse:
            _set_auto(
                project, ring, lambda c, k=k, r0=r0: not (c.frame == k and c.source == f"auto:{r0}")
            )
            st.rollbacks.append(
                {"round": "final", "ring": ring, "frame": k, "correction_round": r0}
            )
            touched.add(ring)
        _remask_with_guard(project, steps, sorted(touched), -1, p, st)
        v, a = _solve_and_check(project, steps, st, budget)
        row = {
            "round": "final rollback",
            "rolled_back": _by_ring((r, k) for r, k, _ in pending_worse),
            "gate": _gate_numbers(v),
        }
        if not (v.get("gate") or {}).get("pass"):
            row["outcome"] = "gate failed: restored the state before this pass"
            restore(project, "before_final_rollback")
        else:
            row |= {"flagged": _by_ring(_flagged(a)), "n_flagged": len(_flagged(a))}
            row["outcome"] = "kept"
            cur_v, cur_a = v, a
        guard["dirty"] = False
        st.rounds.append(row)
    return {
        "stop": stop,
        "rounds": st.rounds,
        "rejected": st.rejected,
        "rollbacks": st.rollbacks,
        "skipped": st.skipped,
        "ignored_flags": st.ignored_flags,
        "review": st.review,
        "corrections_log": corrections_log(
            st.placed,
            st.rounds,
            st.rejected,
            st.rollbacks,
            {r: P.load(project, r) for r in {e["ring"] for e in st.placed}},
        ),
        "rim_guard_rings": sorted(r for r, b in st.band.items() if b is not None),
        "final": {
            "n_flagged": len(_flagged(cur_a)),
            "flagged": _by_ring(_flagged(cur_a)),
            "gate": _gate_numbers(cur_v),
        },
        "times_s": {k: round(v, 1) for k, v in st.times.items()},
        "time_limit": budget.record() | {"stopped": timed_out},
        **({"not_rolled_back": not_rolled_back} if not_rolled_back else {}),
        "_tiles": st.tiles,
    }


QUARTERS = ("top", "upper middle", "lower middle", "bottom")


def systematic_pattern(audit_res: dict, final: Callable[[str, int], np.ndarray],
                       p: AutofixParams) -> dict[str, Any]:  # fmt: skip
    """Whether the audit's flags are one systematic pattern. For each flagged frame, each hit's
    height in the frame's final-mask bounding box (0 top, 1 bottom) in quarters; the frame's
    dominant quarter holds most of its hits. `final(ring, frame)` -> the final mask (bool)."""
    from scipy import ndimage

    rows = [r for r in audit_res.get("frames", []) if not r.get("pose_unreliable")]
    flagged = [r for r in rows if r.get("flag")]
    out: dict[str, Any] = {"audited": len(rows), "flagged": len(flagged), "trigger": False}
    if not rows or not flagged:
        return out | {"note": "no flagged frames"}
    dom: dict[tuple[str, int], int] = {}
    dists: list[np.ndarray] = []
    for r in flagged:
        pts = np.array([q for c in r.get("clusters", []) for q in c.get("points", [])])
        if len(pts) == 0:
            continue
        m = final(r["ring"], r["frame"])
        ys = np.nonzero(m.any(1))[0]
        if len(ys) == 0:
            continue
        y0, y1 = ys.min(), ys.max()
        hgt = np.clip((pts[:, 1] - y0) / max(y1 - y0, 1), 0, 1)
        q = np.minimum((hgt * 4).astype(int), 3)
        dom[(r["ring"], r["frame"])] = int(np.bincount(q, minlength=4).argmax())
        xi = np.clip(pts[:, 0], 0, m.shape[1] - 1).astype(int)
        yi = np.clip(pts[:, 1], 0, m.shape[0] - 1).astype(int)
        dists.append(ndimage.distance_transform_edt(~m)[yi, xi])
    if not dom:
        return out | {"note": "flagged frames have no hit points"}
    counts = np.bincount(list(dom.values()), minlength=4)
    quarter = int(counts.argmax())
    share = counts[quarter] / len(dom)
    rings: dict[str, list[int]] = {}
    for (ring, _), d in dom.items():
        rings.setdefault(ring, []).append(d)
    holding = sorted(g for g, ds in rings.items()
                     if np.mean(np.array(ds) == quarter) >= p.pattern_min_share)  # fmt: skip
    med = float(np.median(np.concatenate(dists)))
    rate = len(flagged) / len(rows)
    tests = {
        "flagged_share": (round(rate, 3), rate >= p.pattern_min_flagged),
        "quarter_share": (round(float(share), 3), share >= p.pattern_min_share),
        "rings_share": (round(len(holding) / len(rings), 3),
                        len(holding) / len(rings) >= p.pattern_min_rings),
        "median_dist_px": (round(med, 1), med < p.pattern_max_dist_px),
    }  # fmt: skip
    trig = all(ok for _, ok in tests.values())
    words = (
        f"hits in the {QUARTERS[quarter]} quarter of the object on {share:.0%} of "
        f"{len(dom)} flagged frames ({rate:.0%} of {len(rows)} frames flagged), "
        f"{len(holding)} of {len(rings)} rings, median {med:.0f} px from the mask"
    )
    return out | {
        "trigger": trig,
        "quarter": QUARTERS[quarter],
        "quarter_counts": counts.tolist(),
        "rings": sorted(rings),
        "rings_holding": holding,
        "tests": {k: {"value": v, "pass": ok} for k, (v, ok) in tests.items()},
        "note": words,
        "frames": sorted([f"{g}:{k}" for (g, k), d in dom.items() if d == quarter]),
    }


PATTERN_ADVICE = (
    "Autofix places clicks frame by frame and can't fix a pattern every frame shares; each "
    "round would cost a re-mask and a full re-solve. Fix it ring by ring instead: an anchor "
    "edit on each ring's anchors (SAM 2 carries it round the ring), or a rule for the pattern "
    "(the round-base rule covers a black base on a black turntable). Then run again. To run "
    "the rounds anyway: [params.autofix] stop_on_pattern = false."
)


def _pattern_stop(project: Project, a0: dict, v0: dict, pat: dict) -> dict:
    """The report when autofix stops on a systematic pattern: no clicks, masks unchanged."""
    import random

    keys = set(pat.get("frames", []))
    rows = [r for r in a0.get("frames", []) if f"{r['ring']}:{r['frame']}" in keys]
    pick = random.Random(0).sample(rows, min(6, len(rows)))
    tiles = [audit.frame_tile(project, r) for r in sorted(pick, key=lambda r: r["stem"])]
    return {
        "stop": f"systematic pattern: {pat['note']}",
        "pattern": pat,
        "advice": PATTERN_ADVICE,
        "rounds": [
            {
                "round": 0,
                "flagged": _by_ring(_flagged(a0)),
                "n_flagged": len(_flagged(a0)),
                "gate": _gate_numbers(v0),
            }
        ],  # fmt: skip
        "_tiles": {"pattern": tiles},
    }


def _gate_numbers(v: dict) -> dict:
    keys = ("gate", "registered", "well_registered", "well_registered_pct", "mean_reproj_px")
    return {k: v.get(k) for k in keys}


def _before_after(project, snap: str, kept, a_before: dict, a_after: dict, rnd: int) -> list:
    """Before | after tiles for every corrected frame (audit hits before, clicks after)."""
    root = _snap_dir(project, snap)
    rows_b = {(r["ring"], r["frame"]): r for r in a_before.get("frames", [])}
    rows_a = {(r["ring"], r["frame"]): r for r in a_after.get("frames", [])}
    tiles = []
    for ring, k in sorted(kept):
        rp = P.load(project, ring)
        c = next((c for c in rp.corrections if c.frame == k and c.source == f"auto:{rnd}"), None)
        size = Image.open(
            project.root / mask.frame_index(project)[_ring_frames(project)[ring][k]].ml
        ).size
        clicks = (P.to_px(c.pos, size), P.to_px(c.neg, size)) if c else None
        hb = rows_b.get((ring, k), {}).get("red_hits", "-")
        ha = rows_a.get((ring, k), {}).get("red_hits", "-")
        cl_b = rows_b.get((ring, k), {}).get("clusters", [])
        cl_a = rows_a.get((ring, k), {}).get("clusters", [])
        hits_b = [pt for c in cl_b for pt in c["points"]]
        hits_a = [pt for c in cl_a for pt in c["points"]]
        fin_b, fin_a = _final(project, ring, k, root), _final(project, ring, k)
        tiles += [
            _tile(project, ring, k, fin_b, f"{ring} f{k} before: {hb} hits", hits=hits_b),
            _tile(project, ring, k, fin_a, f"after round {rnd}: {ha} hits", clicks, hits_a),
        ]
        box = _zoom_box(cl_b, size)
        if box is not None:
            tiles += [
                _tile(project, ring, k, fin_b, f"{ring} f{k} before (zoom)", hits=hits_b, zoom=box),
                _tile(project, ring, k, fin_a, "after (zoom)", clicks, hits_a, zoom=box),
            ]
    return tiles


# --- stage -----------------------------------------------------------------------------


def report_dir(project: Project) -> Path:
    return project.reports_dir / "autofix"


def cache_spec(project: Project, params: AutofixParams) -> CacheSpec:
    g = load_grouping(project)
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        inputs={
            "solve": upstream_digest(project, solve.NAME),
            "masks": digest_set(
                {r.id: upstream_digest(project, mask.NAME, r.id) for r in g.rings if r.solve}
            ),
        },
        tools={},
    )


def run(
    project: Project,
    gpu: int,
    params: AutofixParams | None = None,
    force: bool = False,
    steps: Steps | None = None,
) -> StageResult:
    params = params or params_for(project)
    spec = cache_spec(project, params)
    if not force and not needs_run(project, spec):
        m = load_manifest(project, NAME)
        log.info("autofix: up to date, skipped")
        vm = load_manifest(project, validate.NAME)
        now = as_of_now(m.summary, m.warnings, (vm.summary.get("gate") if vm else None))
        if now is not None and now[0] != m.summary:
            m = m.model_copy(update={"summary": now[0], "warnings": now[1]})
            atomic_write_json(manifest_path(project, NAME), m.model_dump(mode="json"))
            log.info("autofix: %s", now[0]["stop"])
        return StageResult(
            stage=NAME,
            status="cached",
            key=spec.key,
            output_digest=m.output_digest,
            warnings=m.warnings,
            summary=m.summary,
        )
    from turntable2mesh.core.sources import has_added_photos

    if has_added_photos(project):
        # photos added: the earlier rings are held in the model; a round
        # that re-masked one would change frames the registration keeps fixed
        from turntable2mesh.core import events

        text = (
            "skipped: photos were added to this project, and autofix would re-mask rings the "
            "registration holds; fix the added rings' flagged frames on the Fix page"
        )
        log.info("autofix: %s", text)
        events.emit("finish", NAME, None, status="skipped", duration_s=0.0, warnings=0,
                    reason=text)  # fmt: skip
        return StageResult(stage=NAME, status="skipped", key=spec.key, output_digest="",
                           summary={"skip_reason": text})  # fmt: skip
    steps = steps or default_steps(gpu)
    v0 = steps.validate(project)
    why = masks_cant_fix(v0)
    if why:
        from turntable2mesh.core import events

        text = skip_text(why, v0)
        log.warning("autofix: %s", text)
        events.emit("finish", NAME, None, status="skipped", duration_s=0.0, warnings=1,
                    reason=text)  # fmt: skip
        return StageResult(stage=NAME, status="skipped", key=spec.key, output_digest="",
                           warnings=[f"autofix {text}"],
                           summary={"skip_reason": text, "gate": v0.get("gate")})  # fmt: skip
    from turntable2mesh.core.resources import ResourceSampler

    with ResourceSampler() as rs:
        return _run(project, params, steps, rs)


def _run(project: Project, params: AutofixParams, steps: Steps, rs) -> StageResult:
    started, t0 = datetime.now(), _clock()
    archive_decisions(project, started)  # a fresh review list: old decisions are information
    out = report_dir(project)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    v0 = steps.validate(project)
    if v0.get("main_model") is None:
        rep = {"stop": "no main model", "rounds": []}
    else:
        a0 = steps.audit(project)
        pat = systematic_pattern(a0, lambda ring, k: _final(project, ring, k), params)
        log.info("autofix: pattern check: %s (%s)", "STOP" if pat["trigger"] else "no",
                 pat.get("note"))  # fmt: skip
        if pat["trigger"] and params.stop_on_pattern:
            rep = _pattern_stop(project, a0, v0, pat)
        else:
            guard: dict = {}
            try:
                rep = loop(project, steps, params, v0, a0, guard)
            except BaseException:  # Cancelled (SIGTERM) is a SystemExit
                if guard.get("dirty"):
                    log.warning("autofix: interrupted mid-round: restoring snapshot %s",
                                guard["safe"])  # fmt: skip
                    restore(project, guard["safe"])
                raise
            rep["pattern"] = pat
    tiles = rep.pop("_tiles", {})
    if rep.get("review"):
        tiles["review"] = review_tiles(project, rep["review"])
    paths = [out / "autofix.json"]
    if candidates_dir(project).exists():
        paths.append(candidates_dir(project))
    for name, ts in tiles.items():
        paths += overlay.sheets(ts, out / f"{name}_sheet.jpg", cols=2)
    rep["wall_clock_s"] = round(_clock() - t0, 1)
    atomic_write_json(out / "autofix.json", rep)
    if not params.keep_snapshots and (project.root / "70_autofix").exists():
        shutil.rmtree(project.root / "70_autofix")
    warnings = []
    if "failed the gate" in rep.get("stop", ""):
        warnings.append(f"autofix: {rep['stop']}; pre-correction masks restored")
    if rep.get("stop", "").startswith("systematic pattern"):
        warnings.append(f"autofix stopped before round 1: {rep['stop']}. {PATTERN_ADVICE}")
    if (rep.get("time_limit") or {}).get("stopped"):
        warnings.append(
            f"autofix stopped at its time limit: {rep['stop']}. The masks and solve are the last "
            "kept round's. More time: [params.autofix] time_limit_minutes (0 = none), then "
            "`turntable2mesh autofix --force`"
        )
    summary = {
        "stop": rep.get("stop"),
        "n_flagged": [r.get("n_flagged") for r in rep.get("rounds", [])],
        "final": rep.get("final"),
        "rejected": len(rep.get("rejected", [])),
        "rollbacks": len(rep.get("rollbacks", [])),
        "review": len(rep.get("review", [])),
        "wall_clock_s": rep["wall_clock_s"],
        "pattern": (rep.get("pattern") or {}).get("note"),
        "pattern_stop": bool((rep.get("pattern") or {}).get("trigger") and params.stop_on_pattern),
        "time_limit_minutes": params.time_limit_minutes,
        "time_limit_stop": bool((rep.get("time_limit") or {}).get("stopped")),
    }
    rs.__exit__(None, None, None)  # the sampling ends here (stopping twice is harmless)
    if rs.result() is not None:
        summary["resources"] = rs.result()
    log.info("autofix: %s; flagged per round %s", summary["stop"], summary["n_flagged"])
    # key on the final state, so the next run finds the stage up to date
    final_spec = cache_spec(project, params)
    return write_manifest(
        project,
        final_spec,
        UnitOutput(paths=paths, warnings=warnings, summary=summary),
        started,
        _clock() - t0,
    )


def load_report(project: Project) -> dict[str, Any] | None:
    p = report_dir(project) / "autofix.json"
    return json.loads(p.read_text()) if p.exists() else None


# --- review: one-click accept/reject of rolled-back candidates ----------------------------


def review_tiles(project: Project, review: list[dict]) -> list[Image.Image]:
    """Per review item: current mask | candidate (2b), each full frame and zoomed on the
    rim gain; or the frame with the clicks that weren't placed (2a)."""
    tiles = []
    for r in review:
        ring, k = r["ring"], r["frame"]
        cur = _final(project, ring, k)
        size = (cur.shape[1], cur.shape[0])
        if r.get("candidate"):
            cand = np.asarray(Image.open(project.root / r["candidate"])) > 127
            ys, xs = np.nonzero(cand & ~cur)
            box = None
            if len(xs):
                b = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                box = _zoom_box([{"bbox": b}], size)
            title = f"{ring} f{k}: current (correction rolled back)"
            tiles += [
                _tile(project, ring, k, cur, title),
                _tile(project, ring, k, cand, f"candidate: +{r['rim_gain_px']} px in the rim"),
            ]
            if box is not None:
                tiles += [
                    _tile(project, ring, k, cur, "current (zoom)", zoom=box),
                    _tile(project, ring, k, cand, "candidate (zoom)", zoom=box),
                ]
        else:
            pts = r.get("clicks_not_placed", [])
            tiles.append(
                _tile(
                    project,
                    ring,
                    k,
                    cur,
                    f"{ring} f{k}: {len(pts)} click(s) near the turntable not placed (magenta)",
                    clicks=((), pts),
                )
            )
            tiles.append(Image.new("RGB", tiles[-1].size, (20, 20, 20)))
    return tiles


def decisions_path(project: Project) -> Path:
    """Owner decisions on review items. Kept outside the autofix report (a stage output), so
    deciding doesn't make the stage stale."""
    return project.root / "review.json"


def _decisions(project: Project) -> dict[str, dict]:
    p = decisions_path(project)
    return json.loads(p.read_text()) if p.exists() else {}


def _key(r: dict) -> str:
    return f"{r['ring']}:{r['frame']}:{r['kind']}"


PREVIOUS_WORD = {"accepted": "accepted", "rejected": "kept", "corrected": "corrected"}


def archive_decisions(project: Project, when: datetime | None = None) -> Path | None:
    """Start a fresh review list. Decisions are keyed by ring:frame:kind,
    so a new run's item on a decided frame would otherwise show as decided without anyone
    seeing it. review.json (and the correction mode's review items) move to
    review.<timestamp>.json; their decisions are already in the prompts files. Each decision
    keeps its date (older ones without a date get review.json's modification date)."""
    rp, ep = decisions_path(project), edits_path(project)
    dec = _decisions(project)
    edits = json.loads(ep.read_text()) if ep.exists() else {}
    if not dec and not edits.get("items"):
        return None
    when = when or datetime.now()
    mdate = datetime.fromtimestamp(rp.stat().st_mtime).date().isoformat() if rp.exists() else ""
    dated = {k: {"date": mdate} | v for k, v in dec.items()}
    out = project.root / f"review.{when.strftime('%Y-%m-%dT%H%M%S')}.json"
    atomic_write_json(
        out,
        {
            "archived": when.isoformat(timespec="seconds"),
            "decisions": dated,
            "items": [r for r in review_items(project)],
        },
    )
    if rp.exists():
        rp.unlink()
    if edits.get("items"):
        edits["items"] = []
        atomic_write_json(ep, edits)
    log.info("review: %d decisions archived to %s; fresh review list", len(dec), out.name)
    return out


def previous_decisions(project: Project) -> dict[tuple[str, int], dict]:
    """(ring, frame) -> {"status", "date"} from the latest archived review list. A frame with
    several decided items reports accepted over corrected over kept."""
    arch = sorted(project.root.glob("review.*.json"))
    if not arch:
        return {}
    dec = json.loads(arch[-1].read_text()).get("decisions", {})
    rank = {"accepted": 0, "corrected": 1, "rejected": 2}
    out: dict[tuple[str, int], dict] = {}
    for key, v in dec.items():
        ring, frame, _kind = key.split(":", 2)
        k = (ring, int(frame))
        if k not in out or rank.get(v.get("status"), 9) < rank.get(out[k]["status"], 9):
            out[k] = {"status": v.get("status"), "date": v.get("date", "")}
    return out


def previously_text(r: dict) -> str:
    """'previously accepted on 2026-11-09' (information only), or ''."""
    p = r.get("previously")
    if not p:
        return ""
    word = PREVIOUS_WORD.get(p["status"], p["status"])
    return f"previously {word}" + (f" on {p['date']}" if p.get("date") else "")


def edits_path(project: Project) -> Path:
    """The picker correction mode's log and review items (frames a user correction changed
    outside its propagation window). Outside the stage outputs, like review.json."""
    return project.root / "edits.json"


OUTSIDE_KIND = "changed outside window"


PROMPT_FIELDS = ("frame", "pos", "neg", "lasso", "cut", "stem", "source", "note")


def corrections_log(
    placed: list[dict],
    rounds: list[dict],
    rejected: list[dict],
    rollbacks: list[dict],
    final: dict[str, P.RingPrompts | None],
) -> list[dict]:
    """Every correction autofix made, with its exact prompts (so any of them can be restored
    later, after the snapshots are deleted) and what became of it:
      kept         in the final prompts file exactly as placed
      undone       its round was undone (or a failed gate restored round 0)
      rejected     the guard took it out (rim gain or new QA flags; `why`)
      rolled back  its frame had more audit hits after the re-solve
      removed      gone for another reason."""
    gone = undone_rounds({"rounds": rounds})
    rej = {(x["ring"], x["frame"], x["round"]): x.get("new_flags") for x in rejected}
    rb = {(x["ring"], x["frame"], x["correction_round"]): x["round"] for x in rollbacks}
    out = []
    for e in placed:
        rp = final.get(e["ring"])
        prompt = {k: e[k] for k in PROMPT_FIELDS if k in e}
        now = [
            c.model_dump(mode="json")
            for c in (rp.corrections if rp else [])
            if c.frame == e["frame"] and c.source == e["source"]
        ]
        key = (e["ring"], e["frame"], e["round"])
        why = None
        if any({k: c.get(k) for k in prompt} == prompt for c in now):
            status = "kept"
        elif e["round"] in gone:
            status = "undone"
        elif key in rej:
            status, why = "rejected", rej[key]
        elif key in rb:
            status, why = "rolled back", f"in round {rb[key]}"
        else:
            status = "removed"
        out.append({"ring": e["ring"], "round": e["round"], "status": status, "why": why} | prompt)
    return out


def restore_correction(entry: dict) -> P.Correction:
    """The exact correction from a `corrections_log` entry (frame, clicks, lassos, cuts,
    source and note as autofix placed it)."""
    return P.Correction.model_validate({k: entry[k] for k in PROMPT_FIELDS if k in entry})


def undone_rounds(rep: dict) -> set[int]:
    """Rounds whose masks and prompts were restored away: an undone round, or every round up
    to one that failed the gate (round 0 restored)."""
    out: set[int] = set()
    for row in rep.get("rounds", []):
        o, rnd = row.get("outcome") or "", row.get("round", 0)
        if not isinstance(rnd, int):  # the final rollback pass: a failed gate undoes only it
            continue
        if "round undone" in o:
            out.add(rnd)
        elif o.startswith("gate failed"):
            out |= set(range(1, rnd + 1))
    return out


def report_review(rep: dict | None) -> list[dict]:
    """A report's review items that still apply. Items of an undone round are left out
    (reports before 2026-11-09 kept them). The same item (ring, frame,
    kind) from two kept rounds is listed once, the latest round's (one decision closes both)."""
    if not rep:
        return []
    gone = undone_rounds(rep)
    latest: dict[str, dict] = {}
    for r in rep.get("review", []):
        if r.get("round") not in gone:
            latest[_key(r)] = r
    return list(latest.values())


def review_items(project: Project) -> list[dict]:
    """The latest autofix run's review items, plus the correction mode's, with the user's
    decisions applied."""
    dec = _decisions(project)
    ep = edits_path(project)
    extra = json.loads(ep.read_text()).get("items", []) if ep.exists() else []
    prev = previous_decisions(project)
    out = []
    for r in report_review(load_report(project)) + extra:
        r = r | {"status": dec.get(_key(r), {}).get("status", "pending")}
        p = prev.get((r["ring"], r["frame"]))
        if p:
            r["previously"] = p  # information for the user, never a decision
        out.append(r)
    return out


def _today() -> str:
    return datetime.now().date().isoformat()


def accept_prompts(project: Project, ring: str, item: dict) -> P.RingPrompts:
    """The ring's prompts with `item`'s candidate corrections added (by content) and the
    automatic corrections within the window of its frame dropped. Nothing is written."""
    rp = P.load(project, ring)
    # matched by content (frame and prompts), not by (frame, source): a frame can hold an
    # accepted correction from an earlier run with the same source label but different
    # clicks (figure B_mid:17, 2026-11-10: the candidate's correction was silently skipped)
    have = {content_key(c) for c in rp.corrections}
    added = 0
    for c in item["corrections"]:
        c = P.Correction.model_validate({**c, "source": f"accepted:{c.get('source', 'auto')}"})
        if content_key(c) not in have:  # accepting a neighbour may have added it already
            rp.corrections.append(c)
            have.add(content_key(c))
            added += 1
    if not added:
        log.info("%s frame %d: its corrections are already in the prompts", ring, item["frame"])
    n = len(_ring_frames(project)[ring])
    drop_auto_near(rp, [item["frame"]], n, _window(project))
    return rp


def decision_item(project: Project, ring: str, frame: int, accept: bool) -> dict:
    """The item a decision on `frame` acts on (validated as in `decide`, nothing written)."""
    pending = [
        r
        for r in review_items(project)
        if r["ring"] == ring
        and r["frame"] == frame
        and r["status"] == "pending"
        and r["kind"] != OUTSIDE_KIND
    ]
    if not pending:
        raise ValueError(f"no pending review item for {ring} frame {frame}")
    item = next((r for r in pending if r.get("corrections")), pending[0])
    if accept and not item.get("corrections"):
        raise ValueError(
            f"{ring} frame {frame} has no candidate to accept (clicks near the turntable "
            "weren't placed); correct it in the picker"
        )
    return item


def decide(
    project: Project, ring: str, frame: int, accept: bool, write_prompts: bool = True
) -> dict:
    """Accept or reject a review item. Accepting a candidate puts its correction back in the
    prompts file (source "accepted:<original source>", which autofix never removes); the
    next `turntable2mesh run` re-masks the ring with it (the propagation window applies); that is
    a real mask change, so automatic corrections within the propagation window of the frame
    are dropped and recomputed by the next run. Rejecting ("keep current") closes the item and
    changes nothing else: the prompts file is untouched (decision 2026-11-10; dropping
    corrections on a reject made the same items return on every run)."""
    items = [r for r in review_items(project) if r["ring"] == ring and r["frame"] == frame]
    pending = [r for r in items if r["status"] == "pending"]
    rep = load_report(project) or {}
    gone = undone_rounds(rep)
    stale = [
        r
        for r in rep.get("review", [])
        if r["ring"] == ring and r["frame"] == frame and r.get("round") in gone
    ]
    if accept and stale and not any(r.get("corrections") for r in pending):
        rnd = stale[0]["round"]
        raise ValueError(
            f"{ring} frame {frame}: its item comes from autofix round {rnd}, which was undone "
            f"(its corrections were thrown away and its masks restored); nothing to accept"
        )
    if not items:
        raise ValueError(f"no review item for {ring} frame {frame}")
    if not pending:
        raise ValueError(f"{ring} frame {frame} is already {items[0]['status']}")
    if all(r["kind"] == OUTSIDE_KIND for r in pending):  # correction mode: look, then keep
        if not accept:
            r = pending[0]
            raise ValueError(
                f"{ring} frame {frame} was changed by the correction on frame "
                f"{r.get('edit_frame')}; to undo the change, edit that correction in the picker "
                "(turntable2mesh prompt --correct)"
            )
        dec = _decisions(project)
        for r in pending:
            dec[_key(r)] = {"status": "accepted", "date": _today()}
        atomic_write_json(decisions_path(project), dec)
        return pending[0] | {"status": "accepted"}
    outside = [r for r in pending if r["kind"] == OUTSIDE_KIND]
    pending = [r for r in pending if r["kind"] != OUTSIDE_KIND]
    item = next((r for r in pending if r.get("corrections")), pending[0])
    if accept:
        if not item.get("corrections"):
            raise ValueError(
                f"{ring} frame {frame} has no candidate to accept (clicks near the turntable "
                "weren't placed); correct it in the picker"
            )
        if write_prompts:  # (correction mode writes them itself, after its preview)
            P.save(project, accept_prompts(project, ring, item))
    dec = _decisions(project)
    for r in pending + (outside if accept else []):  # closes every pending item of the frame
        dec[_key(r)] = {"status": "accepted" if accept else "rejected", "date": _today()}
    atomic_write_json(decisions_path(project), dec)
    log.info("review: %s %s frame %d", "accepted" if accept else "rejected", ring, frame)
    return item | {"status": "accepted" if accept else "rejected"}


# --- user edits: recompute automatic corrections near an edit ----------------------------


def _prompt_key(fp: P.FramePrompt) -> tuple:
    return (fp.pos, fp.neg, fp.lasso, fp.cut)


def content_key(c: P.FramePrompt) -> str:
    """A correction's identity for matching: its frame and prompts (not source or note)."""
    return json.dumps(
        c.model_dump(mode="json", include={"frame", "pos", "neg", "lasso", "cut"}), sort_keys=True
    )


def edited_frames(old: P.RingPrompts | None, new: P.RingPrompts) -> set[int]:
    """Frames whose human prompts (anchors and non-automatic corrections) differ."""

    def human(rp: P.RingPrompts | None) -> dict[int, list]:
        out: dict[int, list] = {}
        if rp is None:
            return out
        for a in rp.anchors:
            out.setdefault(a.frame, []).append(("anchor", _prompt_key(a)))
        for c in rp.corrections:
            if not c.source.startswith("auto:"):
                out.setdefault(c.frame, []).append((c.source, _prompt_key(c)))
        return out

    a, b = human(old), human(new)
    return {
        f
        for f in a.keys() | b.keys()
        if sorted(map(repr, a.get(f, []))) != sorted(map(repr, b.get(f, [])))
    }


def drop_auto_near(
    rp: P.RingPrompts, frames: set[int] | list[int], n_frames: int, window: int | None
) -> list[P.Correction]:
    """Remove the automatic corrections within `window` frames (around the ring) of any of
    `frames`; the next run's autofix recomputes them. Returns the removed corrections."""
    frames = list(frames)
    if not frames:
        return []
    near = [
        c
        for c in rp.corrections
        if c.source.startswith("auto:")
        and any(_covers(c.frame, f, n_frames, window) for f in frames)
    ]
    rp.corrections = [c for c in rp.corrections if c not in near]
    if near:
        log.info(
            "%s: owner edit on %s: dropped automatic corrections on %s (recomputed next run)",
            rp.ring,
            sorted(frames),
            sorted(c.frame for c in near),
        )
    return near


def owner_edit_prompts(project: Project, new: P.RingPrompts) -> list[P.Correction]:
    """Drop (in `new`, in place) the automatic corrections within the propagation window of
    every frame the user changed; returns them. Nothing is written."""
    if not any(c.source.startswith("auto:") for c in new.corrections):
        return []
    old = P.load(project, new.ring)
    n = len(_ring_frames(project)[new.ring])
    return drop_auto_near(new, edited_frames(old, new), n, _window(project))


def save_owner_edit(project: Project, new: P.RingPrompts) -> list[P.Correction]:
    """Save prompts edited by the user, first dropping automatic corrections within the
    propagation window of every frame the user changed."""
    dropped = owner_edit_prompts(project, new)
    P.save(project, new)
    return dropped
