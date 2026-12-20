"""Group (DESIGN.md §3, §4.2): frames → rings, written to an editable grouping.toml.

Proposal, from capture times and backdrop comparison:
1. cut where the time gap > max(min_gap_s, gap_factor × median gap);
2. exclude unusable frames: near-black, and frames inside a big group that don't match it
   (blocked lens, a hand in front);
3. big groups (≥ min_ring frames) are ring seeds; consecutive seeds whose backdrops match are
   merged (a ring paused mid-way);
4. each frame of a small group joins the previous or next ring if its backdrop matches
   (retakes, strays, the tail of a paused ring); otherwise it becomes a single-frame `image`
   ring (overhead shots); distances in the ambiguity band are marked for review;
5. heights = rings with matching backdrops; side labels are a heuristic (a new side starts
   when a height repeats), since the backdrop separates heights, not sides;
6. per-ring warnings when exposure settings differ from the set's.

Capture aids (DESIGN.md §4.2) are classified before any of that and never
enter a ring: chart frames (the aids stage found a verified chart) and clean plates (an empty
turntable: shot from a ring's camera position, at the edge of that ring in time, and missing
the part of the foreground every frame of the ring has: the object). They go to `[[aid]]`
sections; a set without aids is proposed exactly as before. With a marker layout, each ring
also gets notes from the per-frame turntable angles (turn closure, even steps).

The proposal goes to 50_reports/grouping/ (proposed.toml, sheet.jpg, details.json). The
project's grouping.toml is created from it, and is never overwritten once it was edited or
confirmed (`confirmed = true`), unless regrouping is forced (the old file is backed up).
"""

from __future__ import annotations

import logging
import statistics
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from string import ascii_uppercase
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from turntable2mesh.core.hashing import atomic_write_json, atomic_write_text, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    MissingStage,
    StageResult,
    UnitOutput,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages.ingest import Frame, FramesFile, load_frames

log = logging.getLogger(__name__)

NAME = "group"
VERSION = 17  # 17: heights named by where the camera was (level / mid / high, pos<k> unmeasured),
# never by shooting order;
# 16: a camera height change alone starts a new side (R2: the card slid 5.6 mm);
# 15: end closure, disc plates, plates split sides, heights by elevation;
# 12: capture aids (chart frames, clean plates) and marker angle notes;
# 13: plates only at ring boundaries with a margin, "plate?" suspects kept in their ring;
# 14: mid-ring "plate?" only in sets with a classified plate
SIG_SIZE = (160, 107)
AID_KINDS = ("clean_plate", "chart")
POS_WIDTH = 400  # camera-position signatures (lighting-invariant comparison, CP3 follow-up)


class GroupParams(BaseModel):
    gap_factor: float = 4.0
    min_gap_s: float = 20.0
    min_ring: int = 7
    # Backdrop distances, calibrated on the RAW proxies of both sample sets at CP3:
    same_position: float = 33.0  # ring-to-ring position distance below this = same camera
    frame_same_position: float = 2.7  # a frame this close to a ring's backdrop: same camera
    attach_max: float = 5.0  # a stray frame joins a neighbouring ring only within this
    weak_frame: float = 4.5  # frames further than this from their ring's median: CHECK
    outlier: float = 5.5  # frames further than this from their own time group: excluded
    closure_steps: float = 1.75  # (old closure measure, kept for reports)
    # end closure: the last frames' distance to the first ones over the ring's peak distance;
    # complete turns 0.01-0.39, partial pieces 0.80-0.99 on R2 and both R8 sets (R2 grouping)
    closure_frac: float = 0.6
    # ... or the last frames within this many steps of the first (a coarse ring: 12 frames of
    # 30° end a whole step from the start); pieces end 1.64-2.79 steps away
    closure_end_steps: float = 1.25
    # clean plate on a dark turntable: the frame's dark-or-foreground region is the disc alone
    # (ellipse IoU and solidity; plates 0.980-0.989 / 1.00, object frames <= 0.939 / 0.991)
    disc_iou: float = 0.965
    disc_solidity: float = 0.995
    # camera positions this close in elevation are one height (the tripod is reset between
    # sides): within a level 1-4° apart on the R8 sets, R2's levels 6.5° and 9° apart
    height_gap_deg: float = 5.0
    # below this elevation the camera is at board height ("level", looking across): CP3 low
    # rings 1.5-6°, the MSI board-level rings ~2°; the mid rings start near 15-20°
    level_max_deg: float = 10.0
    # A camera height change alone starts a new side (placement): on R2 the card slid 5.6 mm
    # on the turntable when the camera moved, with no flip and no plate to show it. Two sides
    # that really are one placement can be merged later from their rotation axes in the solve.
    height_change_keeps_side: bool = False
    continuity_steps: float = 2.5  # a paused ring's next piece starts within this many steps
    dark_frame_ratio: float = 0.35  # mean brightness below this × set median = unusable
    # clean plates (DESIGN.md §4.2): share of the ring's always-foreground area (object +
    # turntable) a frame must miss, also as a multiple of what the ring's own frames miss;
    # how much foreground it may add outside that area. A frame is removed as a plate only
    # at a ring boundary (first / last frame of its time group) and with both margins at
    # least plate_margin; any other frame that passes stays in its ring as "plate?" (CP1
    # review: a lost solve frame is worse than a missed plate)
    plate_min_missing: float = 0.02
    plate_rel_missing: float = 4.0
    plate_max_extra: float = 0.03
    plate_margin: float = 0.015


class GroupError(ValueError):
    """grouping.toml is invalid; the message says what to fix."""


# --- backdrop signatures ---------------------------------------------------------------


def signature(path: Path) -> np.ndarray:
    im = Image.open(path).convert("L").resize(SIG_SIZE, Image.BILINEAR)
    return np.asarray(im, np.float32) / 255


def _bright(a: np.ndarray) -> np.ndarray:
    """Backdrop pixels: the backdrop is the bright majority, object and turntable are dark.
    Relative threshold, so it works for camera JPEGs and the darker RAW proxies alike."""
    return a > 0.7 * np.percentile(a, 90)


def position_signature(path: Path, width: int = POS_WIDTH) -> np.ndarray:
    im = Image.open(path).convert("L")
    im = im.resize((width, max(1, round(width * im.height / im.width))), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255


def _log_gradient(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy import ndimage

    g = ndimage.gaussian_filter(np.log(np.maximum(a, 1e-3)), sigma)
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


def position_distance(a: np.ndarray, b: np.ndarray) -> float:
    """How different the camera position of two (ring-median) views is, ignoring lighting:
    1 - correlation ×100 of the gradient of log brightness over backdrop pixels. A smooth
    change of light (exposure, a lamp drifting, the Av ring) multiplies the image, which the
    log turns into an offset and the gradient removes; booth edges only move when the camera
    does. CP3 follow-up on both sets: same camera position ≤ 24 (figure A_h1/A_h2: 11),
    different positions ≥ 45; the plain backdrop distance couldn't separate them."""
    from scipy import ndimage

    sigma = 5.0 * a.shape[1] / POS_WIDTH
    m = ndimage.binary_erosion(_bright(a) & _bright(b), iterations=2)
    if m.sum() < 500:
        return float("nan")
    x, y = _log_gradient(a, sigma)[m], _log_gradient(b, sigma)[m]
    x, y = x - x.mean(), y - y.mean()
    den = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return float((1 - np.dot(x, y) / den) * 100) if den > 0 else float("nan")


def camera_elevation(ring_sigs: list[np.ndarray]) -> float | None:
    """Camera elevation (degrees) from the turntable seen over a ring. Pixels dark in ≥ 90 %
    of the frames are the turntable plus the object's core (rotating overhangs drop out); the
    bottom edge of that region is the lower arc of the turntable's ellipse, shifted down by
    its thickness, so a fitted b/a = sin(elevation), independent of thickness and distance.
    CP3: 1.5–6° for the low rings, 20–26° mid, 36–39° high, on both sets."""
    from scipy import ndimage
    from scipy.optimize import least_squares

    if len(ring_sigs) < 4:
        return None
    dark = np.mean([~_bright(x) for x in ring_sigs], 0) >= 0.9
    dark = ndimage.binary_opening(dark, iterations=2)
    lab, n = ndimage.label(dark)
    if n == 0:
        return None
    h, w = dark.shape

    def score(k: int) -> int:
        m = lab == k
        if m[0].any():  # touches the top edge: dark booth surroundings, not the turntable
            return -1
        return int(m[h // 3 :, w // 5 : 4 * w // 5].sum())

    best = max(range(1, n + 1), key=score)
    if score(best) <= 0:
        return None
    m = lab == best
    if m[-1].any():  # runs off the bottom of the frame: the arc isn't visible
        return None
    cols = np.nonzero(m.any(0))[0]
    yb = np.array([np.nonzero(m[:, x])[0].max() for x in cols], float)
    x0, x1 = float(cols.min()), float(cols.max())
    cx0, a0 = (x0 + x1) / 2, (x1 - x0) / 2
    if a0 < 10:
        return None
    keep = np.abs(cols - cx0) < 0.9 * a0
    X, Y = cols[keep].astype(float), yb[keep]

    def f(q):
        cx, a, c, b = q
        u = np.clip((X - cx) / a, -1, 1)
        return c + b * np.sqrt(1 - u * u) - Y

    sol = least_squares(
        f,
        [cx0, a0, Y.min(), max(Y.max() - Y.min(), 1.0)],
        loss="soft_l1",
        f_scale=1.5,
        bounds=([x0, 0.5 * a0, 0, 0], [x1, 1.5 * a0, h, h]),
    )
    _, a, _, b = sol.x
    if np.median(np.abs(sol.fun)) > 2.0:
        return None
    return float(np.degrees(np.arcsin(min(b / a, 1.0))))


def level_names(n: int) -> list[str]:
    """Names for n distinct camera heights above board level, lowest first: the highest is always
    `high` (looking down the most)."""
    if n <= 0:
        return []
    if n == 1:
        return ["high"]
    if n == 2:
        return ["mid", "high"]
    return [f"mid{k}" for k in range(1, n)] + ["high"]


def height_names(
    elev: dict[int, list[float]], gap_deg: float, level_max_deg: float
) -> tuple[dict[int, str], dict[int, int], list[int]]:
    """Camera-height names for camera positions from their measured elevations (degrees above
    the turntable plane), so a name says where the camera was, whatever the shooting order:

    - `level`: the camera at board height (elevation under `level_max_deg`), looking across;
    - `mid…` / `high`: above it, looking down; `high` is the highest (level_names);
    - `low`: below board height, looking up (negative elevation; the turntable ellipse can't
      measure that, so the grouper never proposes it; it stays a name the user can set);
    - `pos<k>`: elevation not measurable (k = order of shooting): no up/down claim.

    The elevation is measured against the turntable top, not the object: an object raised on a
    support (the Radeon on a box) reads higher, so a camera level with its board can come out
    `mid` (Radeon J/K: 16°). Only the solve knows the camera's height over the object.

    Positions within `gap_deg` of each other are one height. Returns (name, rank, unmeasured)
    per position; rank orders the heights (unmeasured ones after the measured, by shooting)."""
    measured = {k: float(np.mean(v)) for k, v in elev.items() if v}
    clusters: list[list[int]] = []
    prev = None
    for k in sorted(measured, key=measured.get):
        if prev is None or measured[k] - prev >= gap_deg:
            clusters.append([])
        clusters[-1].append(k)
        prev = measured[k]
    mean = [float(np.mean([measured[k] for k in c])) for c in clusters]
    below = [i for i, e in enumerate(mean) if e < -level_max_deg]
    level = [i for i, e in enumerate(mean) if -level_max_deg <= e < level_max_deg]
    above = [i for i, e in enumerate(mean) if e >= level_max_deg]
    cname: dict[int, str] = {}
    for j, i in enumerate(below):
        cname[i] = "low" if len(below) == 1 else f"low{len(below) - j}"
    for j, i in enumerate(level):
        cname[i] = "level" if j == 0 else f"level{j + 1}"
    for i, nm in zip(above, level_names(len(above)), strict=True):
        cname[i] = nm
    names: dict[int, str] = {}
    rank: dict[int, int] = {}
    for ci, c in enumerate(clusters):
        for k in c:
            names[k], rank[k] = cname[ci], ci
    unmeasured = sorted(k for k in elev if k not in measured)
    for j, k in enumerate(unmeasured):
        names[k], rank[k] = f"pos{k + 1}", len(clusters) + j
    return names, rank, unmeasured


def backdrop_distance(a: np.ndarray, ref: np.ndarray, min_px: int = 500) -> float:
    """Mean absolute difference ×100 of brightness-normalised backdrop pixels.
    Within a ring ~0.3–2 (up to ~4 when the object fills more of the frame); between
    camera heights 3.5–18 (camera JPEGs; recalibrated on RAW proxies)."""
    m = _bright(a) & _bright(ref)
    if m.sum() < min_px:
        return float("nan")
    a2, r2 = a / np.median(a[m]), ref / np.median(ref[m])
    return float(np.mean(np.abs(a2 - r2)[m]) * 100)


# --- proposal --------------------------------------------------------------------------


@dataclass
class ProposedRing:
    frames: list[int]  # indices into the time-ordered frame list
    mode: Literal["video", "image"] = "video"
    id: str = ""
    side: str = ""
    height: str = ""
    notes: list[str] = field(default_factory=list)
    flipped_from_previous: str = ""  # evidence that the object was flipped before this ring
    level: str = ""  # per side, by camera elevation: low / mid / high
    level_rank: int = 0  # 1 = lowest camera on that side
    elevation_deg: float | None = None
    solve: bool = True
    closure: tuple[float, float] = (float("inf"), float("inf"))  # turn_closure()
    part: bool = False  # doesn't return to its first view: turn = "part" (the gate's arc fit)
    continues: ProposedRing | None = None  # the ring before a split made by a height change alone


@dataclass
class ProposedAid:
    kind: Literal["clean_plate", "chart"]
    frames: list[int]
    ring: ProposedRing | None = None  # clean plates: the ring it serves
    notes: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)


@dataclass
class Proposal:
    rings: list[ProposedRing]
    excluded: dict[int, str]
    groups: list[list[int]]
    cut_s: float
    details: dict
    aids: list[ProposedAid] = field(default_factory=list)
    suspects: list[ProposedAid] = field(default_factory=list)  # "plate?": kept in their ring


def time_groups(times: list[float], gap_factor: float, min_gap_s: float) -> tuple[list, float]:
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    cut = max(min_gap_s, gap_factor * statistics.median(gaps)) if gaps else min_gap_s
    groups: list[list[int]] = [[0]]
    for i, g in enumerate(gaps, 1):
        if g > cut:
            groups.append([])
        groups[-1].append(i)
    return groups, cut


def _norm(a: np.ndarray) -> np.ndarray:
    """Exposure-normalised signature: divided by its backdrop brightness. (CP3: GPU R5's first
    frame was shot at 0.4 s, the rest at 0.25 s; unnormalised, it looked like another view.)"""
    m = _bright(a)
    return a / float(np.median(a[m])) if m.any() else a


def content_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Whole-frame difference ×100 (object included), exposure-normalised."""
    return float(np.mean(np.abs(_norm(a) - _norm(b))) * 100)


def object_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Difference ×100 over the object region only (pixels that aren't backdrop in either
    frame). Tells a flipped object apart even when the camera hasn't moved (CP3: GPU
    IMG_3717 is 1.45 from the next ring's first frame, 5.63 from the previous ring's last)."""
    m = ~(_bright(a) & _bright(b))
    if not m.any():
        return 0.0
    # not exposure-normalised: across two camera positions the backdrop brightness changes
    # with the view, not with exposure
    return float(np.mean(np.abs(a - b)[m]) * 100)


def _adjacent(seed: list[int], i: int) -> int:
    """The seed frame next to frame i in time (its last frame before i, or first after)."""
    before = [j for j in seed if j < i]
    return max(before) if before else min(seed)


def _step(idx: list[int], sigs: list[np.ndarray]) -> float:
    steps = [content_distance(sigs[a], sigs[b]) for a, b in zip(idx, idx[1:], strict=False)]
    return float(np.median([x for x in steps if x > 0] or [1.0]))


def continuity_steps(a: list[int], b: list[int], sigs: list[np.ndarray]) -> float:
    """How far ring piece b's first frame is from piece a's last frame, in a's frame steps.
    A paused ring continues (~1 step); a restart starts over somewhere else."""
    return content_distance(sigs[max(a)], sigs[min(b)]) / _step(sorted(a), sigs)


def closure_steps(idx: list[int], sigs: list[np.ndarray]) -> float:
    """How closely the second half of a ring returns to one of its first views, in units of
    the ring's median frame-to-frame change (exposure-normalised). A complete turn comes
    back within ~1.4 steps (CP3: 0.0–1.4 on both sets); a partial ring stays ≥ 2 away."""
    if len(idx) < 8:
        return float("inf")
    step = _step(idx, sigs)
    # reference: the best of the first three frames (the first can be a stray shot from
    # another camera position, e.g. GPU IMG_3717)
    tail = idx[len(idx) // 2 :]
    return min(content_distance(sigs[r], sigs[i]) for r in idx[:3] for i in tail) / step


def turn_closure(idx: list[int], sigs: list[np.ndarray]) -> tuple[float, float]:
    """Does the ring end where it began? The closest of its last three frames to its first
    three, over the ring's peak distance from its start (middle half of the ring). A complete
    turn ends near 0 (0.01-0.39 on R2 and both R8 sets); a partial piece stays near 1
    (0.80-0.99). Unlike `closure_steps`, a flat object's 180° look-alike half way round doesn't
    count (R2: a 20-frame piece of a 28-frame turn read 1.2 steps, "closed").
    Returns (that ratio, the same end distance in frame steps)."""
    if len(idx) < 8:
        return float("inf"), float("inf")
    d0 = [min(content_distance(sigs[a], sigs[i]) for a in idx[:3]) for i in idx]
    peak = max(d0[len(idx) // 4 : 3 * len(idx) // 4] or [0.0])
    if peak <= 0:
        return float("inf"), float("inf")
    end = min(content_distance(sigs[a], sigs[b]) for a in idx[:3] for b in idx[-3:])
    return end / peak, end / _step(idx, sigs)


def closed(c: tuple[float, float], p: GroupParams) -> bool:
    """A complete turn: by the end-closure ratio, or the end within ~a step of the start."""
    return c[0] <= p.closure_frac or c[1] <= p.closure_end_steps


def propose(
    frames: list[Frame],
    sigs: list[np.ndarray],
    p: GroupParams,
    pos_sigs: list[np.ndarray] | None = None,
    barriers: list[float] | None = None,
) -> Proposal:
    """`sigs`: 160 px backdrop signatures (frame-to-ring matching); `pos_sigs`: 400 px
    signatures for ring-to-ring camera position and elevation (default: `sigs`). `barriers`:
    capture times of clean plates (the object was lifted: the rings either side are separate
    placements)."""
    pos_sigs = pos_sigs if pos_sigs is not None else sigs

    def pmed(idx: list[int]) -> np.ndarray:
        return np.median(np.stack([pos_sigs[i] for i in idx]), 0)

    times = [f.exif.time if f.exif.time is not None else float(i) for i, f in enumerate(frames)]
    groups, cut = time_groups(times, p.gap_factor, p.min_gap_s)
    bright = np.array([float(s.mean()) for s in sigs])
    med_bright = float(np.median(bright))
    excluded: dict[int, str] = {}
    for i, b in enumerate(bright):
        if b < p.dark_frame_ratio * med_bright:
            excluded[i] = (
                f"too dark: black frame or blocked lens ({b / med_bright:.0%} of the set's "
                "median brightness)"
            )

    def med(idx: list[int]) -> np.ndarray:
        return np.median(np.stack([sigs[i] for i in idx]), 0)

    # 1. seeds: big time groups, minus frames that don't match their own group (blocked lens)
    rings: list[ProposedRing] = []
    small: list[list[int]] = []
    for g in groups:
        live = [i for i in g if i not in excluded]
        if len(live) >= p.min_ring:
            m = med(live)
            far = {}
            for i in live:
                d = backdrop_distance(sigs[i], m)
                if not d <= p.outlier:  # also catches NaN
                    far[i] = f"doesn't match its ring's backdrop (distance {d:.1f}; blocked?)"
            if len(far) == len(live):
                # no frame matches the group's own backdrop: a burst of handheld or overhead
                # shots, not a ring (HIS run 3: 9 close-ups in 18 s). Each frame is placed
                # like a small group's: it joins a ring whose backdrop fits, else a single.
                small.append(live)
                continue
            excluded.update(far)
            rings.append(ProposedRing(frames=[i for i in live if i not in excluded]))
        elif live:
            small.append(live)
    medians = [med(r.frames) for r in rings]
    pmedians = [pmed(r.frames) for r in rings]
    bounds = [(min(r.frames), max(r.frames)) for r in rings]
    seed_frames = [sorted(r.frames) for r in rings]

    # 2. small-group frames join the previous or next seed in time when that backdrop is
    #    clearly the nearest (retakes, strays, pieces of a paused ring); else single frames
    singles: list[ProposedRing] = []
    for g in small:
        for i in g:
            prev = [k for k, (_, hi) in enumerate(bounds) if hi < i][-1:]
            nxt = [k for k, (lo, _) in enumerate(bounds) if lo > i][:1]
            cands = sorted(
                (d, k) for k in prev + nxt if (d := backdrop_distance(sigs[i], medians[k])) == d
            )
            ok = [(d, k) for d, k in cands if d <= p.attach_max]
            if ok:
                d, k = ok[0]
                why = f"backdrop {d:.2f}"
                if len(ok) > 1:
                    # Both neighbouring rings fit the backdrop: the object decides. Compare
                    # with each ring's adjacent frame (an object flipped before the camera
                    # moved, GPU IMG_3717; pieces of one paused ring look alike either way).
                    same_pos = position_distance(pmedians[k], pmedians[ok[1][1]]) < p.same_position
                    od = sorted(
                        (object_distance(sigs[i], sigs[_adjacent(seed_frames[kk], i)]), kk)
                        for _, kk in ok
                    )
                    k = od[0][1]
                    d = next(dd for dd, kk in ok if kk == k)
                    clear = od[1][0] >= 1.5 * od[0][0]
                    why = (
                        f"backdrop {d:.2f}; both neighbouring rings' backdrops fit, the object "
                        f"matches this ring ({od[0][0]:.1f} vs {od[1][0]:.1f})"
                    )
                    if not clear and not same_pos:
                        why = "CHECK: " + why + ", a close call"
                    elif (
                        clear
                        and k == max(kk for _, kk in ok)
                        and backdrop_distance(sigs[i], medians[min(kk for _, kk in ok)])
                        < p.frame_same_position
                    ):
                        # shot from the previous ring's camera position, but clearly showing
                        # the next ring's object: the object was flipped between the two rings
                        rings[k].flipped_from_previous = frames[i].stem
                rings[k].frames.append(i)
                note = f"{frames[i].stem} joined from a {len(g)}-frame group ({why})"
                if d > p.weak_frame and not note.startswith("CHECK"):
                    note = "CHECK: " + note + ", weak match"
                rings[k].notes.append(note)
                continue
            allc = sorted(
                (d, k) for k, m in enumerate(medians) if (d := backdrop_distance(sigs[i], m)) == d
            )
            r = ProposedRing(frames=[i], mode="image")
            if allc and allc[0][0] <= p.attach_max:
                near = frames[bounds[allc[0][1]][0]].stem
                r.notes.append(
                    f"CHECK: close to the backdrop of the ring starting {near} "
                    f"({allc[0][0]:.2f}): a stray of that ring, or a separate single frame?"
                )
            else:
                nearest = f"{allc[0][0]:.1f}" if allc else "n/a"
                r.notes.append(f"matches no ring (nearest backdrop {nearest}): overhead shot?")
            singles.append(r)
    for r in rings:
        r.frames.sort()

    # 3. merge consecutive rings with the same backdrop, unless the first one already
    #    closed its turn (then the second is a flipped side, or a repeat, at the same height)
    merged: list[ProposedRing] = []
    for r in rings:
        if merged:
            prev = merged[-1]
            d = position_distance(pmed(prev.frames), pmed(r.frames))
            if d < p.same_position:
                c = turn_closure(prev.frames, sigs)
                cont = continuity_steps(prev.frames, r.frames, sigs)
                if not closed(c, p) and cont <= p.continuity_steps:
                    prev.frames = sorted(prev.frames + r.frames)
                    prev.notes += r.notes
                    prev.flipped_from_previous = prev.flipped_from_previous or (
                        r.flipped_from_previous
                    )
                    prev.notes.append(
                        f"pieces joined after a pause (position {d:.1f}; the earlier piece "
                        f"had not closed its turn: end closure {c[0]:.2f}; the next one continues "
                        f"it: {cont:.1f} steps)"
                    )
                    continue
                if not closed(c, p):
                    r.notes.append(
                        f"same camera position as the previous ring (position {d:.1f}), which "
                        f"hadn't closed its turn (end closure {c[0]:.2f}), but this ring doesn't "
                        f"continue it ({cont:.1f} steps): kept separate"
                    )
                else:
                    r.notes.append(
                        f"same camera position as the previous ring (position {d:.1f}), but "
                        f"that ring had closed its turn (end closure {c[0]:.2f}): kept separate"
                    )
        merged.append(r)
    rings = merged
    medians = [med(r.frames) for r in rings]
    for k, r in enumerate(rings):
        c = turn_closure(r.frames, sigs)
        r.closure = c
        r.elevation_deg = camera_elevation([pos_sigs[i] for i in r.frames[::2]])
        r.notes.append(
            f"turn closure: {c[0]:.2f}, end {c[1]:.1f} steps from the start (complete ring: "
            f"≲ {p.closure_frac} or ≲ {p.closure_end_steps} steps)"
        )
        if not closed(c, p) and r.mode == "video":
            r.part = True
            r.notes.append(
                'CHECK: the ring doesn\'t return to its first view: marked turn = "part" (the '
                "gate judges it by an arc fit; delete the line if it is a full turn)"
            )
        far = [
            (frames[i].stem, d)
            for i in r.frames
            if (d := backdrop_distance(sigs[i], medians[k])) > p.weak_frame
        ]
        if far:
            r.notes.append(
                "CHECK: frames with a weak backdrop match: "
                + ", ".join(f"{s} ({d:.1f})" for s, d in far[:6])
                + (" …" if len(far) > 6 else "")
            )
    all_rings = sorted(rings + singles, key=lambda r: r.frames[0])
    pmed_by_id = {id(r): pmed(r.frames) for r in rings}
    label(all_rings, [pmed_by_id.get(id(r)) for r in all_rings], p, times, barriers or [])
    exposure_notes(all_rings, frames)
    details = {
        "cut_s": round(cut, 2),
        "time_groups": [[frames[g[0]].stem, frames[g[-1]].stem, len(g)] for g in groups],
        "ring_position_distances": [
            [round(position_distance(pmed(a.frames), pmed(b.frames)), 1) for b in rings]
            for a in rings
        ],
    }
    return Proposal(all_rings, excluded, groups, cut, details)


def dark_frames(sigs: list[np.ndarray], p: GroupParams) -> set[int]:
    bright = np.array([float(s.mean()) for s in sigs])
    return set(np.nonzero(bright < p.dark_frame_ratio * float(np.median(bright)))[0].tolist())


def plate_evidence(fg: np.ndarray, ref: list[np.ndarray], p: GroupParams) -> dict | None:
    """How much of the ring's always-foreground area (pixels foreground in >= 90 % of the
    ring's frames: turntable + the object's core) a frame misses, against what the ring's own
    frames miss, and how much foreground it adds outside that area. A clean plate misses the
    object and adds nothing; None when the ring has no stable foreground to compare with."""
    from scipy import ndimage

    stack = np.stack(ref)
    always = stack.mean(0) >= 0.9
    n = int(always.sum())
    if n < 50:
        return None
    missing = float((always & ~fg).sum()) / n
    own = float(np.median([(always & ~f).sum() / n for f in ref]))
    extra = float((fg & ~ndimage.binary_dilation(always, iterations=2)).sum()) / n
    need = max(p.plate_min_missing, p.plate_rel_missing * own)
    m_missing, m_extra = missing - need, p.plate_max_extra - extra
    return {
        "missing": round(missing, 4),
        "ring_missing": round(own, 4),
        "missing_needed": round(need, 4),
        "extra": round(extra, 4),
        "extra_limit": p.plate_max_extra,
        "margin_missing": round(m_missing, 4),
        "margin_extra": round(m_extra, 4),
        "plate": bool(m_missing >= 0 and m_extra >= 0),
        "near_limit": bool(min(m_missing, m_extra) < p.plate_margin),
    }


def plate_text(ev: dict) -> str:
    """The evidence with its margins, for grouping.toml comments and the summary."""
    if ev.get("by") == "disc":
        return (
            f"the dark / foreground region is the turntable's disc alone (ellipse IoU "
            f"{ev['disc_iou']:.3f}, solidity {ev['disc_solidity']:.3f}); "
            f"backdrop {ev['backdrop']:.2f}"
        )
    return (
        f"misses {ev['missing']:.1%} of the ring's always-foreground area (needs "
        f"{ev['missing_needed']:.1%}: margin {ev['margin_missing'] * 100:+.1f} pp; ring's own "
        f"frames {ev['ring_missing']:.1%}), adds {ev['extra']:.1%} (limit "
        f"{ev['extra_limit']:.1%}: margin {ev['margin_extra'] * 100:+.1f} pp); backdrop "
        f"{ev['backdrop']:.2f}"
    )


def find_plates(
    frames: list[Frame],
    sigs: list[np.ndarray],
    fgs: list[np.ndarray],
    p: GroupParams,
    skip: set[int],
    discs: dict[int, tuple[float, float]] | None = None,
) -> dict[int, dict]:
    """Frame index -> evidence, for every frame whose foreground looks like a clean plate's.
    Each frame is compared with the ring it would belong to (its own big time group, or the
    neighbouring big groups for a frame of a small group) when it was shot from that ring's
    camera position. evidence["status"]: "plate" (passes with both margins >= plate_margin
    and sits at a ring boundary: the first or last frame of its time group, which includes a
    single frame between rings) or "suspect" (passes, but mid-ring or near a limit: never
    removed automatically)."""
    times = [f.exif.time if f.exif.time is not None else float(i) for i, f in enumerate(frames)]
    live = [i for i in range(len(frames)) if i not in skip]
    if not live:
        return {}
    tg, _ = time_groups([times[i] for i in live], p.gap_factor, p.min_gap_s)
    groups = [[live[j] for j in g] for g in tg]
    big = [g for g in groups if len(g) >= p.min_ring]
    out: dict[int, dict] = {}
    for g in groups:
        is_big = len(g) >= p.min_ring
        for pos, i in enumerate(g):
            boundary = pos == 0 or pos == len(g) - 1
            if is_big:
                refs = [[j for j in g if j != i]]
            else:
                refs = [b for b in big if max(b) < i][-1:] + [b for b in big if min(b) > i][:1]
            disc = (discs or {}).get(i)
            if disc and disc[0] >= p.disc_iou and disc[1] >= p.disc_solidity and refs:
                # dark turntable: BiRefNet calls the empty disc foreground, so the extra-
                # foreground rule fails; the disc's shape alone decides (R2 grouping)
                dd = [
                    (backdrop_distance(sigs[i], np.median(np.stack([sigs[j] for j in r]), 0)), k)
                    for k, r in enumerate(refs)
                ]
                d, k = min((x for x in dd if x[0] == x[0]), default=(float("nan"), 0))
                out[i] = {
                    "by": "disc", "disc_iou": round(disc[0], 3), "disc_solidity": round(disc[1], 3),
                    "backdrop": round(d, 2), "ref": refs[k], "boundary": boundary,
                    "near_limit": False, "plate": True,
                    "status": "plate" if boundary else "suspect",
                    "why_kept": "" if boundary else "mid-ring (not at a time-group boundary)",
                }  # fmt: skip
                continue
            for ref in refs:
                d = backdrop_distance(sigs[i], np.median(np.stack([sigs[j] for j in ref]), 0))
                if not d <= p.frame_same_position:
                    continue
                ev = plate_evidence(fgs[i], [fgs[j] for j in ref], p)
                if ev and ev["plate"]:
                    why = []
                    if not boundary:
                        why.append("mid-ring (not the first or last frame of its time group)")
                    if ev["near_limit"]:
                        why.append(f"within {p.plate_margin * 100:.1f} pp of a limit")
                    status = "suspect" if why else "plate"
                    out[i] = ev | {
                        "backdrop": round(d, 2),
                        "ref": ref,
                        "boundary": boundary,
                        "status": status,
                        "why_kept": "; ".join(why),
                    }
                    break
    return out


def propose_with_aids(
    frames: list[Frame],
    sigs: list[np.ndarray],
    p: GroupParams,
    pos_sigs: list[np.ndarray] | None = None,
    fgs: list[np.ndarray] | None = None,
    charts: dict[int, str] | None = None,
    discs: dict[int, tuple[float, float]] | None = None,
) -> Proposal:
    """`propose` on the frames that aren't capture aids. `charts`: frame index -> note, from
    the aids stage; `fgs`: foreground masks at signature size (plates need them); `discs`:
    frame index -> (ellipse IoU, solidity) of its dark / foreground region (plates on a dark
    turntable). Without aids this is exactly `propose`."""
    charts = charts or {}
    found = (
        find_plates(frames, sigs, fgs, p, set(charts) | dark_frames(sigs, p), discs)
        if fgs is not None
        else {}
    )
    plates = {i: ev for i, ev in found.items() if ev["status"] == "plate"}
    # "plate?" on a mid-ring frame only when the set has a classified plate: on a bare set a
    # thin view (an end-on card) can look like a plate and the proposal stays as before
    # (owner, CP1 review option B); a near-limit frame at a ring boundary is always noted
    suspects = {
        i: ev for i, ev in found.items() if ev["status"] == "suspect" and (plates or ev["boundary"])
    }
    aid_idx = set(charts) | set(plates)
    if not aid_idx:
        prop = propose(frames, sigs, p, pos_sigs)
        _suspect_notes(prop, suspects, frames)
        return prop
    keep = [i for i in range(len(frames)) if i not in aid_idx]
    sub = propose(
        [frames[i] for i in keep],
        [sigs[i] for i in keep],
        p,
        [pos_sigs[i] for i in keep] if pos_sigs is not None else None,
        barriers=[frames[i].exif.time for i in plates if frames[i].exif.time is not None],
    )
    for r in sub.rings:
        r.frames = [keep[i] for i in r.frames]
    prop = Proposal(
        rings=sub.rings,
        excluded={keep[i]: why for i, why in sub.excluded.items()},
        groups=[[keep[i] for i in g] for g in sub.groups],
        cut_s=sub.cut_s,
        details=sub.details,
    )
    for i, note in sorted(charts.items()):
        prop.aids.append(ProposedAid("chart", [i], notes=[note]))
    for i, ev in sorted(plates.items()):
        ref = set(ev.pop("ref"))
        ring = max(
            (r for r in prop.rings if r.mode == "video"),
            key=lambda r: len(ref & set(r.frames)),
            default=None,
        )
        if ring is not None and not ref & set(ring.frames):
            ring = None
        note = f"clean plate: {plate_text(ev)}"
        aid = ProposedAid("clean_plate", [i], ring=ring, notes=[note], evidence=ev)
        if ring is None:
            aid.notes.append("CHECK: no ring found for this plate; set ring = or height =")
        prop.aids.append(aid)
    _suspect_notes(prop, suspects, frames)
    prop.details["aids"] = [
        {
            "kind": a.kind,
            "frames": [frames[i].stem for i in a.frames],
            "ring": a.ring.id if a.ring else "",
            "evidence": a.evidence,
        }
        for a in prop.aids
    ]
    return prop


def _suspect_notes(prop: Proposal, suspects: dict[int, dict], frames: list[Frame]) -> None:
    """Frames that look like plates but may not be one stay in their ring: a CHECK note on
    that ring and a "plate?" row on the grouping sheet."""
    for i, ev in sorted(suspects.items()):
        ev = {k: v for k, v in ev.items() if k != "ref"}
        ring = next((r for r in prop.rings if i in r.frames), None)
        note = (
            f"CHECK: {frames[i].stem} looks like a clean plate ({plate_text(ev)}), but "
            f"{ev['why_kept']}: kept in the ring. If it is a plate, move it to an [[aid]] "
            "section"
        )
        if ring is not None:
            ring.notes.append(note)
        prop.suspects.append(ProposedAid("clean_plate", [i], ring=ring, notes=[note], evidence=ev))
    if prop.suspects:
        prop.details["plate_suspects"] = [
            {
                "frame": frames[a.frames[0]].stem,
                "ring": a.ring.id if a.ring else "",
                "evidence": a.evidence,
            }
            for a in prop.suspects
        ]


def label(
    rings: list[ProposedRing],
    pmedians: list,
    p: GroupParams,
    times: list[float] | None = None,
    barriers: list[float] | None = None,
) -> None:
    """Camera positions, sides (placements), heights and ring ids.

    A new side (placement) starts at a clean plate between two rings (the object was lifted
    off), an object seen flipped from the previous ring's camera position, a camera position
    used again after a ring there closed its turn (the object was turned over at that height),
    or a camera height change: moving the camera can move the object, and nothing in the images
    shows it before the solve. `height_change_keeps_side` restores the old rule, where a height
    change alone kept the side. Heights are named across the whole set by camera elevation from the
    turntable ellipse (low / mid / high), not by order of shooting; levels per side follow."""
    times = times or []
    barriers = sorted(barriers or [])
    positions: list[np.ndarray] = []
    side = 0
    used: dict[int, ProposedRing] = {}  # position -> last ring at it, on the current side
    last: ProposedRing | None = None
    pos_of: dict[int, int] = {}
    for r, m in zip(rings, pmedians, strict=True):
        if r.mode == "image":
            continue
        h = next(
            (k for k, hm in enumerate(positions) if position_distance(m, hm) < p.same_position),
            None,
        )
        if h is None:
            positions.append(m)
            h = len(positions) - 1
        pos_of[id(r)] = h
        plate_between = (
            last is not None
            and bool(times)
            and any(times[max(last.frames)] < b < times[min(r.frames)] for b in barriers)
        )
        if last is None:
            pass
        elif plate_between:
            side += 1
            used = {}
            r.notes.append(
                "new side: a clean plate was shot before this ring (the object was lifted off "
                "the turntable)"
            )
        elif r.flipped_from_previous:
            side += 1
            used = {}
            r.notes.append(
                f"new side: {r.flipped_from_previous} was shot from the previous ring's camera "
                "position but shows this ring's (flipped) object"
            )
        elif h in used:
            prev = used[h]
            if not closed(prev.closure, p):
                # same position again right after an incomplete ring: a restart, same side
                prev.solve = False
                prev.notes.append(
                    "incomplete turn, restarted from the same camera position by the next ring "
                    "at this height: kept for masks and exposure tests, left out of the solve "
                    "(solve = false)"
                )
                r.notes.append("restart of an incomplete ring from the same camera position")
            else:
                side += 1
                used = {}
                r.notes.append(
                    "new side: this camera position was used for a complete turn already, so "
                    "the object was turned over (CHECK if it was a repeated ring)"
                )
        elif p.height_change_keeps_side:
            r.notes.append(
                "same side as the previous ring: the camera height changed, with no sign the "
                "object moved (no clean plate, no flip seen)"
            )
        else:
            side += 1
            used = {}
            r.notes.append(
                "new side: the camera height changed, and the object may have moved with it "
                "(a rotation-axis check after the solve can merge the two placements)"
            )
            r.continues = last
        used[h] = r
        last = r
        r.side = ascii_uppercase[min(side, 25)]
    # heights across the set, by camera elevation
    elev: dict[int, list[float]] = {}
    for r in rings:
        if r.mode == "video":
            elev.setdefault(pos_of[id(r)], [])
            if r.elevation_deg is not None:
                elev[pos_of[id(r)]].append(r.elevation_deg)
    # named by where the camera was (height_names), never by shooting order: a position whose
    # elevation isn't measurable gets a neutral pos<k> instead of borrowing low/high (MSI,
    # 2026-11-26: one unmeasured position sent the whole set to shooting order, and the
    # top-down first ring was called "low")
    hname, level_of, unmeasured = height_names(elev, p.height_gap_deg, p.level_max_deg)
    for r in rings:
        if r.mode == "video" and pos_of[id(r)] in unmeasured:
            r.notes.append(
                "CHECK: camera elevation not measurable (the turntable's rim isn't seen); "
                f"named {hname[pos_of[id(r)]]} by order of shooting: rename it high, mid or level "
                "after looking at it"
            )
    for r in rings:
        if r.mode == "video":
            r.height = hname[pos_of[id(r)]]
    for sd in sorted({r.side for r in rings if r.mode == "video"}):
        rs = [r for r in rings if r.mode == "video" and r.side == sd]
        hs = sorted({level_of[pos_of[id(r)]] for r in rs})
        for r in rs:
            r.level = r.height
            r.level_rank = hs.index(level_of[pos_of[id(r)]]) + 1
    n = Counter()
    for r in rings:
        if r.mode == "image":
            n["O"] += 1
            r.id, r.side, r.height, r.level = f"O{n['O']}", r.side or "", "single", "single"
        else:
            base = f"{r.side}_{r.level}"
            n[base] += 1
            r.id = base if n[base] == 1 else f"{base}_{n[base]}"


def _settings(f: Frame) -> tuple:
    e = f.exif
    return (e.exposure_program, e.iso, e.shutter_s, e.fnumber, e.white_balance, e.color_temperature)


def exposure_notes(rings: list[ProposedRing], frames: list[Frame]) -> None:
    common = Counter(_settings(f) for f in frames).most_common(1)[0][0]
    names = ("mode", "ISO", "shutter", "aperture", "WB", "WB K")
    for r in rings:
        diffs: Counter = Counter()
        for i in r.frames:
            for name, a, b in zip(names, _settings(frames[i]), common, strict=True):
                if a != b:
                    diffs[f"{name} {a} (set: {b})"] += 1
        for d, c in diffs.most_common(3):
            r.notes.append(f"settings differ from the set: {d} on {c}/{len(r.frames)} frames")


# --- grouping.toml ---------------------------------------------------------------------


def _ranges(idx: list[int], frames: list[Frame]) -> list[str]:
    out, start = [], None
    for k, i in enumerate(idx):
        if start is None:
            start = i
        if k + 1 == len(idx) or idx[k + 1] != i + 1:
            a, b = frames[start].stem, frames[i].stem
            out.append(a if a == b else f"{a}-{b}")
            start = None
    return out


def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _elev(e: float | None) -> str:
    return f", camera elevation ~{e:.0f}°" if e is not None else ""


def render_toml(prop: Proposal, frames: list[Frame], generated: str) -> str:
    lines = [
        "# Rings for this project, proposed by `turntable2mesh group` on " + generated + ".",
        "# Edit freely: move frames between rings, rename ids, change sides/heights, exclude",
        "# frames. `frames` are ranges of file names in capture order (inclusive).",
        "# mode: video = a turntable ring (SAM 2 propagation); image = a single frame.",
        "# height: camera position, numbered in shooting order (rings sharing it were shot from",
        "# the same spot). level / level_rank: camera height within the side, by elevation",
        "# (level_rank 1 = lowest). solve = false: masked, but left out of the COLMAP solve.",
        "# continues: the ring shot just before, same face up, only the camera height changed:",
        "# the picker pre-fills this ring's clicks from it; the solve reports if the object moved.",
        '# turn = "part": the ring doesn\'t close its turn (an arc): the gate judges its camera',
        "# path by an arc fit, piece by piece, instead of a closed circle; it still solves.",
        "# When it looks right, set confirmed = true (or run `turntable2mesh prepare --yes`).",
        "",
        "confirmed = false",
        "",
    ]
    for r in prop.rings:
        for n in r.notes:
            lines.append(f"# {n}")
        lines += [
            "[[ring]]",
            f"id = {_q(r.id)}",
            f"side = {_q(r.side)}",
            f"height = {_q(r.height)}",
            f"level = {_q(r.level)}",
            *([f"level_rank = {r.level_rank}"] if r.level_rank else []),
            f"mode = {_q(r.mode)}",
            f"solve = {'true' if r.solve else 'false'}",
            *(['turn = "part"'] if r.part else []),
            *([f"continues = {_q(r.continues.id)}"] if r.continues else []),
            f"frames = [{', '.join(_q(x) for x in _ranges(r.frames, frames))}]",
            f"# {len(r.frames)} frames{_elev(r.elevation_deg)}",
            "",
        ]
    if prop.aids:
        lines += [
            "# Capture aids: never in a ring (not masked, solved or exported). kind: clean_plate",
            "# (empty turntable; ring = the ring it serves, or height = the camera position) or",
            "# chart (colour chart frame). Fix a wrong call here, like a ring.",
            "",
        ]
    for a in prop.aids:
        for n in a.notes:
            lines.append(f"# {n}")
        lines += [
            "[[aid]]",
            f"kind = {_q(a.kind)}",
            f"frames = [{', '.join(_q(x) for x in _ranges(a.frames, frames))}]",
        ]
        if a.kind == "clean_plate" and a.ring is not None:
            lines.append(f"ring = {_q(a.ring.id)}")
        lines.append("")
    for i, why in sorted(prop.excluded.items()):
        lines += ["[[excluded]]", f"frames = [{_q(frames[i].stem)}]", f"reason = {_q(why)}", ""]
    return "\n".join(lines)


class Ring(BaseModel):
    id: str
    side: str = ""
    height: str = ""
    level: str = ""
    level_rank: int | None = None
    mode: Literal["video", "image"] = "video"
    solve: bool = True
    frames: list[str]  # stems, capture order
    continues: str = ""  # ring shot just before when only the camera height changed (a hint)
    turn: Literal["full", "part"] = "full"  # part: doesn't close its turn (validate's arc fit)


class Aid(BaseModel):
    kind: Literal["clean_plate", "chart"]
    frames: list[str]  # stems, capture order
    ring: str = ""  # clean plates: the ring served ...
    height: str = ""  # ... or the camera position (ring height id) served


class Grouping(BaseModel):
    confirmed: bool
    rings: list[Ring]
    excluded: dict[str, str]  # stem -> reason
    unassigned: list[str]
    aids: list[Aid] = []

    @property
    def digest(self) -> str:
        # without aids the digest is the Phase 1 one (previews and caches stay valid)
        # continues is a hint and turn only the gate's judgement: neither is an input upstream
        skip: dict = {"confirmed": True, "rings": {"__all__": {"continues", "turn"}}}
        if not self.aids:
            skip["aids"] = True
        return digest(self.model_dump(exclude=skip))

    def plates_for(self, ring: Ring) -> list[Aid]:
        """Clean plates serving a ring: its own first, then those of its camera position."""
        own = [a for a in self.aids if a.kind == "clean_plate" and a.ring == ring.id]
        by_h = [
            a
            for a in self.aids
            if a.kind == "clean_plate" and not a.ring and a.height and a.height == ring.height
        ]
        return own + by_h


def parse_grouping(text: str, frames: list[Frame]) -> Grouping:
    """Validate a grouping.toml against the project's frames. Raises GroupError."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise GroupError(f"grouping.toml is not valid TOML: {e}") from e
    order = {f.stem: k for k, f in enumerate(frames)}
    stems = [f.stem for f in frames]

    def expand(items: list, where: str) -> list[str]:
        out: list[str] = []
        for it in items:
            if not isinstance(it, str):
                raise GroupError(f"{where}: frames must be strings, got {it!r}")
            a, _, b = it.partition("-") if it.count("-") == 1 and it not in order else (it, "", "")
            for s in (a, b or a):
                if s not in order:
                    raise GroupError(f"{where}: unknown frame '{s}'")
            i, j = order[a], order[b or a]
            if j < i:
                raise GroupError(f"{where}: range '{it}' runs backwards in capture order")
            out += stems[i : j + 1]
        return out

    seen: dict[str, str] = {}
    rings = []
    ids: set[str] = set()
    for k, rd in enumerate(data.get("ring", [])):
        rid = str(rd.get("id", ""))
        where = f"ring {rid or k + 1}"
        if not rid:
            raise GroupError(f"ring #{k + 1} has no id")
        if rid in ids:
            raise GroupError(f"duplicate ring id '{rid}'")
        ids.add(rid)
        fr = expand(rd.get("frames", []), where)
        if not fr:
            raise GroupError(f"{where} has no frames")
        mode = rd.get("mode", "video")
        if mode not in ("video", "image"):
            raise GroupError(f"{where}: mode must be 'video' or 'image', got '{mode}'")
        turn = rd.get("turn", "full")
        if turn not in ("full", "part"):
            raise GroupError(f"{where}: turn must be 'full' or 'part', got '{turn}'")
        if mode == "image" and len(fr) != 1:
            raise GroupError(f"{where}: image mode takes exactly one frame ({len(fr)} given)")
        for s in fr:
            if s in seen:
                raise GroupError(f"frame {s} is in both {seen[s]} and {where}")
            seen[s] = where
        rings.append(
            Ring(
                id=rid,
                side=str(rd.get("side", "")),
                height=str(rd.get("height", "")),
                level=str(rd.get("level", "")),
                level_rank=rd.get("level_rank"),
                mode=mode,
                solve=bool(rd.get("solve", True)),
                frames=sorted(fr, key=order.__getitem__),
                continues=str(rd.get("continues", "")),
                turn=turn,
            )
        )
    aids: list[Aid] = []
    heights = {r.height for r in rings if r.height}
    for k, ad in enumerate(data.get("aid", [])):
        where = f"aid #{k + 1}"
        kind = ad.get("kind")
        if kind not in AID_KINDS:
            raise GroupError(f"{where}: kind must be one of {', '.join(AID_KINDS)}, got {kind!r}")
        fr = expand(ad.get("frames", []), where)
        if not fr:
            raise GroupError(f"{where} has no frames")
        ring, height = str(ad.get("ring", "")), str(ad.get("height", ""))
        if kind == "clean_plate":
            if bool(ring) == bool(height):
                raise GroupError(f"{where}: a clean plate needs ring = or height = (one of them)")
            if ring and ring not in ids:
                raise GroupError(f"{where}: unknown ring '{ring}'")
            if height and height not in heights:
                raise GroupError(f"{where}: no ring has height '{height}'")
        elif ring or height:
            raise GroupError(f"{where}: a chart serves the session; remove ring / height")
        for s in fr:
            if s in seen:
                raise GroupError(f"frame {s} is in both {seen[s]} and {where}")
            seen[s] = where
        aids.append(
            Aid(kind=kind, frames=sorted(fr, key=order.__getitem__), ring=ring, height=height)
        )
    excluded: dict[str, str] = {}
    for k, ex in enumerate(data.get("excluded", [])):
        for s in expand(ex.get("frames", []), f"excluded #{k + 1}"):
            if s in seen:
                raise GroupError(f"frame {s} is in both {seen[s]} and excluded")
            seen[s] = "excluded"
            excluded[s] = str(ex.get("reason", ""))
    if not rings:
        raise GroupError("grouping.toml defines no rings")
    unassigned = [s for s in stems if s not in seen]
    return Grouping(
        confirmed=bool(data.get("confirmed", False)),
        rings=rings,
        excluded=excluded,
        unassigned=unassigned,
        aids=aids,
    )


def load_grouping(project: Project, frames: FramesFile | None = None) -> Grouping:
    if not project.grouping_toml.exists():
        from turntable2mesh.core.pipeline import _MissingStageText

        raise MissingStage(_MissingStageText(
            project, NAME, None, "no grouping.toml yet: run `turntable2mesh prepare` (or `group`)"
        ))  # fmt: skip
    ff = frames or load_frames(project)
    return parse_grouping(project.grouping_toml.read_text(), ff.frames)


def confirm(project: Project) -> Grouping:
    """Set confirmed = true in grouping.toml (after validating it), keeping the user's text."""
    g = load_grouping(project)
    text = project.grouping_toml.read_text()
    lines = text.splitlines()
    for k, ln in enumerate(lines):
        if ln.strip().startswith("confirmed"):
            lines[k] = "confirmed = true"
            break
    else:
        lines.insert(0, "confirmed = true")
    atomic_write_text(project.grouping_toml, "\n".join(lines) + "\n")
    return g.model_copy(update={"confirmed": True})


# --- contact sheet ---------------------------------------------------------------------


def sheet(project: Project, prop: Proposal, frames: list[Frame], out: Path) -> None:
    """One row per ring: first, quarter, middle and last frame; CHECK rings in yellow with
    the first reason; excluded frames in a last row."""
    import textwrap

    tw, th = 300, 200
    rows = []
    for r in prop.rings:
        idx = r.frames
        pick = sorted({idx[0], idx[len(idx) // 4], idx[len(idx) // 2], idx[-1]})
        checks = [n.removeprefix("CHECK: ") for n in r.notes if n.startswith("CHECK")]
        text = [
            r.id,
            f"{r.mode}, {len(idx)} frames",
            f"{frames[idx[0]].stem} to",
            f"{frames[idx[-1]].stem}",
        ]
        if checks:
            text += textwrap.wrap(checks[0], 30)[:4]
        rows.append((text, pick, "yellow" if checks else "white"))
    for a in prop.aids:  # aid rows: the aid frame, then (plates) the ring it serves
        name = "clean plate" if a.kind == "clean_plate" else "chart frame"
        text = [f"AID: {name}", frames[a.frames[0]].stem]
        pick = list(a.frames[:1])
        if a.kind == "clean_plate":
            text.append(f"serves ring {a.ring.id}" if a.ring else "CHECK: no ring found")
            if a.ring is not None:
                rf = a.ring.frames
                pick += [rf[0], rf[len(rf) // 2]]
        text += textwrap.wrap(a.notes[0], 30)[:5] if a.notes else []
        rows.append((text, pick, "cyan" if a.ring is not None or a.kind == "chart" else "yellow"))
    for a in prop.suspects:  # "plate?": looks like a plate, kept in its ring for review
        i = a.frames[0]
        text = ["PLATE? (kept in ring)", frames[i].stem]
        text.append(f"in ring {a.ring.id}" if a.ring else "")
        text += textwrap.wrap(a.evidence.get("why_kept", ""), 30)[:3]
        ev = a.evidence
        text.append(
            f"margins {ev['margin_missing'] * 100:+.1f} / {ev['margin_extra'] * 100:+.1f} pp"
        )
        pick = [i]
        if a.ring is not None:
            k = a.ring.frames.index(i)
            pick += [
                a.ring.frames[(k - 1) % len(a.ring.frames)],
                a.ring.frames[(k + 1) % len(a.ring.frames)],
            ]
        rows.append((text, pick, "cyan"))
    if prop.excluded:
        ex = sorted(prop.excluded)
        text = ["excluded"] + [
            line
            for i in ex[:3]
            for line in textwrap.wrap(f"{frames[i].stem}: {prop.excluded[i]}", 30)[:2]
        ]
        rows.append((text, ex[:4], "yellow"))
    W = 4 * tw + 360
    img = Image.new("RGB", (W, len(rows) * (th + 8)), (24, 24, 24))
    d = ImageDraw.Draw(img)
    for k, (text, pick, colour) in enumerate(rows):
        y = k * (th + 8)
        d.text((8, y + 6), "\n".join(text), fill=colour, font_size=18)
        for j, i in enumerate(pick):
            t = Image.open(project.root / frames[i].ml)
            t.thumbnail((tw, th))
            img.paste(t, (360 + j * tw, y))
            d.text((364 + j * tw, y + 4), frames[i].stem, fill="yellow", font_size=16)
    img.save(out, quality=85)


# --- stage -----------------------------------------------------------------------------


def params_for(project: Project, **overrides) -> GroupParams:
    return GroupParams(**(project.params(NAME) | overrides))


def report_dir(project: Project) -> Path:
    return project.reports_dir / "grouping"


def fg_signature(path: Path) -> np.ndarray:
    """A BiRefNet foreground mask at signature size (for clean-plate detection)."""
    im = Image.open(path).convert("L").resize(SIG_SIZE, Image.BILINEAR)
    return np.asarray(im) > 127


def disc_shape(ml: Path, fg: Path, width: int = 400) -> tuple[float, float]:
    """(ellipse IoU, solidity) of a frame's largest dark-or-foreground region (the turntable,
    plus the object when there is one). An empty turntable is a near-perfect convex ellipse."""
    import cv2
    from scipy import ndimage

    im = Image.open(ml).convert("RGB")
    h = round(width * im.height / im.width)
    rgb = np.asarray(im.resize((width, h)), np.float32)
    f = np.asarray(Image.open(fg).convert("L").resize((width, h))) > 127
    lum = rgb.mean(2)
    bd = float(np.median(lum[~f])) if (~f).any() else 255.0
    m = ndimage.binary_opening(f | (lum < 0.35 * bd), np.ones((3, 3)))
    lab, n = ndimage.label(m)
    if n == 0:
        return 0.0, 0.0
    m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    if len(c) < 5:
        return 0.0, 0.0
    sol = float(m.sum()) / max(float(cv2.contourArea(cv2.convexHull(c))), 1.0)
    e = np.zeros(m.shape, np.uint8)
    cv2.ellipse(e, cv2.fitEllipse(c), 1, -1)
    e = e > 0
    return float((e & m).sum()) / max(float((e | m).sum()), 1.0), sol


def _aid_inputs(
    project: Project, frames: list[Frame]
) -> tuple[list | None, dict[int, str], dict[int, tuple[float, float]] | None]:
    """(foreground signatures or None, chart frames, disc shapes or None) from the backdrop and
    aids stages, when they have run (a Phase 1 project grouped before them has neither)."""
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import aids, backdrop

    fgs = None
    discs = None
    if load_manifest(project, backdrop.NAME) is not None:
        paths = [backdrop.fg_dir(project) / f"{f.stem}.png" for f in frames]
        if all(p.exists() for p in paths):
            fgs = [fg_signature(p) for p in paths]
            discs = {
                k: disc_shape(project.root / f.ml, pp)
                for k, (f, pp) in enumerate(zip(frames, paths, strict=True))
            }
    data = aids.load(project)
    charts = {}
    for k, f in enumerate(frames):
        ch = (data or {}).get("frames", {}).get(f.stem, {}).get("chart") or {}
        if ch.get("found"):
            charts[k] = f"chart found (patch lightness r = {ch.get('lightness_corr', 0):.3f})"
    return fgs, charts, discs


def marker_notes(project: Project, prop: Proposal, frames: list[Frame]) -> None:
    """Per video ring: turntable angles from the markers (turn closure, even steps)."""
    from turntable2mesh.aids import markers as M
    from turntable2mesh.stages import aids, geometry

    data = aids.load(project)
    try:
        layout = M.project_layout(project)
    except M.LayoutError as e:
        log.warning("marker layout: %s", e)
        return
    if data is None or layout is None:
        return
    for r in prop.rings:
        if r.mode != "video":
            continue
        stems = [frames[i].stem for i in r.frames]
        plates = [
            frames[i].stem
            for a in prop.aids
            if a.kind == "clean_plate" and a.ring is r
            for i in a.frames
        ]
        obs = {s: aids.marker_obs(data, s) for s in stems + plates}
        res = geometry.ring_angles(layout, obs, stems)
        r.notes += geometry.angle_notes(res)
        # the turntable diameter checks are the scale stage's (DESIGN.md §4.8)


def _group(project: Project, params: GroupParams) -> UnitOutput:
    ff = load_frames(project)
    frames = ff.frames
    sigs = [signature(project.root / f.ml) for f in frames]
    pos_sigs = [position_signature(project.root / f.ml) for f in frames]
    fgs, charts, discs = _aid_inputs(project, frames)
    prop = propose_with_aids(frames, sigs, params, pos_sigs, fgs, charts, discs)
    marker_notes(project, prop, frames)
    out = report_dir(project)
    out.mkdir(parents=True, exist_ok=True)
    generated = datetime.now().isoformat(timespec="seconds")
    text = render_toml(prop, frames, generated)
    parse_grouping(text, frames)  # the proposal must be valid
    atomic_write_text(out / "proposed.toml", text)
    sheet(project, prop, frames, out / "sheet.jpg")
    details = prop.details | {
        "rings": [
            {
                "id": r.id,
                "mode": r.mode,
                "frames": len(r.frames),
                "level": r.level,
                "elevation_deg": r.elevation_deg,
                "solve": r.solve,
                "notes": r.notes,
            }
            for r in prop.rings
        ],
        "excluded": {frames[i].stem: why for i, why in prop.excluded.items()},
    }
    atomic_write_json(out / "details.json", details)
    checks = sum(any("CHECK" in n for n in r.notes) for r in prop.rings)
    summary = {
        "rings": sum(r.mode == "video" for r in prop.rings),
        "single_frames": sum(r.mode == "image" for r in prop.rings),
        "excluded": len(prop.excluded),
        "time_groups": len(prop.groups),
        "cut_s": round(prop.cut_s, 1),
        "proposal": " ".join(f"{r.id}:{len(r.frames)}" for r in prop.rings),
    }
    if prop.aids:
        summary["aids"] = " ".join(
            f"{a.kind}:{frames[a.frames[0]].stem}" + (f"->{a.ring.id}" if a.ring else "")
            for a in prop.aids
        )
    plates = [a for a in prop.aids if a.kind == "clean_plate"]
    if plates:  # the foreground margins of every classified plate (CP1 review)
        summary["plate_margins"] = {
            frames[a.frames[0]].stem: plate_text(a.evidence) for a in plates
        }
    if prop.suspects:
        summary["plate_suspects"] = {
            frames[a.frames[0]].stem: f"{a.evidence['why_kept']}; {plate_text(a.evidence)}"
            for a in prop.suspects
        }
    return UnitOutput(
        paths=[out / "proposed.toml", out / "sheet.jpg", out / "details.json"],
        warnings=[f"{checks} ring(s) marked CHECK in grouping.toml"] if checks else [],
        summary=summary,
    )


def install_proposal(project: Project, regroup: bool = False) -> str:
    """Copy the proposal to grouping.toml unless the user's file must be kept.
    Returns 'created', 'replaced', 'kept (edited)', 'kept (confirmed)' or 'unchanged'."""
    proposed = (report_dir(project) / "proposed.toml").read_text()
    path = project.grouping_toml
    marker = project.manifests_dir / "grouping.installed"
    if not path.exists():
        atomic_write_text(path, proposed)
        atomic_write_text(marker, digest(proposed))
        return "created"
    current = path.read_text()
    if regroup:
        backup = path.with_name(f"grouping.toml.bak-{datetime.now():%Y%m%d-%H%M%S}")
        backup.write_text(current)
        atomic_write_text(path, proposed)
        atomic_write_text(marker, digest(proposed))
        return f"replaced (old file saved as {backup.name})"
    installed = marker.read_text().strip() if marker.exists() else None
    try:
        confirmed = bool(tomllib.loads(current).get("confirmed", False))
    except tomllib.TOMLDecodeError:
        confirmed = False
    if confirmed:
        return "kept (confirmed)"
    if installed != digest(current):
        return "kept (edited)"
    if current == proposed:
        return "unchanged"
    atomic_write_text(path, proposed)
    atomic_write_text(marker, digest(proposed))
    return "replaced (unedited proposal updated)"


def cache_spec(project: Project, params: GroupParams) -> CacheSpec:
    from turntable2mesh.core.stage import load_manifest

    # local: the proposal is the original set's; photos added later are grouped by `add`
    # (their rings are appended to grouping.toml), so an extended ingest leaves it up to date
    inputs = {"ingest": upstream_digest(project, "ingest", local=True)}
    for stage in ("backdrop", "aids"):  # when they've run (clean plates, charts, markers)
        if load_manifest(project, stage) is not None:
            inputs[stage] = upstream_digest(project, stage, local=True)
    # [turntable] diameter is not an input: only the scale stage reads it (option C)
    return CacheSpec(stage=NAME, version=VERSION, params=params, inputs=inputs, tools={})


def run(project: Project, params: GroupParams | None = None, force: bool = False) -> StageResult:
    params = params or params_for(project)
    return run_cached(
        project, cache_spec(project, params), lambda: _group(project, params), force=force
    )
