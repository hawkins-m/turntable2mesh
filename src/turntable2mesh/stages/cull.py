"""cull (DESIGN.md §4.5): blurred and broken photos, proposed for dropping.

Dry run by default: the stage writes a proposal (frame, ring, reason, score) and a ranked HTML
page with full-resolution crops to 50_reports/cull/. `turntable2mesh cull --apply` drops the
proposals that pass the coverage check: the frames move from their ring to [[excluded]] in
grouping.toml (reason "cull: ..."), and every drop is logged to 50_reports/logs/cull-*.jsonl
like a picker decision. Nothing is deleted; editing grouping.toml back undoes a drop.

Broken (per frame):
  unreadable   the camera JPEG doesn't open or has no end-of-image marker (truncated); the RAW
               doesn't open, or is under `raw_min_size` of the ring's median size
  missing pair a RAW without its JPEG or a JPEG without its RAW, in a set where the other
               frames have both
  exposure     the backdrop (outside the backdrop mask, linear light) more than `exposure_ev`
               off the ring's median
  cut off      the object's mask touches a frame edge along `edge_min_px` or more (full-res
               pixels). Consecutive frames cut off at the same edge are one run (one finding,
               listed per frame). A cut-off frame is flagged and kept; it is proposed for
               dropping only when an estimated `cutoff_drop_share` or more of the object lies
               outside the frame: the object's extent across that edge (its height for the top
               and bottom edges, its width for the sides) against the median of the ring's
               nearest frames not cut at that edge. A thin part past the edge (a spear tip)
               barely shortens the extent; a head or base cut away does. With no uncut frame in
               the ring there is nothing to compare with: flagged, never proposed.
  duplicate    the same photo twice: identical file hash, or a proxy almost identical to the
               previous frame's (difference under `dup_ratio` of the ring's typical step)

Blur (per frame): sharpness inside the object mask only, in tiles of the camera JPEG at full
resolution, compared with the frame's ring neighbours (`neighbours` either side), not with one
global threshold, so the depth-of-field softness every frame of a ring shares cancels out.
Tile score: RMS of the Laplacian over the RMS of the Laplacian after a 2 px Gaussian blur, i.e.
fine over coarse detail. Blur lowers it whatever the amount of detail in the tile (the A7R V
check's Laplacian / standard deviation also fell on plain, sharp views such as an end-on bracket).
A frame is "soft" when its median tile score falls under `soft_ratio` of its neighbours'
median; "motion blur" when its horizontal / vertical fine-over-coarse ratio (the same measure
per axis, second derivatives) falls under `motion_ratio` of its neighbours' (the turntable turns
about a near-vertical axis, so its motion smears horizontally; a horizontal smear barely lowers
the overall score); "partly soft" (information only, never dropped) when `part_frac` of its
tiles score under `soft_ratio` of the neighbours' median tile score. Defaults from planted blur
on a scratch copy of the GPU set (Gaussian σ 1 px: 0.57; 5 px horizontal smear: direction
0.59) against the natural spread on four sets (0.5th percentile: score 0.73-0.90, direction
0.79-0.83), checked on random samples by eye.

Coverage: a drop is allowed only if the ring keeps its angular coverage: no gap between kept
frames over `coverage_gap` × the ring's median step. Angles come from the solve (camera centres
around each ring's orbit) when there is one, else from capture order (equal steps).

Masks: the ring's final object mask when the mask stage has run, else the backdrop mask (the
object on a dark turntable, as BiRefNet gives it on these sets).
"""

from __future__ import annotations

import csv
import html
import json
import logging
import math
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel

from turntable2mesh.core.hashing import atomic_write_json, atomic_write_text, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, StageResult, UnitOutput, load_manifest, run_cached

log = logging.getLogger(__name__)

NAME = "cull"
VERSION = 4  # 4: cut off by edge length in pixels, runs, outside-share drop rule
REASONS = ("unreadable", "missing pair", "exposure", "cut off", "duplicate", "motion blur", "soft")
INFO = ("partly soft",)

Image.MAX_IMAGE_PIXELS = None


class CullParams(BaseModel):
    neighbours: int = 3  # ring neighbours on each side a frame is compared with
    tile_frac: float = 1 / 24  # tile side, as a share of the image's long side (250 px at 6000)
    erode_frac: float = 0.004  # mask erosion before tiling (24 px at 6000): edges excluded
    min_tiles: int = 6  # fewer tiles inside the mask: no blur verdict for the frame
    soft_ratio: float = 0.70  # median tile score / neighbours' median under this: soft
    motion_ratio: float = 0.70  # gx²/gy² / neighbours' under this, with soft: motion blur
    part_frac: float = 0.35  # share of tiles under soft_ratio × neighbours' tiles: partly soft
    exposure_ev: float = 1.0  # "far off": 0.5-0.7 EV backdrop shifts looked normal (sample)
    # full-res px of the mask on one frame edge: the frame is cut off (2 ML px at 1600 px wide
    # on a 61 MP frame, above one-pixel grazes; the Asuka set's spear contacts: 77-261 px)
    edge_min_px: float = 12.0
    # proposed for dropping when this share of the object's extent across the edge is outside:
    # a thin tip barely shortens it (the Asuka spear runs: 0 %), a cut-away head or base shortens
    # it by a fifth or more; 10 % sits between, so a frame missing a real part is caught
    cutoff_drop_share: float = 0.10
    dup_ratio: float = 0.15
    raw_min_size: float = 0.6
    coverage_gap: float = 2.0
    workers: int = 4  # each worker holds one full-resolution frame (~1 GB at 61 MP)


def params_for(project: Project, **overrides) -> CullParams:
    return CullParams(**(project.params(NAME) | overrides))


def report_dir(project: Project) -> Path:
    return project.reports_dir / "cull"


# --- per-frame measures (worker) --------------------------------------------------------


def jpeg_complete(path: Path) -> bool:
    """A JPEG ends with the end-of-image marker (FF D9), allowing trailing padding."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        n = f.tell()
        f.seek(max(0, n - 4096))
        tail = f.read().rstrip(b"\x00")
    return tail.endswith(b"\xff\xd9")


def raw_opens(path: Path) -> str:
    """'' if the RAW opens and its sensor data unpacks, else why not."""
    try:
        import rawpy

        with rawpy.imread(str(path)) as r:
            r.raw_image_visible.shape  # noqa: B018 - forces the unpack
        return ""
    except Exception as e:  # noqa: BLE001 - any decoder failure means unreadable
        return f"{type(e).__name__}: {e}"


def tile_scores(gray: np.ndarray, mask: np.ndarray, tile: int) -> tuple[np.ndarray, float, list]:
    """(tile scores, gx²/gy² ratio, tile centres) inside `mask` (same size as `gray`, 0-1)."""
    import cv2

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(0), float("nan"), []
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = gray[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    # the same at a coarser scale: blur lowers fine / coarse, whatever the amount of detail
    lap2 = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 2.0), cv2.CV_32F, ksize=3)
    ex2 = ey2 = 0.0
    gb = cv2.GaussianBlur(g, (0, 0), 2.0)
    # per axis, fine / coarse second derivative: a horizontal smear lowers x, not y
    gx, gx2 = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 2, 0, ksize=3)
    gy, gy2 = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 2, ksize=3)
    out, ex, ey, xy = [], 0.0, 0.0, []
    for ty in range(0, g.shape[0] - tile + 1, tile):
        for tx in range(0, g.shape[1] - tile + 1, tile):
            sl = np.s_[ty : ty + tile, tx : tx + tile]
            if m[sl].mean() < 0.9:
                continue
            sd = float(g[sl].std())
            if sd < 0.01:  # flat tile: no edges to judge
                continue
            coarse = float(np.sqrt((lap2[sl] ** 2).mean()))
            if coarse < 1e-4:
                continue
            out.append(float(np.sqrt((lap[sl] ** 2).mean())) / coarse)
            xy.append((int(x0 + tx + tile // 2), int(y0 + ty + tile // 2)))
            ex += float((gx[sl] ** 2).mean())
            ey += float((gy[sl] ** 2).mean())
            ex2 += float((gx2[sl] ** 2).mean())
            ey2 += float((gy2[sl] ** 2).mean())
    ok = min(ey, ex2, ey2) > 0
    ratio = math.sqrt((ex / ex2) / (ey / ey2)) if ok else float("nan")
    return np.array(out, np.float32), ratio, xy


def measure(job: dict) -> dict:
    """Everything per frame that needs pixels. Runs in a worker process."""
    import cv2
    from scipy import ndimage as ndi

    res: dict[str, Any] = {"stem": job["stem"], "broken": []}
    jpg = Path(job["jpg"]) if job["jpg"] else None
    if jpg is not None and not jpg.exists():
        res["broken"].append(("unreadable", f"{jpg.name} missing"))
        jpg = None
    if jpg is not None and not jpeg_complete(jpg):
        res["broken"].append(("unreadable", f"{jpg.name} truncated (no end-of-image marker)"))
    if job["raw"]:
        why = raw_opens(Path(job["raw"])) if Path(job["raw"]).exists() else "missing"
        if why:
            res["broken"].append(("unreadable", f"RAW: {why}"))
    gray = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE) if jpg is not None else None
    if gray is None:
        if jpg is not None:
            res["broken"].append(("unreadable", f"{jpg.name} doesn't decode"))
        gray = cv2.imread(job["proxy"], cv2.IMREAD_GRAYSCALE)
        res["sharp_source"] = "proxy"
    else:
        res["sharp_source"] = "jpeg"
    h, w = gray.shape
    m_small = np.asarray(Image.open(job["mask"]).convert("L")) > 127
    mh, mw = m_small.shape
    res["edge"] = edge_share(m_small)
    res["edge_px"], res["extent"] = edge_pixels(m_small, w / mw)
    er = max(1, round(job["erode_frac"] * max(mh, mw)))
    me = ndi.binary_erosion(m_small, iterations=er)
    mask = cv2.resize(me.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    tile = max(32, round(job["tile_frac"] * max(h, w)))
    sc, ratio, xy = tile_scores(gray.astype(np.float32) / 255.0, mask, tile)
    res |= {"tiles": sc.tolist(), "gxgy": ratio, "tile_px": tile, "size": [w, h]}
    # backdrop exposure, linear light, on the proxy outside the backdrop mask
    prx = np.asarray(Image.open(job["proxy"]).convert("L"), np.float32) / 255.0
    fg = np.asarray(Image.open(job["fg"]).convert("L").resize(prx.shape[::-1])) > 127
    lin = np.where(prx <= 0.04045, prx / 12.92, ((prx + 0.055) / 1.055) ** 2.4)
    res["backdrop"] = float(np.median(lin[~fg])) if (~fg).any() else float("nan")
    th = np.asarray(Image.open(job["proxy"]).convert("L").resize((256, 171)), np.float32)
    res["thumb"] = th.tolist()
    res["worst_xy"] = list(xy[int(np.argmin(sc))]) if len(sc) else [w // 2, h // 2]
    return res


def edge_share(mask: np.ndarray) -> float:
    """Share of the mask's outline lying on the frame edge."""
    from scipy import ndimage as ndi

    if not mask.any():
        return 0.0
    outline = mask & ~ndi.binary_erosion(mask)
    on_edge = outline[0].sum() + outline[-1].sum() + outline[:, 0].sum() + outline[:, -1].sum()
    return float(on_edge / max(1, outline.sum()))


EDGES = ("top", "bottom", "left", "right")
_AXIS = {"top": "h", "bottom": "h", "left": "w", "right": "w"}  # extent across each edge


def edge_pixels(mask: np.ndarray, scale: float = 1.0) -> tuple[dict, dict]:
    """({edge: mask pixels lying on that frame edge}, {"w", "h": the mask's bounding-box size}),
    both in full-resolution pixels (`scale` = full-res width / mask width)."""
    px = {
        "top": float(mask[0].sum()) * scale,
        "bottom": float(mask[-1].sum()) * scale,
        "left": float(mask[:, 0].sum()) * scale,
        "right": float(mask[:, -1].sum()) * scale,
    }
    if not mask.any():
        return px, {"w": 0.0, "h": 0.0}
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    ext = {"w": float(xs[-1] - xs[0] + 1) * scale, "h": float(ys[-1] - ys[0] + 1) * scale}
    return px, ext


def _runs(on: list[bool], closed: bool) -> list[list[int]]:
    """Index runs of consecutive True; on a closed ring a run may wrap past the last frame."""
    n = len(on)
    if all(on):
        return [list(range(n))]
    segs, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            segs.append(list(range(i, j + 1)))
            i = j + 1
        else:
            i += 1
    if closed and len(segs) > 1 and segs[0][0] == 0 and segs[-1][-1] == n - 1:
        segs[0] = segs.pop() + segs[0]
    return segs


def cutoff_findings(stems: list[str], m: dict[str, dict], p: CullParams, closed: bool
                    ) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """(per-frame rows, runs) for frames whose object touches a frame edge (module docstring).
    Rows carry `run` (the run's id), `edge`, `edge_px`, `outside` (estimated share outside, or
    None) and `info` (True: flagged, not proposed)."""
    n = len(stems)
    rows: list[dict] = []
    runs: list[dict] = []
    for e in EDGES:
        px = [float((m[s].get("edge_px") or {}).get(e, 0.0)) for s in stems]
        on = [v >= p.edge_min_px for v in px]
        if not any(on):
            continue
        ax = _AXIS[e]
        ext = [float((m[s].get("extent") or {}).get(ax, 0.0)) for s in stems]
        free = [k for k in range(n) if not on[k] and ext[k] > 0]
        for seg in _runs(on, closed):
            rid = f"{e}:{stems[seg[0]]}"
            label = f"{stems[seg[0]]}-{stems[seg[-1]]}" if len(seg) > 1 else stems[seg[0]]
            run = {"id": rid, "edge": e, "first": stems[seg[0]], "last": stems[seg[-1]],
                   "frames": len(seg), "stems": [stems[k] for k in seg],
                   "max_edge_px": round(max(px[k] for k in seg), 1)}  # fmt: skip
            outs = []
            for k in seg:

                def dist(j: int, k: int = k) -> int:
                    d = abs(j - k)
                    return min(d, n - d) if closed else d

                near = sorted(free, key=dist)[: 2 * p.neighbours]
                ref = float(np.median([ext[j] for j in near])) if near else 0.0
                out = max(0.0, 1.0 - ext[k] / ref) if ref > 0 else None
                outs.append(out)
                drop = out is not None and out >= p.cutoff_drop_share
                est = (f"about {out:.0%} of its {'height' if ax == 'h' else 'width'} outside "
                       f"(the ring's nearest uncut frames: {len(near)})" if out is not None
                       else "no uncut frame in the ring to compare with")  # fmt: skip
                rows.append({
                    "stem": stems[k],
                    "reason": "cut off",
                    "score": (out / p.cutoff_drop_share if out is not None else 0.0) + 0.01,
                    "detail": f"{e} edge: {px[k]:.0f} px of the object on the edge; run {label} "
                              f"({len(seg)} frame{'s' if len(seg) > 1 else ''}); {est}",
                    "run": rid, "edge": e, "edge_px": round(px[k], 1),
                    "outside": None if out is None else round(out, 4), "info": not drop,
                })  # fmt: skip
            known = [o for o in outs if o is not None]
            run["max_outside"] = round(max(known), 4) if known else None
            runs.append(run)
    return rows, runs


# --- ring-level verdicts ------------------------------------------------------------------


def neighbours(i: int, n: int, k: int, closed: bool) -> list[int]:
    out = []
    for d in range(1, k + 1):
        for j in (i - d, i + d):
            if closed:
                out.append(j % n)
            elif 0 <= j < n:
                out.append(j)
    return [j for j in dict.fromkeys(out) if j != i]


def ring_verdicts(
    stems: list[str],
    m: dict[str, dict],
    p: CullParams,
    closed: bool,
    sizes: dict[str, int],
    hashes: dict[str, str],
) -> list[dict]:
    """One row per finding: {stem, reason, score, detail}. score: higher = worse."""
    rows: list[dict] = []
    n = len(stems)
    med = [
        float(np.median(m[s]["tiles"])) if len(m[s]["tiles"]) >= p.min_tiles else math.nan
        for s in stems
    ]
    bd = np.array([m[s]["backdrop"] for s in stems])
    bd_med = float(np.nanmedian(bd)) if np.isfinite(bd).any() else math.nan
    th = [np.asarray(m[s]["thumb"], np.float32) for s in stems]
    steps = [float(np.abs(th[i] - th[i - 1]).mean()) for i in range(1, n)]
    step_med = float(np.median(steps)) if steps else math.nan
    raw_sizes = [sizes[s] for s in stems if sizes.get(s)]
    raw_med = float(np.median(raw_sizes)) if raw_sizes else math.nan
    for i, s in enumerate(stems):
        for reason, detail in m[s]["broken"]:
            rows.append({"stem": s, "reason": reason, "score": 10.0, "detail": detail})
        if sizes.get(s) and raw_med and sizes[s] < p.raw_min_size * raw_med:
            rows.append(
                {
                    "stem": s,
                    "reason": "unreadable",
                    "score": 5.0,
                    "detail": f"RAW {sizes[s] / raw_med:.0%} of the ring's median size",
                }
            )
        if math.isfinite(bd[i]) and math.isfinite(bd_med) and bd[i] > 0 and bd_med > 0:
            ev = math.log2(bd[i] / bd_med)
            if abs(ev) > p.exposure_ev:
                rows.append(
                    {
                        "stem": s,
                        "reason": "exposure",
                        "score": abs(ev) / p.exposure_ev,
                        "detail": f"backdrop {ev:+.2f} EV from the ring's median",
                    }
                )
        nb = neighbours(i, n, p.neighbours, closed)
        if i > 0:
            if hashes.get(s) and hashes.get(s) == hashes.get(stems[i - 1]):
                rows.append(
                    {
                        "stem": s,
                        "reason": "duplicate",
                        "score": 10.0,
                        "detail": f"same file as {stems[i - 1]}",
                    }
                )
            elif step_med > 0 and steps[i - 1] < p.dup_ratio * step_med:
                rows.append(
                    {
                        "stem": s,
                        "reason": "duplicate",
                        "score": p.dup_ratio * step_med / max(steps[i - 1], 1e-6),
                        "detail": f"proxy differs from {stems[i - 1]} by "
                        f"{steps[i - 1] / step_med:.0%} of the ring's step",
                    }
                )
        # blur against the neighbours
        nbm = [med[j] for j in nb if math.isfinite(med[j])]
        if not math.isfinite(med[i]) or len(nbm) < 2:
            continue
        ref = float(np.median(nbm))
        rel = med[i] / ref
        m[s]["sharp_rel"] = rel
        gx = [m[stems[j]]["gxgy"] for j in nb if math.isfinite(m[stems[j]]["gxgy"])]
        dir_rel = m[s]["gxgy"] / float(np.median(gx)) if gx and math.isfinite(m[s]["gxgy"]) else 1
        m[s]["dir_rel"] = dir_rel
        detail = (
            f"sharpness {rel:.0%} of its neighbours' (horizontal/vertical {dir_rel:.0%} of theirs)"
        )
        if dir_rel < p.motion_ratio:
            rows.append(
                {
                    "stem": s,
                    "reason": "motion blur",
                    "score": p.motion_ratio / dir_rel,
                    "detail": detail,
                }
            )
        elif rel < p.soft_ratio:
            rows.append(
                {
                    "stem": s,
                    "reason": "soft",
                    "score": p.soft_ratio / rel,
                    "detail": f"sharpness {rel:.0%} of its neighbours' "
                    f"(horizontal/vertical detail {dir_rel:.0%} of theirs)",
                }
            )
        else:
            pool = np.concatenate([np.asarray(m[stems[j]]["tiles"]) for j in nb])
            t = np.asarray(m[s]["tiles"])
            low = float((t < p.soft_ratio * float(np.median(pool))).mean())
            if low > p.part_frac:
                rows.append(
                    {
                        "stem": s,
                        "reason": "partly soft",
                        "score": low / p.part_frac,
                        "detail": f"{low:.0%} of its tiles under {p.soft_ratio:.0%} of the "
                        "neighbours' median tile",
                    }
                )
    rows += cutoff_findings(stems, m, p, closed)[0]
    return rows


def ring_angles(project: Project, stems: list[str]) -> tuple[np.ndarray, bool]:
    """(angle of each frame in radians, unwrapped in capture order; closed turn?). From the
    solve's camera centres when there is a full-res model, else equal steps."""
    try:
        from turntable2mesh.stages import scale as S

        model = S._model(project)
    except Exception:  # noqa: BLE001 - no model: fall back to capture order
        model = None
    if model is not None:
        by = model.by_name()
        ims = [by.get(f"{s}.jpg") for s in stems]
        if sum(im is not None for im in ims) >= 6:
            c = np.array([im.center for im in ims if im is not None])
            centre, nrm, _, _ = S.orbit_circle(c)
            e1 = np.cross(nrm, [1.0, 0, 0] if abs(nrm[0]) < 0.9 else [0, 1.0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nrm, e1)
            a = []
            for im in ims:
                if im is None:
                    a.append(math.nan)
                    continue
                v = np.asarray(im.center) - centre
                a.append(math.atan2(float(v @ e2), float(v @ e1)))
            a = np.array(a)
            ok = np.isfinite(a)
            a[ok] = np.unwrap(a[ok])
            span = abs(a[ok][-1] - a[ok][0]) if ok.sum() > 1 else 0
            step = span / max(1, ok.sum() - 1)
            return a, span + step >= 2 * math.pi * 0.97
    n = len(stems)
    return np.arange(n, dtype=float) * (2 * math.pi / max(n, 1)), True


def coverage_ok(angles: np.ndarray, keep: list[bool], k: int, closed: bool, limit: float) -> bool:
    """May frame k be dropped from the kept set? The gap it leaves between its kept neighbours
    (by angle) must stay within `limit` × the ring's median step. Gaps the ring already has
    elsewhere (numbering holes) don't block it."""
    fin = np.isfinite(angles)
    if not fin[k]:
        return True  # not in the solve: dropping it changes no solved coverage
    allv = np.sort(angles[fin])
    kept = np.array(keep) & fin
    kept[k] = False
    a = np.sort(angles[kept])
    if len(a) < 3 or len(allv) < 3:
        return False
    step = float(np.median(np.abs(np.diff(allv))))
    x = angles[k]
    lo, hi = a[a < x], a[a > x]
    if len(lo) and len(hi):
        gap = hi[0] - lo[-1]
    elif closed:
        gap = (hi[0] if len(hi) else a[0] + 2 * math.pi) - (
            lo[-1] if len(lo) else a[-1] - 2 * math.pi
        )
    else:
        return True  # the end of an open ring: no gap is created inside it
    return float(gap) <= limit * step + 1e-9


# --- the stage ----------------------------------------------------------------------------


def _mask_for(project: Project, ring: str, stem: str) -> Path:
    from turntable2mesh.stages import backdrop, mask

    fin = mask.ring_dir(project, ring) / "final" / f"{stem}.png"
    return fin if fin.exists() else backdrop.fg_dir(project) / f"{stem}.png"


def cache_spec(project: Project, p: CullParams) -> CacheSpec:
    from turntable2mesh.core.sources import load_sources
    from turntable2mesh.core.stage import data_digest
    from turntable2mesh.stages import group
    from turntable2mesh.stages.ingest import NAME as INGEST

    g = group.load_grouping(project)
    inputs = {"sources": load_sources(project).digest, "grouping": g.digest}
    for st in (INGEST, "backdrop", "solve"):
        m = load_manifest(project, st)
        if m is not None:
            inputs[st] = data_digest(project, m)
    for r in g.rings:
        m = load_manifest(project, "mask", r.id)
        if m is not None:
            inputs[f"mask.{r.id}"] = data_digest(project, m)
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=p.model_copy(update={"workers": 0}),
        inputs=inputs,
        tools={},
    )


def run(project: Project, params: CullParams | None = None, force: bool = False) -> StageResult:
    p = params or params_for(project)
    return run_cached(project, cache_spec(project, p), lambda: _body(project, p), force=force)


def _body(project: Project, p: CullParams) -> UnitOutput:
    from turntable2mesh.core.sources import load_sources
    from turntable2mesh.stages import backdrop
    from turntable2mesh.stages.group import load_grouping
    from turntable2mesh.stages.ingest import load_frames

    src = load_sources(project)
    by_rel = {f.rel: f for f in src.files}
    frames = {f.stem: f for f in load_frames(project).frames}
    g = load_grouping(project)
    any_pairs = sum(1 for f in frames.values() if f.raw and f.image) > len(frames) / 2
    jobs, ring_of = [], {}
    for r in g.rings:
        if r.mode != "video":
            continue
        for s in r.frames:
            f = frames[s]
            ring_of[s] = r.id
            jobs.append(
                {
                    "stem": s,
                    "jpg": str(src.path(project, f.image)) if f.image else "",
                    "raw": str(src.path(project, f.raw)) if f.raw else "",
                    "proxy": str(project.root / f.proxy),
                    "fg": str(backdrop.fg_dir(project) / f"{s}.png"),
                    "mask": str(_mask_for(project, r.id, s)),
                    "tile_frac": p.tile_frac,
                    "erode_frac": p.erode_frac,
                }
            )
    if p.workers > 0:
        import multiprocessing as mp

        with ProcessPoolExecutor(p.workers, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(measure, jobs))
    else:
        res = [measure(j) for j in jobs]
    m = {r["stem"]: r for r in res}
    sizes = {s: by_rel[frames[s].raw].size for s in m if frames[s].raw in by_rel}
    hashes = {s: by_rel[frames[s].image or frames[s].raw].sha256 for s in m}
    rows: list[dict] = []
    cut_runs: list[dict] = []
    for r in g.rings:
        if r.mode != "video":
            continue
        angles, closed = ring_angles(project, r.frames)
        rr = ring_verdicts(r.frames, m, p, closed, sizes, hashes)
        for s in r.frames:
            f = frames[s]
            if any_pairs and not (f.raw and f.image):
                rr.append(
                    {
                        "stem": s,
                        "reason": "missing pair",
                        "score": 10.0,
                        "detail": "RAW only" if f.raw else "JPEG only",
                    }
                )
        for x in rr:
            x["ring"] = r.id
        # coverage: drop worst first while the ring keeps its coverage
        keep = [True] * len(r.frames)
        idx = {s: k for k, s in enumerate(r.frames)}
        worst: dict[str, dict] = {}
        for x in rr:
            if x["reason"] in INFO or x.get("info"):
                continue
            if x["stem"] not in worst or x["score"] > worst[x["stem"]]["score"]:
                worst[x["stem"]] = x
        for x in sorted(worst.values(), key=lambda x: -x["score"]):
            k = idx[x["stem"]]
            if coverage_ok(angles, keep, k, closed, p.coverage_gap):
                keep[k] = False
        for x in rr:
            flagged = x["reason"] in INFO or x.get("info")
            x["drop"] = not flagged and not keep[idx[x["stem"]]]
            if x["reason"] == "cut off" and x.get("info"):
                x["kept_why"] = ("cut part small" if x.get("outside") is not None
                                 else "nothing to compare with")  # fmt: skip
            elif not flagged and keep[idx[x["stem"]]]:
                x["kept_why"] = "coverage"
        for run in cutoff_findings(r.frames, m, p, closed)[1]:
            run["ring"] = r.id
            run["drops"] = sorted({x["stem"] for x in rr if x.get("run") == run["id"]
                                   and x["drop"]})  # fmt: skip
            cut_runs.append(run)
        rows += rr
    rows.sort(key=lambda x: (-x["score"], x["stem"]))
    out = report_dir(project)
    out.mkdir(parents=True, exist_ok=True)
    measures = {s: {k: v for k, v in r.items() if k not in ("thumb",)} for s, r in m.items()}
    for v in measures.values():
        t = np.asarray(v.pop("tiles"))
        v["tile_median"] = float(np.median(t)) if len(t) else None
        v["n_tiles"] = int(len(t))
        v["ring"] = ring_of[v["stem"]]
    atomic_write_json(out / "measures.json", measures)
    with open(out / "proposal.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "ring", "reason", "score", "drop", "detail"])
        for x in rows:
            w.writerow(
                [
                    x["stem"],
                    x["ring"],
                    x["reason"],
                    f"{x['score']:.2f}",
                    x["drop"],
                    x["detail"] + (f" (kept: {x['kept_why']})" if x.get("kept_why") else ""),
                ]
            )
    atomic_write_json(out / "proposal.json", rows)
    write_page(project, rows, m, frames, src, out)
    counts: dict[str, int] = {}
    for x in rows:
        if x["reason"] != "cut off":
            counts[x["reason"]] = counts.get(x["reason"], 0) + 1
    if cut_runs:
        counts["cut off"] = len(cut_runs)  # a run of frames is one finding
    atomic_write_json(out / "cut_off_runs.json", cut_runs)
    drops = sorted({x["stem"] for x in rows if x["drop"]})
    summary = {
        "frames": len(m),
        "findings": sum(counts.values()),
        "by_reason": counts,
        "cut_off_runs": [{k: v for k, v in r.items() if k != "stems"} for r in cut_runs],
        "cut_off_frames": sum(r["frames"] for r in cut_runs),
        "proposed_drops": len(drops),
        "drop_frames": drops,
        "html": project.rel(out / "index.html"),
    }
    return UnitOutput(
        paths=[
            out / "proposal.csv",
            out / "proposal.json",
            out / "measures.json",
            out / "cut_off_runs.json",
            out / "index.html",
            out / "crops",
        ],
        summary=summary,
    )


def write_page(project, rows, m, frames, src, out: Path) -> None:
    """Ranked HTML page: each finding with a full-res crop of the frame (its softest tile for
    blur, the whole frame scaled for the rest) next to the same crop of its ring neighbour."""
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    for old in crops.iterdir():
        old.unlink()
    from turntable2mesh.stages.group import load_grouping

    rings = {r.id: r.frames for r in load_grouping(project).rings}
    # a run of cut-off frames is one entry: its worst frame (rows are sorted worst first)
    run_frames: dict[tuple, list[str]] = {}
    shown = []
    for x in rows:
        if x.get("run"):
            key = (x["ring"], x["run"])
            if key in run_frames:
                run_frames[key].append(x["stem"])
                continue
            run_frames[key] = [x["stem"]]
        shown.append(x)
    rows = shown
    items = []
    for k, x in enumerate(rows):
        s = x["stem"]
        fr = rings[x["ring"]]
        i = fr.index(s)
        nb = fr[i - 1] if i > 0 else (fr[1] if len(fr) > 1 else s)
        tiles = []
        for stem in (s, nb):
            f = frames[stem]
            path = src.path(project, f.image) if f.image else project.root / f.proxy
            name = f"{k:03d}_{stem}.jpg"
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    if x["reason"] in ("soft", "motion blur", "partly soft"):
                        box = _tile_box(m[s], im.size)
                        im = im.crop(box)
                    else:
                        im.thumbnail((900, 900))
                    im.save(crops / name, quality=88)
                tiles.append((stem, name))
            except Exception as e:  # noqa: BLE001 - an unreadable frame is itself a finding
                tiles.append((stem, f"(no image: {html.escape(str(e))})"))
        items.append((x, tiles))
    parts = [
        "<!doctype html><meta charset=utf-8><title>Cull proposal</title>",
        "<style>body{font:14px sans-serif;background:#1d1d1d;color:#ddd;margin:16px}"
        "img{max-width:46vw;border:1px solid #444}.r{margin:18px 0;border-top:1px solid #333}"
        ".d{color:#e6a23c}.k{color:#8c8}</style>",
        f"<h1>Cull proposal: {html.escape(project.name)}</h1>",
        f"<p>{len(rows)} findings (a run of cut-off frames counts once), ranked worst first. "
        "Dry run: nothing is dropped until "
        "<code>turntable2mesh cull --apply</code>. Left: the frame; right: the same crop of its "
        "ring neighbour. Blur crops are the frame's softest tile at full resolution.</p>",
    ]
    for x, tiles in items:
        tag = (
            "<span class=d>drop</span>"
            if x["drop"]
            else "<span class=k>kept (" + html.escape(x.get("kept_why", "information")) + ")</span>"
        )
        imgs = "".join(
            f"<figure style='display:inline-block;margin:4px'><img src='crops/{n}'>"
            f"<figcaption>{html.escape(st)}</figcaption></figure>"
            if not n.startswith("(")
            else f"<p>{html.escape(st)} {n}</p>"
            for st, n in tiles
        )
        run = ""
        if x.get("run"):
            fr = sorted(run_frames[(x["ring"], x["run"])], key=rings[x["ring"]].index)
            run = (f"<p>Run of {len(fr)} frame{'s' if len(fr) > 1 else ''} cut off at the "
                   f"{html.escape(x['edge'])} edge (shown: the worst): "
                   f"{html.escape(', '.join(fr))}</p>")  # fmt: skip
        parts.append(
            f"<div class=r><h3>{html.escape(x['stem'])} · {html.escape(x['ring'])} · "
            f"{html.escape(x['reason'])} · score {x['score']:.2f} · {tag}</h3>"
            f"<p>{html.escape(x['detail'])}</p>{run}{imgs}</div>"
        )
    atomic_write_text(out / "index.html", "\n".join(parts))


def _tile_box(meas: dict, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """A 1000 px full-res crop centred on the frame's softest tile."""
    w, h = size
    cx, cy = meas.get("worst_xy", [w // 2, h // 2])
    c = 500
    x0, y0 = min(max(0, cx - c), max(0, w - 2 * c)), min(max(0, cy - c), max(0, h - 2 * c))
    return (x0, y0, min(w, x0 + 2 * c), min(h, y0 + 2 * c))


# --- apply --------------------------------------------------------------------------------


_PUT_BACK = re.compile(r"^\s*#\s*(\S+) put back on \S+ \(was excluded: cull:", re.M)


def kept_by_hand(grouping_text: str) -> set[str]:
    """Frames put back into a ring after a cull drop (the note `group-edit include` leaves in
    the ring: "# DSC01056 put back on 2026-12-13 (was excluded: cull: ...)"). `apply` leaves
    them in their ring; the Groups screen reads them as kept by hand."""
    return set(_PUT_BACK.findall(grouping_text))


def drop_reason(row: dict) -> str:
    """The [[excluded]] reason of a cull drop, as `apply` writes it."""
    return f"cull: {row['reason']} ({row['detail']})"


def findings(project: Project) -> dict[str, dict]:
    """The last proposal's worst finding per frame (a drop before information), {} before the
    stage has run. Information-only findings (partly soft) are included."""
    f = report_dir(project) / "proposal.json"
    if not f.is_file():
        return {}
    worst: dict[str, dict] = {}
    for x in json.loads(f.read_text()):
        k = (bool(x["drop"]), x["score"])
        w = worst.get(x["stem"])
        if w is None or k > (bool(w["drop"]), w["score"]):
            worst[x["stem"]] = x
    return worst


def apply(project: Project) -> list[str]:
    """Drop the current proposal's drops: move them to [[excluded]] in grouping.toml and log
    each to 50_reports/logs/cull-*.jsonl. A frame put back by hand after a cull drop stays in
    its ring (kept_by_hand). Returns the dropped frames."""
    from turntable2mesh.core.editlog import EditLog
    from turntable2mesh.stages import group

    rows = json.loads((report_dir(project) / "proposal.json").read_text())
    kept = kept_by_hand(project.grouping_toml.read_text())
    worst: dict[str, dict] = {}
    for x in rows:
        if x["stem"] in kept:
            continue
        if x["drop"] and (x["stem"] not in worst or x["score"] > worst[x["stem"]]["score"]):
            worst[x["stem"]] = x
    if kept & {x["stem"] for x in rows if x["drop"]}:
        log.info("cull: kept by hand, not dropped: %s",
                 ", ".join(sorted(kept & {x["stem"] for x in rows if x["drop"]})))  # fmt: skip
    if not worst:
        return []
    from turntable2mesh.core.click_format import ensure_converted

    ensure_converted(project)  # clicks keyed by photo before rings lose frames (format 2)
    text = project.grouping_toml.read_text()
    from turntable2mesh.stages.ingest import load_frames

    frames = load_frames(project).frames
    order = {f.stem: k for k, f in enumerate(frames)}
    g = group.parse_grouping(text, frames)
    new_frames = {r.id: [s for s in r.frames if s not in worst] for r in g.rings}
    out, cur = [], None
    for ln in text.splitlines():
        st = ln.strip()
        if st.startswith("[["):
            cur = None
        if st.startswith("id =") and cur is None:
            cur = st.split("=", 1)[1].strip().strip('"')
        if st.startswith("frames =") and cur in new_frames:
            idx = [order[s] for s in new_frames[cur]]
            ln = "frames = [" + ", ".join(group._q(x) for x in group._ranges(idx, frames)) + "]"
        out.append(ln)
    elog = EditLog(project.reports_dir, "cull", prefix="cull")
    elog.event("session_start", frames=len(worst))
    for s, x in sorted(worst.items()):
        out += [
            "",
            "[[excluded]]",
            f"frames = [{group._q(s)}]",
            f"reason = {group._q(drop_reason(x))}",
        ]
        ring = next(r for r in g.rings if s in r.frames)
        elog.event(
            "drop",
            ring=ring.id,
            frame=ring.frames.index(s),
            stem=s,
            reason=x["reason"],
            score=round(x["score"], 3),
            detail=x["detail"],
        )
    new = "\n".join(out) + "\n"
    group.parse_grouping(new, frames)  # validate before writing
    backup = project.grouping_toml.with_name(f"grouping.toml.bak-cull-{digest(text)[:8]}")
    backup.write_text(text)
    atomic_write_text(project.grouping_toml, new)
    elog.event("session_end", dropped=sorted(worst), backup=backup.name)
    return sorted(worst)
