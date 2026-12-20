"""Flag list (DESIGN.md §4.7): the frames that need a human, defined by harm to the outputs.

Classes:
  A  turntable or background kept: always flagged. Two independent tests, either one flags:
     A1  the mask edge runs along the turntable's outline for >= rim_frac of it (an object's
         outline crosses the rim; a kept pocket or sliver follows it; `qa.checks.rim_run`);
     A3  the frame itself observed >= a3_min solved points that most other frames' masks
         remove (turntable features triangulate; a frame only observes what it keeps).
         Measured 2026-12-13: a turntable kept on one frame only gives A3 nothing (its features
         match no other frame, so they form no track).
     A4  the frame keeps >= a4_frac of the turntable region in pixels that fewer than a4_q of
         the ring's other frames keep (`kept_unusual`): a kept turntable whose edge isn't on the
         rim (A1's blind spot), whole or in part. Masks only, at 1/a4_scale size.
     Marked untrusted unless the ring's turntable region comes from a clean plate.
  B  a coverage hole: the same 3D points dropped on >= n_consecutive consecutive frames of a
     ring, counting only points that no other ring observed (audit with point IDs). Flagged.
  C  any other audit drop (isolated, or covered by another ring). Information only, for
     masks-folder and transparent RGBA outputs alike (a random check
     of 30 unfilled figure drops found 29 turntable or shadow, and the one object point
     renders filled from other views). C rows stay on the list, below A and B, with zooms.

  R  (projects with added photos only) a frame of a solved ring that didn't register: it is
     left out of every output; information, at the end of the list.

  Confirmation (v5; without it most flags were props, supports or bad-depth points, not mask
  faults, and buried the real ones): an A or B candidate is flagged only when the other
  frames' masks agree that the frame's mask is wrong there (`qa.hull`: a pixel shows the object
  when a point on its ray lands inside the masks of >= hull_share of the frames that see it;
  the frame's own ring within hull_window frames of the candidate's run doesn't vote). B: the
  removed pixels (`b_region`: the box beyond the edge band at the mask's outline, and a hole
  the mask encloses whole) show the object over >= hole_min_frac of the frame. A: the kept
  pixels at the candidate's evidence, beyond the band, show nothing. Candidates the test
  doesn't confirm stay on the list as C (information) with the result. The edge band
  (edge_frac of the long edge) is the solve's ordinary silhouette misfit: drops inside it at
  the outline are explained by geometry, not by the mask.

  P  the frame's pose disagrees with the rest of the solve: more than the audit's
     pose_misfit_max of its visible object points land outside its mask beyond the band
     (the exports leave these frames out by default: core/leftout.py). Not a mask fault (no lasso
     fixes it); information, listed with the share. Its A/B candidates aren't tested.

Outputs: 50_reports/flags/{flags.json, flags.csv, index.html, zoom/}. The ranked list puts A
first, then B, then C; each row has its reason and a full-resolution zoom (from the fullres
export when there is one, else the proxy).
"""

from __future__ import annotations

import csv
import html
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel
from scipy import ndimage

from turntable2mesh.colmap import model as M
from turntable2mesh.core.hashing import atomic_write_json, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    digest_set,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.qa import checks
from turntable2mesh.stages import audit, mask, solve, validate
from turntable2mesh.stages.group import load_grouping

log = logging.getLogger(__name__)

NAME = "flags"
VERSION = 8  # 2: point-free drops (check (a)) stay B / C candidates; 3: C information only;
# 4: frames where the round-base rule added much (mask summary base_fit.large), information only;
# 5: A/B confirmed by the other frames' masks (qa.hull) beyond an edge band; P (pose) information;
# 6: frames the solve left out (summary left_out_frames, solve version 7) are listed as P;
# 7: a part-turn ring's first and last frames aren't neighbours (B runs, point-free runs, hull)
# 8: A4, kept turntable area the ring's other frames remove (a kept turntable off the rim)


class FlagsParams(BaseModel):
    n_consecutive: int = 3  # class B: dropped on >= N consecutive frames
    rim_frac: float = 0.05  # A1: share of the turntable outline the mask edge follows
    rim_near_px: float = 3.0
    a3_min: int = 20  # A3: observed points that other frames' masks remove
    a4_q: float = 0.2  # A4: a pixel is unusual when fewer than this share of the ring keeps it
    a4_frac: float = 0.1  # A4: unusual kept pixels, share of the turntable region
    a4_scale: int = 4  # A4 works at 1/a4_scale of the ML size
    zoom_width: int = 900
    # v5 confirmation
    confirm: bool = True
    edge_frac: float = 0.0075  # edge band, share of the long edge (12 px at a 1600 px ML size)
    hull_share: float = 0.9  # a ray sample is object when this share of voting masks keep it
    hull_min_views: int = 12
    hull_window: int = 8  # own-ring frames this close to the candidate's run don't vote
    hull_pixels: int = 300  # pixels tested per candidate
    confirm_share: float = 0.5  # B: share of tested pixels that show the object
    # B/A: confirmed area beyond the band, share of the frame (853 px at 1600 x 1066: a 33 px disc)
    hole_min_frac: float = 0.0005
    a_empty_share: float = 0.25  # A: share of tested kept pixels that show nothing
    a_hull_share: float = 0.6  # A: "shows nothing" = no sample on the ray reaches this share


def params_for(project: Project, **overrides) -> FlagsParams:
    return FlagsParams(**(project.params(NAME) | overrides))


def report_dir(project: Project) -> Path:
    return project.reports_dir / "flags"


# --- classes ------------------------------------------------------------------------------


def cyclic_runs(hit: np.ndarray, closed: bool = True) -> np.ndarray:
    """Length of the run of consecutive True each position belongs to, on a closed loop (or,
    with `closed=False`, on an open ring: a partial arc, whose ends don't meet)."""
    n = len(hit)
    out = np.zeros(n, int)
    if not hit.any():
        return out
    if not closed:
        i = 0
        while i < n:
            if not hit[i]:
                i += 1
                continue
            k = i
            while k < n and hit[k]:
                k += 1
            out[i:k] = k - i
            i = k
        return out
    if hit.all():
        return np.full(n, n)
    start = int(np.argmin(hit))
    i = 0
    while i < n:
        j = (start + i) % n
        if not hit[j]:
            i += 1
            continue
        k = i
        while k < n and hit[(start + k) % n]:
            k += 1
        for m in range(i, k):
            out[(start + m) % n] = k - i
        i = k
    return out


def observing_rings(model: M.Model, ring_of: dict[str, str]) -> dict[int, set[str]]:
    """3D point ID -> rings with a frame that observed it."""
    out: dict[int, set[str]] = {}
    for im in model.images.values():
        ring = ring_of.get(im.name)
        if ring is None or im.p3d is None:
            continue
        for pid in im.p3d[im.p3d != -1]:
            out.setdefault(int(pid), set()).add(ring)
    return out


def class_b(
    rows: list[dict],
    ring_len: dict[str, int],
    seen_by: dict[int, set[str]],
    p: FlagsParams,
    min_hits: int,
    open_rings: frozenset[str] = frozenset(),
) -> dict[str, dict]:
    """stem -> B evidence. A point is a run point on a frame when it is a red hit (in a
    cluster) on that frame and on the frames around it for >= n_consecutive in a row (a ring
    in `open_rings`, a part turn, doesn't wrap from its last frame to its first); it counts
    only if no other ring observed it. A frame is B when one of its clusters holds >= min_hits
    such points."""
    by_ring: dict[str, list[dict]] = {}
    for r in rows:
        if not r["pose_unreliable"]:
            by_ring.setdefault(r["ring"], []).append(r)
    out: dict[str, dict] = {}
    for ring, rr in by_ring.items():
        n = ring_len[ring]
        hits: dict[int, np.ndarray] = {}
        for r in rr:
            for c in r["clusters"]:
                for pid in c.get("point_ids", []):
                    hits.setdefault(pid, np.zeros(n, bool))[r["frame"]] = True
        runs = {pid: cyclic_runs(h, ring not in open_rings) for pid, h in hits.items()}
        for r in rr:
            best = None
            for c in r["clusters"]:
                pts = [
                    pid
                    for pid in c.get("point_ids", [])
                    if runs[pid][r["frame"]] >= p.n_consecutive
                    and not (seen_by.get(pid, set()) - {ring})
                ]
                if len(pts) >= min_hits and (best is None or len(pts) > best["points"]):
                    best = {
                        "points": len(pts),
                        "run": int(max(runs[q][r["frame"]] for q in pts)),
                        "bbox": c["bbox"],
                    }
            if best:
                out[r["stem"]] = best
    return out


def boxes_touch(a, b, near_px: int) -> bool:
    return bool(a and b) and not (
        a[2] + near_px < b[0] or b[2] + near_px < a[0]
        or a[3] + near_px < b[1] or b[3] + near_px < a[1]
    )  # fmt: skip


def box_runs(boxes: list, near_px: int = 20, closed: bool = True) -> list[int]:
    """Per frame of a ring: how many consecutive frames have a box that touches its
    neighbour's (0 where there is no box). A closed ring wraps from its last frame to its
    first; an open one (`closed=False`, a part turn) doesn't."""
    n = len(boxes)
    link = [boxes_touch(boxes[k], boxes[(k + 1) % n], near_px) for k in range(n)]
    if not closed and n:
        link[-1] = False
    out = []
    for k in range(n):
        if boxes[k] is None:
            out.append(0)
            continue
        run, j = 1, k
        while link[(j - 1) % n] and run < n:
            j, run = (j - 1) % n, run + 1
        j = k
        while link[j] and run < n:
            j, run = (j + 1) % n, run + 1
        out.append(run)
    return out


def point_free_drops(
    project: Project, rows: list[dict], p: FlagsParams, near_px: int = 20
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Drops that left no 3D points (thin dark parts often don't), from mask check (a)
    (backdrop mask kept, SAM 2 removed; point-free): a frame's (a) blob with no audit red hit
    within near_px of it. The audit can't see these, so the ring-coverage rule never applies:
    on >= n_consecutive consecutive frames whose blobs overlap, they are B; alone, C.
    Check (a) is blind inside the turntable region, so drops over the turntable stay unseen.
    Returns (stem -> B evidence, stem -> C evidence)."""
    g = load_grouping(project)
    by_stem = {r["stem"]: r for r in rows}
    b_out: dict[str, dict] = {}
    c_out: dict[str, dict] = {}

    for ring in g.rings:
        if not ring.solve or ring.mode != "video":
            continue
        q = mask.report_dir(project, ring.id) / "qa.csv"
        if not q.exists():
            continue
        with open(q, newline="") as fh:
            qa = {r["stem"]: r for r in csv.DictReader(fh)}
        n = len(ring.frames)
        box: list[list[int] | None] = [None] * n
        for k, s in enumerate(ring.frames):
            r = qa.get(s)
            row = by_stem.get(s)
            if not r or r.get("flag_a") != "True" or not r.get("qa_a_blob_bbox"):
                continue
            if row is None or row["pose_unreliable"]:
                continue
            bb = json.loads(r["qa_a_blob_bbox"])
            pts = [pt for c in row["clusters"] for pt in c["points"]]
            if not any(boxes_touch(bb, [x, y, x, y], near_px) for x, y in pts):
                box[k] = bb
        for k, run in enumerate(box_runs(box, near_px, ring.turn != "part")):
            if box[k] is None:
                continue
            ev = {"points": 0, "run": run, "bbox": box[k], "source": "check (a), no 3D points"}
            (b_out if run >= p.n_consecutive else c_out)[ring.frames[k]] = ev
    return b_out, c_out


def kept_unusual(kept: np.ndarray, region: np.ndarray, q: float) -> np.ndarray:
    """A4: per frame of a ring (`kept`: n x h x w, bool), the kept pixels of the turntable
    `region` that fewer than `q` of the ring's other frames keep. The object stands on the
    turntable and turns, so most of what a frame keeps there the other frames keep too; a kept
    turntable (whole, or a part, with its edge anywhere) is kept by that frame alone, or by it
    and the few neighbours SAM 2 carried it to."""
    kr = kept & region
    n = len(kr)
    if n < 3:
        return np.zeros_like(kr)
    tot = kr.sum(0, dtype=np.int32)
    lim = q * (n - 1)
    return np.stack([kr[k] & ((tot - kr[k]) < lim) for k in range(n)])


def _unusual_full(small: np.ndarray, scale: int, shape: tuple[int, int]) -> np.ndarray:
    """A4's small mask back at the ML size (each small pixel covers scale x scale)."""
    big = np.repeat(np.repeat(small, scale, 0), scale, 1)
    out = np.zeros(shape, bool)
    h, w = min(shape[0], big.shape[0]), min(shape[1], big.shape[1])
    out[:h, :w] = big[:h, :w]
    return out


def class_a(project: Project, rows: list[dict], p: FlagsParams) -> tuple[dict, dict]:
    """(stem -> A evidence, ring -> availability). A1 and A4 need the ring's turntable fit
    (stored by the mask stage); A3 needs the solve. A4's pixels ride along as "_a4_mask" (small
    size) for the confirmation; frame_entries leaves them out of the list."""
    g = load_grouping(project)
    out: dict[str, dict] = {}
    avail: dict[str, dict] = {}
    by_stem = {r["stem"]: r for r in rows}
    for ring in g.rings:
        if not ring.solve or ring.mode != "video":
            continue
        man = load_manifest(project, mask.NAME, ring.id)
        summ = man.summary if man else {}
        tt = summ.get("turntable") if summ.get("turntable_ok") else None
        geo = load_manifest(project, "geometry", ring.id)
        plate = bool(geo and "clean plate" in str(geo.summary.get("region_source", "")))
        avail[ring.id] = {"a1": tt is not None, "plate": plate}
        params = None
        if tt is not None:
            cx, cy, a, b, t, th_deg = tt
            params = (cx, cy, a, b, t, float(np.radians(th_deg)))
        sc = max(1, p.a4_scale)
        small: list[np.ndarray] = []
        a1: dict[int, dict] = {}
        if params is not None:
            for k, s in enumerate(ring.frames):
                fin = np.asarray(Image.open(mask.ring_dir(project, ring.id) / "final" / f"{s}.png"))
                fin = fin > 127
                rr = checks.rim_run(fin, params, p.rim_near_px)
                if rr["run_frac"] >= p.rim_frac:
                    a1[k] = rr
                small.append(fin[sc // 2 :: sc, sc // 2 :: sc])
        unusual = None
        if small:  # A4 on the same masks, at 1/sc size (pixel centres)
            from turntable2mesh.qa.turntable import ellipse_r

            hs, ws = small[0].shape
            yy, xx = np.mgrid[0:hs, 0:ws]
            reg = ellipse_r(params, xx * sc + sc // 2, yy * sc + sc // 2) <= 1
            unusual = kept_unusual(np.stack(small), reg, p.a4_q)
            reg_px = max(int(reg.sum()), 1)
        for k, s in enumerate(ring.frames):
            ev: dict[str, Any] = {}
            if k in a1:
                ev["a1"] = a1[k]
            if unusual is not None:
                u = unusual[k]
                frac = float(u.sum()) / reg_px
                if frac >= p.a4_frac:
                    ys, xs = np.nonzero(u)
                    ev["a4"] = {
                        "frac": round(frac, 4),
                        "px": int(u.sum()) * sc * sc,
                        "bbox": [int(xs.min()) * sc, int(ys.min()) * sc,
                                 (int(xs.max()) + 1) * sc, (int(ys.max()) + 1) * sc],
                    }  # fmt: skip
                    ev["_a4_mask"] = u
            row = by_stem.get(s)
            if row and row.get("nonobj_obs", 0) >= p.a3_min:
                pts = np.array(row["nonobj_points"])
                ev["a3"] = {
                    "points": row["nonobj_obs"],
                    "bbox": [int(pts[:, 0].min()), int(pts[:, 1].min()),
                             int(pts[:, 0].max()) + 1, int(pts[:, 1].max()) + 1],
                }  # fmt: skip
            if ev:
                out[s] = ev | {"ring": ring.id, "frame": k, "untrusted": not plate}
    return out, avail


def _public(ev: dict) -> dict:
    """Evidence without the private pixel masks (for the list and its JSON)."""
    return {k: v for k, v in ev.items() if not k.startswith("_")}


def _box(shape: tuple[int, int], bbox: list[int]) -> np.ndarray:
    out = np.zeros(shape, bool)
    x0, y0, x1, y1 = (int(v) for v in bbox)
    out[max(y0, 0) : y1 + 1, max(x0, 0) : x1 + 1] = True
    return out


def b_region(final: np.ndarray, fg: np.ndarray, bbox: list[int], band: float) -> np.ndarray:
    """The removed pixels a B candidate is judged on. Outside the mask's outline: the box, beyond
    the edge band (the solve's silhouette misfit explains drops inside it). A hole the mask
    encloses has no misfit to explain it: all of it, as far as the box grown by half its size
    (at least 3 bands) reaches, since the points that found it rarely span the whole hole."""
    filled = ndimage.binary_fill_holes(final)
    outer = ~filled & (ndimage.distance_transform_edt(~filled) > band)
    x0, y0, x1, y1 = (int(v) for v in bbox)
    m = int(max(3 * band, (x1 - x0) / 2, (y1 - y0) / 2))
    grown = _box(final.shape, [x0 - m, y0 - m, x1 + m, y1 + m])
    return ((_box(final.shape, bbox) & outer) | (grown & filled & ~final)) & fg


def confirm(
    project: Project,
    p: FlagsParams,
    model: M.Model,
    frames: dict[str, audit.AuditFrame],
    rows: list[dict],
    a: dict[str, dict],
    b: dict[str, dict],
    ap: audit.AuditParams | None = None,
) -> tuple[dict, dict, dict, dict]:
    """(a confirmed, b confirmed, stem -> unconfirmed evidence, stem -> P evidence)."""
    from turntable2mesh.qa import hull

    g = load_grouping(project)
    rings = {r.id: r for r in g.rings}
    by_stem = {r["stem"]: r for r in rows}
    pose = {
        s: {"misfit": m} for s, m in audit.pose_disagrees(rows, ap or audit.AuditParams()).items()
    }
    p_names = {f"{s}.jpg" for s in pose}
    hl = hull.Hull(
        model,
        {n: (af.ring, (lambda af=af: af.load()[0])) for n, af in frames.items()},
        p.edge_frac, min_share=p.hull_share, min_views=p.hull_min_views,
    )  # fmt: skip

    def skip(ring_id: str, stem: str, run: int) -> set[str]:
        ring = rings[ring_id]
        n, k, w = len(ring.frames), ring.frames.index(stem), run + p.hull_window
        if ring.turn == "part":  # an arc: its ends aren't neighbours
            near = [ring.frames[i] for i in range(max(0, k - w), min(n, k + w + 1))]
        else:
            near = [ring.frames[(k + j) % n] for j in range(-w, w + 1)]
        return {f"{s}.jpg" for s in near} | p_names

    a_ok: dict[str, dict] = {}
    b_ok: dict[str, dict] = {}
    notes: dict[str, dict] = {}
    for s in sorted(set(a) | set(b)):
        if s not in by_stem:
            # not in the model (a frame or ring the solve left out): the rim test (A1) reads
            # masks only, so it can name such a frame, but there is no pose to judge it with and
            # no output it is in (frame_entries lists model frames only)
            if "a4" in a.get(s, {}):  # A4 reads masks only: a kept turntable can be why the
                # solve dropped the frame (binchoutan B_low 13, 2026-12-13); listed, untested
                a_ok[s] = a[s] | {"undecided": True, "not_in_model": True}
            else:
                notes[s] = {"why": "not in the model"}
            continue
        if s in pose:
            notes[s] = {"why": "pose", **({"A": _public(a[s])} if s in a else {}),
                        **({"B": b[s]} if s in b else {})}  # fmt: skip
            continue
        name = f"{s}.jpg"
        final, fg = frames[name].load()
        long_edge, min_px = max(final.shape), p.hole_min_frac * final.size
        band = p.edge_frac * long_edge
        ring = by_stem[s]["ring"]
        if s in b:
            ev = b[s]
            reg = b_region(final, fg, ev["bbox"], band)
            res = hull.region_share(hl, name, reg, p.hull_pixels, skip(ring, s, ev["run"]))
            px = int((res["share"] or 0) * res["area_px"])
            ev = ev | {"hull": res, "hole_px": px}
            if res["share"] is None and res["area_px"] >= min_px:
                b_ok[s] = ev | {"undecided": True}  # no evidence to clear it: stays flagged
            elif res["share"] is not None and res["share"] >= p.confirm_share and px >= min_px:
                b_ok[s] = ev
            else:
                notes.setdefault(s, {"why": "hull"})["B"] = ev
        if s in a:
            ev = a[s]
            din = ndimage.distance_transform_edt(final)
            reg = np.zeros(final.shape, bool)
            if "a1" in ev and ev["a1"].get("bbox"):  # the kept strip along the rim run
                reg |= _box(final.shape, ev["a1"]["bbox"]) & (din <= 4 * band)
            pts = by_stem[s].get("nonobj_points") or []
            if "_a4_mask" in ev:  # the kept turntable pixels the ring's other frames remove
                reg |= _unusual_full(ev["_a4_mask"], max(1, p.a4_scale), final.shape)
            if "a3" in ev and pts:  # around the kept points the other frames remove
                d = np.zeros(final.shape, bool)
                xy = np.clip(np.asarray(pts, int), 0, [final.shape[1] - 1, final.shape[0] - 1])
                d[xy[:, 1], xy[:, 0]] = True
                reg |= ndimage.distance_transform_edt(~d) <= 3 * band
            reg &= din > band
            res = hull.region_share(hl, name, reg, p.hull_pixels, skip(ring, s, 0), p.a_hull_share)
            dec = res["object"] + res["empty"]
            empty = res["empty"] / dec if dec else None
            px = int((empty or 0) * res["area_px"])
            ev = ev | {"hull": res, "empty_px": px}
            if empty is None and res["area_px"] >= min_px:
                a_ok[s] = ev | {"undecided": True}
            elif empty is not None and empty >= p.a_empty_share and px >= min_px:
                a_ok[s] = ev
            elif set(ev) & {"a1", "a3"}:
                notes.setdefault(s, {"why": "hull"})["A"] = _public(ev)
            # an unconfirmed A4-only candidate isn't listed: the object turning on the turntable
            # makes some (a long object's ends sweep it); the summary counts them
    return a_ok, b_ok, notes, pose


# --- zooms and page -----------------------------------------------------------------------


def _union(boxes: list[list[int]]) -> list[int]:
    b = np.array(boxes)
    return [int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())]


def zoom(project: Project, stem: str, ring: str, box: list[int], out: Path, width: int) -> None:
    """Full-resolution crop around `box` (ML px) with the mask edge (yellow) and the box."""
    fi = mask.frame_index(project)[stem]
    ml = Image.open(project.root / fi.ml)
    full = project.exports_dir / "fullres" / "images" / f"{stem}.jpg"
    full_mask = project.exports_dir / "fullres" / "masks" / f"{stem}.jpg.png"
    if full.exists() and full_mask.exists():
        im, m = Image.open(full).convert("RGB"), Image.open(full_mask).convert("L")
    else:
        im = Image.open(project.root / fi.proxy).convert("RGB")
        m = Image.open(mask.ring_dir(project, ring) / "final" / f"{stem}.png").resize(im.size)
    s = im.width / ml.width
    x0, y0, x1, y1 = box
    pad = max(40, (120 - min(x1 - x0, y1 - y0)) // 2)
    cb = [max(int((x0 - pad) * s), 0), max(int((y0 - pad) * s), 0),
          min(int((x1 + pad) * s), im.width), min(int((y1 + pad) * s), im.height)]  # fmt: skip
    crop = np.asarray(im.crop(cb)).copy()
    mm = np.asarray(m.crop(cb)) > 127
    crop[mm ^ ndimage.binary_erosion(mm)] = (255, 230, 0)
    c = Image.fromarray(crop)
    d = ImageDraw.Draw(c)
    d.rectangle(
        (int(x0 * s) - cb[0], int(y0 * s) - cb[1], int(x1 * s) - cb[0], int(y1 * s) - cb[1]),
        outline=(255, 0, 255),
        width=max(2, int(s)),
    )
    if c.width > width:
        c = c.resize((width, max(1, round(c.height * width / c.width))), Image.LANCZOS)
    c.save(out, quality=88)


def classes(row: dict) -> str:
    """The flags.csv classes column: A, B, C, P (pose), R (not registered), plus "base" for a
    large round-base addition."""
    return "".join(k for k in "ABCPR" if row.get(k)) + ("+base" if row.get("base") else "")


def _reason(row: dict) -> str:
    parts = []
    a = row.get("A")
    if a:
        bits = []
        if "a1" in a:
            bits.append(f"mask edge follows the turntable rim for {a['a1']['run_px']:.0f} px "
                        f"({a['a1']['run_frac'] * 100:.0f} % of it)")  # fmt: skip
        if "a3" in a:
            bits.append(f"keeps {a['a3']['points']} solved points the other frames remove")
        if "a4" in a:
            bits.append(f"keeps {a['a4']['frac'] * 100:.0f} % of the turntable that the ring's "
                        "other frames remove")  # fmt: skip
        if a.get("not_in_model"):
            bits.append("the solve left the frame out")
        parts.append("A turntable kept: " + "; ".join(bits)
                     + (" (untrusted: no clean plate)" if a["untrusted"] else ""))  # fmt: skip
    if row.get("B"):
        b = row["B"]
        if b.get("source"):
            parts.append(f"B coverage hole: dropped on {b['run']} consecutive frames "
                         f"({b['source']})")  # fmt: skip
        else:
            parts.append(f"B coverage hole: {b['points']} points dropped on {b['run']} "
                         "consecutive frames, seen by no other ring")  # fmt: skip
    if row.get("C"):
        c = row["C"]
        if c.get("unconfirmed"):
            u = c["unconfirmed"]
            if u.get("why") == "pose":
                parts.append("C candidate not tested: the frame's pose disagrees (P)")
            else:
                bits = []
                for k, what in (
                    ("A", "kept pixels show nothing"),
                    ("B", "removed pixels show the object"),
                ):
                    h = (u.get(k) or {}).get("hull")
                    if h and h.get("share") is not None:
                        sh = h["share"] if k == "B" else 1 - h["share"]
                        bits.append(f"{k}: {sh * 100:.0f} % of tested {what}")
                parts.append("C candidate not confirmed by the other frames' masks"
                             + (" (" + "; ".join(bits) + ")" if bits else ""))  # fmt: skip
        else:
            parts.append(f"C one-frame drop: {c['hits']} hits" if not c.get("source")
                         else f"C one-frame drop ({c['source']})")  # fmt: skip
    if row.get("P", {}).get("left_out_by_solve"):
        m = row["P"].get("misfit")
        parts.append(
            "P pose disagrees: the solve couldn't pose this frame to fit its mask"
            + (f" ({m * 100:.1f} % of the model's points outside it" if m is not None
               else " (not registered")
            + f", {row['P'].get('n_obs', 0)} observations), so it is left out of every output; "
            "information"
        )  # fmt: skip
    elif row.get("P"):
        parts.append(
            f"P pose disagrees: {row['P']['misfit'] * 100:.1f} % of its object points "
            "land outside the mask beyond the edge band (not a mask fault); information"
        )
    if row.get("base"):
        parts.append(f"round base added {row['base']['added_px']} px (the mask missed the "
                     "base's foot); information")  # fmt: skip
    if row.get("R"):
        parts.append("R not registered: the solve couldn't place this added photo, so it is "
                     "left out of every output; information")  # fmt: skip
    return " | ".join(parts)


def write_page(project: Project, rows: list[dict], summary: dict, out: Path) -> None:
    css = (
        "body{font:14px sans-serif;background:#1d1d1d;color:#ddd;margin:16px}"
        "table{border-collapse:collapse}td{border-bottom:1px solid #444;padding:6px;"
        "vertical-align:top}img{max-width:900px}.A{color:#ff7ad9}.B{color:#ffb000}"
        ".C{color:#8ab4ff}.R{color:#aaa}"
    )
    head = (
        f"<h1>{html.escape(project.name)}: flag list</h1>"
        f"<p>{summary['frames']} frames. Flagged (A and B, for masks-folder and transparent "
        f"RGBA outputs alike): {summary['flagged_masks']} ({summary['rate_masks'] * 100:.1f} %)."
        f" C one-frame drops ({summary['C']}) are listed below them for information only. "
        f"This project's splat: {html.escape(summary['splat_variant'])}.</p>"
    )
    trs = []
    for i, r in enumerate(rows, 1):
        cls = classes(r)
        img = f"<img src='zoom/{r['stem']}.jpg'>" if r.get("zoom") else ""
        trs.append(
            f"<tr><td>{i}</td><td class='{cls[0]}'>{cls}</td><td>{r['ring']} f{r['frame']}"
            f"<br>{r['stem']}</td><td>{html.escape(_reason(r))}<br>{img}</td></tr>"
        )
    out.write_text(
        f"<!doctype html><meta charset='utf-8'><title>Flag list</title><style>{css}</style>"
        f"{head}<table>{''.join(trs)}</table>"
    )


# --- stage --------------------------------------------------------------------------------


def _score(r: dict) -> float:
    if r.get("A"):
        a = r["A"]
        return (
            3
            + a.get("a3", {}).get("points", 0) / 1000
            + a.get("a1", {}).get("run_frac", 0)
            + a.get("a4", {}).get("frac", 0)
        )
    if r.get("B"):
        return 2 + r["B"]["run"] / 100 + r["B"]["points"] / 1e5
    if r.get("P"):
        return 1.5 + r["P"]["misfit"]
    if r.get("C"):
        return 1 + r["C"]["hits"] / 1e5
    return 0.5 + r["base"]["added_px"] / 1e7


def flag_list(project: Project, p: FlagsParams, model: M.Model) -> tuple[list[dict], dict]:
    from turntable2mesh.stages import splat

    ap = audit.params_for(project)
    frames = audit._frames(project)
    rows, _stats = audit.audit_model(model, frames, ap, ids=True,
                                     misfit_band=ap.misfit_band)  # fmt: skip
    ring_of = {name: af.ring for name, af in frames.items()}
    g = load_grouping(project)
    ring_len = {r.id: len(r.frames) for r in g.rings}
    seen_by = observing_rings(model, ring_of)
    open_rings = frozenset(r.id for r in g.rings if r.turn == "part")
    b = class_b(rows, ring_len, seen_by, p, ap.min_hits, open_rings)
    b_free, c_free = point_free_drops(project, rows, p)
    for k, v in b_free.items():
        b.setdefault(k, v)
    a, avail = class_a(project, rows, p)
    cand = {"A": len(a), "B": len(b), "A4": sum(1 for v in a.values() if "a4" in v)}
    notes: dict[str, dict] = {}
    pose: dict[str, dict] = {}
    if p.confirm:
        a, b, notes, pose = confirm(project, p, model, frames, rows, a, b, ap)
    variant = splat.default_variant(project)
    out = frame_entries(rows, a, b, c_free, base_large(project), notes, pose)
    n = sum(not r["pose_unreliable"] for r in rows)
    cnt = {k: sum(1 for e in out if e.get(k)) for k in "ABC"}
    fm = sum(e["flag_masks"] for e in out)
    fr = sum(e["flag_rgba"] for e in out)
    summary = {
        "frames": n,
        "A": cnt["A"],
        "B": cnt["B"],
        "C": cnt["C"],
        "A_a1": sum(1 for e in out if e.get("A", {}).get("a1")),
        "A_a3": sum(1 for e in out if e.get("A", {}).get("a3")),
        "A_a4": sum(1 for e in out if e.get("A", {}).get("a4")),
        "B_point_free": sum(1 for e in out if e.get("B", {}).get("points") == 0),
        "C_point_free": sum(1 for e in out if e.get("C", {}).get("source")),
        "base_large": sum(1 for e in out if e.get("base")),
        "P": sum(1 for e in out if e.get("P")),
        "candidates": cand,
        "unconfirmed": sum(1 for e in out if e.get("C", {}).get("unconfirmed")),
        "edge_band_px": round(p.edge_frac * max(_ml_shape(frames)), 1) if p.confirm else None,
        "flagged_masks": fm,
        "flagged_rgba": fr,
        "rate_masks": round(fm / max(n, 1), 4),
        "rate_rgba": round(fr / max(n, 1), 4),
        "splat_variant": variant,
        "flagged": fr if variant in ("rgba", "both") else fm,
        "rate": round((fr if variant in ("rgba", "both") else fm) / max(n, 1), 4),
        "a1_unavailable_rings": sorted(k for k, v in avail.items() if not v["a1"]),
        "a_untrusted": not any(v["plate"] for v in avail.values()),
    }
    return out, summary


def _ml_shape(frames: dict[str, audit.AuditFrame]) -> tuple[int, int]:
    return next(iter(frames.values())).load()[0].shape if frames else (0, 0)


def base_large(project: Project) -> dict[str, dict]:
    """Frames where the round-base rule added more than its listing limit (mask summaries'
    base_fit.large): stem -> {added_px, bbox}."""
    out = {}
    for r in load_grouping(project).rings:
        m = load_manifest(project, mask.NAME, r.id)
        for x in (m.summary.get("base_fit") or {}).get("large", []) if m else []:
            out[x["stem"]] = {"added_px": x["added_px"], "bbox": x["bbox"]}
    return out


def frame_entries(
    rows: list[dict],
    a: dict[str, dict],
    b: dict[str, dict],
    c_free: dict[str, dict],
    base: dict[str, dict] | None = None,
    notes: dict[str, dict] | None = None,
    pose: dict[str, dict] | None = None,
) -> list[dict]:
    """One ranked entry per frame with any class. A and B flag both output kinds; C is
    information only (flag_masks = flag_rgba = False on a C-only frame), and so are `base` (the
    round-base rule added much to the frame), unconfirmed A/B candidates (`notes`, listed as C
    with the test's result) and P (`pose`)."""
    base, notes, pose = base or {}, notes or {}, pose or {}
    out = []
    have = {r["stem"] for r in rows}
    for s, v in a.items():  # A4 candidates on frames the model doesn't hold (confirm lists them)
        if s not in have and v.get("not_in_model"):
            e = {"ring": v["ring"], "frame": v["frame"], "stem": s,
                 "A": {k: x for k, x in v.items()
                       if k in ("a1", "a4", "untrusted", "undecided", "not_in_model")}}  # fmt: skip
            e["flag_masks"] = e["flag_rgba"] = True
            e["box"] = _union([e["A"][k]["bbox"] for k in ("a1", "a4") if k in e["A"]])
            e["score"] = round(_score(e), 5)
            out.append(e)
    for r in rows:
        if r["pose_unreliable"]:
            continue
        e: dict[str, Any] = {"ring": r["ring"], "frame": r["frame"], "stem": r["stem"]}
        if r["stem"] in a:
            e["A"] = {
                k: v
                for k, v in a[r["stem"]].items()
                if k in ("a1", "a3", "a4", "untrusted", "hull", "empty_px", "undecided")
            }
        if r["stem"] in b:
            e["B"] = b[r["stem"]]
        elif r["stem"] in notes and r["stem"] not in a:
            u = notes[r["stem"]]
            src = u.get("B") or u.get("A") or {}
            bbox = src.get("bbox") or next(
                (src[k]["bbox"] for k in ("a1", "a3", "a4") if k in src and src[k].get("bbox")),
                None,
            )
            hits = sum(c["hits"] for c in r["clusters"]) if r["flag"] else 0
            e["C"] = {"hits": hits, "bbox": bbox or r["clusters"][0]["bbox"] if r["clusters"]
                      else bbox, "unconfirmed": u}  # fmt: skip
        elif r["flag"]:
            hits = sum(c["hits"] for c in r["clusters"])
            e["C"] = {"hits": hits, "bbox": r["clusters"][0]["bbox"]}
        elif r["stem"] in c_free:
            e["C"] = {"hits": 0} | c_free[r["stem"]]
        if r["stem"] in base:
            e["base"] = base[r["stem"]]
        if r["stem"] in pose:
            e["P"] = pose[r["stem"]]
        if len(e) == 3:
            continue
        e["flag_masks"] = bool(e.get("A") or e.get("B"))
        e["flag_rgba"] = e["flag_masks"]  # C is information only for RGBA too
        boxes = [x["bbox"] for k in ("B", "C", "base") if e.get(k) for x in [e[k]] if x.get("bbox")]
        if e.get("A"):
            boxes += [e["A"][k]["bbox"] for k in ("a1", "a3", "a4") if k in e["A"]]
        e["box"] = _union(boxes) if boxes else [0, 0, 1, 1]
        e["score"] = round(_score(e), 5)
        out.append(e)
    out.sort(key=lambda e: -e["score"])
    return out


def fullres_digest(project: Project) -> str:
    """The fullres export's output digest (its masks and images), or "" before it runs
    (manifest inputs are strings)."""
    from turntable2mesh.core.stage import data_digest

    m = load_manifest(project, "export", "fullres")
    return data_digest(project, m) if m else ""


def cache_spec(project: Project, p: FlagsParams) -> CacheSpec:
    from turntable2mesh.stages import splat

    g = load_grouping(project)
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=p,
        inputs={
            "solve": upstream_digest(project, solve.NAME),
            "validate": upstream_digest(project, validate.NAME),
            "masks": digest_set(
                {r.id: upstream_digest(project, mask.NAME, r.id) for r in g.rings if r.solve}
            ),
            "audit_params": digest(audit.params_for(project).model_dump()),
            "splat_variant": splat.default_variant(project),
            # the zooms read the full-resolution masks when the fullres export exists
            "fullres": fullres_digest(project),
        },
        tools={},
    )


def run(project: Project, params: FlagsParams | None = None, force: bool = False) -> StageResult:
    p = params or params_for(project)

    def body() -> UnitOutput:
        out = report_dir(project)
        (out / "zoom").mkdir(parents=True, exist_ok=True)
        vm = load_manifest(project, validate.NAME)
        main = vm.summary.get("main_model") if vm else None
        if main is None:
            raise RuntimeError("no solved model: run `turntable2mesh run` first")
        model = M.read_txt(project.colmap_dir / "txt" / str(main))
        rows, summary = flag_list(project, p, model)
        for r in rows:  # every listed frame, C included (information only)
            zoom(project, r["stem"], r["ring"], r["box"], out / "zoom" / f"{r['stem']}.jpg",
                 p.zoom_width)  # fmt: skip
            r["zoom"] = True
        rows += not_registered(project, model, summary)  # photos added: frames left out
        rows += solve_left_out(project, summary)  # the solve couldn't pose them: P, named
        atomic_write_json(out / "flags.json", {"summary": summary, "frames": rows})
        with open(out / "flags.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "ring", "frame", "stem", "classes", "flag_masks", "flag_rgba",
                        "reason"])  # fmt: skip
            for i, r in enumerate(rows, 1):
                w.writerow([i, r["ring"], r["frame"], r["stem"],
                            classes(r), r["flag_masks"],
                            r["flag_rgba"], _reason(r)])  # fmt: skip
        write_page(project, rows, summary, out / "index.html")
        log.info(
            "flags: A %d B %d C %d of %d; flagged %.1f %% (masks) / %.1f %% (rgba)",
            summary["A"], summary["B"], summary["C"], summary["frames"],
            summary["rate_masks"] * 100, summary["rate_rgba"] * 100,
        )  # fmt: skip
        paths = [out / "flags.json", out / "flags.csv", out / "index.html", out / "zoom"]
        return UnitOutput(paths=paths, summary=summary)

    return run_cached(project, cache_spec(project, p), body, force=force)


def not_registered(project: Project, model: M.Model, summary: dict) -> list[dict]:
    """Class R rows (projects with added photos): frames of solved rings the model doesn't
    have. Sets summary["not_registered"] when there are any; other projects are unchanged."""
    from turntable2mesh.core.sources import has_added_photos

    if not has_added_photos(project):
        return []
    have = {Path(im.name).stem for im in model.images.values()}
    rows = [{"ring": r.id, "frame": k, "stem": s, "R": {"in_model": False},
             "flag_masks": False, "flag_rgba": False, "score": 0.0, "zoom": False}
            for r in load_grouping(project).rings if r.solve
            for k, s in enumerate(r.frames) if s not in have]  # fmt: skip
    if rows:
        summary["not_registered"] = [r["stem"] for r in rows]
    return rows


def solve_left_out(project: Project, summary: dict) -> list[dict]:
    """P rows for the frames the solve left out of the model (solve version 7: the turntable
    registration couldn't pose them to fit their masks). Adds them to summary["P"] and lists
    them in summary["solve_left_out"]; other projects are unchanged."""
    lf = validate.left_out_frames(project)
    if not lf:
        return []
    pos = {s: (r.id, k) for r in load_grouping(project).rings for k, s in enumerate(r.frames)}
    rows = [{"ring": pos[s][0], "frame": pos[s][1], "stem": s,
             "P": {"misfit": v.get("misfit"), "n_obs": v.get("n_obs"), "left_out_by_solve": True},
             "flag_masks": False, "flag_rgba": False, "score": 0.0, "zoom": False}
            for s, v in sorted(lf.items()) if s in pos]  # fmt: skip
    summary["P"] = summary.get("P", 0) + len(rows)
    summary["solve_left_out"] = [r["stem"] for r in rows]
    return rows


def load(project: Project) -> dict | None:
    f = report_dir(project) / "flags.json"
    return json.loads(f.read_text()) if f.exists() else None
