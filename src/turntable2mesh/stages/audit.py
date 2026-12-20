"""Audit (DESIGN.md §4.7, check c): find object parts the masks dropped, from the solved model.

Every sparse point comes from kept pixels, so it lies on the object; projected into any
registered frame (seen or occluded) it must land inside that frame's object silhouette. A
cluster of object points landing on pixels SAM 2 removed (inside the backdrop mask) marks a
dropped part.

  1. points: track >= min_track, error <= max_error_px; object points only: a point that lands
     on removed pixels in more than max_removed_frac of the well-registered frames it projects
     into is not an object point (turntable features triangulate, being rigid with the object
     within a side);
  2. leave-one-out: in frame j, the points j observed are re-triangulated without j's
     observations (linear DLT, >= 2 other views, angle >= min_angle_deg) or skipped, so a frame
     can't vouch for its own mask;
  3. hits: projections on removed pixels more than edge_px from the kept mask; red = the
     backdrop model kept the pixel (SAM 2 removed it: flagged), blue = the backdrop model
     removed it (reported only);
  4. clusters: red hits dilated by cluster_px; a cluster of >= min_hits flags the frame;
  5. frames with < min_obs observations aren't audited (their poses are unreliable);
  6. visibility (`visibility`): a point counts as kept or removed (step 1) and
     as a hit (step 3) only in frames where it is visible: the frame observed it (its track), or
     the frame's own observed points around its projection (within vis_radius_px) are not
     clearly nearer the camera (most of them nearer by more than vis_depth_tol of its depth
     means it is hidden behind them). A frame where it is hidden votes neither way. Without
     this, a turntable point hidden behind the object in most frames lands on kept pixels
     there, passes as an object point, and makes false hits in the frames that see it. A
     frame's features come from its kept pixels only, so a dropped part has no features of its
     own; the depth test uses the kept parts around it.

Works at the ML size (the masks' and prompts' pixels); projections are scaled from the solve
size. Outputs: 50_reports/audit/{audit.json, audit.csv, audit_sheet.jpg}.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel
from scipy import ndimage

from turntable2mesh.colmap import geometry as G
from turntable2mesh.colmap import model as M
from turntable2mesh.core.hashing import atomic_write_json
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
from turntable2mesh.qa import overlay
from turntable2mesh.stages import backdrop, mask, solve, validate
from turntable2mesh.stages.group import load_grouping

log = logging.getLogger(__name__)

NAME = "audit"
VERSION = 3  # 2: visibility (a point votes only in frames where it is visible); 3: per-frame
# misfit and the frames whose pose disagrees (summary pose_disagrees; core/leftout.py)


class AuditParams(BaseModel):
    min_track: int = 3
    max_error_px: float = 1.5
    max_removed_frac: float = 0.3
    min_obs: int = 50
    edge_px: float = 4.0
    cluster_px: int = 8
    min_hits: int = 5
    leave_one_out: bool = True
    min_angle_deg: float = 2.0
    visibility: bool = True
    vis_radius_px: float = 16.0  # at ML size
    vis_depth_tol: float = 0.06  # relative depth: nearer by more than this occludes (tuned:
    # 2 % lost two frames of a real hole on GPU B_high, 4-8 % kept all of them; 6 % keeps
    # 99.6 % / 95 % of 4 %'s turntable-hit cut with one step of margin. R2 (A7R V) is the
    # out-of-sample check)
    vis_min_neighbours: int = 2
    # per-frame pose check (flag list class P, exports leave these out: core/leftout.py)
    misfit_band: float = 0.0075  # share of the long edge (the flag list's edge band)
    pose_misfit_max: float = 0.03  # visible object points outside the mask beyond the band


def params_for(project: Project, **overrides) -> AuditParams:
    return AuditParams(**(project.params(NAME) | overrides))


@dataclass
class AuditFrame:
    stem: str
    ring: str
    frame: int  # index in the ring
    load: Callable[[], tuple[np.ndarray, np.ndarray]]  # (final, fg) booleans at ML size


def _landing(cam, im: M.Image, X: np.ndarray, shape: tuple[int, int]):
    """Pixel indices at ML size and whether each point projects in front, inside the frame."""
    h, w = shape
    x, y, z = G.project(cam, im.R, im.t, X)
    x, y = x * w / cam[1], y * h / cam[2]
    ok = (z > 0) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
    xi = np.clip(np.nan_to_num(np.floor(x)).astype(int), 0, w - 1)
    yi = np.clip(np.nan_to_num(np.floor(y)).astype(int), 0, h - 1)
    return ok, xi, yi


def hidden(
    cam, im: M.Image, X: np.ndarray, own_xyz: np.ndarray, shape: tuple[int, int], p: AuditParams
) -> np.ndarray:
    """(N,) True where point X[i] is hidden in this frame behind the frame's own observed
    points `own_xyz`: at least vis_min_neighbours of them project within vis_radius_px (ML px)
    and most of those are nearer the camera by more than vis_depth_tol of its depth. Points
    with too few neighbours count as visible (no evidence)."""
    from scipy.spatial import cKDTree

    out = np.zeros(len(X), bool)
    if len(own_xyz) < p.vis_min_neighbours or len(X) == 0:
        return out
    h, w = shape
    xo, yo, zo = G.project(cam, im.R, im.t, own_xyz)
    keep = np.isfinite(xo) & np.isfinite(yo) & (zo > 0)
    xo, yo, zo = xo[keep] * w / cam[1], yo[keep] * h / cam[2], zo[keep]
    if len(zo) < p.vis_min_neighbours:
        return out
    x, y, z = G.project(cam, im.R, im.t, X)
    x, y = x * w / cam[1], y * h / cam[2]
    q = np.isfinite(x) & np.isfinite(y) & (z > 0)
    k = min(16, len(zo))
    d, j = cKDTree(np.c_[xo, yo]).query(np.c_[x[q], y[q]], k=k,
                                        distance_upper_bound=p.vis_radius_px)  # fmt: skip
    d, j = d.reshape(len(d), k), j.reshape(len(j), k)
    near = np.isfinite(d)
    zn = np.where(near, zo[np.minimum(j, len(zo) - 1)], np.inf)
    nearer = near & (zn < z[q, None] * (1 - p.vis_depth_tol))
    n = near.sum(1)
    out[np.nonzero(q)[0]] = (n >= p.vis_min_neighbours) & (nearer.sum(1) * 2 > n)
    return out


def _clusters(xi, yi, shape, cluster_px: int, min_hits: int, ids=None) -> list[dict]:
    """Red hits dilated by cluster_px into clusters of >= min_hits distinct pixels. With `ids`
    (one 3D point ID per hit), each cluster also lists the points that made it."""
    if len(xi) == 0:
        return []
    hm = np.zeros(shape, bool)
    hm[yi, xi] = True
    lab, _ = ndimage.label(ndimage.binary_dilation(hm, iterations=cluster_px))
    which = lab[yi, xi]
    out = []
    for k in np.unique(which):
        sel = which == k
        pts = np.unique(np.stack([xi[sel], yi[sel]], 1), axis=0)
        if len(pts) >= min_hits:
            extra = {} if ids is None else {"point_ids": sorted({int(v) for v in ids[sel]})}
            out.append(
                extra
                | {
                    "hits": len(pts),
                    "bbox": [
                        int(pts[:, 0].min()),
                        int(pts[:, 1].min()),
                        int(pts[:, 0].max()) + 1,
                        int(pts[:, 1].max()) + 1,
                    ],
                    "points": pts.tolist(),
                }
            )
    return sorted(out, key=lambda c: -c["hits"])


def audit_model(
    model: M.Model,
    frames: dict[str, AuditFrame],
    p: AuditParams,
    ids: bool = False,
    misfit_band: float | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Audit every registered frame named in `frames` (keys: image names in the model).
    Returns (rows per frame, stats).

    ids=True (the flag list, DESIGN.md §4.7) keeps 3D point IDs: each cluster lists its points
    (`point_ids`), and each row gets `nonobj_obs` / `nonobj_points`: how many of the points this
    frame itself observed are non-object points (removed by most other frames' masks), and where
    they land. A frame's own observations come from its kept pixels, so those are kept pixels
    the other frames remove: kept turntable or background (class A evidence).

    misfit_band (a share of the long edge; the flag list, v5) adds `misfit` to each row: the
    share of the frame's visible object points that land outside its mask by more than the
    band. A pose that disagrees with the rest of the solve shows as a high share."""
    good = (model.track >= p.min_track) & (model.error <= p.max_error_px)
    gidx = np.nonzero(good)[0]
    X0 = model.xyz[gidx]
    tracks = G.Tracks(model) if (p.leave_one_out or ids or p.visibility) else None
    seen = np.zeros(len(gidx), int)
    removed = np.zeros(len(gidx), int)
    pos_in_good = np.full(len(model.xyz), -1)
    pos_in_good[gidx] = np.arange(len(gidx))
    per_frame: list[dict] = []
    for im in sorted(model.images.values(), key=lambda m: m.name):
        af = frames.get(im.name)
        if af is None:
            continue
        cam = model.cameras[im.camera]
        row: dict[str, Any] = {
            "stem": af.stem,
            "ring": af.ring,
            "frame": af.frame,
            "n_obs": im.n_obs,
            "pose_unreliable": im.n_obs < p.min_obs,
        }
        per_frame.append(row)
        if row["pose_unreliable"]:
            continue
        final, fg = af.load()
        shape = final.shape
        dist_out = ndimage.distance_transform_edt(~final)
        far = dist_out > p.edge_px  # removed, away from the edge
        own_all = tracks.observed_by(im.id) if tracks is not None else np.zeros(0, int)
        own_xyz = model.xyz[own_all]
        is_own = np.zeros(len(gidx), bool)
        is_own[pos_in_good[own_all][pos_in_good[own_all] >= 0]] = True

        def visible(X, own_xyz=own_xyz, is_own=is_own, cam=cam, im=im, shape=shape):
            if not p.visibility:
                return np.ones(len(X), bool)
            return is_own | ~hidden(cam, im, X, own_xyz, shape, p)

        # pass 1 (all good points, as triangulated): how often is each point removed?
        ok, xi, yi = _landing(cam, im, X0, shape)
        ok &= visible(X0)
        hit = ok & far[yi, xi]
        seen += ok
        removed += hit
        # pass 2 (leave-one-out positions)
        X = X0.copy()
        use = np.ones(len(gidx), bool)
        loo_n = loo_skip = 0
        own_good = np.zeros(0, int)
        if tracks is not None:
            own = tracks.observed_by(im.id)
            own = own[pos_in_good[own] >= 0]
            own_good = pos_in_good[own]
        if tracks is not None and p.leave_one_out:
            Xl, okl = tracks.leave_one_out(im.id, own, min_angle_deg=p.min_angle_deg)
            k = pos_in_good[own]
            X[k[okl]] = Xl[okl]
            use[k[~okl]] = False
            loo_n, loo_skip = int(okl.sum()), int((~okl).sum())
        ok, xi, yi = _landing(cam, im, X, shape)
        ok &= use
        vis = visible(X)
        n_hidden = int((ok & ~vis).sum())
        ok &= vis
        hit = ok & far[yi, xi]
        row |= {
            "_ok": ok,
            "_hit": hit,
            "_xi": xi,
            "_yi": yi,
            "_red": fg[yi, xi],
            "_shape": shape,
            "_own": own_good,
            "_beyond": (dist_out[yi, xi] > misfit_band * max(shape)) if misfit_band else None,
            "hidden": n_hidden,
            "loo_retriangulated": loo_n,
            "loo_skipped": loo_skip,
        }
    frac = removed / np.maximum(seen, 1)
    obj = frac <= p.max_removed_frac
    rows = []
    for row in per_frame:
        if row["pose_unreliable"]:
            rows.append(
                row | {"projected": 0, "red_hits": 0, "blue_hits": 0, "flag": False, "clusters": []}
            )
            continue
        ok, hit, xi, yi, red = (row.pop(k) for k in ("_ok", "_hit", "_xi", "_yi", "_red"))
        shape = row.pop("_shape")
        own_good = row.pop("_own")
        beyond = row.pop("_beyond")
        if beyond is not None:
            sel = ok & obj
            row["misfit"] = round(float(beyond[sel].mean()), 5) if sel.any() else 0.0
        hit &= obj
        r_sel, b_sel = hit & red, hit & ~red
        pid = model.point_ids[gidx] if (ids and model.point_ids is not None) else None
        cl = _clusters(
            xi[r_sel],
            yi[r_sel],
            shape,
            p.cluster_px,
            p.min_hits,
            ids=None if pid is None else pid[r_sel],
        )
        if ids:
            no = own_good[~obj[own_good]]
            row |= {
                "nonobj_obs": int(len(no)),
                "nonobj_points": np.stack([xi[no], yi[no]], 1).tolist(),
            }
        rows.append(
            row
            | {
                "projected": int((ok & obj).sum()),
                "red_hits": int(r_sel.sum()),
                "blue_hits": int(b_sel.sum()),
                "flag": bool(cl),
                "clusters": cl,
                "blue_points": np.stack([xi[b_sel], yi[b_sel]], 1).tolist(),
            }
        )
    stats = {
        "points_used": len(gidx),
        "object_points": int(obj.sum()),
        "non_object_points": int((~obj).sum()),
        "frames_audited": sum(not r["pose_unreliable"] for r in rows),
        "frames_flagged": sum(r["flag"] for r in rows),
        "pose_unreliable": [r["stem"] for r in rows if r["pose_unreliable"]],
    }
    return rows, stats


# --- stage ----------------------------------------------------------------------------


def pose_disagrees(rows: list[dict], p: AuditParams) -> dict[str, float]:
    """stem -> misfit for the frames whose pose disagrees with the solve (rows from
    audit_model with misfit_band)."""
    return {r["stem"]: r["misfit"] for r in rows
            if not r["pose_unreliable"] and r.get("misfit", 0) > p.pose_misfit_max}  # fmt: skip


def report_dir(project: Project) -> Path:
    return project.reports_dir / "audit"


def audit_path(project: Project) -> Path:
    return report_dir(project) / "audit.json"


def _frames(project: Project) -> dict[str, AuditFrame]:
    g = load_grouping(project)
    out = {}
    for r in g.rings:
        if not r.solve:
            continue
        rd = mask.ring_dir(project, r.id)
        for k, s in enumerate(r.frames):

            def load(s=s, rd=rd):
                final = np.asarray(Image.open(rd / "final" / f"{s}.png")) > 127
                fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{s}.png")) > 127
                return final, fg

            out[f"{s}.jpg"] = AuditFrame(s, r.id, k, load)
    return out


def cache_spec(project: Project, params: AuditParams) -> CacheSpec:
    g = load_grouping(project)
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        inputs={
            "solve": upstream_digest(project, solve.NAME),
            "validate": upstream_digest(project, validate.NAME),
            "masks": digest_set(
                {r.id: upstream_digest(project, mask.NAME, r.id) for r in g.rings if r.solve}
            ),
        },
        tools={},
    )


def load(project: Project) -> dict[str, Any] | None:
    import json

    p = audit_path(project)
    return json.loads(p.read_text()) if p.exists() else None


def flagged_by_ring(res: dict[str, Any]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for r in res.get("frames", []):
        if r["flag"]:
            out.setdefault(r["ring"], []).append(r["frame"])
    return out


def frame_tile(
    project: Project, row: dict, width: int = 800, final: np.ndarray | None = None, title: str = ""
) -> Image.Image:
    """Three-colour overlay of one frame with its audit hits (yellow = red hits, magenta =
    blue hits) and cluster boxes, at `width` px."""
    fi = mask.frame_index(project)
    s = row["stem"]
    rgb = np.asarray(Image.open(project.root / fi[s].ml).convert("RGB"))
    fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{s}.png"), np.float32) / 255
    if final is None:
        final = np.asarray(Image.open(mask.ring_dir(project, row["ring"]) / "final" / f"{s}.png"))
        final = final > 127
    im = overlay.overlay(rgb, fg, final)
    d = ImageDraw.Draw(im)
    for c in row.get("clusters", []):
        for x, y in c["points"]:
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 255, 0))
        d.rectangle(tuple(c["bbox"]), outline=(255, 255, 0), width=3)
    for x, y in row.get("blue_points", []):
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 0, 255))
    im.thumbnail((width, width))
    text = title or f"{row['ring']} f{row['frame']} ({s}) hits {row['red_hits']}"
    return overlay.label(im, text)


def run(project: Project, params: AuditParams | None = None, force: bool = False) -> StageResult:
    params = params or params_for(project)
    spec = cache_spec(project, params)

    def body() -> UnitOutput:
        out = report_dir(project)
        out.mkdir(parents=True, exist_ok=True)
        vm = load_manifest(project, validate.NAME)
        main = vm.summary.get("main_model") if vm else None
        rows: list[dict] = []
        stats: dict[str, Any] = {"available": main is not None}
        if main is not None:
            model = M.read_txt(project.colmap_dir / "txt" / str(main))
            rows, s = audit_model(model, _frames(project), params,
                                  misfit_band=params.misfit_band)  # fmt: skip
            stats |= s | {"pose_disagrees": pose_disagrees(rows, params)}
        res = {"params": params.model_dump(), "stats": stats, "frames": rows}
        atomic_write_json(audit_path(project), res)
        with open(out / "audit.csv", "w", newline="") as fh:
            cols = ["ring", "frame", "stem", "n_obs", "pose_unreliable", "projected"]
            cols += ["red_hits", "blue_hits", "flag", "loo_retriangulated", "loo_skipped"]
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        tiles = [frame_tile(project, r) for r in rows if r["flag"]]
        sheets = overlay.sheets(tiles, out / "audit_sheet.jpg", cols=2)
        by_ring = flagged_by_ring(res)
        log.info(
            "audit: %s of %s frames flagged %s",
            stats.get("frames_flagged", 0),
            stats.get("frames_audited", 0),
            {k: len(v) for k, v in by_ring.items()},
        )
        summary = stats | {"flagged": by_ring}
        paths = [audit_path(project), out / "audit.csv", *sheets]
        return UnitOutput(paths=paths, summary=summary)

    return run_cached(project, spec, body, force=force)
