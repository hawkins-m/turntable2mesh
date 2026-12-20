"""The round-base rule (DESIGN.md §4.4, step 7).

SAM 2 drops a black base's foot where it meets a black turntable; BiRefNet keeps it, but keeps
the turntable too, and nothing in the image tells them apart. The solve does: a round base
standing on the turntable is one fixed circle in the object's frame for every placement. From
the solved model:

1. up: the mean of the rings' camera-orbit normals, pointing towards the cameras;
2. object points: inside SAM 2's object mask in at least half of a sample of frames;
3. the contact circle: a circle fitted to the lowest `slice_rel` of the object points' height;
4. the detection tests (all must pass, else the set is skipped with a note):
   - at least `min_points` points in the slice;
   - residual: median |r - R| / R <= `max_resid` (Asuka 0.29 %; the earlier sets 10-26 %);
   - coverage: points in at least `min_sectors` of 12 angular sectors round the centre (an arc
     of a square base or a figure's two feet doesn't pass);
   - profile: the slice's thirds each fit a circle within `profile_resid` and within
     `profile_radius` of R (a cylinder or a slightly tapered disc; a cone point or a flat
     side doesn't);
5. per frame, the foot: the convex hull of the contact circle and the same circle `foot_rel`
   of the object's height higher, projected with the frame's camera (ML px).

The mask stage adds the BiRefNet pixels inside the foot that touch the final mask.

The record (`20_masks/base_fit.json`) is fitted once per set of SAM 2 outputs (its `basis`) and
kept: a re-solve after the masks change doesn't refit it, so the mask stage and the solve don't
chase each other. New SAM 2 outputs (new clicks, autofix corrections) refit it from whatever
model is current.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from turntable2mesh.colmap import geometry as G
from turntable2mesh.colmap import model as M
from turntable2mesh.core.hashing import atomic_write_json, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import load_manifest

log = logging.getLogger(__name__)

FORMAT = 1
# detection and foot settings (fixed: tuned on Asuka and three sets without a round base,
# 2026-11-21)
SLICE_REL = 0.03
MIN_POINTS = 30
MAX_RESID = 0.03
MIN_SECTORS = 9
PROFILE_RESID = 0.05
PROFILE_RADIUS = 0.15
FOOT_REL = 0.03
SAMPLE_STEP = 4


def record_path(project: Project) -> Path:
    return project.masks_dir / "base_fit.json"


def load(project: Project) -> dict[str, Any] | None:
    import json

    p = record_path(project)
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def main_model(project: Project) -> M.Model | None:
    vm = load_manifest(project, "validate")
    main = vm.summary.get("main_model") if vm else None
    if main is None:
        return None
    d = project.colmap_dir / "txt" / str(main)
    return M.read_txt(d) if d.exists() else None


def fit_circle_2d(xy: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.column_stack([2 * xy, np.ones(len(xy))])
    s = np.linalg.lstsq(a, (xy**2).sum(1), rcond=None)[0]
    return s[:2], float(np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0.0)))


def _orbit_normal(c: np.ndarray) -> np.ndarray:
    _, _, vt = np.linalg.svd(c - c.mean(0))
    return vt[2]


def detect(P: np.ndarray, up: np.ndarray) -> dict[str, Any]:
    """The detection tests on object points P (N, 3) with unit up axis `up`. Returns a dict
    with `ok`, `note`, the test values and (when ok) the circle."""
    h = P @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    span = float(hi - lo)
    out: dict[str, Any] = {"ok": False, "object_points": len(P)}
    if span <= 0:
        return out | {"note": "no object height"}
    sel = (h >= lo) & (h <= lo + SLICE_REL * span)
    sl, hs = P[sel], h[sel]
    out["slice_points"] = int(len(sl))
    if len(sl) < MIN_POINTS:
        return out | {"note": f"too few points at the bottom ({len(sl)} < {MIN_POINTS})"}
    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    xy = np.column_stack([sl @ e1, sl @ e2])
    c, r = fit_circle_2d(xy)
    res = np.abs(np.hypot(*(xy - c).T) - r)
    keep = res < 3 * np.median(res) + 1e-12
    c, r = fit_circle_2d(xy[keep])
    if r <= 0:
        return out | {"note": "no circle"}
    d = xy[keep] - c
    resid = float(np.median(np.abs(np.hypot(*d.T) - r)) / r)
    ang = np.arctan2(d[:, 1], d[:, 0])
    sectors = int(len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 12).clip(0, 11))))
    profile = []
    edges = lo + SLICE_REL * span * np.array([0, 1 / 3, 2 / 3, 1])
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = keep & (hs >= a) & (hs <= b)
        if m.sum() < 10:
            profile.append(None)
            continue
        cc, rr = fit_circle_2d(xy[m])
        rs = float(np.median(np.abs(np.hypot(*(xy[m] - cc).T) - rr)) / max(rr, 1e-12))
        profile.append({"resid": round(rs, 4), "radius_rel": round(rr / r, 4)})
    prof_ok = [p is not None and p["resid"] <= PROFILE_RESID
               and abs(p["radius_rel"] - 1) <= PROFILE_RADIUS for p in profile]  # fmt: skip
    out |= {
        "resid_rel_radius": round(resid, 4),
        "sectors": sectors,
        "profile": profile,
        "radius_rel_height": round(r / span, 4),
    }
    if resid > MAX_RESID:
        return out | {"note": f"not a circle: residual {resid:.1%} of the radius > {MAX_RESID:.0%}"}
    if sectors < MIN_SECTORS:
        return out | {"note": f"points cover {sectors} of 12 sectors (< {MIN_SECTORS})"}
    if sum(prof_ok) < 2:
        return out | {"note": "profile: the bottom slice's thirds don't fit one circle"}
    centre = c[0] * e1 + c[1] * e2
    return out | {
        "ok": True,
        "note": f"round base: residual {resid:.2%} of the radius, {sectors}/12 sectors",
        "circle": {
            "centre": centre.tolist(),
            "up": up.tolist(),
            "e1": e1.tolist(),
            "e2": e2.tolist(),
            "radius": r,
            "bottom": float(lo),
            "height": span,
        },
    }


def foot_points(circle: dict, foot_rel: float = FOOT_REL, n: int = 180) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    up, e1, e2 = (np.array(circle[k]) for k in ("up", "e1", "e2"))
    ctr = np.array(circle["centre"])
    ring = ctr + circle["radius"] * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))
    lo = ring + np.outer(np.full(n, circle["bottom"]), up)
    hi = lo + np.outer(np.full(n, foot_rel * circle["height"]), up)
    return np.vstack([lo, hi])


def project_foot(model: M.Model, im: M.Image, X: np.ndarray, size: tuple[int, int]):
    """The foot's convex hull in ML px [[x, y], ...], or None when any of it is behind the
    camera."""
    from scipy.spatial import ConvexHull

    cam = model.cameras[im.camera]
    x, y, z = G.project(cam, im.R, im.t, X)
    if not np.all(z > 0) or not np.all(np.isfinite(x) & np.isfinite(y)):
        return None
    w, h = size
    pts = np.column_stack([x * w / cam[1], y * h / cam[2]])
    hull = pts[ConvexHull(pts).vertices]
    return [[round(float(a), 2), round(float(b), 2)] for a, b in hull]


def fit(project: Project, rings: list, basis: str, ml_sizes: dict[str, tuple[int, int]],
        object_mask, write: bool = True) -> dict[str, Any]:  # fmt: skip
    """Fit the round base from the current model. `rings`: the grouping's rings; `object_mask`
    (ring, stem) -> bool array at ML size (SAM 2's object mask). Returns the record, and writes
    it unless write=False."""
    rec: dict[str, Any] = {"format": FORMAT, "basis": basis, "status": "skipped"}
    model = main_model(project)
    if model is None:
        rec["note"] = "no solved model yet: the rule runs after the first solve"
        rec["status"] = "no model"
        return rec  # not written: the next mask run after a solve fits it
    rec["model"] = str(load_manifest(project, "validate").summary.get("main_model"))
    by = model.by_name()
    video = [r for r in rings if r.mode == "video" and r.solve]
    normals = []
    for r in video:
        c = np.array([by[f"{s}.jpg"].center for s in r.frames if f"{s}.jpg" in by])
        if len(c) < 6:
            continue
        n = _orbit_normal(c)
        if (c.mean(0) - model.xyz.mean(0)) @ n < 0:
            n = -n
        normals.append(n)
    if not normals:
        rec["note"] = "no turntable ring with 6 or more solved frames"
        if write:
            atomic_write_json(record_path(project), rec)
        return rec
    up = np.mean(normals, 0)
    up /= np.linalg.norm(up)
    good = (model.track >= 3) & (model.error <= 1.5)
    X = model.xyz[good]
    inside = np.zeros(len(X))
    seen = np.zeros(len(X))
    for r in video:
        for s in r.frames[::SAMPLE_STEP]:
            im = by.get(f"{s}.jpg")
            if im is None:
                continue
            obj = object_mask(r.id, s)
            hgt, wid = obj.shape
            cam = model.cameras[im.camera]
            x, y, z = G.project(cam, im.R, im.t, X)
            x, y = x * wid / cam[1], y * hgt / cam[2]
            ok = (z > 0) & (x >= 0) & (y >= 0) & (x < wid) & (y < hgt)
            ii = np.nonzero(ok)[0]
            seen[ii] += 1
            inside[ii] += obj[y[ii].astype(int), x[ii].astype(int)]
    P = X[(seen >= 5) & (inside / np.maximum(seen, 1) >= 0.5)]
    det = detect(P, up)
    rec["tests"] = {k: v for k, v in det.items() if k not in ("ok", "circle")}
    rec["note"] = det["note"]
    if det["ok"]:
        rec["status"] = "detected"
        rec["circle"] = det["circle"]
        rec["foot_rel"] = FOOT_REL
        X = foot_points(det["circle"])
        feet = {}
        for r in video:
            for s in r.frames:
                im = by.get(f"{s}.jpg")
                if im is not None and s in ml_sizes:
                    poly = project_foot(model, im, X, ml_sizes[s])
                    if poly is not None:
                        feet[s] = poly
        rec["feet"] = feet
    log.info("base fit: %s (%s)", rec["status"], rec["note"])
    if write:
        atomic_write_json(record_path(project), rec)
    return rec


def feet_digest(rec: dict | None, stems: list[str]) -> str | None:
    """The cache input for one ring: its frames' feet, or None when no base was detected."""
    if not rec or rec.get("status") != "detected":
        return None
    feet = rec.get("feet", {})
    return digest({"format": FORMAT, "feet": {s: feet.get(s) for s in stems}})


def add_foot(final: np.ndarray, fg: np.ndarray, poly: list | None) -> np.ndarray:
    """The pixels to add: BiRefNet-kept (fg) pixels inside the foot polygon, not in the final
    mask, in pieces that touch it. Boolean arrays at ML size."""
    from scipy import ndimage as ndi

    if not poly:
        return np.zeros_like(final)
    h, w = final.shape
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in poly], fill=255)
    cand = fg & (np.asarray(im) > 0) & ~final
    if not cand.any():
        return cand
    lab, _ = ndi.label(cand)
    touch = np.unique(lab[ndi.binary_dilation(final) & cand])
    return np.isin(lab, touch[touch > 0])
