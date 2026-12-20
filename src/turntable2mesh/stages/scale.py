"""mesh_scale (DESIGN.md §4.8): real-world size for the textured mesh.

The mesh (mesh_texture's OBJ) is in the solve's units. This stage finds a scale factor, in mm
per solve unit, from the first source the project has, in this order:
  1. markers      ArUco corners (`aids`), triangulated per side with the solved full-res
                  cameras; their distances against the layout file's corner positions
  2. turntable    [turntable] diameter against the rim measured in the solve (below)
  3. object       the longest of [object] dimensions against the mesh's longest extent
  4. none         units stay "solve" (no scaled mesh written)
When a second source exists it is reported as a check (`check_difference_pct`), with a warning
past `check_tol_pct` (2 %). scale.json is always written: every source is listed with its status
(used, check or rejected), the reason, and the factor it gives or would have given.

The rim, measured in the solve. Within one side the object sits still on the turntable, so in
the solve's frame the cameras of that side's rings orbit the turntable axis: a circle fitted to
each ring's camera centres gives the axis (its normal, the centre on it). The turntable's top
face is then a circle of radius r at height h on that axis; (h, r) are fitted so the circle,
projected into frames of every ring, lies on the ring's turntable ellipse from the mask stage
(ring-wide fit, ML px; the top face's ellipse). Each side gives a diameter on its own; they
should agree (the turntable doesn't change between sides). A side's rim is rejected when its
median residual is above `rim_max_resid_frac` of the ellipse's half-width, or when it follows less
than `rim_min_outline_frac` of the ellipse's outline; with no side left the next source is used.

[object] dimensions (one to three lengths) are the outer size of the smallest box the object
fits in. They are compared with the mesh's oriented-bounding-box extents after scaling: all three
sorted against sorted extents when three are given, otherwise only the largest against the
longest extent. With two or three lengths, `object_ratios` gives the scale each axis alone would
imply and their spread, so one bad measurement shows up as the axis out of line. The axis-aligned,
PCA and minimum-volume boxes are all reported (`boxes`).

[turntable] diameter is read here only, not by group or geometry (setting it would re-run them,
and everything keyed on them, for a value they only reported): their CHECK notes on the
measured plate edge and the marker layout's turntable size are reported here too.

Outputs in 60_exports/mesh-openmvs/<mode>/: scale.json (everything above) and, when a source
was found, textured_scaled.obj (vertices in mm; same faces, texture coordinates and .mtl).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from turntable2mesh.core.hashing import atomic_write_json, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    NeedsInput,
    StageResult,
    UnitOutput,
    load_manifest,
    run_cached,
    upstream_digest,
)

log = logging.getLogger(__name__)

NAME = "mesh_scale"
VERSION = 2
SOURCES = ("markers", "turntable", "object")
SCALED = "textured_scaled.obj"


class ScaleParams(BaseModel):
    check_tol_pct: float = 2.0  # sources disagreeing by more than this: warning
    # rim limits from three sets: the GPU and figure rims pass, R2's don't
    rim_max_resid_frac: float = 0.02  # rim fit's median residual / ellipse half-width, at most
    rim_frames_per_ring: int = 8  # frames per ring the projected rim is compared in
    min_ring_frames: int = 6  # registered frames a ring needs to give the axis
    rim_min_radius_frac: float = 0.05  # rim radius / camera orbit radius, below it: collapsed
    rim_outline_tol_frac: float = 0.03  # projected rim within this of the ellipse half-width
    rim_min_outline_frac: float = 0.5  # share of the ellipse's outline the rim must follow


def params_for(project: Project, **overrides) -> ScaleParams:
    return ScaleParams(**(project.params(NAME) | overrides))


# --- mesh geometry ----------------------------------------------------------------------


def obj_vertices(path: Path) -> np.ndarray:
    """(N, 3) vertex positions of an OBJ ("v x y z" lines)."""
    rows = [ln.split()[1:4] for ln in Path(path).read_bytes().split(b"\n") if ln[:2] == b"v "]
    return np.array(rows, dtype=np.float64).reshape(-1, 3)


def _min_rect(xy: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Smallest-area rectangle around 2-D points (rotating calipers on the hull edges):
    (area, its two side lengths, its angle in radians)."""
    from scipy.spatial import ConvexHull

    h = xy[ConvexHull(xy).vertices]
    e = np.roll(h, -1, 0) - h
    best = (np.inf, np.zeros(2), 0.0)
    for a in np.unique(np.mod(np.arctan2(e[:, 1], e[:, 0]), np.pi / 2)):
        c, s = np.cos(a), np.sin(a)
        q = h @ np.array([[c, s], [-s, c]]).T
        ext = q.max(0) - q.min(0)
        if ext[0] * ext[1] < best[0]:
            best = (float(ext[0] * ext[1]), ext, float(a))
    return best


def _box(v: np.ndarray, axes: np.ndarray) -> dict[str, np.ndarray]:
    """The box around v along the rows of `axes`, sorted by extent (ascending)."""
    q = v @ axes.T
    lo, hi = q.min(0), q.max(0)
    order = np.argsort(hi - lo, kind="stable")
    return {"extents": (hi - lo)[order], "axes": axes[order], "center": (lo + hi) / 2 @ axes}


def oriented_box(v: np.ndarray) -> dict[str, np.ndarray]:
    """A small oriented bounding box, {"extents" (ascending), "axes" (rows, same order),
    "center"}: for each convex-hull face normal, the box with one side along it and the smallest
    rectangle across it; the smallest volume wins (exact when the best box has a face on a hull
    face; the usual approximation)."""
    from scipy.spatial import ConvexHull, QhullError

    if len(v) == 0:
        return {"extents": np.zeros(3), "axes": np.eye(3), "center": np.zeros(3)}
    try:
        hull = ConvexHull(v)
    except (QhullError, ValueError):
        return _box(v, np.eye(3))
    h = v[hull.vertices]
    best, axes = np.inf, np.eye(3)
    for n in np.unique(np.round(hull.equations[:, :3], 6), axis=0):
        n = n / np.linalg.norm(n)
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        area, _, a = _min_rect(np.column_stack([h @ e1, h @ e2]))
        vol = area * float(np.ptp(h @ n))
        if vol < best:
            c, s = np.cos(a), np.sin(a)
            best, axes = vol, np.stack([c * e1 + s * e2, c * e2 - s * e1, n])
    return _box(h, axes)


def oriented_extents(v: np.ndarray) -> np.ndarray:
    """Sorted extents (ascending) of oriented_box."""
    return np.asarray(oriented_box(v)["extents"], dtype=np.float64)


def pca_box(v: np.ndarray) -> dict[str, np.ndarray]:
    """The box along the vertices' principal axes (same keys as oriented_box)."""
    if len(v) < 4:
        return _box(v, np.eye(3)) if len(v) else oriented_box(v)
    return _box(v, np.linalg.eigh(np.cov(v.T))[1].T)


def _box_report(box: dict[str, np.ndarray], scale: float | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "extents_solve": [round(float(e), 6) for e in box["extents"]],
        "axes": [[round(float(x), 5) for x in a] for a in box["axes"]],
        "center_solve": [round(float(x), 6) for x in box["center"]],
    }
    if scale:
        out["extents_mm"] = [round(float(e) * scale, 1) for e in box["extents"]]
    return out


def mesh_boxes(v: np.ndarray, scale: float | None = None) -> dict[str, Any]:
    """The mesh's boxes, smallest extent first: axis-aligned (its axes are the solve's),
    PCA and minimum-volume. `turn_deg` is how far the minimum-volume box's longest axis is
    from the nearest solve axis."""
    aligned = _box(v, np.eye(3)) if len(v) else oriented_box(v)
    obb = oriented_box(v)
    turn = np.degrees(np.arccos(np.clip(np.abs(obb["axes"][-1]).max(), 0.0, 1.0)))
    return {
        "axis_aligned": _box_report(aligned, scale),
        "pca": _box_report(pca_box(v), scale),
        "oriented": _box_report(obb, scale) | {"method": "minimum volume over hull faces"},
        "turn_deg": round(float(turn), 2),
    }


def write_scaled_obj(src: Path, dst: Path, s: float) -> None:
    """Copy an OBJ with every vertex position multiplied by s (texture coordinates, normals'
    directions, faces and the mtllib line unchanged)."""
    tmp = dst.with_suffix(".obj.tmp")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        for ln in fi:
            if ln[:2] == b"v ":
                p = ln.split()
                xyz = " ".join(f"{float(x) * s:.6f}" for x in p[1:4])
                rest = b" " + b" ".join(p[4:]) if len(p) > 4 else b""  # vertex colours
                fo.write(b"v " + xyz.encode() + rest + b"\n")
            else:
                fo.write(ln)
    tmp.replace(dst)


_PLY_SIZES = {"char": 1, "uchar": 1, "int8": 1, "uint8": 1, "short": 2, "ushort": 2, "int16": 2,
              "uint16": 2, "int": 4, "uint": 4, "int32": 4, "uint32": 4, "float": 4, "float32": 4,
              "double": 8, "float64": 8}  # fmt: skip


def write_scaled_ply(src: Path, dst: Path, s: float) -> dict[str, int]:
    """Copy a binary little-endian PLY with every vertex position multiplied by s. The vertex
    element must come first and start with float x, y, z (other vertex properties scalar and
    kept); the header and everything after the vertices (faces) are copied byte for byte.
    Returns {"vertices", "faces"}. Raises ValueError for any other layout."""
    raw = src.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii")
    lines = head.splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{src.name}: not a binary little-endian PLY")
    elems: list[tuple[str, int, list[list[str]]]] = []
    for ln in lines:
        t = ln.split()
        if t[:1] == ["element"]:
            elems.append((t[1], int(t[2]), []))
        elif t[:1] == ["property"] and elems:
            elems[-1][2].append(t[1:])
    if not elems or elems[0][0] != "vertex":
        raise ValueError(f"{src.name}: the vertex element must come first")
    _, nv, props = elems[0]
    if [q[-1] for q in props[:3]] != ["x", "y", "z"] or any(q[0] not in ("float", "float32")
                                                           for q in props[:3]):  # fmt: skip
        raise ValueError(f"{src.name}: vertices must start with float x, y, z")
    if any(q[0] == "list" for q in props):
        raise ValueError(f"{src.name}: list properties on vertices aren't supported")
    stride = sum(_PLY_SIZES[q[0]] for q in props)
    vb = np.frombuffer(raw, dtype=np.uint8, count=nv * stride, offset=end).reshape(nv, stride)
    xyz = vb[:, :12].copy().view("<f4").reshape(nv, 3)
    out = vb.copy()
    out[:, :12] = (xyz.astype(np.float64) * s).astype("<f4").view(np.uint8).reshape(nv, 12)
    tmp = dst.with_suffix(".ply.tmp")
    with open(tmp, "wb") as fo:
        fo.write(raw[:end])
        fo.write(out.tobytes())
        fo.write(raw[end + nv * stride :])
    tmp.replace(dst)
    nf = next((n for name, n, _ in elems if name == "face"), 0)
    return {"vertices": nv, "faces": nf}


# --- the rim, measured in the solve -------------------------------------------------------


def orbit_circle(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Circle through 3-D camera centres: (centre, unit normal, radius, out-of-plane
    spread / in-plane spread)."""
    c0 = c.mean(0)
    _, sv, vt = np.linalg.svd(c - c0)
    e1, e2, n = vt
    xy = np.column_stack([(c - c0) @ e1, (c - c0) @ e2])
    a = np.column_stack([2 * xy, np.ones(len(xy))])
    sol = np.linalg.lstsq(a, (xy**2).sum(1), rcond=None)[0]
    centre = c0 + sol[0] * e1 + sol[1] * e2
    return centre, n, float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)), float(sv[2] / sv[0])


def top_ellipse(tt: list[float], s: float) -> tuple[float, ...]:
    """The turntable region's top-face ellipse (mask manifest `turntable`: cx, cy, a, b, t in
    ML px, roll in degrees) in ellipse_r's parameters, scaled by s (camera px per ML px)."""
    cx, cy, a, b, t, roll_deg = tt
    th = np.radians(roll_deg)
    tcx, tcy = cx + t / 2 * np.sin(th), cy - t / 2 * np.cos(th)  # top face: the sweep's top
    return (tcx * s, tcy * s, a * s, b * s, 0.0, th)


def outline_found(el: tuple[float, ...], u: np.ndarray, v: np.ndarray, z: np.ndarray,
                  tol_px: float, sectors: int = 36) -> float:  # fmt: skip
    """Share of the ellipse's outline the projected rim follows: the ellipse is cut into equal
    angular sectors, and a sector counts when a projected point in it lies within tol_px of the
    outline (measured along the ray from the ellipse's centre). A rim collapsed to a point, or one
    that matches only part of the ellipse, finds little."""
    cx, cy, a, b, _, th = el
    c, s = np.cos(th), np.sin(th)
    x = ((u - cx) * c + (v - cy) * s) / a
    y = (-(u - cx) * s + (v - cy) * c) / b
    ang = np.arctan2(y, x)
    off = (np.hypot(x, y) - 1) * np.hypot(a * np.cos(ang), b * np.sin(ang))
    hit = (z > 0) & (np.abs(off) <= tol_px)
    bins = np.floor((ang[hit] + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    return len(np.unique(bins)) / sectors


def fit_rim(rings: list[dict], cameras: dict, p: ScaleParams) -> dict:
    """One side's rim. rings: [{"id", "images": [model Image], "ellipse": ellipse_r params in
    camera px}]; cameras: camera id -> COLMAP camera. Returns {"diameter": solve units, "h",
    "resid_px", "resid_frac", "axis_spread_deg", "rings": {...}} or {"error": why}."""
    from scipy.optimize import least_squares

    from turntable2mesh.colmap import geometry as G
    from turntable2mesh.qa.turntable import ellipse_r

    use = [r for r in rings if len(r["images"]) >= p.min_ring_frames]
    if not use:
        return {"error": f"no ring with {p.min_ring_frames}+ registered frames"}
    orbits = [orbit_circle(np.array([im.center for im in r["images"]])) for r in use]
    ns = np.array([o[1] if o[1] @ orbits[0][1] > 0 else -o[1] for o in orbits])
    n = ns.mean(0) / np.linalg.norm(ns.mean(0))
    p0 = np.mean([o[0] for o in orbits], 0)
    radius = float(np.mean([o[2] for o in orbits]))
    spread = np.degrees(np.arccos(np.clip(ns @ n, -1, 1)))
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    phi = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    ring_circle = np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    obs = []
    for r in use:
        if r.get("ellipse") is None:
            continue
        step = max(1, len(r["images"]) // p.rim_frames_per_ring)
        obs += [(r["id"], im, r["ellipse"]) for im in r["images"][::step]]
    if not obs:
        return {"error": "no ring has a turntable ellipse from the mask stage"}

    def res(x, only: str | None = None) -> np.ndarray:
        pts = p0 + x[0] * n + x[1] * ring_circle
        out = []
        for rid, im, el in obs:
            if only is None or rid == only:
                u, v, z = G.project(cameras[im.camera], im.R, im.t, pts)
                d = (ellipse_r(el, u, v) - 1) * el[3]
                out.append(np.where(z > 0, d, 10 * el[3]))
        return np.concatenate(out)

    best = None
    for h0 in np.linspace(-radius, radius, 21):
        for r0 in (0.1, 0.25, 0.5, 1.0):
            s = least_squares(res, [h0, r0 * radius], loss="soft_l1", f_scale=5.0)
            if abs(s.x[1]) < p.rim_min_radius_frac * radius:
                continue  # collapsed to a point: small residuals, but no rim
            if best is None or s.cost < best.cost:
                best = s
    if best is None:
        return {"error": "the rim fit collapsed to a point from every start"}
    h, rad = float(best.x[0]), abs(float(best.x[1]))
    resid = np.abs(res(best.x))
    half = float(np.mean([el[2] for _, _, el in obs]))
    rim = p0 + best.x[0] * n + best.x[1] * ring_circle
    found = []
    for _, im, el in obs:
        u, v, z = G.project(cameras[im.camera], im.R, im.t, rim)
        found.append(outline_found(el, u, v, z, p.rim_outline_tol_frac * el[2]))
    per_ring = {}
    for rid in dict.fromkeys(o[0] for o in obs):
        s1 = least_squares(lambda x, rid=rid: res(x, rid), best.x, loss="soft_l1", f_scale=5.0)
        per_ring[rid] = {
            "diameter": round(2 * abs(float(s1.x[1])), 5),
            "resid_px": round(float(np.median(np.abs(res(s1.x, rid)))), 1),
        }
    return {
        "diameter": round(2 * rad, 5),
        "h": round(h, 5),
        "resid_px": round(float(np.median(resid)), 1),
        "resid_frac": round(float(np.median(resid)) / half, 4),
        "outline_frac": round(float(np.median(found)), 3),
        "rings_fitted": len({o[0] for o in obs}),
        "rings_total": len(rings),
        "axis_spread_deg": round(float(spread.max()), 3),
        "orbit_planarity": [round(o[3], 4) for o in orbits],
        "rings": per_ring,
    }


def _model(project: Project):
    from turntable2mesh.colmap.model import read_txt
    from turntable2mesh.exporters import fullres

    d = fullres.export_dir(project) / "sparse" / "0"
    if not (d / "images.txt").exists():
        return None
    return read_txt(d)


def _sides(project: Project) -> dict[str, list]:
    """side -> its video rings (in grouping order)."""
    from turntable2mesh.stages.group import load_grouping

    out: dict[str, list] = {}
    for r in load_grouping(project).rings:
        if r.mode == "video":
            out.setdefault(r.side or "-", []).append(r)
    return out


def rim_problem(side: dict, p: ScaleParams) -> str | None:
    """Why a side's fitted rim can't be trusted, or None."""
    if side["resid_frac"] > p.rim_max_resid_frac:
        return (f"median residual {side['resid_frac']:.1%} of the ellipse half-width "
                f"(limit {p.rim_max_resid_frac:.1%})")  # fmt: skip
    if side.get("outline_frac", 1.0) < p.rim_min_outline_frac:
        return (f"rim follows {side['outline_frac']:.0%} of the ellipse outline "
                f"(at least {p.rim_min_outline_frac:.0%} needed)")  # fmt: skip
    return None


def measure_rim(project: Project, p: ScaleParams, model=None) -> dict:
    """{"sides": {side: fit_rim result}, "diameter": mean over the sides that fit, "spread_pct"}
    or {"error": why}."""
    from PIL import Image as PILImage

    from turntable2mesh.stages.ingest import load_frames

    model = model or _model(project)
    if model is None:
        return {"error": "no full-res export model (60_exports/fullres/sparse/0)"}
    by_name = model.by_name()
    frames = {f.stem: f for f in load_frames(project).frames}
    sides = {}
    for side, rings in _sides(project).items():
        rr = []
        for r in rings:
            ims = [by_name[f"{s}.jpg"] for s in r.frames if f"{s}.jpg" in by_name]
            m = load_manifest(project, "mask", r.id)
            tt = m.summary.get("turntable") if m else None
            el = None
            if ims and tt and m.summary.get("turntable_ok", True):
                f0 = frames[r.frames[0]]
                with PILImage.open(project.root / f0.ml) as im:
                    ml_w = im.width
                el = top_ellipse(tt, model.cameras[ims[0].camera][1] / ml_w)
            rr.append({"id": r.id, "images": ims, "ellipse": el})
        sides[side] = fit_rim(rr, model.cameras, p)
    for v in sides.values():
        if "diameter" in v and (why := rim_problem(v, p)):
            v["rejected"] = why
    good = {k: v for k, v in sides.items() if "diameter" in v and "rejected" not in v}
    limits = {"max_resid_frac": p.rim_max_resid_frac, "min_outline_frac": p.rim_min_outline_frac}
    if not good:
        why = "; ".join(
            f"side {k}: {v.get('error') or v.get('rejected')}" for k, v in sides.items()
        )
        out = {"error": why or "no video rings", "sides": sides, "limits": limits}
        fitted = [v["diameter"] for v in sides.values() if "diameter" in v]
        if fitted:  # what the rejected sides would have given, for the report only
            out["rejected_diameter"] = round(float(np.mean(fitted)), 5)
        return out
    ds = [v["diameter"] for v in good.values()]
    return {
        "sides": sides,
        "diameter": round(float(np.mean(ds)), 5),
        "spread_pct": round(100 * (max(ds) - min(ds)) / float(np.mean(ds)), 2),
        "limits": limits,
    }


# --- markers -------------------------------------------------------------------------------


def marker_scale(observations: dict[str, dict[int, list]], images: dict, cameras: dict,
                 layout, px_scale: float, min_views: int = 3) -> dict:  # fmt: skip
    """Scale (mm per solve unit) from marker corners seen in one side's frames.
    observations: stem -> {marker id: 4 corners in proxy px}; images: stem -> model Image;
    px_scale: camera px per proxy px. Each corner is triangulated from every frame that sees
    it; every pair of triangulated corners gives layout distance / solve distance."""
    from turntable2mesh.colmap import geometry as G

    keys = sorted({(mid, k) for o in observations.values() for mid in o for k in range(4)
                   if mid in layout.corners})  # fmt: skip
    stems = [s for s in observations if s in images]
    if len(keys) < 4 or len(stems) < 2:
        return {"error": "too few marker corners or frames"}
    P = np.zeros((len(keys), len(stems), 3, 4))
    uv = np.zeros((len(keys), len(stems), 2))
    valid = np.zeros((len(keys), len(stems)))
    for j, s in enumerate(stems):
        im = images[s]
        cam = cameras[im.camera]
        Pj = np.hstack([im.R, im.t.reshape(3, 1)])
        for i, (mid, k) in enumerate(keys):
            c = observations[s].get(mid)
            if c is None:
                continue
            P[i, j] = Pj
            uv[i, j] = G.normalized(cam, np.asarray(c, float)[k : k + 1] * px_scale)[0]
            valid[i, j] = 1
    ok = valid.sum(1) >= min_views
    X = G.triangulate(P[ok], uv[ok], valid[ok])
    mm = np.array([layout.corners[mid][k] for (mid, k), o in zip(keys, ok, strict=True) if o])
    if len(X) < 4:
        return {"error": f"fewer than 4 corners seen in {min_views}+ frames"}
    iu = np.triu_indices(len(X), 1)
    d_solve = np.linalg.norm(X[:, None] - X[None], axis=2)[iu]
    d_mm = np.linalg.norm(mm[:, None] - mm[None], axis=2)[iu]
    keep = (d_solve > 0) & (d_mm > 0.5 * layout.marker_size_mm) & np.isfinite(d_solve)
    ratio = d_mm[keep] / d_solve[keep]
    if len(ratio) == 0:
        return {"error": "no usable corner pairs"}
    q1, med, q3 = np.percentile(ratio, [25, 50, 75])
    return {"scale": float(med), "corners": int(len(X)), "pairs": int(len(ratio)),
            "iqr_pct": round(float(100 * (q3 - q1) / med), 2)}  # fmt: skip


def markers_source(project: Project, model) -> dict | None:
    """Per side marker scales, combined (median); None when the project has no layout."""
    from turntable2mesh.aids import markers as M
    from turntable2mesh.stages import aids
    from turntable2mesh.stages.ingest import load_frames

    try:
        layout = M.project_layout(project)
    except M.LayoutError as e:
        return {"error": f"marker layout: {e}"}
    if layout is None:
        return None
    data = aids.load(project)
    if data is None or model is None:
        return {"error": "markers configured, but no aids results or full-res model"}
    by_name = model.by_name()
    frames = {f.stem: f for f in load_frames(project).frames}
    sides = {}
    for side, rings in _sides(project).items():
        stems = [s for r in rings for s in r.frames]
        obs = {s: aids.marker_obs(data, s) for s in stems}
        obs = {s: o for s, o in obs.items() if o}
        images = {s: by_name[f"{s}.jpg"] for s in obs if f"{s}.jpg" in by_name}
        if not images:
            sides[side] = {"error": "no registered frame with markers"}
            continue
        s0 = next(iter(images))
        px = model.cameras[images[s0].camera][1] / frames[s0].proxy_size[0]
        sides[side] = marker_scale(obs, images, model.cameras, layout, px)
    good = [v["scale"] for v in sides.values() if "scale" in v]
    if not good:
        return {"error": "; ".join(f"side {k}: {v['error']}" for k, v in sides.items())}
    return {"scale": float(np.median(good)), "sides": sides, "layout": layout.name}


# --- the stage -----------------------------------------------------------------------------


def _pct(a: float, b: float) -> float:
    return round(100 * (a / b - 1), 2)


def compare_dimensions(dims_mm: list[float], extents_mm: np.ndarray) -> list[dict]:
    """[object] dimensions against the scaled mesh's sorted OBB extents (largest first)."""
    ext = sorted((float(e) for e in extents_mm), reverse=True)
    dims = sorted(dims_mm, reverse=True)
    if len(dims) < 3:
        dims, ext = dims[:1], ext[:1]
    return [{"given_mm": d, "mesh_mm": round(e, 1), "difference_pct": _pct(e, d)}
            for d, e in zip(dims, ext, strict=True)]  # fmt: skip


def dimension_ratios(dims_mm: list[float], extents_solve: np.ndarray,
                     tol_pct: float = 2.0) -> dict[str, Any]:  # fmt: skip
    """The scale each given length implies on its own: lengths and the box's longest extents, both
    sorted, are paired. With two or three lengths, `spread_pct` is (largest - smallest factor) /
    median; past tol_pct the lengths disagree, and with three the axis furthest from the median is
    named as `out_of_line` (two can't say which one is wrong)."""
    dims = sorted((float(d) for d in dims_mm), reverse=True)
    ext = sorted((float(e) for e in extents_solve), reverse=True)[: len(dims)]
    factors = [d / e for d, e in zip(dims, ext, strict=True)]
    med = float(np.median(factors))
    out: dict[str, Any] = {
        "axes": [{"given_mm": d, "mesh_solve": round(e, 6), "factor": round(f, 6),
                  "vs_median_pct": _pct(f, med)}
                 for d, e, f in zip(dims, ext, factors, strict=True)],
        "spread_pct": None,
        "out_of_line": None,
    }  # fmt: skip
    if len(dims) == 1:
        out["note"] = "one length: compared with the box's longest axis"
        return out
    out["spread_pct"] = round(100 * (max(factors) - min(factors)) / med, 2)
    if out["spread_pct"] > tol_pct and len(dims) == 3:
        out["out_of_line"] = dims[int(np.argmax([abs(f - med) for f in factors]))]
    return out


def _object_dims(project: Project) -> tuple[list[dict], str | None]:
    """([object] dimensions, the problem with them): a bad setting must not stop the stage."""
    try:
        return project.object_dimensions(), None
    except ValueError as e:
        return [], str(e)


def _rim_inputs(project: Project) -> dict[str, str]:
    from turntable2mesh.exporters import fullres

    inputs: dict[str, str] = {}
    if load_manifest(project, fullres.NAME, fullres.PROFILE) is not None:
        inputs["fullres"] = upstream_digest(project, fullres.NAME, fullres.PROFILE)
    try:
        sides = _sides(project)
    except NeedsInput:
        return inputs
    rings = []
    for side, rs in sides.items():
        for r in rs:
            m = load_manifest(project, "mask", r.id)
            tt = (m.summary.get("turntable"), m.summary.get("turntable_ok")) if m else None
            rings.append([side, r.id, r.frames, tt])
    inputs["rings"] = digest(rings)
    return inputs


def cache_spec(project: Project, mode: str, p: ScaleParams) -> CacheSpec:
    from turntable2mesh.aids import markers as M
    from turntable2mesh.stages import aids, geometry

    inputs = {"mesh": upstream_digest(project, "mesh_texture", mode)}
    dims, bad = _object_dims(project)
    if dims or bad:
        inputs["object_dimensions_mm"] = digest([d["mm"] for d in dims] if dims else bad)
    dia, _ = geometry.project_diameter(project)
    if dia:
        inputs["turntable_diameter_mm"] = str(dia["mm"])
    try:
        layout = M.project_layout(project)
    except M.LayoutError:
        layout = None
    if layout is not None:
        inputs["layout"] = layout.digest
        for st in (aids.NAME,):
            if load_manifest(project, st) is not None:
                inputs[st] = upstream_digest(project, st)
    for gm in sorted((project.root / "manifests").glob(f"{geometry.NAME}.*.json")):
        unit = gm.stem.split(".", 1)[1]
        inputs[f"geometry.{unit}"] = upstream_digest(project, geometry.NAME, unit)
    inputs |= _rim_inputs(project)
    from turntable2mesh.stages import mesh

    if mesh.params_for(project).keep_master and load_manifest(project, "mesh_reconstruct", mode):
        # the archival master (master_scaled.ply) is made from this mesh.ply; projects with
        # keep_master off keep their old key
        inputs["master"] = upstream_digest(project, "mesh_reconstruct", mode)
    return CacheSpec(stage=NAME, unit=mode, version=VERSION, params=p, inputs=inputs, tools={})


def _diameter_checks(project: Project, setting: dict | None) -> list[str]:
    """geometry's plate-edge measurement and the marker layout against [turntable] diameter
    (the CHECK notes geometry and group gave before option C)."""
    from turntable2mesh.aids import markers as M
    from turntable2mesh.stages import geometry

    if not setting:
        return []
    try:
        layout = M.project_layout(project)
    except M.LayoutError:
        layout = None
    notes: list[str] = []
    for f in sorted((project.reports_dir / "aids" / "rings").glob("*/geometry.json")):
        g = json.loads(f.read_text())
        ring = f.parent.name
        lay = layout if g.get("markers") else None
        for n in geometry.diameter_notes(g.get("edge_measured_mm"), lay, setting):
            notes.append(f"{ring}: {n}")
    return list(dict.fromkeys(notes))


def _guarded(what: str, fn: Callable[[], dict | None]) -> dict | None:
    """Run one source's measurement; any failure becomes that source's error, never the stage's."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 (a source that fails must not lose the report)
        log.warning("mesh_scale: %s failed: %s: %s", what, type(e).__name__, e)
        return {"error": f"{type(e).__name__}: {e}"}


def _measure_sources(
    project: Project, p: ScaleParams, ext: np.ndarray
) -> tuple[dict, dict, Any, list[dict]]:
    """(sources, rim, diameter setting, object dimensions), nothing chosen yet. A source has
    "scale" when usable; "factor" is what it gives or would have given, "error" why it can't."""
    from turntable2mesh.stages import geometry

    sources: dict[str, dict] = {}
    model = None
    try:
        model = _model(project)
    except Exception as e:  # noqa: BLE001 (each source reports the missing model itself)
        log.warning("mesh_scale: full-res model: %s: %s", type(e).__name__, e)
    mk = _guarded("markers", lambda: markers_source(project, model))
    if mk is not None:
        sources["markers"] = mk | {"factor": mk.get("scale")}
    rim = _guarded("rim", lambda: measure_rim(project, p, model)) or {"error": "not measured"}
    dia, problem = geometry.project_diameter(project)
    if dia:
        got = rim.get("diameter") or rim.get("rejected_diameter")
        src: dict[str, Any] = {"setting": dia, "factor": dia["mm"] / got if got else None}
        if rim.get("diameter"):
            src["scale"] = src["factor"]
        else:
            src["error"] = f"rim not measured: {rim.get('error', 'no diameter')}"
        sources["turntable"] = src
    elif problem and "not set" not in problem:
        sources["turntable"] = {"error": problem, "factor": None}
    dims, bad = _object_dims(project)
    if bad:
        sources["object"] = {"error": bad, "factor": None}
    elif dims:
        longest = max(d["mm"] for d in dims)
        if len(ext) and ext[-1] > 0:
            f = longest / float(ext[-1])
            sources["object"] = {"scale": f, "factor": f, "longest_mm": longest}
        else:
            sources["object"] = {"error": "the mesh has no extent", "factor": None,
                                 "longest_mm": longest}  # fmt: skip
    return sources, rim, dia, dims


def _judge_sources(sources: dict[str, dict]) -> tuple[str | None, str | None]:
    """Give every source its status and reason; returns (used, check)."""
    usable = [k for k in SOURCES if "scale" in sources.get(k, {})]
    chosen = usable[0] if usable else None
    check = usable[1] if len(usable) > 1 else None
    for k, s in sources.items():
        if k == chosen:
            s |= {"status": "used", "reason": "first usable source (markers, turntable, object)"}
        elif k in usable:
            s |= {"status": "check", "reason": f"compared with {chosen}"}
        else:
            s |= {"status": "rejected", "reason": s.get("error", "not usable")}
        if chosen and k != chosen and s.get("factor"):
            s["difference_pct"] = _pct(s["factor"], sources[chosen]["scale"])
    return chosen, check


def measure(project: Project, mode: str, p: ScaleParams) -> dict[str, Any]:
    """The whole report for one mask mode, without writing anything."""
    tex = load_manifest(project, "mesh_texture", mode)
    src = project.root / tex.summary["mesh_file"]
    warnings: list[str] = []
    try:
        v = obj_vertices(src) if src.suffix == ".obj" else np.zeros((0, 3))
    except (OSError, ValueError) as e:
        v = np.zeros((0, 3))
        warnings.append(f"mesh: {type(e).__name__}: {e}")
    ext = oriented_extents(v)
    sources, rim, dia, dims = _measure_sources(project, p, ext)
    chosen, check = _judge_sources(sources)
    for k in SOURCES:
        if sources.get(k, {}).get("status") == "rejected":
            warnings.append(f"{k}: {sources[k]['reason']}")
    scale = sources[chosen]["scale"] if chosen and len(v) else None
    diff = sources[check]["difference_pct"] if check else None
    if diff is not None and abs(diff) > p.check_tol_pct:
        warnings.append(f"scale from {check} differs from {chosen} by {diff:+.1f} % "
                        f"(limit {p.check_tol_pct:g} %)")  # fmt: skip
    try:
        warnings += _diameter_checks(project, dia)
    except (OSError, ValueError, KeyError) as e:
        warnings.append(f"turntable diameter checks: {type(e).__name__}: {e}")
    rep: dict[str, Any] = {
        "units": "mm" if scale else "solve",
        "scale_factor": round(scale, 6) if scale else None,
        "scale_source": chosen or "none",
        "check_source": check,
        "check_difference_pct": diff,
        "sources": sources,
        "extents_solve": [round(float(e), 6) for e in ext],
        "boxes": mesh_boxes(v, scale),
        "rim": rim,
        "turntable_diameter": dia,
        "object_dimensions": dims,
        "mesh_solve": project.rel(src),
        "mesh_file": project.rel(src),
        "has_vertices": bool(len(v)),
    }
    if dims and len(v):
        rep["object_ratios"] = dimension_ratios([d["mm"] for d in dims], ext, p.check_tol_pct)
        spread = rep["object_ratios"]["spread_pct"]
        if spread is not None and spread > p.check_tol_pct:
            odd = rep["object_ratios"]["out_of_line"]
            warnings.append(f"[object] dimensions disagree by {spread:.1f} % across the box's axes"
                            + (f"; {odd:g} mm is out of line" if odd else ""))  # fmt: skip
    if scale:
        ext_mm = ext * scale
        rep["extents_mm"] = [round(float(e), 1) for e in ext_mm]
        if dims:
            rep["object_check"] = compare_dimensions([d["mm"] for d in dims], ext_mm)
        if "diameter" in rim:
            rep["rim_diameter_mm"] = round(rim["diameter"] * scale, 1)
            if dia:
                rep["rim_vs_setting_pct"] = _pct(rep["rim_diameter_mm"], dia["mm"])
    elif "diameter" in rim:
        rep["rim_diameter_solve"] = rim["diameter"]
    rep["notes"] = warnings
    return rep


def _body(project: Project, mode: str, p: ScaleParams) -> UnitOutput:
    from turntable2mesh.stages import mesh

    od = mesh.out_dir(project, mode)
    rep = measure(project, mode, p)
    has_vertices = rep.pop("has_vertices")
    paths = [od / "scale.json"]
    if rep["scale_factor"]:
        src = project.root / rep["mesh_solve"]
        write_scaled_obj(src, od / SCALED, _used(rep))
        rep["mesh_file"] = project.rel(od / SCALED)
        paths.append(od / SCALED)
        if mesh.params_for(project).keep_master and (od / "mesh.ply").exists():
            # archival master: the full-size reconstruct mesh in mm.
            # Best effort: a layout it can't scale leaves the master in solve units, with a note
            try:
                counts = write_scaled_ply(od / "mesh.ply", od / mesh.MASTER, _used(rep))
            except (ValueError, OSError) as e:
                rep["notes"].append(f"master: {e}; the master stays mesh.ply in solve units")
            else:
                rep["master_file"] = project.rel(od / mesh.MASTER)
                rep["master_counts"] = counts
                paths.append(od / mesh.MASTER)
    atomic_write_json(od / "scale.json", rep)
    if not has_vertices:
        raise NeedsInput(f"{Path(rep['mesh_solve']).name}: no OBJ vertices (the scale stage needs "
                         "export_type obj)")  # fmt: skip
    summary = {k: rep[k] for k in ("units", "scale_factor", "scale_source", "check_source",
                                   "check_difference_pct", "mesh_file", "boxes")}  # fmt: skip
    summary["source_status"] = {k: s["status"] for k, s in rep["sources"].items()}
    for k in ("extents_mm", "rim_diameter_mm", "object_check", "object_ratios", "master_file"):
        if k in rep:
            summary[k] = rep[k]
    summary["extents_solve"] = rep["extents_solve"]
    return UnitOutput(paths=paths, warnings=rep["notes"], summary=summary)


def _used(rep: dict[str, Any]) -> float:
    """The used source's factor at full precision."""
    return rep["sources"][rep["scale_source"]]["scale"]


def run(project: Project, mode: str | None = None, params: ScaleParams | None = None,
        force: bool = False) -> StageResult:  # fmt: skip
    """Scale the mask mode's textured mesh (default: [params.mesh] mask_mode)."""
    from turntable2mesh.stages import mesh

    mode = mode or mesh.params_for(project).mask_mode
    if load_manifest(project, "mesh_texture", mode) is None:
        raise NeedsInput(f"no textured mesh for {mode!r}: run `turntable2mesh mesh` first")
    p = params or params_for(project)
    spec = cache_spec(project, mode, p)
    return run_cached(project, spec, lambda: _body(project, mode, p), force=force)
