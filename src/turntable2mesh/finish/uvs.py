"""Automatic UVs for the working mesh: one atlas.

- Seams by surface angle and unwrapping: xatlas charts (its normal-deviation and roundness costs).
- Islands turned to the object's axes: a1 >= a2 >= a3 from the minimum-volume oriented box; an
  island uses a1 unless a1 runs nearly along its mean normal (|a1 . n| > 0.8, e.g. an end), then
  a2, and is rotated so that axis runs along +U.
- Outer surfaces (openness >= 0.5: the share of hemisphere rays from a face that escape the mesh) at
  full texel density, interior ones (pockets, leaves) at `interior_scale` of it.
- Faces that close a hole (`filled`, from `watertight`) are left out of xatlas's charts; each patch
  is one island of its own (`disk_uvs`), at `filled_scale` of the full density (class 2).
- Packing: xatlas, no further rotation, at the largest density that fits one size x size atlas.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from turntable2mesh.finish.workmesh import face_components

log = logging.getLogger(__name__)


def face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(c, axis=1)
    return c / np.maximum(a, 1e-30)[:, None], 0.5 * a


def raycaster(V: np.ndarray, F: np.ndarray):
    """A function (origins, directions) -> hit distance (inf on a miss) over the mesh."""
    import open3d as o3d

    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)),
    )

    def cast(o: np.ndarray, d: np.ndarray) -> np.ndarray:
        rays = o3d.core.Tensor(np.hstack([o, d]).astype(np.float32))
        return sc.cast_rays(rays)["t_hit"].numpy()

    return cast


def openness(V: np.ndarray, F: np.ndarray, n_dirs: int = 48) -> np.ndarray:
    """Share of cosine-distributed hemisphere rays from each face centroid that escape the mesh."""
    Nf, _ = face_normals_areas(V, F)
    cast = raycaster(V, F)
    i = np.arange(n_dirs) + 0.5
    phi = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(i / n_dirs)
    loc = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], 1)
    cen = V[F].mean(1)
    a = np.where(np.abs(Nf[:, 0:1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    T1 = np.cross(Nf, a)
    T1 /= np.linalg.norm(T1, axis=1, keepdims=True)
    T2 = np.cross(Nf, T1)
    eps = 1e-4 * float(np.linalg.norm(V.max(0) - V.min(0)))
    out = np.zeros(len(F))
    for k in range(n_dirs):
        d = loc[k, 0] * T1 + loc[k, 1] * T2 + loc[k, 2] * Nf
        out += ~np.isfinite(cast(cen + eps * Nf, d))
    return out / n_dirs


def object_axes(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(axes as rows a1, a2, a3 by decreasing extent, extents) of the minimum-volume oriented box
    (its edges follow straight object edges; PCA axes are arbitrary on a near-square object)."""
    import open3d as o3d

    obb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V)).get_minimal_oriented_bounding_box()
    R, ext = np.asarray(obb.R), np.asarray(obb.extent)
    o = np.argsort(-ext)
    return R[:, o].T, ext[o]


def _uv_to_3d(E1, E2, e1u, e2u):
    """Per face, the 3x2 map from UV to 3D (columns: 3D directions of +U and +V), and validity."""
    Ud = np.stack([e1u, e2u], 2)
    Ed = np.stack([E1, E2], 2)
    det = Ud[:, 0, 0] * Ud[:, 1, 1] - Ud[:, 0, 1] * Ud[:, 1, 0]
    ok = np.abs(det) > 1e-14 * max(1.0, float(np.abs(det).max(initial=0.0)))
    inv = np.zeros_like(Ud)
    inv[:, 0, 0], inv[:, 1, 1] = Ud[:, 1, 1], Ud[:, 0, 0]
    inv[:, 0, 1], inv[:, 1, 0] = -Ud[:, 0, 1], -Ud[:, 1, 0]
    inv[ok] /= det[ok, None, None]
    return Ed @ inv, ok


def axis_angle_in_uv(V, F, UV, faces, A, axis) -> float:
    """Area-weighted direction (radians from +U) that the 3D `axis` takes in UV over `faces`."""
    q0 = UV[F[faces, 0]]
    M, ok = _uv_to_3d(
        V[F[faces, 1]] - V[F[faces, 0]],
        V[F[faces, 2]] - V[F[faces, 0]],
        UV[F[faces, 1]] - q0,
        UV[F[faces, 2]] - q0,
    )
    d = np.linalg.pinv(M) @ axis
    d = (d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-30) * A[faces, None])[ok].sum(0)
    return math.atan2(d[1], d[0])


def patch_components(Fp: np.ndarray) -> list[np.ndarray]:
    """Face index lists of the pieces of `Fp` joined through shared edges (two holes that touch at
    one vertex are two pieces)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(Fp)
    e = np.concatenate([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]])
    e = np.sort(e, axis=1)
    fid = np.tile(np.arange(n), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    es, fs = e[o], fid[o]
    same = (es[1:] == es[:-1]).all(1)
    a, b = fs[:-1][same], fs[1:][same]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    return [np.nonzero(lab == i)[0] for i in range(k)]


def disk_uvs(P: np.ndarray, Fl: np.ndarray) -> np.ndarray:
    """UVs for a patch that is a disk: its rim on a circle by arc length, the inside by the
    uniform (Tutte) embedding, which never flips a triangle; counter-clockwise like xatlas's
    charts. A patch that isn't one disk is projected onto its best-fitting plane."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    from turntable2mesh.finish.holefill import boundary_loops

    loops = boundary_loops(Fl)
    n = len(P)
    if len(loops) != 1:
        c = P - P.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        return c @ vt[:2].T
    rim = np.array(loops[0])
    seg = np.linalg.norm(P[np.roll(rim, -1)] - P[rim], axis=1)
    t = 2 * np.pi * np.r_[0.0, np.cumsum(seg)[:-1]] / max(seg.sum(), 1e-30)
    UV = np.zeros((n, 2))
    UV[rim] = np.stack([np.cos(t), np.sin(t)], 1)
    inner = np.setdiff1d(np.arange(n), rim)
    if len(inner):
        e = np.unique(
            np.sort(np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]]), 1), axis=0
        )
        A = coo_matrix(
            (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)
        ).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        L = (coo_matrix((deg, (np.arange(n), np.arange(n))), shape=(n, n)) - A).tocsr()
        Lii = L[inner][:, inner].tocsc()
        rhs = -(L[inner][:, rim] @ UV[rim])
        UV[inner] = np.column_stack([spsolve(Lii, rhs[:, k]) for k in range(2)])
    q0 = UV[Fl[:, 0]]
    e1, e2 = UV[Fl[:, 1]] - q0, UV[Fl[:, 2]] - q0
    if (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() < 0:
        UV[:, 0] = -UV[:, 0]
    return UV


def unwrap(
    V: np.ndarray,
    F: np.ndarray,
    size: int = 8192,
    interior_scale: float = 0.5,
    padding: int = 8,
    brute_force: bool = False,
    tidy_uvs: bool = False,
    filled: np.ndarray | None = None,
    filled_scale: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """(V_out, F_out, VT, summary, per-face meta). V_out repeats vertices along seams; F_out keeps
    the input face order. VT is in OBJ convention (v up). Texel sizes in the summary: mesh units.
    The meta also holds `vertex_source`: each output vertex's index in V."""
    import xatlas

    Nf, A = face_normals_areas(V, F)
    op = openness(V, F)
    axes, ext = object_axes(V)
    has_filled = filled is not None and bool(np.any(filled))
    at = xatlas.Atlas()
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bilinear = 4096, 1, True
    if has_filled:
        # the surface is charted by xatlas; each patch (a disk) is one island of its own, laid
        # out by `disk_uvs`, so no chart runs across a patch's edge and a patch isn't cut up
        fm = np.asarray(filled, bool)
        at.add_mesh(V.astype(np.float32), F[~fm].astype(np.uint32))
        at.generate(xatlas.ChartOptions(), po)
        vm_s, Fo_s, UV_s = (np.asarray(x) for x in at.get_mesh(0))
        vmap, UV = [vm_s.astype(np.int64)], [UV_s.astype(np.float64)]
        Fo = np.zeros_like(F)
        Fo[~fm] = Fo_s.astype(np.int64)
        nxt = len(vm_s)
        fi_all = np.nonzero(fm)[0]
        for comp in patch_components(F[fm]):
            fi = fi_all[comp]
            verts, local = np.unique(F[fi], return_inverse=True)
            Fl = local.reshape(-1, 3)
            vmap.append(verts)
            UV.append(disk_uvs(V[verts], Fl))
            Fo[fi] = Fl + nxt
            nxt += len(verts)
        vmap, UV = np.concatenate(vmap), np.concatenate(UV)
    else:
        at.add_mesh(V.astype(np.float32), F.astype(np.uint32))
        at.generate(xatlas.ChartOptions(), po)
        vmap, Fo, UVo = (np.asarray(x) for x in at.get_mesh(0))
        vmap, Fo, UV = vmap.astype(np.int64), Fo.astype(np.int64), UVo.astype(np.float64)
    if len(Fo) != len(F) or not np.all(vmap[Fo] == F):
        raise RuntimeError("xatlas changed the face order")
    straight = np.zeros(len(F), bool)
    tidy_summary = None
    if tidy_uvs:
        from turntable2mesh.finish.uvtidy import tidy

        vmap, Fo, UV, straight, tidy_summary = tidy(V, vmap, Fo, UV, op >= 0.5)
    Vo = V[vmap]
    vsrc = vmap
    lab = face_components(Fo, len(Vo))
    n_isl = int(lab.max()) + 1 if len(lab) else 0
    # per island: class, mean normal, the rotation that puts the chosen object axis along +U, and
    # the scale to mesh units (UV area -> 3D area)
    q0 = UV[Fo[:, 0]]
    e1u, e2u = UV[Fo[:, 1]] - q0, UV[Fo[:, 2]] - q0
    Auv = 0.5 * np.abs(e1u[:, 0] * e2u[:, 1] - e1u[:, 1] * e2u[:, 0])
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(n_isl + 1))
    isl_cls = np.zeros(n_isl, np.int64)
    UVu = np.zeros_like(UV)  # island UVs in mesh units, rotated, at the origin
    Pm = Vo.copy()  # positions given to the packer: interior islands shrunk about their centre
    for k in range(n_isl):
        fi = order[bounds[k] : bounds[k + 1]]
        a3 = A[fi].sum()
        isl_cls[k] = 0 if (op[fi] * A[fi]).sum() / max(a3, 1e-30) >= 0.5 else 1
        if has_filled and filled[fi].mean() >= 0.5:
            isl_cls[k] = 2
        n = (Nf[fi] * A[fi, None]).sum(0)
        n /= np.linalg.norm(n) + 1e-30
        ax = axes[0] if abs(axes[0] @ n) <= 0.8 else axes[1]
        # a straightened strip already runs along +U (its own length, not an object axis)
        th = 0.0 if straight[fi].any() else axis_angle_in_uv(Vo, Fo, UV, fi, A, ax)
        vi = np.unique(Fo[fi])
        s = math.sqrt(a3 / max(Auv[fi].sum(), 1e-30))
        c, sn = math.cos(-th), math.sin(-th)
        p = (UV[vi] @ np.array([[c, -sn], [sn, c]]).T) * s
        UVu[vi] = p - p.min(0)
        if isl_cls[k] in (1, 2):
            c0 = Pm[vi].mean(0)
            k_ = interior_scale if isl_cls[k] == 1 else filled_scale
            Pm[vi] = c0 + (Pm[vi] - c0) * k_  # xatlas scales charts by 3D/UV area

    def pack(tpu: float):
        a2 = xatlas.Atlas()
        a2.add_mesh(Pm.astype(np.float32), Fo.astype(np.uint32), None, UVu.astype(np.float32))
        co = xatlas.ChartOptions()
        co.use_input_mesh_uvs, co.fix_winding = True, False
        p2 = xatlas.PackOptions()
        p2.resolution, p2.padding, p2.bilinear, p2.texels_per_unit = size, padding // 2, True, tpu
        p2.rotate_charts = p2.rotate_charts_to_axis = p2.blockAlign = False
        p2.bruteForce = brute_force
        a2.generate(co, p2)
        return a2

    # texels per mesh unit: start from the density that would fill the atlas, binary search
    scale2 = np.where(isl_cls[lab] == 1, interior_scale**2, 1.0)
    if has_filled:
        scale2 = np.where(isl_cls[lab] == 2, filled_scale**2, scale2)
    area = float((A * scale2).sum())
    guess = size / math.sqrt(max(area, 1e-30))

    def fits(a2) -> bool:
        return a2.atlas_count == 1 and a2.width <= size and a2.height <= size

    lo, hi, best = guess * 0.25, guess * 1.2, None
    for _ in range(8):  # padding can dominate on small atlases: find a density that fits first
        a2 = pack(lo)
        if fits(a2):
            best = a2
            break
        hi, lo = lo, lo / 2
    if best is None:
        raise RuntimeError("the islands did not fit one atlas at any density tried")
    for _ in range(11):
        mid = math.sqrt(lo * hi)
        a2 = pack(mid)
        if fits(a2):
            lo, best = mid, a2
        else:
            hi = mid
    vm2, F2, U2 = (np.asarray(x) for x in best.get_mesh(0))
    vm2, F2 = vm2.astype(np.int64), F2.astype(np.int64)
    if len(F2) != len(Fo) or not np.allclose(Vo[vm2][F2], Vo[Fo]):
        raise RuntimeError("xatlas changed the face order while packing")
    Vo, Fo, vsrc = Vo[vm2], F2, vsrc[vm2]
    UVt = U2.astype(np.float64) * np.array([best.width, best.height])  # texels, y down
    VT = np.stack([UVt[:, 0] / size, 1 - UVt[:, 1] / size], 1)
    stats = layout_stats(Vo, Fo, UVt, size, isl_cls[lab])
    angles = []
    for k in range(n_isl):
        fi = order[bounds[k] : bounds[k + 1]]
        if straight[fi].any():
            continue
        n = (Nf[fi] * A[fi, None]).sum(0)
        n /= np.linalg.norm(n) + 1e-30
        ax = axes[0] if abs(axes[0] @ n) <= 0.8 else axes[1]
        angles.append(
            (abs(math.degrees(axis_angle_in_uv(Vo, Fo, UVt * [1, -1], fi, A, ax))), A[fi].sum())
        )
    ang = np.array(angles) if angles else np.zeros((0, 2))
    big = ang[:, 1] >= np.percentile(ang[:, 1], 90) if len(ang) else np.zeros(0, bool)
    summary = {
        "islands": n_isl,
        "outer_islands": int((isl_cls == 0).sum()),
        "xatlas_charts": int(at.chart_count),
        "atlas": size,
        "padding": padding,
        "interior_scale": interior_scale,
        "texels_per_unit_outer": round(lo, 3),
        "object_extents": [float(x) for x in ext],
        "axis_rule_max_deg_largest_islands": round(float(ang[big, 0].max()), 2)
        if big.any()
        else None,
        **stats,
    }
    if tidy_summary is not None:
        summary["tidy"] = tidy_summary
    meta = {"face_island": lab, "face_class": isl_cls[lab], "openness": op, "axes": axes}
    meta["vertex_source"] = vsrc
    if has_filled:
        summary["filled_islands"] = int((isl_cls == 2).sum())
        summary["filled_scale"] = filled_scale
    log.info("UVs: %d islands, fill %.1f %%", n_isl, 100 * stats["fill"])
    return Vo, Fo, VT, summary, meta


def layout_stats(
    V: np.ndarray, F: np.ndarray, UVt: np.ndarray, size: int, face_class: np.ndarray | None = None
) -> dict[str, Any]:
    """Atlas fill and texel sizes (mesh units per texel; median, p95 per class). UVt in texels."""
    _, A = face_normals_areas(V, F)
    q0 = UVt[F[:, 0]]
    e1, e2 = UVt[F[:, 1]] - q0, UVt[F[:, 2]] - q0
    at = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    texel = np.sqrt(A / np.maximum(at, 1e-30))
    out: dict[str, Any] = {"fill": round(float(at.sum() / size**2), 4)}
    cls = np.zeros(len(F), np.int64) if face_class is None else face_class
    for c, name in ((0, "outer"), (1, "interior"), (2, "filled")):
        sel = (cls == c) & (at > 0)
        if sel.any():
            out[f"texel_{name}"] = float(np.median(texel[sel]))
            out[f"texel_{name}_p95"] = float(np.percentile(texel[sel], 95))
            out[f"area_{name}"] = float(A[cls == c].sum())
    return out


def supplied_uv_stats(V, F, VT, FT, size: int) -> dict[str, Any]:
    """Fill and texel size of UVs that came with the mesh (all faces as one class)."""
    UVt = np.stack([VT[:, 0] * size, (1 - VT[:, 1]) * size], 1)
    # layout_stats indexes UVs by the face's vertex ids: give it per-corner arrays
    Vc = V[F].reshape(-1, 3)
    Uc = UVt[FT].reshape(-1, 2)
    Fc = np.arange(len(Vc)).reshape(-1, 3)
    return layout_stats(Vc, Fc, Uc, size)
