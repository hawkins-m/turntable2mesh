"""Colour transfer from a textured mesh (the OpenMVS texture on the full mesh) onto the working
mesh's
UV atlas: each texel's 3D point on the working mesh -> the closest point on the source mesh -> that
face's UV (barycentric) -> a bilinear sample of its atlas. Texels outside every island (padding and
empty space) are filled from a pyramid of the sampled ones (push-pull), so mip levels and bilinear
lookups at island borders don't pull in black.

Faces that close a hole (`filled`, the watertight option) are never sampled from the source: no
photo saw that surface. Their colour is interpolated across the patch (harmonic) from the colour
baked on the faces around it, read just inside those faces at the patch's edge; their normal-map
texels are set flat (`flatten_normals`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from turntable2mesh.finish.objio import Mesh

log = logging.getLogger(__name__)


def rasterise(
    VT: np.ndarray, FT: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(rows, cols, face, barycentrics) of every texel whose centre a UV triangle covers."""
    import cv2

    tid = np.zeros((size, size), np.int32)
    P2 = np.stack([VT[:, 0] * size, (1 - VT[:, 1]) * size], 1)
    SH = 4
    tri = np.round(P2[FT] * (1 << SH) - (1 << (SH - 1))).astype(np.int32)
    for f in range(len(FT)):
        cv2.fillPoly(tid, [tri[f]], int(f + 1), lineType=cv2.LINE_8, shift=SH)
    rr, cc = np.nonzero(tid)
    ft = tid[rr, cc].astype(np.int64) - 1
    del tid
    q = np.stack([cc + 0.5, rr + 0.5], 1)
    a = P2[FT[ft, 0]]
    v0, v1, v2 = P2[FT[ft, 1]] - a, P2[FT[ft, 2]] - a, q - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[den == 0] = 1e-30
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    bar = np.clip(np.stack([1 - bv - bw, bv, bw], 1), 0, None)
    bar /= np.maximum(bar.sum(1, keepdims=True), 1e-30)
    return rr, cc, ft, bar


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pixel centres at integer + 0.5. Returns float32 (n, C)."""
    H, W = img.shape[:2]
    xf, yf = x - 0.5, y - 0.5
    x0 = np.clip(np.floor(xf).astype(np.int64), 0, W - 2)
    y0 = np.clip(np.floor(yf).astype(np.int64), 0, H - 2)
    ax = np.clip(xf - x0, 0, 1).astype(np.float32)[:, None]
    ay = np.clip(yf - y0, 0, 1).astype(np.float32)[:, None]
    a, b = img[y0, x0].astype(np.float32), img[y0, x0 + 1].astype(np.float32)
    c, d = img[y0 + 1, x0].astype(np.float32), img[y0 + 1, x0 + 1].astype(np.float32)
    return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay


def pushpull(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Fill weight-0 pixels from a pyramid of weighted averages; weight-1 pixels stay as are."""
    import cv2

    levels = [(img * w[:, :, None], w)]
    while min(levels[-1][1].shape) > 1:
        ci, cw = levels[-1]
        h, ww = cw.shape
        ci, cw = ci[: h - h % 2, : ww - ww % 2], cw[: h - h % 2, : ww - ww % 2]
        levels.append(
            (
                ci[0::2, 0::2] + ci[1::2, 0::2] + ci[0::2, 1::2] + ci[1::2, 1::2],
                cw[0::2, 0::2] + cw[1::2, 0::2] + cw[0::2, 1::2] + cw[1::2, 1::2],
            )
        )
    fi, fw = levels[-1]
    cur = fi / np.maximum(fw, 1e-12)[:, :, None]
    for li, lw in reversed(levels[:-1]):
        up = cv2.resize(cur, (lw.shape[1], lw.shape[0]), interpolation=cv2.INTER_LINEAR)
        own = li / np.maximum(lw, 1e-12)[:, :, None]
        a = np.clip(lw, 0, 1)[:, :, None]
        cur = own * a + up * (1 - a)
    return cur


def patch_colours(
    work: Mesh, filled: np.ndarray, tex: np.ndarray, size: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """(colour per vertex of the filled faces (n_vertices, 3), stats). Edge vertices (shared with
    unfilled faces) take the mean of `tex` sampled a quarter of the way from each unfilled corner
    at that vertex towards its face's centre (clear of the island's border); the rest solve the
    graph Laplace equation over the filled faces with the edge vertices fixed."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    F, FT, VT = work.F, work.FT, work.VT
    nv = len(work.V)
    fm = np.asarray(filled, bool)
    edge = np.zeros(nv, bool)
    edge[np.intersect1d(np.unique(F[fm]), np.unique(F[~fm]))] = True
    col = np.zeros((nv, 3), np.float64)
    if edge.any():
        uf = np.nonzero(~fm)[0]
        corner = np.isin(F[uf], np.nonzero(edge)[0])
        fi, k = np.nonzero(corner)
        f = uf[fi]
        uv = VT[FT[f, k]]
        cen = VT[FT[f]].mean(1)
        q = uv + 0.25 * (cen - uv)
        c = bilinear(tex, q[:, 0] * size, (1 - q[:, 1]) * size).astype(np.float64)
        acc = np.zeros((nv, 3))
        cnt = np.zeros(nv)
        np.add.at(acc, F[f, k], c)
        np.add.at(cnt, F[f, k], 1)
        ok = cnt > 0
        col[ok] = acc[ok] / cnt[ok, None]
        edge &= ok
    pv = np.unique(F[fm])
    inner = pv[~edge[pv]]
    if len(inner) and edge.any():
        e = np.concatenate([F[fm][:, [0, 1]], F[fm][:, [1, 2]], F[fm][:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        A = coo_matrix(
            (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
            shape=(nv, nv),
        ).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        L = (coo_matrix((deg, (np.arange(nv), np.arange(nv))), shape=(nv, nv)) - A).tocsr()
        fix = pv[edge[pv]]
        Lii = L[inner][:, inner].tocsc()
        rhs = -(L[inner][:, fix] @ col[fix])
        col[inner] = np.column_stack([spsolve(Lii, rhs[:, j]) for j in range(3)])
    stats = {
        "filled_faces": int(fm.sum()),
        "patch_edge_vertices": int(edge.sum()),
        "patch_inner_vertices": int(len(inner)),
    }
    return np.clip(col, 0, 255), stats


def flatten_normals(
    png: Path, work: Mesh, filled: np.ndarray, size: int, margin: int
) -> dict[str, Any]:
    """Set the tangent-space normal map flat (128, 128, 255) on the filled faces' texels and on the
    border texels nearer to a filled island than to any other (up to `margin` texels)."""
    import cv2

    img = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    fm = np.asarray(filled, bool)
    rr, cc, ft, _ = rasterise(work.VT, work.FT, size)
    mf = np.zeros((size, size), np.uint8)
    mn = np.zeros((size, size), np.uint8)
    sel = fm[ft]
    mf[rr[sel], cc[sel]] = 1
    mn[rr[~sel], cc[~sel]] = 1
    df = cv2.distanceTransform(1 - mf, cv2.DIST_L2, 3)
    dn = cv2.distanceTransform(1 - mn, cv2.DIST_L2, 3)
    flat = (mf > 0) | ((mn == 0) & (df < dn) & (df <= margin))
    flat_px = np.array([255, 128, 128], np.uint8)  # B, G, R
    if img.ndim == 3 and img.shape[2] == 4:
        img[flat, :3] = flat_px
    else:
        img[flat] = flat_px
    cv2.imwrite(str(png), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return {"texels_flat": int(flat.sum()), "filled_texels": int(sel.sum())}


def bake_colour(
    src: Mesh,
    work: Mesh,
    size: int,
    out_png: Path,
    chunk: int = 2_000_000,
    filled: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write the working mesh's colour atlas (8-bit PNG) from the textured source mesh. Faces in
    `filled` are coloured from the faces around them (`patch_colours`), never from the source."""
    import cv2
    import open3d as o3d

    if not src.has_uvs or not src.textures:
        raise ValueError("the source mesh has no texture coordinates or texture")
    if not work.has_uvs:
        raise ValueError("the working mesh has no texture coordinates")
    texs = []
    for t in src.textures:
        im = cv2.imread(str(t), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"texture {t} could not be read")
        texs.append(im[:, :, ::-1].copy())
    face_mat = src.face_mat if src.face_mat is not None else np.zeros(len(src.F), np.int64)
    rr, cc, ft, bar = rasterise(work.VT, work.FT, size)
    has_filled = filled is not None and bool(np.any(filled))
    if has_filled:  # filled texels: kept aside, coloured after the rest
        fsel = np.asarray(filled, bool)[ft]
        frr, fcc, fft, fbar = rr[fsel], cc[fsel], ft[fsel], bar[fsel]
        rr, cc, ft, bar = rr[~fsel], cc[~fsel], ft[~fsel], bar[~fsel]
    V, F = work.V, work.F
    P = (V[F[ft, 0]] * bar[:, :1] + V[F[ft, 1]] * bar[:, 1:2] + V[F[ft, 2]] * bar[:, 2:]).astype(
        np.float32
    )
    del bar
    # OpenMVS gives every face no photo saw the same texture point (zero UV area) in a strip of its
    # empty colour; such faces carry no colour, so the bake never samples them
    tsz = np.array([t.shape[:2] for t in texs], np.float64)[face_mat]  # (h, w) per source face
    q = src.VT[src.FT] * tsz[:, None, ::-1]
    uv_area = 0.5 * np.abs(
        (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1])
        - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])
    )
    textured = np.nonzero(uv_area > 1e-6)[0]
    if len(textured) == 0:
        raise ValueError("no face of the source mesh has texture coordinates with any area")
    untextured = len(src.F) - len(textured)

    def scene(faces):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(src.V, np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(src.F[faces], np.uint32)),
        )
        return sc

    sc = scene(textured)
    sc_all = scene(np.arange(len(src.F))) if untextured else None
    n = len(rr)
    col = np.zeros((n, 3), np.float32)
    dist = np.zeros(n, np.float32)
    dist_all = np.zeros(n, np.float32)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        r = sc.compute_closest_points(o3d.core.Tensor(P[i0:i1]))
        pid = textured[r["primitive_ids"].numpy().astype(np.int64)]
        uv = r["primitive_uvs"].numpy()
        dist[i0:i1] = np.linalg.norm(r["points"].numpy() - P[i0:i1], axis=1)
        if sc_all is not None:
            ra = sc_all.compute_closest_points(o3d.core.Tensor(P[i0:i1]))
            dist_all[i0:i1] = np.linalg.norm(ra["points"].numpy() - P[i0:i1], axis=1)
        u, v = uv[:, :1], uv[:, 1:2]  # Open3D: p = (1-u-v) a + u b + v c
        tc = (
            src.VT[src.FT[pid, 0]] * (1 - u - v)
            + src.VT[src.FT[pid, 1]] * u
            + src.VT[src.FT[pid, 2]] * v
        )
        mats = face_mat[pid]
        for m in np.unique(mats):
            sel = mats == m
            t = texs[int(m)]
            th, tw = t.shape[:2]
            col[i0:i1][sel] = bilinear(t, tc[sel, 0] * tw, (1 - tc[sel, 1]) * th)
    tex = np.zeros((size, size, 3), np.float32)
    wt = np.zeros((size, size), np.float32)
    # where an unseen surface is clearly nearer than any textured one, leave the texel to the fill
    # from its neighbours rather than colour it from a farther surface
    gap = dist - dist_all if untextured else np.zeros(n, np.float32)
    tol = float(np.percentile(dist_all, 99)) if untextured and n else 0.0
    keep = gap <= tol
    tex[rr, cc] = col
    wt[rr[keep], cc[keep]] = 1
    tex = pushpull(tex, wt)
    patch_info = None
    if has_filled:
        vcol, patch_info = patch_colours(work, filled, tex, size)
        fc = (vcol[F[fft]] * fbar[:, :, None]).sum(1).astype(np.float32)
        tex2 = np.zeros((size, size, 3), np.float32)
        tex2[rr, cc] = col
        tex2[frr, fcc] = fc
        wt[frr, fcc] = 1
        tex = pushpull(tex2, wt)
        patch_info["filled_texels"] = int(len(frr))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(out_png),
        np.clip(tex + 0.5, 0, 255).astype(np.uint8)[:, :, ::-1],
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    out = {
        "texels": int(n),
        "texel_share": round(n / size**2, 4),
        "source_textures": len(texs),
        "untextured_source_faces": int(untextured),
        "texels_filled_not_sampled": int(n - keep.sum()),
        "distance_to_source": {
            "median": float(np.median(dist)) if n else 0.0,
            "p99": float(np.percentile(dist, 99)) if n else 0.0,
            "max": float(dist.max()) if n else 0.0,
        },
    }
    if patch_info is not None:
        out["filled"] = patch_info
    return out
