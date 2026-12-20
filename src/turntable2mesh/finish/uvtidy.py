"""UV tidy-up between xatlas's charts and packing.

- Sliver merge: an island that is small (under `small_frac` of the surface) or thin and modest
  (isoperimetric ratio under `thin_ratio`, under `thin_frac` of the surface) is joined to the
  neighbour it shares the longest seam with (same outer/interior class first). Only the sliver's
  own vertices move: an LSCM solve with the shared seam vertices pinned to the neighbour's UVs, so
  the neighbour keeps its shape. Refused, and the island left as it was, when a face flips, the
  sliver overlaps the neighbour, or its texel size leaves [1/2, 2] x the neighbour's.
- Strip straightening: an island at least `strip_elongation` times longer than wide whose centreline
  bends (chord under `strip_chord` of its length) is laid straight: each vertex moves to
  (arc length of its nearest centreline point, signed distance from the centreline). Refused when a
  face flips or the texel size or anisotropy spreads past `strip_max_stretch` (p95 / p5 within it).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from turntable2mesh.finish.workmesh import face_components

log = logging.getLogger(__name__)


def _signed_area(UV: np.ndarray, F: np.ndarray) -> np.ndarray:
    a, b, c = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    return 0.5 * (
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    )


def _area3(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def boundary_edges_of(F: np.ndarray) -> np.ndarray:
    """Edges (sorted vertex pairs) used by exactly one face."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return u[c == 1]


def lscm(V3: np.ndarray, F: np.ndarray, pins: dict[int, np.ndarray]) -> np.ndarray:
    """Least-squares conformal map of local faces F (into V3), pinned UVs (>= 2 pins)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    n = len(V3)
    p0, p1, p2 = V3[F[:, 0]], V3[F[:, 1]], V3[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    l1 = np.linalg.norm(e1, axis=1) + 1e-30
    x1 = l1
    x2 = (e1 * e2).sum(1) / l1
    y2 = np.linalg.norm(np.cross(e1, e2), axis=1) / l1
    z = np.stack([np.zeros(len(F)), x1, x2], 1) + 1j * np.stack(
        [np.zeros(len(F)), np.zeros(len(F)), y2], 1
    )
    d = np.sqrt(np.maximum(x1 * y2, 1e-30))  # sqrt(2 A)
    W = np.stack([z[:, 2] - z[:, 1], z[:, 0] - z[:, 2], z[:, 1] - z[:, 0]], 1) / d[:, None]
    rows = np.repeat(np.arange(len(F)), 3)
    cols = F.ravel()
    m1, m2 = W.real.ravel(), W.imag.ravel()
    m = len(F)
    # [[M1, -M2], [M2, M1]] [u; v] = 0
    R = np.concatenate([rows, rows, rows + m, rows + m])
    C = np.concatenate([cols, cols + n, cols, cols + n])
    D = np.concatenate([m1, -m2, m2, m1])
    A = coo_matrix((D, (R, C)), shape=(2 * m, 2 * n)).tocsc()
    pin_idx = np.array(sorted(pins))
    x_pin = np.zeros(2 * n)
    for i in pin_idx:
        x_pin[i], x_pin[i + n] = pins[i]
    fixed = np.zeros(2 * n, bool)
    fixed[pin_idx] = fixed[pin_idx + n] = True
    b = -(A[:, fixed] @ x_pin[fixed])
    sol = lsqr(A[:, ~fixed], b, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    x = x_pin.copy()
    x[~fixed] = sol
    return np.stack([x[:n], x[n:]], 1)


def _cover_overlap(UV: np.ndarray, F: np.ndarray, box: tuple, res: int = 256) -> bool:
    """True when two of the faces cover the same sample point inside box (u0, v0, u1, v1)."""
    u0, v0, u1, v1 = box
    sc = res / max(u1 - u0, v1 - v0, 1e-30)
    cnt = np.zeros((res + 1, res + 1), np.int16)
    T = (UV[F] - [u0, v0]) * sc
    for t in T:
        lo = np.maximum(np.floor(t.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(t.max(0)).astype(int), res)
        if (hi < lo).any():
            continue
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1) + 0.5, np.arange(lo[1], hi[1] + 1) + 0.5)
        a, b, c = t
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-20:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        inside = (w0 > 1e-6) & (w1 > 1e-6) & (1 - w0 - w1 > 1e-6)
        sub = cnt[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        sub[inside[: sub.shape[0], : sub.shape[1]]] += 1
    return bool((cnt > 1).any())


def _islands(Fo: np.ndarray, nv: int) -> tuple[np.ndarray, list[np.ndarray]]:
    lab = face_components(Fo, nv)
    order = np.argsort(lab, kind="stable")
    n = int(lab.max()) + 1 if len(lab) else 0
    b = np.searchsorted(lab[order], np.arange(n + 1))
    return lab, [order[b[k] : b[k + 1]] for k in range(n)]


def merge_slivers(
    V: np.ndarray,
    vmap: np.ndarray,
    Fo: np.ndarray,
    UV: np.ndarray,
    face_outer: np.ndarray,
    small_frac: float = 2e-4,
    thin_ratio: float = 0.1,
    thin_frac: float = 2e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """(vmap, Fo, UV, counts). V welded; vmap: Vo -> V; Fo into Vo; UV per Vo."""
    vmap, Fo, UV = vmap.copy(), Fo.copy(), UV.copy()
    A3 = _area3(V[vmap], Fo)
    total = float(A3.sum())
    lab, isl = _islands(Fo, len(vmap))
    n = len(isl)
    area = np.array([A3[f].sum() for f in isl])
    outer = np.array([(face_outer[f] * A3[f]).sum() >= 0.5 * area[k] for k, f in enumerate(isl)])
    # island boundary edges in welded ids, and perimeter in 3D
    bnd = {}
    perim = np.zeros(n)
    Vo3 = V[vmap]
    for k, f in enumerate(isl):
        be = boundary_edges_of(Fo[f])
        bnd[k] = be
        perim[k] = np.linalg.norm(Vo3[be[:, 0]] - Vo3[be[:, 1]], axis=1).sum()
    iso = 4 * math.pi * area / np.maximum(perim, 1e-30) ** 2
    cand = [
        k
        for k in range(n)
        if area[k] < small_frac * total or (iso[k] < thin_ratio and area[k] < thin_frac * total)
    ]
    cand.sort(key=lambda k: area[k])
    # welded seam edge -> islands; per island, the seam length shared with each neighbour
    owner: dict[tuple[int, int], list[int]] = {}
    wb = {}
    for k in range(n):
        wb[k] = np.sort(vmap[bnd[k]], axis=1)
        for a, b in map(tuple, wb[k]):
            owner.setdefault((a, b), []).append(k)
    neigh: list[dict[int, float]] = [{} for _ in range(n)]
    for (a, b), ks in owner.items():
        if len(ks) > 1:
            ln = float(np.linalg.norm(V[a] - V[b]))
            for i in ks:
                for j in ks:
                    if i != j:
                        neigh[i][j] = neigh[i].get(j, 0.0) + ln
    parent = list(range(n))

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    face_isl = lab.copy()
    counts = {"candidates": len(cand), "merged": 0, "refused": 0}
    for k in cand:
        if root(k) != k:
            continue
        # neighbours by shared seam length
        shared: dict[int, float] = {}
        for j, ln in neigh[k].items():
            r = root(j)
            if r != k:
                shared[r] = shared.get(r, 0.0) + ln
        if not shared:
            counts["refused"] += 1
            continue
        same = {j: s for j, s in shared.items() if outer[j] == outer[k]}
        tgt = max(same or shared, key=lambda j: (same or shared)[j])
        fs = np.nonzero(face_isl == k)[0]
        ft = np.nonzero(face_isl == tgt)[0]
        # pins: the sliver's vertices on the seam it shares with the target, at the target's UVs
        tbe = boundary_edges_of(Fo[ft])
        tw = {tuple(e) for e in np.sort(vmap[tbe], axis=1)}
        wmap: dict[int, int] = {}
        dup = set()
        for vi in np.unique(tbe):
            w = int(vmap[vi])
            if w in wmap:
                dup.add(w)
            wmap[w] = int(vi)
        sbe = boundary_edges_of(Fo[fs])
        seam = {
            int(v)
            for e in sbe
            if tuple(sorted((int(vmap[e[0]]), int(vmap[e[1]])))) in tw
            for v in e
        }
        sv = np.unique(Fo[fs])
        pins_o = {v: wmap[int(vmap[v])] for v in seam if int(vmap[v]) not in dup}
        if len(pins_o) < 2:
            counts["refused"] += 1
            continue
        loc = {int(v): i for i, v in enumerate(sv)}
        Fl = np.vectorize(loc.get)(Fo[fs])
        pins = {loc[v]: UV[t] for v, t in pins_o.items()}
        uvl = lscm(V[vmap[sv]], Fl, pins)
        # checks: orientation of the target, no flips, texel size, no overlap with the target nearby
        st = np.sign(np.median(_signed_area(UV, Fo[ft])))
        sa = _signed_area(uvl, Fl)
        ok = bool(np.all(sa * st > 0))
        if ok:
            tex_s = np.sqrt(A3[fs] / np.abs(sa))
            tex_t = float(
                np.median(np.sqrt(A3[ft] / np.maximum(np.abs(_signed_area(UV, Fo[ft])), 1e-30)))
            )
            ok = bool(np.all((tex_s > 0.5 * tex_t) & (tex_s < 2 * tex_t)))
        if ok:
            new_F = np.array([[pins_o.get(int(v), -1) for v in row] for row in Fo[fs]])
            # new vertex ids for the sliver's free vertices: keep their Vo ids, new UVs
            UV2 = UV.copy()
            for v, i in loc.items():
                if v not in pins_o:
                    UV2[v] = uvl[i]
            Fm = np.where(new_F >= 0, new_F, Fo[fs])
            lo, hi = uvl.min(0), uvl.max(0)
            pad = 0.05 * max(hi[0] - lo[0], hi[1] - lo[1], 1e-12)
            box = (lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad)
            tmin, tmax = UV2[Fo[ft]].min(1), UV2[Fo[ft]].max(1)
            near = ft[
                (tmax[:, 0] >= box[0])
                & (tmin[:, 0] <= box[2])
                & (tmax[:, 1] >= box[1])
                & (tmin[:, 1] <= box[3])
            ]
            ok = not _cover_overlap(UV2, np.vstack([Fo[near], Fm]), box)
        if not ok:
            counts["refused"] += 1
            continue
        UV = UV2
        Fo[fs] = Fm
        face_isl[fs] = tgt
        parent[k] = tgt
        area[tgt] += area[k]
        counts["merged"] += 1
    used = np.unique(Fo)
    remap = np.full(len(vmap), -1)
    remap[used] = np.arange(len(used))
    return vmap[used], remap[Fo], UV[used], counts


def straighten_strips(
    V3: np.ndarray,
    Fo: np.ndarray,
    UV: np.ndarray,
    strip_elongation: float = 6.0,
    strip_chord: float = 0.9,
    strip_max_stretch: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """(UV, straightened-face mask, counts). V3: Vo positions; UV per Vo (scale per island free)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    UV = UV.copy()
    A3 = _area3(V3, Fo)
    _, isl = _islands(Fo, len(V3))
    mask = np.zeros(len(Fo), bool)
    counts = {"candidates": 0, "straightened": 0, "refused": 0}
    for f in isl:
        if len(f) < 20:
            continue
        vi = np.unique(Fo[f])
        loc = np.full(len(V3), -1)
        loc[vi] = np.arange(len(vi))
        Fl = loc[Fo[f]]
        sa = _signed_area(UV, Fo[f])
        s = math.sqrt(A3[f].sum() / max(float(np.abs(sa).sum()), 1e-30))
        P = UV[vi] * s
        e = np.unique(
            np.sort(np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]]), axis=1), axis=0
        )
        w = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) + 1e-12
        G = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(vi), len(vi))).tocsr()
        d0 = dijkstra(G, directed=False, indices=0)
        p = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
        dp = dijkstra(G, directed=False, indices=p)
        L = float(np.max(dp[np.isfinite(dp)]))
        area = float(A3[f].sum())
        W = area / max(L, 1e-30)
        if L / max(W, 1e-30) < strip_elongation:
            continue
        nb = int(np.clip(2 * L / W, 8, 200))
        bins = np.minimum((dp / L * nb).astype(int), nb - 1)
        cnt = np.bincount(bins, minlength=nb)
        if (cnt == 0).any():
            continue
        c = np.stack([np.bincount(bins, P[:, j], nb) / cnt for j in (0, 1)], 1)
        k = np.array([0.25, 0.5, 0.25])
        for _ in range(2):
            c[1:-1] = k[0] * c[:-2] + k[1] * c[1:-1] + k[2] * c[2:]
        seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
        plen = float(seg.sum())
        if np.linalg.norm(c[-1] - c[0]) >= strip_chord * plen:
            continue
        counts["candidates"] += 1
        # dense centreline with arc length and normals
        step = W / 10
        arc = np.concatenate([[0], np.cumsum(seg)])
        t = np.arange(0, plen, step)
        cx = np.stack([np.interp(t, arc, c[:, j]) for j in (0, 1)], 1)
        tg = np.gradient(cx, axis=0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-30
        _, ni = cKDTree(cx).query(P)
        d = P - cx[ni]
        Q = np.stack([t[ni] + (d * tg[ni]).sum(1), tg[ni, 0] * d[:, 1] - tg[ni, 1] * d[:, 0]], 1)
        sq = _signed_area(Q, Fl)
        orient = np.sign(np.median(sa))
        ok = bool(np.all(sq * np.sign(np.median(sq)) > 0))
        if ok:
            tex = np.sqrt(A3[f] / np.abs(sq))
            an = _anisotropy(V3[vi], Fl, Q)
            ok = (np.percentile(tex, 95) / np.percentile(tex, 5) <= strip_max_stretch) and (
                np.percentile(an, 95) <= strip_max_stretch
            )
        if not ok:
            counts["refused"] += 1
            continue
        if np.sign(np.median(sq)) != orient:
            Q[:, 1] = -Q[:, 1]
        UV[vi] = Q / s
        mask[f] = True
        counts["straightened"] += 1
    return UV, mask, counts


def _anisotropy(V3: np.ndarray, F: np.ndarray, UV: np.ndarray) -> np.ndarray:
    """Per face, the ratio of the larger to the smaller singular value of the UV -> 3D map."""
    e1, e2 = V3[F[:, 1]] - V3[F[:, 0]], V3[F[:, 2]] - V3[F[:, 0]]
    l1 = np.linalg.norm(e1, axis=1) + 1e-30
    x = np.stack([l1, (e1 * e2).sum(1) / l1], 1)
    y = np.stack([np.zeros(len(F)), np.linalg.norm(np.cross(e1, e2), axis=1) / l1], 1)
    u1, u2 = UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]
    # J maps local 2D (columns e1, e2) to UV: J @ [[x1, x2], [0, y2]] = [u1 u2]
    Mloc = np.stack([np.stack([x[:, 0], x[:, 1]], 1), np.stack([y[:, 0], y[:, 1]], 1)], 1)
    Muv = np.stack([np.stack([u1[:, 0], u2[:, 0]], 1), np.stack([u1[:, 1], u2[:, 1]], 1)], 1)
    det = Mloc[:, 0, 0] * Mloc[:, 1, 1] - Mloc[:, 0, 1] * Mloc[:, 1, 0]
    inv = (
        np.stack(
            [
                np.stack([Mloc[:, 1, 1], -Mloc[:, 0, 1]], 1),
                np.stack([-Mloc[:, 1, 0], Mloc[:, 0, 0]], 1),
            ],
            1,
        )
        / np.where(np.abs(det) > 1e-30, det, 1e-30)[:, None, None]
    )
    J = np.einsum("nij,njk->nik", Muv, inv)
    sv = np.linalg.svd(J, compute_uv=False)
    return sv[:, 0] / np.maximum(sv[:, 1], 1e-30)


def tidy(
    V: np.ndarray, vmap: np.ndarray, Fo: np.ndarray, UV: np.ndarray, face_outer: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """(vmap, Fo, UV, straightened-face mask, summary). Face order is kept."""
    n0 = int(face_components(Fo, len(vmap)).max()) + 1
    vmap, Fo, UV, mc = merge_slivers(V, vmap, Fo, UV, face_outer)
    UV, mask, sc = straighten_strips(V[vmap], Fo, UV)
    n1 = int(face_components(Fo, len(vmap)).max()) + 1
    summary = {"islands_before": n0, "islands_after": n1, "slivers": mc, "strips": sc}
    log.info("UV tidy: islands %d -> %d, %s, %s", n0, n1, mc, sc)
    return vmap, Fo, UV, mask, summary
