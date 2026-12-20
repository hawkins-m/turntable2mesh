"""Folded and degenerate triangles in the simplified working mesh, found and repaired.

Simplifying 1.3 M faces to about 100 k leaves some tiny triangles folded back onto their
neighbours (they face the wrong way) and a few needle slivers on sharp creases, and a few of zero
area. The mesh stays watertight and manifold, so no topology check notices, but the normal-map bake
writes a sharp wedge of tilted normals on and around each one (a comet-shaped fleck in a lit
render; FAULT notes 2026-12-11).

A face is a defect when it is
- degenerate: its area is under `DEGENERATE_REL` x the median face area;
- folded: it is the smaller face of an edge whose two faces' normals differ by more than
  `FOLD_DEG`, and it is small (under `SMALL_REL` x the median area) or thin (an angle under
  `THIN_DEG`); well-shaped faces meeting back to back are a real knife edge (a thin leaf's rim);
- a creased needle: its smallest angle is under `NEEDLE_DEG` and one of its edges is sharper than
  `CREASE_DEG` (so smooth shading doesn't blend it into its neighbours).

Each defect is repaired by collapsing one of its edges (one end vertex moves onto the other, the
two faces on that edge go). A collapse is made only when it keeps the mesh manifold (the link
condition), flips no surviving face, changes the surface by little, and leaves fewer defects in its
neighbourhood than before. "Little": every vertex removed so far around the kept vertex (they are
handed on to it, so changes can't add up over several collapses) still lies within
`MAX_ERROR_REL` x the median edge length of the new surface around it, and no vertex moves more
than `MAX_MOVE_REL` median edges. Of the allowed collapses the one with the fewest defects left,
then the smallest surface change, is made.

The repair runs on the UV-mapped asset (after the unwrap): faces keep their own texture
coordinates, so the atlas layout is unchanged everywhere outside the repaired spots.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

FOLD_DEG = 120.0
NEEDLE_DEG = 2.0
CREASE_DEG = 30.0
DEGENERATE_REL = 1e-5
SMALL_REL = 0.5  # a folded face under this share of the median area is a defect
THIN_DEG = 15.0  # ... or one with an angle under this
MAX_ROUNDS = 20
MAX_ERROR_REL = 0.1  # surface change allowed per collapse, in median edge lengths
MAX_MOVE_REL = 3.0  # vertex move allowed per collapse, in median edge lengths


def _point_tri_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return float(np.linalg.norm(p - a))
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return float(np.linalg.norm(p - b))
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return float(np.linalg.norm(p - (a + ab * (d1 / (d1 - d3)))))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return float(np.linalg.norm(p - c))
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return float(np.linalg.norm(p - (a + ac * (d2 / (d2 - d6)))))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + (c - b) * w)))
    den = va + vb + vc
    if den == 0:
        return float(min(np.linalg.norm(p - a), np.linalg.norm(p - b), np.linalg.norm(p - c)))
    v, w = vb / den, vc / den
    return float(np.linalg.norm(p - (a + ab * v + ac * w)))


def _normals(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.linalg.norm(c, axis=1)
    return c / np.where(n > 0, n, 1)[:, None], 0.5 * n


def _min_angle(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    out = np.full(len(F), np.pi)
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]
        b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        c = (a * b).sum(1) / np.where(na * nb > 0, na * nb, 1)
        out = np.minimum(out, np.where(na * nb > 0, np.arccos(np.clip(c, -1, 1)), 0.0))
    return np.degrees(out)


class _Mesh:
    """Welded triangles with per-vertex face lists, for local edits."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V = V.astype(np.float64).copy()
        self.F = F.astype(np.int64).copy()
        self.alive = np.ones(len(F), bool)
        self.gone_pts: dict[int, list[int]] = {}  # vertex -> vertices collapsed into it
        self.vf: list[set[int]] = [set() for _ in range(len(V))]
        for f, tri in enumerate(self.F):
            for v in tri:
                self.vf[v].add(f)

    def edge_faces(self, a: int, b: int) -> list[int]:
        return [f for f in self.vf[a] & self.vf[b]]

    def ring(self, v: int) -> set[int]:
        out: set[int] = set()
        for f in self.vf[v]:
            out.update(int(x) for x in self.F[f])
        out.discard(v)
        return out

    def normal(self, f: int, P: dict[int, np.ndarray] | None = None) -> tuple[np.ndarray, float]:
        p = [P[v] if P and v in P else self.V[v] for v in self.F[f]]
        c = np.cross(p[1] - p[0], p[2] - p[0])
        n = float(np.linalg.norm(c))
        return (c / n if n > 0 else c), 0.5 * n


def defects(
    V: np.ndarray, F: np.ndarray, med_area: float | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """(per-face defect mask, counts by kind) for a welded triangle mesh."""
    from turntable2mesh.finish.shading import edge_pairs

    Nf, A = _normals(V, F)
    med = med_area if med_area is not None else float(np.median(A))
    deg = A < DEGENERATE_REL * med
    fa, _, _, fb, _, _ = edge_pairs(F)
    dih = np.degrees(np.arccos(np.clip((Nf[fa] * Nf[fb]).sum(1), -1, 1)))
    fold_e = dih > FOLD_DEG
    smaller = np.where(A[fa] <= A[fb], fa, fb)
    poor = (A < SMALL_REL * med) | (_min_angle(V, F) < THIN_DEG)
    fold_e = fold_e & poor[smaller]
    fold = np.zeros(len(F), bool)
    fold[smaller[fold_e]] = True
    maxdih = np.zeros(len(F))
    np.maximum.at(maxdih, fa, dih)
    np.maximum.at(maxdih, fb, dih)
    needle = (_min_angle(V, F) < NEEDLE_DEG) & (maxdih > CREASE_DEG)
    bad = deg | fold | needle
    return bad, {
        "degenerate": int(deg.sum()),
        "folded": int(fold.sum()),
        "fold_edges": int(fold_e.sum()),
        "creased_needles": int((needle & ~fold & ~deg).sum()),
    }


def _local_bad(m: _Mesh, faces: set[int], P: dict[int, np.ndarray], med_area: float,
               dead: set[int]) -> int:  # fmt: skip
    """Defects among `faces` (and against their edge neighbours) with positions overridden by P
    and the faces in `dead` gone."""
    live = [f for f in faces if f not in dead]
    if not live:
        return 0
    nrm = {}
    for f in live:
        nrm[f] = m.normal(f, P)
    bad = 0
    for f in live:
        n, a = nrm[f]
        if a < DEGENERATE_REL * med_area:
            bad += 1
            continue
        tri = m.F[f]
        p = [P.get(int(v), m.V[v]) for v in tri]
        ang = []
        for k in range(3):
            u, w = p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]
            d = np.linalg.norm(u) * np.linalg.norm(w)
            ang.append(np.degrees(np.arccos(np.clip(u @ w / d, -1, 1))) if d > 0 else 0.0)
        maxd = 0.0
        is_fold = False
        for k in range(3):
            a_, b_ = int(tri[k]), int(tri[(k + 1) % 3])
            for g in m.edge_faces(a_, b_):
                if g == f or g in dead or not m.alive[g]:
                    continue
                ng, ag = nrm[g] if g in nrm else m.normal(g, P)
                d = float(np.degrees(np.arccos(np.clip(n @ ng, -1, 1))))
                maxd = max(maxd, d)
                if d > FOLD_DEG and a <= ag and (a < SMALL_REL * med_area or min(ang) < THIN_DEG):
                    is_fold = True
        if is_fold or (min(ang) < NEEDLE_DEG and maxd > CREASE_DEG):
            bad += 1
    return bad


def _try_collapse(m: _Mesh, keep: int, gone: int, med_area: float, med_edge: float):
    """(defects left nearby, surface change, move, removed faces) if collapsing gone -> keep is
    allowed."""
    if not m.alive.any():
        return None
    shared = [f for f in m.edge_faces(keep, gone) if m.alive[f]]
    if len(shared) != 2:
        return None  # a boundary or non-manifold edge: not touched
    opp = {int(v) for f in shared for v in m.F[f]} - {keep, gone}
    if (m.ring(keep) & m.ring(gone)) != opp:
        return None  # the link condition: the collapse would pinch the surface
    move = float(np.linalg.norm(m.V[gone] - m.V[keep]))
    if move > MAX_MOVE_REL * med_edge:
        return None
    region = set(m.vf[keep]) | set(m.vf[gone])
    region = {f for f in region if m.alive[f]}
    nb = set(region)
    for f in region:  # edge neighbours too: a collapse can fold a face against them
        for k in range(3):
            nb.update(
                g for g in m.edge_faces(int(m.F[f, k]), int(m.F[f, (k + 1) % 3])) if m.alive[g]
            )
    before = _local_bad(m, nb, {}, med_area, set())
    P = {gone: m.V[keep]}
    dead = set(shared)
    for f in region - dead:  # no surviving face may flip
        n0, a0 = m.normal(f)
        n1, _ = m.normal(f, P)
        if a0 > DEGENERATE_REL * med_area and float(n0 @ n1) < 0:
            return None
    after = _local_bad(m, nb, P, med_area, dead)
    if after >= before:
        return None
    fan = [f for f in region - dead]
    tris = [[P.get(int(v), m.V[v]) for v in m.F[f]] for f in fan]
    pts = [gone] + m.gone_pts.get(gone, []) + m.gone_pts.get(keep, [])
    err = 0.0
    for q in pts:  # every vertex removed here so far must stay near the new surface
        dq = min((_point_tri_dist(m.V[q], *t) for t in tris), default=np.inf)
        err = max(err, dq)
        if err > MAX_ERROR_REL * med_edge:
            return None
    return after, err, move, shared


def _apply(m: _Mesh, keep: int, gone: int, shared: list[int]) -> list[int]:
    for f in shared:
        m.alive[f] = False
        for v in m.F[f]:
            m.vf[v].discard(f)
    changed = list(m.vf[gone])
    for f in changed:
        m.F[f][m.F[f] == gone] = keep
        m.vf[keep].add(f)
    m.vf[gone] = set()
    m.gone_pts[keep] = m.gone_pts.get(keep, []) + [gone] + m.gone_pts.pop(gone, [])
    return changed


def repair(
    V: np.ndarray, F: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """(V, F with defects collapsed, kept-face mask over the input faces, report). V keeps its
    order and length (a collapsed vertex is left unused; `compact` drops it); F holds only the
    kept faces, in input order, with collapsed vertices replaced."""
    _, A = _normals(V, F)
    med_area = float(np.median(A))
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    med_edge = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)))
    bad0, counts0 = defects(V, F, med_area)
    m = _Mesh(V, F)
    removed: list[int] = []
    changed: set[int] = set()
    moves: list[float] = []
    errs: list[float] = []
    sites: list[dict[str, Any]] = []
    for rnd in range(MAX_ROUNDS):
        live = np.nonzero(m.alive)[0]
        bad, _ = defects(m.V, m.F[live], med_area)
        cand = live[bad]
        if not len(cand):
            break
        _, Ac = _normals(m.V, m.F[cand])
        touched: set[int] = set()
        done = 0
        for f in cand[np.argsort(Ac, kind="stable")]:
            if not m.alive[f] or any(int(v) in touched for v in m.F[f]):
                continue
            best = None
            tri = [int(v) for v in m.F[f]]
            for k in range(3):
                a, b = tri[k], tri[(k + 1) % 3]
                for keep, gone in ((a, b), (b, a)):
                    r = _try_collapse(m, keep, gone, med_area, med_edge)
                    if r is not None and (best is None or (r[0], r[1]) < (best[0][0], best[0][1])):
                        best = (r, keep, gone)
            if best is None:
                continue
            (after, err, move, shared), keep, gone = best
            c = (m.V[keep] + m.V[gone]) / 2
            ch = _apply(m, keep, gone, shared)
            removed.extend(shared)
            changed.update(ch)
            moves.append(move)
            errs.append(err)
            sites.append({"face": int(f), "keep": int(keep), "at": c.tolist(),
                          "removed": [int(x) for x in shared],
                          "moved": round(move, 7), "surface_change": round(err, 7)})  # fmt: skip
            touched.update(m.ring(keep) | {keep, gone})
            done += 1
        log.info("repair round %d: %d collapses", rnd + 1, done)
        if not done:
            break
    keepmask = m.alive.copy()
    F2 = m.F[keepmask]
    bad1, counts1 = defects(m.V, F2, med_area)
    report = {
        "before": counts0,
        "after": counts1,
        "collapses": len(sites),
        "faces_removed": len(removed),
        "faces_changed": len(changed - set(removed)),
        "largest_move": round(max(moves), 7) if moves else 0.0,
        "largest_surface_change": round(max(errs), 7) if errs else 0.0,
        "median_edge": round(med_edge, 7),
        "sites": sites,
        "left_unrepaired": int(bad1.sum()),
        "rules": {
            "fold_deg": FOLD_DEG,
            "needle_deg": NEEDLE_DEG,
            "crease_deg": CREASE_DEG,
            "degenerate_rel_area": DEGENERATE_REL,
            "small_rel_area": SMALL_REL,
            "thin_deg": THIN_DEG,
            "max_error_rel": MAX_ERROR_REL,
            "max_move_rel": MAX_MOVE_REL,
        },  # fmt: skip
    }
    report["_changed_faces"] = sorted(int(x) for x in changed - set(removed))
    return m.V, F2, keepmask, report


def compact(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V without unused vertices, F re-indexed, old index of each kept vertex)."""
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], used
