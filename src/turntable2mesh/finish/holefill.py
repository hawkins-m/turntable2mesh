"""Closing the working mesh (`[params.finish] watertight`): every boundary loop is filled with a
smooth patch that follows the surrounding surface; nothing else changes.

Per loop (after Liepa, "Filling holes in meshes", 2003, with a disk layout first):
1. connectivity: the loop is laid out on an ellipse shaped like the hole and Delaunay-triangulated
   as a disk with interior points at the loop's edge length (`disk_patch`); failing that, it is
   triangulated with the least total area (dynamic programming; a diagonal that is already a mesh
   edge is not allowed, so no edge gets three faces) and refined by splitting patch edges longer
   than 4/3 of the loop's mean edge length and flipping to Delaunay;
2. fair: the new vertices solve the bi-Laplacian (umbrella operator) with every original vertex
   held where it is, so the patch meets the surface with matching slope; then a few rounds of
   Delaunay flips on the faired positions and fairing again (removes most folds a twisted hole
   leaves in the first connectivity).
Original vertices and faces are never moved, removed or reordered: new vertices and faces are
appended, so `F_out[:len(F)] == F` and `V_out[:len(V)] == V`.

Own code (numpy, scipy); no GPL library is linked.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

log = logging.getLogger(__name__)

SPLIT = 4.0 / 3.0  # split patch edges longer than this x the loop's mean edge length
MAX_ROUNDS = 60


# --- topology -------------------------------------------------------------------------------


def _edges(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(directed half-edges (3m, 2), their undirected keys sorted (3m, 2))."""
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return he, np.sort(he, axis=1)


def boundary_loops(F: np.ndarray) -> list[list[int]]:
    """Each loop of boundary edges as a vertex list in the direction of its half-edges (the face
    beside it runs a -> b). A vertex where two loops touch starts a new loop at the second visit."""
    he, key = _edges(F)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bh = he[cnt[inv.ravel()] == 1]
    nxt: dict[int, list[int]] = defaultdict(list)
    for a, b in bh:
        nxt[int(a)].append(int(b))
    used: set[tuple[int, int]] = set()
    loops = []
    for a0 in sorted(nxt):
        for b0 in nxt[a0]:
            if (a0, b0) in used:
                continue
            loop, at = [a0], {a0: 0}
            a, b = a0, b0
            while True:
                used.add((a, b))
                if b == a0:
                    break
                if b in at:  # touching itself: the part since the last visit is a loop of its own
                    i = at[b]
                    loops.append(loop[i:])
                    for v in loop[i + 1 :]:
                        del at[v]
                    loop = loop[: i + 1]
                else:
                    at[b] = len(loop)
                    loop.append(b)
                c = next((c for c in nxt[b] if (b, c) not in used), None)
                if c is None:
                    break  # an open chain: cannot happen on a mesh, kept as it is
                a, b = b, c
            loops.append(loop)
    return [lp for lp in loops if len(lp) >= 3]


def topology(V: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    """Boundary edges, non-manifold edges (3+ faces) and vertices (more than one fan), edges used
    twice in the same direction (inconsistent orientation), connected pieces."""
    if len(F) == 0:
        return {"boundary_edges": 0, "nonmanifold_edges": 0, "nonmanifold_vertices": 0,
                "misoriented_edges": 0, "pieces": 0, "closed_manifold": False}  # fmt: skip
    he, key = _edges(F)
    _, cnt = np.unique(key, axis=0, return_counts=True)
    _, dcnt = np.unique(he, axis=0, return_counts=True)
    nf, nv = len(F), len(V)
    inc = coo_matrix(
        (np.ones(3 * nf), (np.repeat(np.arange(nf), 3), F.ravel())), shape=(nf, nv)
    ).tocsr()
    pieces = connected_components(inc @ inc.T, directed=False)[0]
    # fans: at each vertex, the corners of its faces joined through the faces' edges at that vertex;
    # a manifold vertex has one connected set of corners
    v = F.ravel()  # corner c = 3f + k at vertex F[f, k]
    nb_next = F[:, [1, 2, 0]].ravel()  # the corner's outgoing neighbour
    nb_prev = F[:, [2, 0, 1]].ravel()
    # node ids: (vertex, neighbour) pairs; each corner joins (v, next) and (v, prev)
    pair = np.concatenate([np.stack([v, nb_next], 1), np.stack([v, nb_prev], 1)])
    uniq, pid = np.unique(pair, axis=0, return_inverse=True)
    pid = pid.ravel()
    n3 = len(v)
    g = coo_matrix((np.ones(n3), (pid[:n3], pid[n3:])), shape=(len(uniq), len(uniq)))
    _, lab = connected_components(g, directed=False)
    fans = np.zeros(nv, np.int64)
    np.add.at(fans, uniq[np.unique(lab, return_index=True)[1], 0], 1)
    used_v = np.zeros(nv, bool)
    used_v[F.ravel()] = True
    out = {
        "boundary_edges": int((cnt == 1).sum()),
        "nonmanifold_edges": int((cnt > 2).sum()),
        "nonmanifold_vertices": int((fans[used_v] > 1).sum()),
        "misoriented_edges": int((dcnt > 1).sum()),
        "pieces": int(pieces),
    }
    out["closed_manifold"] = bool(
        out["boundary_edges"] == 0
        and out["nonmanifold_edges"] == 0
        and out["nonmanifold_vertices"] == 0
        and out["misoriented_edges"] == 0
    )
    return out


# --- 1. least-area triangulation ---------------------------------------------------------------


def triangulate_loop(
    P: np.ndarray, forbidden: set[tuple[int, int]] | None = None
) -> list[tuple[int, int, int]]:
    """Triangles (i, k, j) over loop positions 0..n-1 (i < k < j) with the least total area. Pairs
    in `forbidden` (loop positions, i < j) may not be diagonals."""
    n = len(P)
    if n < 3:
        return []
    W = np.full((n, n), np.inf)
    K = np.full((n, n), -1, np.int64)
    for i in range(n - 1):
        W[i, i + 1] = 0.0
    forbidden = forbidden or set()
    for g in range(2, n):
        for i in range(0, n - g):
            j = i + g
            if (i, j) in forbidden and not (i == 0 and j == n - 1):
                continue
            ks = np.arange(i + 1, j)
            c = np.cross(P[ks] - P[i], P[j] - P[i])
            cost = W[i, ks] + W[ks, j] + 0.5 * np.linalg.norm(c, axis=1)
            b = int(np.argmin(cost))
            if np.isfinite(cost[b]):
                W[i, j], K[i, j] = cost[b], ks[b]
    if not np.isfinite(W[0, n - 1]):
        raise RuntimeError(f"a loop of {n} edges could not be triangulated")
    tris, stack = [], [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = int(K[i, j])
        tris.append((i, k, j))
        stack += [(i, k), (k, j)]
    return tris


# --- 2. refinement (split long edges, flip to Delaunay) ------------------------------------------


class _Patch:
    """The patch's faces (oriented), with the mesh's existing edges among the loop's vertices so
    no flip duplicates one."""

    def __init__(self, P: list[np.ndarray], faces: list[tuple[int, int, int]], fixed: int,
                 taken: set[tuple[int, int]]):  # fmt: skip
        self.P = P  # positions; indices < fixed are loop vertices
        self.faces = faces
        self.fixed = fixed
        self.taken = taken  # undirected edges outside the patch (between loop vertices)

    def edge_faces(self) -> dict[tuple[int, int], list[int]]:
        ef: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, (a, b, c) in enumerate(self.faces):
            for x, y in ((a, b), (b, c), (c, a)):
                ef[(min(x, y), max(x, y))].append(fi)
        return ef

    @staticmethod
    def _opp(face, x, y):
        return next(v for v in face if v != x and v != y)

    def split_long(self, target: float) -> int:
        ef = self.edge_faces()
        long = []
        for (x, y), fs in ef.items():
            if len(fs) == 2:
                d = float(np.linalg.norm(self.P[x] - self.P[y]))
                if d > SPLIT * target:
                    long.append((d, x, y, fs))
        long.sort(reverse=True)
        touched: set[int] = set()
        n = 0
        for _, x, y, (f0, f1) in long:
            if f0 in touched or f1 in touched:
                continue
            m = len(self.P)
            self.P.append(0.5 * (self.P[x] + self.P[y]))
            for fi in (f0, f1):
                a, b, c = self.faces[fi]
                # rotate so the split edge is (a, b) in the face's direction
                while not ({a, b} == {x, y}):
                    a, b, c = b, c, a
                self.faces[fi] = (a, m, c)
                self.faces.append((m, b, c))
                touched.update((fi, len(self.faces) - 1))
            n += 1
        return n

    def _angle(self, at, p, q) -> float:
        u, v = self.P[p] - self.P[at], self.P[q] - self.P[at]
        c = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-30)
        return math.acos(max(-1.0, min(1.0, c)))

    def flip_delaunay(self, max_passes: int = 30) -> int:
        total = 0
        for _ in range(max_passes):
            ef = self.edge_faces()
            flips = 0
            done: set[int] = set()
            made: set[tuple[int, int]] = set()  # edges made by this pass's flips (not in ef yet)
            for (x, y), fs in list(ef.items()):
                if len(fs) != 2 or fs[0] in done or fs[1] in done:
                    continue
                f0, f1 = fs
                c = self._opp(self.faces[f0], x, y)
                d = self._opp(self.faces[f1], x, y)
                if c == d:
                    continue
                cd = (min(c, d), max(c, d))
                if cd in ef or cd in made or cd in self.taken:
                    continue
                if self._angle(c, x, y) + self._angle(d, x, y) <= math.pi + 1e-9:
                    continue
                # orient: f0 runs a -> b -> c with {a, b} = {x, y}
                a, b, cc = self.faces[f0]
                while cc != c:
                    a, b, cc = b, cc, a
                self.faces[f0] = (a, d, c)
                self.faces[f1] = (d, b, c)
                done.update((f0, f1))
                made.add(cd)
                flips += 1
            total += flips
            if flips == 0:
                break
        return total


# --- 3. fairing ---------------------------------------------------------------------------


def fair(V: np.ndarray, F: np.ndarray, free: np.ndarray) -> np.ndarray:
    """New positions for the `free` vertices: the bi-Laplacian (umbrella operator) is zero there,
    every other vertex stays put."""
    nv = len(V)
    _, key = _edges(F)
    key = np.unique(key, axis=0)
    A = coo_matrix(
        (np.ones(2 * len(key)), (np.r_[key[:, 0], key[:, 1]], np.r_[key[:, 1], key[:, 0]])),
        shape=(nv, nv),
    ).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    Dinv = csr_matrix((1.0 / np.maximum(deg, 1), (np.arange(nv), np.arange(nv))), shape=(nv, nv))
    L = identity(nv, format="csr") - Dinv @ A
    K = (L @ L).tocsr()
    fixed = np.setdiff1d(np.arange(nv), free)
    Kff = K[free][:, free].tocsc()
    rhs = -(K[free][:, fixed] @ V[fixed])
    X = np.column_stack([spsolve(Kff, rhs[:, k]) for k in range(3)])
    out = V.copy()
    out[free] = X
    return out


# --- the whole step ---------------------------------------------------------------------------


def disk_patch(P: np.ndarray) -> tuple[list[tuple[int, int, int]], int] | None:
    """(faces over loop positions 0..n-1 and n.. for interior points, interior point count), or
    None when the layout fails. The loop is laid out by arc length on an ellipse shaped like the
    hole (axis ratio from its spread), interior points fill it on a hexagonal grid at the loop's
    spacing, and the disk is Delaunay-triangulated: no sliver or fold in the connectivity, whatever
    the hole's shape in 3D. Faces run against the loop's direction (as a patch must)."""
    from scipy.spatial import Delaunay

    n = len(P)
    seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    if n < 4 or seg.min() <= 0:
        return None
    t = 2 * np.pi * np.r_[0.0, np.cumsum(seg)[:-1]] / seg.sum()
    sv = np.linalg.svd(P - P.mean(0), compute_uv=False)
    ra = float(np.clip(sv[1] / max(sv[0], 1e-30), 0.15, 1.0))
    B = np.stack([np.cos(t), ra * np.sin(t)], 1)
    per = math.pi * (3 * (1 + ra) - math.sqrt((3 + ra) * (1 + 3 * ra)))  # Ramanujan
    h = per / n
    pts = []
    for j, y in enumerate(np.arange(-ra, ra + 1e-12, h * math.sqrt(3) / 2)):
        for x in np.arange(-1 + (h / 2 if j % 2 else 0), 1, h):
            if x * x + (y / ra) ** 2 < 1:
                pts.append((x, y))
    Ipt = np.array(pts, np.float64).reshape(-1, 2)
    if len(Ipt):
        d = np.min(np.linalg.norm(Ipt[:, None] - B[None], axis=2), axis=1)
        Ipt = Ipt[d > 0.6 * h]
    X = np.vstack([B, Ipt])
    try:
        tri = Delaunay(X).simplices.astype(np.int64)
    except Exception:  # noqa: BLE001 (qhull refuses degenerate layouts)
        return None
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    ccw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) > 0
    tri[ccw] = tri[ccw][:, [0, 2, 1]]  # the loop runs counter-clockwise here: the patch clockwise
    faces = [tuple(int(v) for v in f) for f in tri]
    # every loop edge must be on the disk's rim exactly once, and nothing else
    rim: dict[tuple[int, int], int] = defaultdict(int)
    for f in faces:
        for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            rim[(min(x, y), max(x, y))] += 1
    once = {e for e, k in rim.items() if k == 1}
    want = {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}
    if once != want or len(np.unique(tri)) != len(X):
        return None
    return faces, len(Ipt)


def fill_holes(
    V: np.ndarray, F: np.ndarray, rounds: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """(V_out, F_out, filled face mask, stats). Every boundary loop is closed; V and F come first,
    unchanged, in V_out and F_out. Each patch: the disk layout (`disk_patch`), or the least-area
    triangulation refined by splits and flips when the disk can't be used; then the bi-Laplacian
    fairing, and `rounds` times: Delaunay flips on the faired positions, fair again."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    loops = boundary_loops(F)
    if not loops:
        empty = {"loops_filled": 0, "loops": [], "faces_added": 0, "vertices_added": 0}
        return V.copy(), F.copy(), np.zeros(len(F), bool), empty
    _, key = _edges(F)
    mesh_edges = {(int(a), int(b)) for a, b in np.unique(key, axis=0)}
    nv = len(V)
    patches: list[tuple[list[int], int, _Patch]] = []
    rows = []
    for loop in loops:
        n = len(loop)
        P = V[loop]
        target = float(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1).mean())
        pos = {v: i for i, v in enumerate(loop)}
        taken = set()
        for a, b in mesh_edges:
            if a in pos and b in pos:
                i, j = sorted((pos[a], pos[b]))
                if j - i not in (1, n - 1):
                    taken.add((i, j))
        disk = disk_patch(P)
        if disk is not None:
            faces, ni = disk
            inner = {
                (min(x, y), max(x, y))
                for f in faces
                for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))
                if x < n and y < n
            }
            if inner & taken:  # a disk edge would be a third face on an existing edge
                disk = None
        if disk is not None:
            patch = _Patch([p.copy() for p in P] + [P.mean(0) for _ in range(ni)], faces, n, taken)
            how = "disk"
        else:
            tris = triangulate_loop(P, taken)
            patch = _Patch([p.copy() for p in P], [(j, k, i) for i, k, j in tris], n, taken)
            for _ in range(MAX_ROUNDS):
                if patch.split_long(target) == 0:
                    break
                patch.flip_delaunay()
            how = "least-area"
        patches.append((loop, nv, patch))
        nv += len(patch.P) - n
        rows.append(
            {
                "edges": n,
                "perimeter": round(float(target * n), 6),
                "method": how,
                "faces_added": len(patch.faces),
                "vertices_added": len(patch.P) - n,
            }
        )

    def assemble(Vcur: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        newV, newF = [], []
        for loop, base, patch in patches:
            n = len(loop)

            def gid(i: int, loop=loop, base=base, n=n) -> int:
                return loop[i] if i < n else base + (i - n)

            for i in range(n, len(patch.P)):
                newV.append(Vcur[gid(i)] if Vcur is not None else patch.P[i])
            newF += [(gid(a), gid(b), gid(c)) for a, b, c in patch.faces]
        V_ = np.vstack([V, np.array(newV).reshape(-1, 3)])
        return V_, np.vstack([F, np.array(newF, np.int64).reshape(-1, 3)])

    V2, F2 = assemble(None)
    free = np.arange(len(V), len(V2))
    if len(free):
        V2 = fair(V2, F2, free)
        for _ in range(rounds):
            for loop, base, patch in patches:
                n = len(loop)
                patch.P = [V2[loop[i]] if i < n else V2[base + i - n] for i in range(len(patch.P))]
                patch.flip_delaunay()
            V2, F2 = assemble(V2)
            V2 = fair(V2, F2, free)
    filled = np.zeros(len(F2), bool)
    filled[len(F) :] = True
    stats = {
        "loops_filled": len(loops),
        "loops": sorted(rows, key=lambda r: -r["edges"]),
        "faces_added": int(len(F2) - len(F)),
        "vertices_added": int(len(V2) - len(V)),
    }
    log.info("watertight: %d loops filled, %d faces added", len(loops), stats["faces_added"])
    return V2, F2, filled, stats
