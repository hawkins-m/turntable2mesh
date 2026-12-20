"""Smooth shading for the finished asset: corner normals smoothed by angle (Blender's Shade Auto
Smooth / smooth by angle), written into the OBJ as `vn` lines and used by the normal-map bake, so
the asset is shaded the way its normal map was baked.

An edge is sharp when its two faces' normals differ by more than `angle_deg`, or when it is not
shared by exactly two faces. Around each vertex the faces are split into fans at the sharp edges;
every corner of a fan gets the fan's normal: the sum of its faces' normals, each weighted by the
face's angle at that vertex (as Blender does), normalised.
"""

from __future__ import annotations

import numpy as np

SMOOTH_ANGLE_DEG = 30.0  # the approved wallet asset's Shade Auto Smooth angle


def face_normals(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unit face normals, areas); a zero-area face gets a zero normal."""
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.linalg.norm(c, axis=1)
    return c / np.where(n > 0, n, 1)[:, None], 0.5 * n


def corner_angles(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """(m, 3): each face's angle at each of its corners, radians."""
    out = np.zeros(F.shape)
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]
        b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        cos = (a * b).sum(1) / np.where(na * nb > 0, na * nb, 1)
        out[:, k] = np.arccos(np.clip(cos, -1, 1))
    return out


def edge_pairs(F: np.ndarray) -> tuple[np.ndarray, ...]:
    """Edges shared by exactly two faces, as (face a, slot in a of the edge's lower vertex, slot
    in a of its higher vertex, face b, the same two slots in b)."""
    m = len(F)
    s0 = np.repeat(np.arange(3), m)
    s1 = (s0 + 1) % 3
    fid = np.tile(np.arange(m), 3)
    v0, v1 = F[fid, s0], F[fid, s1]
    lo, hi = np.minimum(v0, v1), np.maximum(v0, v1)
    slo = np.where(v0 == lo, s0, s1)
    shi = np.where(v0 == lo, s1, s0)
    o = np.lexsort((hi, lo))
    lo, hi, fid, slo, shi = lo[o], hi[o], fid[o], slo[o], shi[o]
    same = (lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])
    two = same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False]
    i = np.nonzero(two)[0]
    j = i + 1
    return fid[i], slo[i], shi[i], fid[j], slo[j], shi[j]


def smooth_corner_normals(
    V: np.ndarray, F: np.ndarray, angle_deg: float = SMOOTH_ANGLE_DEG
) -> tuple[np.ndarray, int]:
    """((m, 3, 3) unit normal per face corner, sharp edge count)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(F)
    Nf, _ = face_normals(V, F)
    ang = corner_angles(V, F)
    fa, a_lo, a_hi, fb, b_lo, b_hi = edge_pairs(F)
    smooth = (Nf[fa] * Nf[fb]).sum(1) >= np.cos(np.radians(angle_deg))
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    sharp = int(len(np.unique(e, axis=0)) - smooth.sum())
    k = smooth
    # join the corners across each smooth edge: (a, lo) ~ (b, lo) and (a, hi) ~ (b, hi)
    rows = np.concatenate([fa[k] * 3 + a_lo[k], fa[k] * 3 + a_hi[k]])
    cols = np.concatenate([fb[k] * 3 + b_lo[k], fb[k] * 3 + b_hi[k]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(3 * m, 3 * m))
    _, lab = connected_components(g, directed=False)
    w = (Nf[:, None, :] * ang[:, :, None]).reshape(-1, 3)
    acc = np.zeros((lab.max() + 1, 3))
    np.add.at(acc, lab, w)
    n = acc[lab]
    ln = np.linalg.norm(n, axis=1)
    # a fan of zero-area faces only: fall back to the face's own normal (or +Z)
    own = np.repeat(Nf, 3, axis=0)
    own[np.linalg.norm(own, axis=1) == 0] = [0, 0, 1]
    n = np.where(ln[:, None] > 1e-20, n / np.where(ln > 1e-20, ln, 1)[:, None], own)
    return n.reshape(m, 3, 3), sharp


def vn_table(CN: np.ndarray, decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """(unique normals rounded to `decimals`, (m, 3) index of each corner's normal)."""
    q = np.round(CN.reshape(-1, 3), decimals)
    q[q == 0] = 0.0  # no "-0.000000"
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    return uq, inv.reshape(-1, 3)
