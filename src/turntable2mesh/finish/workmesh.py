"""The working mesh: quadric decimation to a target face count, connected pieces under a minimum
size
removed, a few Taubin smoothing passes (lambda/mu: no shrinking). Holes are left as they are."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

log = logging.getLogger(__name__)


def face_components(F: np.ndarray, n_vertices: int) -> np.ndarray:
    """Connected-piece label per face (faces sharing a vertex are connected)."""
    nf = len(F)
    if nf == 0:
        return np.zeros(0, np.int64)
    inc = coo_matrix(
        (np.ones(3 * nf), (np.repeat(np.arange(nf), 3), F.ravel())), shape=(nf, n_vertices)
    ).tocsr()
    return connected_components(inc @ inc.T, directed=False)[1]


def boundary_edges(F: np.ndarray) -> int:
    """Edges used by one face only (hole and outer-border edges)."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def surface_samples(V: np.ndarray, F: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """n points spread uniformly over the surface (area-weighted faces, uniform barycentrics),
    from a fixed seed so the distance check repeats exactly."""
    rng = np.random.default_rng(seed)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    f = rng.choice(len(F), n, p=a / a.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    return (V[F[f]] * w[:, :, None]).sum(1)


def make_working_mesh(
    V: np.ndarray,
    F: np.ndarray,
    target_faces: int = 100_000,
    min_piece_faces: int = 1000,
    smooth_passes: int = 3,
    distance_samples: int = 200_000,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """(V, F, stats). Faces at or under the target are not decimated. `stats` holds face counts,
    the sizes of the pieces removed, boundary edges before and after, and the distance from the
    working mesh to the full one (solve units: mean, p95, p99, max over surface samples)."""
    import open3d as o3d

    full = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    full.remove_duplicated_vertices()
    m = full.simplify_quadric_decimation(target_faces) if len(F) > target_faces else full
    if m is full:
        m = o3d.geometry.TriangleMesh(full)
    Fd = np.asarray(m.triangles)
    lab = face_components(Fd, len(m.vertices))
    cnt = np.bincount(lab) if len(lab) else np.zeros(0, np.int64)
    keep_min = min(min_piece_faces, int(cnt.max()) if len(cnt) else 0)  # never drop everything
    m.remove_triangles_by_mask(cnt[lab] < keep_min)
    m.remove_unreferenced_vertices()
    m.remove_degenerate_triangles()
    if smooth_passes > 0:
        m = m.filter_smooth_taubin(number_of_iterations=smooth_passes, lambda_filter=0.5, mu=-0.53)
    Vw = np.asarray(m.vertices, np.float64)
    Fw = np.asarray(m.triangles, np.int64)
    stats: dict[str, Any] = {
        "faces_full": int(len(F)),
        "faces": int(len(Fw)),
        "vertices": int(len(Vw)),
        "target_faces": target_faces,
        "pieces_before": int(len(cnt)),
        "pieces_removed": sorted((int(c) for c in cnt if c < keep_min), reverse=True)[:50],
        "faces_removed_in_pieces": int(cnt[cnt < keep_min].sum()) if len(cnt) else 0,
        "boundary_edges_full": boundary_edges(F),
        "boundary_edges": boundary_edges(Fw),
        "smooth_passes": smooth_passes,
    }
    if len(Fw) and distance_samples:
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(
            o3d.core.Tensor(np.asarray(full.vertices, np.float32)),
            o3d.core.Tensor(np.asarray(full.triangles, np.uint32)),
        )
        p = surface_samples(Vw, Fw, distance_samples).astype(np.float32)
        d = sc.compute_distance(o3d.core.Tensor(p)).numpy()
        stats["distance_to_full"] = {
            "mean": float(d.mean()),
            "p95": float(np.percentile(d, 95)),
            "p99": float(np.percentile(d, 99)),
            "max": float(d.max()),
        }
    log.info(
        "working mesh: %d -> %d faces, %d pieces removed",
        len(F),
        len(Fw),
        len(stats["pieces_removed"]),
    )
    return Vw, Fw, stats
