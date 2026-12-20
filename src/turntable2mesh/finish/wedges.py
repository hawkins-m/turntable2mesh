"""A scan of the baked normal map for sharp wedges: small spots whose normals are far off their
surroundings, as a folded or creased triangle of the working mesh bakes (FAULT notes 2026-12-11).

Per channel, each texel's difference from the median of the 31 x 31 texels around it; texels at
least `MIN_DEV` levels off form blobs (texels within `JOIN_PX` of each other join one blob: a
needle sliver bakes as a dotted line). A blob counts when it lies more than
`BORDER_PX` texels inside its chart (chart edges and their padding always differ from a median)
and not on a hole-fill patch (those texels are set flat). Inside and outside faces are both
scanned. Each wedge is reported with its atlas position (pixels from the top-left corner, x across,
y down), size, peak difference and the face class under it; the scan reports, it does not change
the map.

A spot is a wedge only when it comes from the mesh: one of its texels' surface points lies within
`FOLD_REACH` median edge lengths of a corner of a folded, creased-needle or degenerate face of the
delivered mesh
(`repair.defects`), the faces whose bake makes wedges. Any other spot is listed as "in the scan":
the full-detail surface has it (a pit, a dimple, a groove) and the map carries it as baked. Whether
the object itself has it the tool can't know (the scan may hold it where the object doesn't), so the
words say where it is, not what it is. Measured 2026-12-13: the three known fold wedges lay 0.03 to
0.34 median edges from a defect face; the 19 spots in the scan (4 on the wallet, 15 on a second
object), each rendered next to the full-detail mesh and found identical, lay 3.4 or more.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

IN_SCAN = "in the scan"  # a spot not at a fold: the full-detail surface has it
OLD_NAMES = {
    "relief": "in_scan",
    "relief_found": "in_scan_found",
}  # scans written before 2026-12-13


def plain(scan: dict[str, Any] | None) -> dict[str, Any] | None:
    """A scan as the user reads it: one written by older code ("relief") in today's words, so
    summary.json and the log never say more than the tool knows."""
    if not scan:
        return scan
    out = {OLD_NAMES.get(k, k): v for k, v in scan.items()}
    out["in_scan_found"] = [
        w | {"kind": IN_SCAN} if w.get("kind") == "relief" else w
        for w in out.get("in_scan_found", [])
    ]
    return out


MEDIAN_PX = 31
MIN_DEV = 40
BORDER_PX = 60
JOIN_PX = 2
FOLD_REACH = 1.0  # median edge lengths from a defect face
CLASS_NAMES = {0: "outside", 1: "inside", 2: "hole-fill"}


def scan(
    png: Path,
    VT: np.ndarray,
    FT: np.ndarray,
    face_class: np.ndarray | None,
    size: int,
    V: np.ndarray | None = None,
    F: np.ndarray | None = None,
) -> dict[str, Any]:
    """The scan's findings. With the mesh (V, F; F matching FT face for face) each spot is a wedge
    or in the scan (see above); without it every spot counts as a wedge."""
    import cv2

    from turntable2mesh.finish.bake import rasterise

    img = cv2.imread(str(png), cv2.IMREAD_COLOR)
    if img is None or img.shape[0] != size or img.shape[1] != size:
        raise ValueError(f"{png}: not a {size} x {size} image")
    dev = np.zeros((size, size), np.int16)
    for c in range(3):
        ch = np.ascontiguousarray(img[:, :, c])
        med = cv2.medianBlur(ch, MEDIAN_PX)
        dev = np.maximum(dev, np.abs(ch.astype(np.int16) - med.astype(np.int16)))
    rr, cc, ft, bar = rasterise(VT, FT, size)
    cls = (
        np.asarray(face_class, np.int64)
        if face_class is not None and len(face_class) == len(FT)
        else np.zeros(len(FT), np.int64)
    )
    covered = np.zeros((size, size), np.uint8)
    covered[rr, cc] = 1
    clsmap = np.full((size, size), -1, np.int8)
    clsmap[rr, cc] = cls[ft]
    inner = cv2.distanceTransform(covered, cv2.DIST_L2, 3) > BORDER_PX
    cand = (dev >= MIN_DEV) & inner & (clsmap != 2)
    k_ = np.ones((2 * JOIN_PX + 1, 2 * JOIN_PX + 1), np.uint8)
    joined = cv2.dilate(cand.astype(np.uint8), k_)
    n, lab = cv2.connectedComponents(joined, connectivity=8)
    ys, xs = np.nonzero(cand)
    ids = lab[ys, xs]
    near = _defect_distance(V, F) if V is not None and F is not None else None
    tex = np.full((size, size), -1, np.int64)
    tex[rr, cc] = np.arange(len(rr))
    found = []
    for k in np.unique(ids):
        sel = ids == k
        y, x = ys[sel], xs[sel]
        cl = np.bincount(clsmap[y, x].clip(0), minlength=3)
        w = {
            "x": int(round(x.mean())),
            "y": int(round(y.mean())),
            "texels": int(sel.sum()),
            "extent": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            "peak": int(dev[y, x].max()),
            "faces": CLASS_NAMES.get(int(cl.argmax()), "?"),
        }
        if near is not None:
            t = tex[y, x]
            t = t[t >= 0]
            P = (V[F[ft[t]]] * bar[t][:, :, None]).sum(1)
            d = float(near(P).min()) if len(t) else float("inf")
            w["defect_distance"] = round(d, 2) if np.isfinite(d) else None
            w["kind"] = "fold" if d <= FOLD_REACH else IN_SCAN
        found.append(w)
    found.sort(key=lambda w: -w["peak"])
    folds = [w for w in found if w.get("kind", "fold") == "fold"]
    in_scan = [w for w in found if w.get("kind") == IN_SCAN]
    return {
        "wedges": len(folds),
        "found": folds,
        "in_scan": len(in_scan),
        "in_scan_found": in_scan,
        "flagged": len(found),
        "rule": {
            "median_px": MEDIAN_PX,
            "min_dev": MIN_DEV,
            "border_px": BORDER_PX,
            "join_px": JOIN_PX,
            "fold_reach_median_edges": FOLD_REACH if near is not None else None,
        },
    }


def _defect_distance(V: np.ndarray, F: np.ndarray):
    """A function: points -> distance to the nearest defect face's corners, in median edges."""
    from scipy.spatial import cKDTree

    from turntable2mesh.finish import repair

    bad, _ = repair.defects(V, F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    med = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1))) or 1.0
    if not bad.any():
        return lambda P: np.full(len(P), np.inf)
    tree = cKDTree(V[F[bad]].reshape(-1, 3))
    return lambda P: tree.query(P)[0] / med
