"""A picture of the UV layout: islands filled by class (outer, interior), outlined, over the colour
atlas when there is one, with a legend of the layout figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

COLOURS = {0: (230, 160, 60), 1: (130, 130, 130)}  # BGR: outer blue, interior grey
NAMES = {0: "outer", 1: "interior"}


def draw(
    VT: np.ndarray,
    FT: np.ndarray,
    face_class: np.ndarray | None,
    out: Path,
    stats: dict[str, Any],
    texture: Path | None = None,
    px: int = 2048,
    units: str = "",
) -> None:
    import cv2

    img = np.full((px, px, 3), 28, np.uint8)
    if texture is not None and Path(texture).exists():
        t = cv2.imread(str(texture), cv2.IMREAD_COLOR)
        if t is not None:
            img = cv2.resize(t, (px, px), interpolation=cv2.INTER_AREA)
    cls = np.zeros(len(FT), np.int64) if face_class is None else face_class
    over = img.copy()
    P = np.stack([VT[:, 0] * px, (1 - VT[:, 1]) * px], 1)
    pts = np.round(P[FT] * 16).astype(np.int32)
    for c, col in COLOURS.items():
        sel = np.nonzero(cls == c)[0]
        if len(sel):
            cv2.fillPoly(over, list(pts[sel]), col, lineType=cv2.LINE_8, shift=4)
    a = 0.45 if texture is not None else 0.0
    img = cv2.addWeighted(img, a, over, 1 - a, 0)
    # island borders: edges used by one UV triangle only
    e = np.concatenate([FT[:, [0, 1]], FT[:, [1, 2]], FT[:, [2, 0]]])
    es = np.sort(e, axis=1)
    _, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
    border = e[cnt[inv.ravel()] == 1]
    lines = np.round(P[border] * 16).astype(np.int32)
    cv2.polylines(img, list(lines), False, (250, 250, 250), 1, cv2.LINE_AA, shift=4)
    leg = np.full((px, 520, 3), 24, np.uint8)
    rows = [
        f"atlas {stats.get('atlas', '?')} x {stats.get('atlas', '?')}",
        f"islands {stats.get('islands', '?')} (outer {stats.get('outer_islands', '?')})",
        f"fill {100 * stats.get('fill', 0):.1f} %",
    ]
    for k in ("outer", "interior"):
        if f"texel_{k}" in stats:
            rows.append(f"texel {k}: {stats[f'texel_{k}']:.4g} {units}".rstrip())
    if stats.get("photo_pixel"):
        rows.append(f"photo pixel: {stats['photo_pixel']:.4g} {units}".rstrip())
    if stats.get("supplied"):
        rows.append("UVs supplied with the mesh (kept)")
    for i, (c, name) in enumerate(NAMES.items()):
        cv2.rectangle(leg, (24, 40 + 60 * i), (64, 80 + 60 * i), COLOURS[c], -1)
        cv2.putText(
            leg,
            name,
            (80, 70 + 60 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    for j, t in enumerate(rows):
        cv2.putText(
            leg,
            t,
            (24, 220 + 44 * j),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack([img, leg]))
