"""Per-frame cuts: a lasso that removes pixels from one
frame's final mask directly, with no SAM 2 re-propagation.

Stored per ring in prompts/<ring>.cuts.json, apart from the SAM 2 prompts, so adding a cut never
re-runs SAM 2 (the mask stage re-applies cuts to the stored SAM 2 output). Polygons are in
full-resolution image pixels (the RAW decode size), so they still apply when the mask
resolution changes. Each cut records how many pixels it removed when it was saved, as
a share of the frame; on every later mask run it is re-applied and logged per frame, and if the
edge has moved so that it would now remove more than its own area plus a margin, it is not
applied but flagged for review.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from turntable2mesh.core.hashing import atomic_write_text, digest
from turntable2mesh.core.project import Project

# over-reach: a re-applied cut may remove at most its saved area x (1 + REL) + ABS_FRAC of the
# frame (at 1600 x 1069, ABS_FRAC = 50 px)
OVERREACH_REL = 0.25
OVERREACH_ABS_FRAC = 50 / (1600 * 1069)

Poly = list[tuple[float, float]]


class FrameCut(BaseModel):
    id: str
    frame: int  # index in the ring
    stem: str
    polygons: list[Poly]  # full-resolution image pixels (x, y)
    full_size: tuple[int, int]  # (width, height) the polygons refer to
    removed_frac: float  # pixels it removed when saved / frame pixels
    created: str = ""
    note: str = ""


class RingCuts(BaseModel):
    """Every cut has always named its photo (`stem`); since format 2 that is what counts when the
    file is read (the index is worked out from the ring's frames now), and cuts whose photo is
    not in the ring now are kept in `detached` until it returns."""

    version: int = 2
    ring: str
    cuts: list[FrameCut] = []
    detached: list[FrameCut] = []

    @property
    def digest(self) -> str:
        return digest(self.model_dump(exclude={"version", "detached"}))

    def for_frame(self, frame: int) -> list[FrameCut]:
        return [c for c in self.cuts if c.frame == frame]


def cuts_path(project: Project, ring: str) -> Path:
    return project.prompts_dir / f"{ring}.cuts.json"


def resolve(rc: RingCuts, frames: list[str] | None) -> RingCuts:
    """Each cut's index from its photo; cuts whose photo left the ring are parked (detached)."""
    if frames is None:
        return rc
    pos = {s: k for k, s in enumerate(frames)}
    cuts, detached = [], []
    for c in [*rc.cuts, *rc.detached]:
        if c.stem in pos:
            cuts.append(c.model_copy(update={"frame": pos[c.stem]}) if c.frame != pos[c.stem]
                        else c)  # fmt: skip
        else:
            detached.append(c)
    return rc.model_copy(update={"cuts": cuts, "detached": detached})


def load(project: Project, ring: str) -> RingCuts | None:
    from turntable2mesh.core import ring_frames

    p = cuts_path(project, ring)
    if not p.exists():
        return None
    return resolve(RingCuts.model_validate_json(p.read_text()), ring_frames.ring(project, ring))


def save(project: Project, rc: RingCuts) -> Path:
    from turntable2mesh.core.prompts import keep_format1

    p = cuts_path(project, rc.ring)
    p.parent.mkdir(parents=True, exist_ok=True)
    keep_format1(p)
    atomic_write_text(p, rc.model_copy(update={"version": 2}).model_dump_json(indent=1) + "\n")
    return p


def rasterize(polys: list[Poly], full_size: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    """The polygons (full-resolution pixels) as a boolean mask of `shape` (h, w)."""
    h, w = shape
    sx, sy = w / full_size[0], h / full_size[1]
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for poly in polys:
        if len(poly) >= 3:
            d.polygon([(x * sx, y * sy) for x, y in poly], fill=255)
    return np.asarray(im) > 0


def new_cut(
    ring: str, frame: int, stem: str, polys: list[Poly], full_size: tuple[int, int],
    final: np.ndarray, note: str = "",
) -> FrameCut:  # fmt: skip
    """A cut of `final` (the frame's current mask, any size) by `polys` (full-res pixels)."""
    area = rasterize(polys, full_size, final.shape)
    removed = int((area & final).sum())
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    return FrameCut(
        id=f"{ring}_f{frame:03d}_{stamp}",
        frame=frame,
        stem=stem,
        polygons=[[(float(x), float(y)) for x, y in p] for p in polys],
        full_size=(int(full_size[0]), int(full_size[1])),
        removed_frac=removed / final.size,
        created=datetime.now().isoformat(timespec="seconds"),
        note=note,
    )


def limit_px(cut: FrameCut, n_px: int) -> int:
    """Most pixels the cut may remove when re-applied to a frame of `n_px` pixels."""
    return int(cut.removed_frac * n_px * (1 + OVERREACH_REL) + OVERREACH_ABS_FRAC * n_px + 0.5)


def apply(final: np.ndarray, cuts: list[FrameCut]) -> tuple[np.ndarray, list[dict]]:
    """Re-apply a frame's cuts in order. A cut that would now remove more than `limit_px` is
    not applied and comes back with status "flagged" (review); the others are "applied"."""
    out = final.copy()
    rows = []
    for c in cuts:
        area = rasterize(c.polygons, c.full_size, out.shape)
        removed = int((area & out).sum())
        lim = limit_px(c, out.size)
        status = "flagged" if removed > lim else "applied"
        if status == "applied":
            out &= ~area
        rows.append(
            {
                "frame": c.frame,
                "stem": c.stem,
                "cut": c.id,
                "removed_px": removed,
                "saved_px": int(round(c.removed_frac * out.size)),
                "limit_px": lim,
                "status": status,
            }
        )
    return out, rows


def describe(rows: list[dict]) -> str:
    return json.dumps(rows)
