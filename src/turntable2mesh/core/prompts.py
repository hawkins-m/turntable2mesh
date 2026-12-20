"""SAM 2 prompts per ring: prompts/<ring>.json (DESIGN.md §4.4 step 5).

Coordinates are fractions of the frame (0–1, x then y), so prompts survive a change of proxy
size. Anchors are prompted before the first propagation (frame 0 and, by default, the frame
half a turn later); corrections are added afterwards as conditioning frames. A lasso is a list
of polygons; it becomes a mask prompt (the frame's click mask OR backdrop inside the polygons).
A cut (remove-lasso) is the inverse: its polygons are removed from that mask prompt. Cuts are
applied after clicks and lassos, so a cut always wins where they overlap. It's meant for the
turntable seen through gaps in the object, where negative clicks destabilise the mask.

A correction marked `only_frame` (the Fix page's "This frame") changes its own frame only: SAM 2
gives that frame the result with it and every other frame the result without it. The key is
written only when true, so files without one read, save and digest exactly as before.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator, model_serializer

from turntable2mesh.core.hashing import atomic_write_text, digest
from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)

Point = tuple[float, float]
FORMAT = 2  # 1: entries by index within the ring; 2: by photo (stem), index worked out on read


class FramePrompt(BaseModel):
    frame: int  # index within the ring (capture order), worked out from `stem` when read
    pos: list[Point] = []
    neg: list[Point] = []
    lasso: list[list[Point]] = []
    cut: list[list[Point]] = []  # remove-lasso polygons
    stem: str = ""  # the photo (format 2; "" in format-1 files until converted)

    @field_validator("pos", "neg")
    @classmethod
    def _in_frame(cls, pts: list[Point]) -> list[Point]:
        for x, y in pts:
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"point ({x}, {y}) is not a fraction of the frame")
        return pts

    @property
    def empty(self) -> bool:
        """Nothing marks the object (a cut alone only removes)."""
        return not (self.pos or self.lasso)

    @property
    def mask_prompt(self) -> bool:
        """Sent to SAM 2 as a mask (lasso or cut) rather than as clicks."""
        return bool(self.lasso or self.cut)


class Correction(FramePrompt):
    source: str = "user"  # "user" or "auto:<round>" (autofix, step 7)
    note: str = ""
    only_frame: bool = False  # changes its own frame only (no propagation, no window)

    @model_serializer(mode="wrap")
    def _drop_default_only(self, handler):  # noqa: ANN001, ANN202
        d = handler(self)
        if not self.only_frame and isinstance(d, dict):
            d.pop("only_frame", None)
        return d


class RingPrompts(BaseModel):
    """Format 1: entries by index within the ring. Format 2: each entry also names its photo
    (`stem`), which is what counts when the file is read: the index is worked out from the ring's
    frames now, so no change of the ring's frames moves a click onto another photo. Entries whose
    photo is not in the ring now are kept in `detached` and come back when it returns."""

    version: Literal[1, 2] = FORMAT
    ring: str
    anchors: list[FramePrompt]
    corrections: list[Correction] = []
    detached: list[dict] = []  # format 2: {"kind": "anchor" | "correction", **entry}

    @property
    def usable(self) -> bool:
        return bool(self.anchors) and not any(a.empty for a in self.anchors)

    @property
    def digest(self) -> str:
        """The mask stage's key for these prompts: exactly the format-1 digest (positions, not
        stems), so converting a file never re-runs masks; a ring whose frames change gets new
        positions, and so a new digest, as before."""
        no_stem = {"__all__": {"stem"}}
        d = self.model_dump(mode="json", exclude={"detached": True, "anchors": no_stem,
                                                  "corrections": no_stem})  # fmt: skip
        d["version"] = 1
        return digest(d)


def prompts_path(project: Project, ring: str) -> Path:
    return project.prompts_dir / f"{ring}.json"


def resolve(rp: RingPrompts, frames: list[str] | None) -> RingPrompts:
    """Positions from photos. Format 1 keeps its positions (the photos they meant can't be known
    any better than the ring now) and gets stems attached in memory; format 2 takes each entry's
    position from its stem, parks entries whose photo left the ring, and brings parked ones back."""
    if frames is None:
        return rp
    if rp.version == 1:

        def attach(items: list) -> list:
            return [x.model_copy(update={"stem": frames[x.frame]})
                    if 0 <= x.frame < len(frames) else x for x in items]  # fmt: skip

        return rp.model_copy(update={"anchors": attach(rp.anchors),
                                     "corrections": attach(rp.corrections)})  # fmt: skip
    pos = {s: k for k, s in enumerate(frames)}
    anchors, corrections, detached = [], [], []
    entries = [("anchor", a) for a in rp.anchors] + [("correction", c) for c in rp.corrections]
    for d in rp.detached:
        kind = d.get("kind", "correction")
        model = FramePrompt if kind == "anchor" else Correction
        entries.append((kind, model.model_validate({k: v for k, v in d.items() if k != "kind"})))
    for kind, x in entries:
        if x.stem and x.stem not in pos:
            detached.append({"kind": kind, **x.model_dump(mode="json")})
            continue
        x = x.model_copy(update={"frame": pos[x.stem]}) if x.stem else x
        (anchors if kind == "anchor" else corrections).append(x)
    return rp.model_copy(update={"anchors": anchors, "corrections": corrections,
                                 "detached": detached})  # fmt: skip


def load(project: Project, ring: str) -> RingPrompts | None:
    """The ring's prompts with positions for its frames now (see `resolve`)."""
    from turntable2mesh.core import ring_frames

    p = prompts_path(project, ring)
    if not p.exists():
        return None
    rp = RingPrompts.model_validate(json.loads(p.read_text()))
    return resolve(rp, ring_frames.ring(project, ring))


def stored_format(path: Path) -> int | None:
    try:
        return int(json.loads(path.read_text()).get("version", 1))
    except (OSError, ValueError, AttributeError):
        return None


def keep_format1(path: Path) -> Path | None:
    """Before a format-1 file is first written in format 2: copy it to
    `<name>.format1-<time>` and log it (the conversion is never silent)."""
    if not path.exists() or stored_format(path) != 1:
        return None
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    b = path.with_name(f"{path.name}.format1-{stamp}")
    n = 2
    while b.exists():
        b = path.with_name(f"{path.name}.format1-{stamp}-{n}")
        n += 1
    b.write_bytes(path.read_bytes())
    log.info("%s: converted to photo keys (format 2); the old file is kept as %s", path.name,
             b.name)  # fmt: skip
    return b


def save(project: Project, prompts: RingPrompts) -> Path:
    """Write in format 2: every entry names its photo, taken from its position in the ring now
    (the positions callers work with); a format-1 file is kept aside first."""
    from turntable2mesh.core import ring_frames

    frames = ring_frames.ring(project, prompts.ring)

    def stems(items: list) -> list:
        if frames is None:
            return items
        return [x.model_copy(update={"stem": frames[x.frame]})
                if 0 <= x.frame < len(frames) else x for x in items]  # fmt: skip

    out = prompts.model_copy(update={"version": 2, "anchors": stems(prompts.anchors),
                                     "corrections": stems(prompts.corrections)})  # fmt: skip
    if any(not x.stem for x in out.anchors + out.corrections):
        out = out.model_copy(update={"version": prompts.version})  # no photos known: as it was
    p = prompts_path(project, prompts.ring)
    if out.version == 2:
        keep_format1(p)
    atomic_write_text(p, out.model_dump_json(indent=1) + "\n")
    return p


def default_anchor_frames(n_frames: int, mode: str = "video") -> list[int]:
    """Frame 0 and the frame half a turn later (DESIGN.md §4.4 step 2); one frame in image mode."""
    if mode == "image" or n_frames < 4:
        return [0]
    return [0, n_frames // 2]


def to_px(points: list[Point], size: tuple[int, int]) -> list[list[float]]:
    w, h = size
    return [[x * w, y * h] for x, y in points]


def to_frac(points, size: tuple[int, int]) -> list[Point]:
    w, h = size
    return [(round(float(x) / w, 5), round(float(y) / h, 5)) for x, y in points]


def missing(project: Project, ring_ids: list[str]) -> list[str]:
    """Rings without a usable prompts file (no file, or an anchor with no click/lasso)."""
    out = []
    for r in ring_ids:
        try:
            p = load(project, r)
        except ValueError:
            out.append(r)
            continue
        if p is None or not p.usable:
            out.append(r)
    return out


def remaining_text(project: Project, ring_ids: list[str]) -> str:
    """After the picker closes: which rings still need anchor clicks, and what to run next
    (a user once quit after one ring and thought the job was done). One text for the
    CLI and the app."""
    miss = missing(project, ring_ids)
    n = len(ring_ids)
    if not miss:
        return f"all {n} rings have anchors. next: turntable2mesh run {project.root}"
    return (f"{len(miss)} of {n} rings still need anchors: {', '.join(miss)}. "
            f"next: turntable2mesh prompt {project.root} --ring {miss[0]}")  # fmt: skip
