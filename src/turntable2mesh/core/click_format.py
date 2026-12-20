"""Converting click and cut files to photo keys (format 2), explicitly and checked.

`turntable2mesh convert-clicks PROJECT` (and every in-tool path that changes rings' frames, before
it writes grouping.toml: `group-edit`, `cull --apply`) converts each format-1 file under the
grouping as it is now, keeps the old file as `<name>.format1-<time>`, logs it, and checks that the
mask stage's key for the ring is unchanged (the prompts digest and the cuts digest). A cut whose
stored photo disagrees with its stored position is reported: the photo wins (it is where the cut
was drawn), which changes that ring's key on purpose.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.core import ring_frames
from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)


@dataclass
class RingResult:
    ring: str
    prompts: str = ""  # "converted", "format 2", "none", or why it was left alone
    cuts: str = ""
    same_key: bool = True  # the mask stage's prompt / cut digests are unchanged
    notes: list[str] = field(default_factory=list)


def _raw_version(path) -> int | None:
    return P.stored_format(path) if path.exists() else None


def convert(project: Project, dry_run: bool = False) -> list[RingResult]:
    """Convert every format-1 prompts / cuts file of the project's rings (see the module doc)."""
    rings = ring_frames.all_rings(project)
    if rings is None:
        raise ValueError("grouping.toml can't be read: convert after the rings are fixed")
    out = []
    for rid, frames in rings.items():
        res = RingResult(rid)
        pp, cp = P.prompts_path(project, rid), FC.cuts_path(project, rid)
        v = _raw_version(pp)
        if v is None:
            res.prompts = "none"
        elif v == 2:
            res.prompts = "format 2"
        else:
            raw = P.RingPrompts.model_validate(json.loads(pp.read_text()))
            bad = [x.frame for x in raw.anchors + raw.corrections
                   if not 0 <= x.frame < len(frames)]  # fmt: skip
            if bad:
                n = len(frames)
                res.prompts = f"left alone: positions {bad} are past the ring's {n} frames"
                res.same_key = False
            else:
                before = raw.digest
                if not dry_run:
                    P.save(project, P.load(project, rid))
                    after = P.load(project, rid).digest
                    res.same_key &= after == before
                res.prompts = "converted" if not dry_run else "would convert"
        cv = _raw_version(cp)
        if cv is None:
            res.cuts = "none"
        elif cv == 2:
            res.cuts = "format 2"
        else:
            raw_c = FC.RingCuts.model_validate_json(cp.read_text())
            moved = [c for c in raw_c.cuts
                     if not (0 <= c.frame < len(frames) and frames[c.frame] == c.stem)]  # fmt: skip
            for c in moved:
                at = frames[c.frame] if 0 <= c.frame < len(frames) else "past the end"
                res.notes.append(f"cut {c.id} names {c.stem} but sat at position {c.frame} "
                                 f"({at}): it goes back to its photo")  # fmt: skip
            if moved:
                res.same_key = False
            if not dry_run:
                FC.save(project, FC.load(project, rid))
            res.cuts = "converted" if not dry_run else "would convert"
        out.append(res)
        done = ("converted", "would convert")
        if res.prompts in done or res.cuts in done:
            log.info("%s: prompts %s, cuts %s%s", rid, res.prompts, res.cuts,
                     "" if res.same_key else " (the ring's mask key changes)")  # fmt: skip
    return out


def ensure_converted(project: Project) -> list[RingResult]:
    """Before an in-tool change of rings' frames: convert format-1 files under the grouping as
    it still is, so positions can't shift. Refuses (ValueError) if a conversion would change a
    ring's mask key, rather than converting it silently."""
    pending = [r for r in convert(project, dry_run=True)
               if "would convert" in (r.prompts, r.cuts) or not r.same_key]  # fmt: skip
    if not pending:
        return []
    bad = [r for r in pending if not r.same_key]
    if bad:
        raise ValueError("some click files need a look before the rings can change: "
                         + "; ".join(f"{r.ring}: {r.prompts}, {r.cuts} {' '.join(r.notes)}"
                                     for r in bad)
                         + ". Run `turntable2mesh convert-clicks` to see them.")  # fmt: skip
    return [r for r in convert(project) if "converted" in (r.prompts, r.cuts)]
