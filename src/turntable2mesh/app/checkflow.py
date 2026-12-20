"""Check, then Make outputs (owner, 2026-12-11): the Process screen's two steps, worked out from
the project's files only.

Check is `run --check`: masks, solve, autofix and the flag list. Then:
- no flag list yet: Check is next;
- flagged frames that need a human and aren't fixed: Fix is next, on the first of them;
- otherwise: Make outputs (`run --targets ...`) is next.

A flagged frame counts as fixed when the ring's prompts hold a user edit on that frame (an anchor
or a correction that isn't autofix's) and its saved mask is newer than the flag list. Qt-free."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

CHECK, FIX, MAKE = "check", "fix", "make"


@dataclass
class Phase:
    next: str  # CHECK / FIX / MAKE
    flagged: int = 0  # frames the flag list says need a human
    unfixed: list[tuple[str, int]] = field(default_factory=list)  # (ring, index), list order

    @property
    def has_list(self) -> bool:
        return self.next != CHECK


def flags_path(root: Path) -> Path:
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import flags

    return flags.report_dir(Project.open(root)) / "flags.json"


def _user_edited(proj, ring: str, stem: str, index: int) -> bool:
    """The ring's prompts hold a user edit on this frame (an anchor or a correction that isn't
    autofix's), or the frame has a per-frame cut (prompts/<ring>.cuts.json; ui2-7: a cut saved on
    a flagged frame wasn't counted, so the frame stayed "to fix")."""
    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.core import prompts as P

    rp = P.load(proj, ring)
    entries = (
        [] if rp is None else (list(rp.anchors) + [c for c in rp.corrections if c.source == "user"])
    )
    if any((e.stem == stem) if e.stem else (e.frame == index) for e in entries):
        return True
    try:
        rc = FC.load(proj, ring)
    except Exception:  # noqa: BLE001 - an unreadable cuts file counts as no cut
        log.debug("cuts of %s", ring, exc_info=True)
        rc = None
    return rc is not None and any(c.stem == stem for c in rc.cuts)


def fixed(root: Path, row, list_mtime: float) -> bool:
    """A flag row (app/masks.FlagRow) whose frame was edited by hand after the flag list."""
    from turntable2mesh.core.project import Project

    ref = row.frame
    if ref.final is None or not Path(ref.final).is_file():
        return False
    if Path(ref.final).stat().st_mtime <= list_mtime:
        return False
    return _user_edited(Project.open(root), ref.ring, ref.stem, ref.index)


def phase(root: Path, view=None) -> Phase:
    """Where the project stands. `view`: the Masks screen's view when loaded (app/masks.load)."""
    from turntable2mesh.app import masks as M

    v = view if view is not None else M.load(root)
    if v.flags_state:  # no flag list yet (or the frames can't be read)
        return Phase(CHECK)
    try:
        mtime = flags_path(root).stat().st_mtime
    except OSError:
        return Phase(CHECK)
    need = [r for r in v.flagged if r.kind == "needs a human"]
    unfixed = [(r.frame.ring, r.frame.index) for r in need if not fixed(root, r, mtime)]
    return Phase(FIX if unfixed else MAKE, len(need), unfixed)


def is_check(args: list[str]) -> bool:
    """A job's arguments are a check (`run <project> --check`)."""
    return bool(args) and args[0] == "run" and "--check" in args
