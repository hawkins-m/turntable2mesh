"""The six steps of the app and where the project stands on each (owner, 2026-11-21): every
screen opens with one plain line saying where the owner is and what comes next, and the sidebar
shows each step's state: done, needs you, next or waiting. The lines are short (owner's
wording rule, 2026-12-11): six words at most; the sidebar gives the order.

Read only from files the CLI writes (app/overview.py, prompts/, the flags list); no Qt here."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# (screen, the line at its top)
STEPS = [
    ("Import", "Choose photos or open a project"),
    ("Setup", "Check camera, enter measurements"),
    ("Groups", "Check and confirm the rings"),
    ("Masks", "Check masks, fix flagged frames"),
    ("Fix", "Fix the frame, then Save"),
    ("Process", "Tick outputs, Check, then Make outputs"),
]  # fmt: skip
NAMES = [n for n, _ in STEPS]
LINES = dict(STEPS)

DONE, NEEDS, NEXT, WAITING = "done", "needs you", "next", "waiting"
GLYPH = {DONE: "\N{CHECK MARK}", NEEDS: "\N{BLACK CIRCLE}", NEXT: "\N{RIGHTWARDS ARROW}",
         WAITING: "\N{WHITE CIRCLE}"}  # fmt: skip
COLOUR = {DONE: "ok", NEEDS: "warn", NEXT: "accent_text", WAITING: "text_dim"}  # theme keys


@dataclass
class StepState:
    state: str  # done / needs you / next / waiting
    why: str = ""  # plain words, for the tooltip
    # Process only: what its state was worked out from (retick() works it out again for other
    # ticks without reading the project)
    facts: Any = field(default=None, compare=False, repr=False)


# output (core/targets.py) -> the (stage, unit) rows that write it; unit None: every unit
MADE_BY: dict[str, tuple[tuple[str, str | None], ...]] = {
    "colmap": (("export", "colmap"),),
    "photocatch": (("export", "photocatch"),),
    "realityscan": (("export", "realityscan"),),
    "mesh": (("mesh_texture", None),),
    "splat": (("splat", None),),
    "finish": (("finish_bake", None),),
}
CURRENT = ("done", "older code")  # written, and the CLI would not make it again
# rows that only some outputs' runs write: (stage, unit or None for every unit) -> those outputs.
# Every other stage (ingest ... flags) is shared: out of date, it keeps any output from done.
OWNED_BY: dict[tuple[str, str | None], frozenset[str]] = {
    ("export", "colmap"): frozenset({"colmap"}),
    ("export", "photocatch"): frozenset({"photocatch"}),
    ("export", "realityscan"): frozenset({"realityscan"}),
    ("export", "fullres"): frozenset({"mesh", "splat", "photocatch", "realityscan", "finish"}),
    ("splat", None): frozenset({"splat"}),
}
OWNED_PREFIX = {"mesh_": frozenset({"mesh", "finish"}), "finish_": frozenset({"finish"})}


def owners(stage: str, unit: str | None) -> frozenset[str] | None:
    """The outputs whose runs write this row, or None for a stage every output rests on."""
    for (st, u), outs in OWNED_BY.items():
        if st == stage and (u is None or u == unit):
            return outs
    for pre, outs in OWNED_PREFIX.items():
        if stage.startswith(pre):
            return outs
    return None


def pending(rows) -> tuple[bool, frozenset[str]]:
    """(a shared stage is stale or running, the outputs some stale or running row of theirs
    belongs to). An unticked output's stale rows don't keep Process from done (ui3-3)."""
    shared, outs = False, set()
    for r in rows:
        if r.state not in ("stale", "running"):
            continue
        o = owners(r.stage, r.unit)
        if o is None:
            shared = True
        else:
            outs |= o
    return shared, frozenset(outs)


@dataclass
class ProcessFacts:
    """What Process's state rests on, from one read of the project."""

    base: dict[str, StepState]  # every step before the one-next rule; Process left out
    confirmed: bool
    no_anchors: bool
    has_list: bool
    need: int
    busy_or_stale: bool  # a shared stage is stale or running: every output would still change
    made: frozenset[str]  # outputs written and current
    present: frozenset[str] = frozenset()  # outputs with any rows (written, maybe out of date)
    pending_outputs: frozenset[str] = frozenset()  # outputs with a stale or running row (pending)


def made_outputs(rows) -> frozenset[str]:
    """The outputs (MADE_BY keys) written and current: each of their (stage, unit) keys has
    rows, all of them current. `rows`: overview StageRow-likes (stage, unit, state)."""
    out = set()
    for name, keys in MADE_BY.items():
        ok = True
        for st, u in keys:
            hits = [r for r in rows if r.stage == st and (u is None or r.unit == u)]
            ok = ok and bool(hits) and all(r.state in CURRENT for r in hits)
        if ok:
            out.add(name)
    return frozenset(out)


def states(root: Path | None, masks=None, ticked: list[str] | None = None,
           edited: bool = False) -> dict[str, StepState]:  # fmt: skip
    """Each step's state. `masks`: the Masks screen's view if loaded (saves reading it again).
    `ticked`: the outputs ticked on Process; Process is done only when each of them is written
    and up to date (None: the COLMAP export stands for them). `edited`: a setting of a ticked
    output was changed on Process since it last made them (Process is then "next")."""
    if root is None:
        out = {n: StepState(WAITING, "open or start a project first") for n in NAMES}
        out["Import"] = StepState(NEXT, "choose your photo folder")
        return out
    try:
        return _states(root, masks, ticked, edited)
    except Exception:  # noqa: BLE001 - a sidebar never breaks the window
        log.debug("step states for %s", root, exc_info=True)
        return {n: StepState(DONE if n == "Import" else WAITING) for n in NAMES}


def _states(root: Path, masks, ticked: list[str] | None, edited: bool = False
            ) -> dict[str, StepState]:  # fmt: skip
    from turntable2mesh.app import checkflow as CF
    from turntable2mesh.app import masks as M
    from turntable2mesh.app import overview
    from turntable2mesh.core import prompts as P
    from turntable2mesh.core.project import Project

    ov = overview.load(root)
    proj = Project.open(root)
    out = {"Import": StepState(DONE, "the project is open")}
    try:
        diameter = proj.turntable_diameter()
    except ValueError:  # entered but unreadable
        diameter = None
    out["Setup"] = (StepState(DONE, "measurements entered") if diameter
                    else StepState(NEEDS, "enter the turntable diameter"))  # fmt: skip
    if ov.grouping == "confirmed":
        out["Groups"] = StepState(DONE, "rings confirmed")
    elif ov.grouping == "not confirmed":
        out["Groups"] = StepState(NEEDS, "check and confirm the rings")
    elif ov.grouping == "invalid":
        out["Groups"] = StepState(NEEDS, "the grouping file has a problem")
    else:
        out["Groups"] = StepState(WAITING, "the photos haven't been read yet")
    confirmed = ov.grouping == "confirmed"
    v = masks if masks is not None else M.load(root)
    # Masks and Fix are never done without a flag list (Check makes it): stage 4, 2026-12-11
    ph = CF.phase(root, v)
    need = len(ph.unfixed)  # flagged frames that need a human and aren't fixed yet
    no_anchors = P.missing(proj, v.rings) if confirmed and v.rings else []
    if not confirmed:
        out["Masks"] = StepState(WAITING, "confirm the rings first")
        out["Fix"] = StepState(WAITING, "confirm the rings first")
    else:
        n, masked = len(v.rings), len(v.masked_rings)
        if not ph.has_list:
            out["Masks"] = StepState(WAITING, "no flag list yet: Check on Process makes it")
        elif need:
            out["Masks"] = StepState(NEEDS, f"{need} flagged frame(s) need you")
        elif masked and masked == n:
            out["Masks"] = StepState(DONE, "every ring has masks; flagged frames fixed or none")
        else:
            out["Masks"] = StepState(WAITING, f"{masked} of {n} rings masked; Check makes the "
                                     "rest")  # fmt: skip
        if no_anchors:
            out["Fix"] = StepState(NEEDS, f"anchor clicks needed on {len(no_anchors)} of {n} "
                                   "ring(s): " + ", ".join(no_anchors[:6]))  # fmt: skip
        elif not ph.has_list:
            out["Fix"] = StepState(WAITING, f"every ring has anchors ({n} of {n}); no flag list "
                                   "yet")  # fmt: skip
        elif need:
            out["Fix"] = StepState(NEEDS, f"{need} flagged frame(s) to fix")
        else:
            out["Fix"] = StepState(DONE, f"every ring has anchors ({n} of {n}); flagged frames "
                                   "fixed or none")  # fmt: skip
    shared, outs = pending(ov.stages)
    facts = ProcessFacts(
        base=dict(out),
        confirmed=confirmed,
        no_anchors=bool(no_anchors),
        has_list=ph.has_list,
        need=need,
        busy_or_stale=shared,
        pending_outputs=outs,
        made=made_outputs(ov.stages),
        present=frozenset(
            t
            for t, keys in MADE_BY.items()
            if any(
                r.stage == st and (u is None or r.unit == u) for st, u in keys for r in ov.stages
            )
        ),
    )
    return _with_process(facts, ticked, edited)


def _process(f: ProcessFacts, ticked: list[str] | None, edited: bool = False) -> StepState:
    """Done only when every ticked output is written and up to date (owner, 2026-12-12: the
    sidebar said done for 13 minutes while a ticked output wasn't on disk yet). Only the ticked
    outputs count, with the ones they are made from (finish: the mesh): an unticked output out
    of date on disk doesn't keep Process from done (ui3-3)."""
    from turntable2mesh.core.targets import TARGETS, with_needs

    wanted = ["colmap"] if ticked is None else list(ticked)
    missing = [t for t in wanted if t not in f.made]
    counted = set(with_needs([t for t in wanted if t in TARGETS]))
    stale = f.busy_or_stale or bool(f.pending_outputs & counted)
    if not f.confirmed or f.no_anchors:
        why = "confirm the rings first" if not f.confirmed else "anchor clicks needed first"
        return StepState(WAITING, why, f)
    if f.need:
        return StepState(WAITING, "flagged frames to fix first", f)
    if not f.has_list:
        return StepState(NEXT, "ready to check", f)
    if not wanted:
        return StepState(NEXT, "nothing ticked: tick an output", f)
    if not missing and not stale and edited:
        return StepState(NEXT, "settings changed: make outputs", f)
    if not missing and not stale:
        return StepState(DONE, "ticked outputs written and up to date", f)
    if stale and not missing:
        return StepState(NEXT, "some outputs are out of date", f)

    def name(t: str) -> str:
        return TARGETS[t].title.split(" (")[0] if t in TARGETS else t

    old = [name(t) for t in missing if t in f.present]
    new = [name(t) for t in missing if t not in f.present]
    why = "; ".join(
        p
        for p in (
            ("not written yet: " + ", ".join(new)) if new else "",
            ("out of date: " + ", ".join(old)) if old else "",
        )
        if p
    )
    return StepState(NEXT, why, f)


def _with_process(f: ProcessFacts, ticked: list[str] | None, edited: bool = False
                  ) -> dict[str, StepState]:  # fmt: skip
    out = dict(f.base)
    out["Process"] = _process(f, ticked, edited)
    # one "next": the first step that isn't done and doesn't wait, unless something needs you
    # (a step waiting on processing isn't "next" when Process already is)
    if not any(s.state in (NEEDS, NEXT) for s in out.values()):
        for n in NAMES:
            before = NAMES[: NAMES.index(n)]
            if out[n].state == WAITING and all(out[m].state == DONE for m in before):
                out[n] = StepState(NEXT, out[n].why, out[n].facts)
                break
    return out


def retick(current: dict[str, StepState], ticked: list[str], edited: bool = False
           ) -> dict[str, StepState]:  # fmt: skip
    """The states again for other ticks or settings, from the facts of the last read (no file
    is read)."""
    f = current.get("Process", StepState(WAITING)).facts
    return dict(current) if f is None else _with_process(f, ticked, edited)
