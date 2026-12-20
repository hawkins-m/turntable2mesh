"""Overall progress of a job (ui-batch-1, stage 8): "step 4 of 9 · about 40 min left". No Qt here.

**The steps** a command goes through, in order (`plan`): `run` follows cli.py's order (masks,
camera positions, the two checks, mask fixing, the COLMAP export, then, for the other outputs,
the full-resolution export, the flag list and each output in the order given); `mesh` its six
OpenMVS stages; `prepare` its five; any other command is one step. The outputs come from
`--targets`, else from the job's `targets` event (a preset's or the default), else COLMAP only.

**The time left** comes from the last run of each step (the manifests' durations), counting
nothing for units that are up to date (they are skipped) and treating a step never run before
as unknown: the text then says "at least". The current step's time is what its last run took
minus the time it has been running (never below zero).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MESH_STAGES = ("mesh_import", "mesh_densify", "mesh_reconstruct", "mesh_refine", "mesh_texture",
               "mesh_scale")  # fmt: skip
# per output (core/targets.py names): the step's name and the stage units it covers
TARGET_STEPS = {"mesh": ("Mesh", ("mesh_*",)), "splat": ("Splat", ("splat",)),
                "photocatch": ("PhotoCatch", ("export[photocatch]",)),
                "realityscan": ("RealityScan", ("export[realityscan]",))}  # fmt: skip
SINGLE = {"mask": ("Masks", ("mask",)), "solve": ("Camera positions", ("solve",)),
          "validate": ("Checking cameras", ("validate",)),
          "audit": ("Checking masks", ("audit",)), "autofix": ("Fixing masks", ("autofix",)),
          "flags": ("Flagging frames", ("flags",)),
          "fullres": ("Full-size export", ("export[fullres]",)),
          "splat": ("Splat", ("splat",)), "cull": ("Soft frames", ("cull",)),
          "ingest": ("Reading photos", ("ingest",)), "backdrop": ("Backdrop masks", ("backdrop",)),
          "aids": ("Capture aids", ("aids",)), "previews": ("Previews", ("previews",))}  # fmt: skip


@dataclass
class Step:
    name: str
    units: tuple[str, ...]  # "mask", "export[colmap]", "mesh_*", "mesh_densify"
    est_s: float | None = None  # what it should take now; None: never run before

    def covers(self, stage: str | None, unit: str | None) -> bool:
        if not stage:
            return False
        label = f"{stage}[{unit}]" if unit else stage
        for u in self.units:
            if u.endswith("*") and stage.startswith(u[:-1]):
                return True
            if u == stage and "[" not in u or u == label:
                return True
        return False


def _arg(args: list[str], opt: str) -> str | None:
    if opt in args:
        i = args.index(opt)
        if i + 1 < len(args):
            return args[i + 1]
    return None


def steps_for(args: list[str], targets: list[str] | None = None) -> list[Step]:
    """The steps of a command line (without estimates)."""
    if not args:
        return []
    cmd = args[0]
    if cmd == "run":
        given = _arg(args, "--targets")
        tl = [t for t in given.split(",") if t] if given else list(targets or ["colmap"])
        out = [Step("Masks", ("mask",)), Step("Camera positions", ("solve",)),
               Step("Checking cameras", ("validate",)),
               Step("Checking masks", ("audit",)),
               Step("Fixing masks", ("autofix",))]  # fmt: skip
        if "colmap" in tl:
            out.append(Step("COLMAP export", ("export[colmap]",)))
        extra = [t for t in tl if t != "colmap"]
        if extra:
            out.append(Step("Full-size export", ("export[fullres]",)))
            out.append(Step("Flagging frames", ("flags",)))
            for t in extra:
                if t in TARGET_STEPS:
                    name, units = TARGET_STEPS[t]
                    out.append(Step(name, units))
        return out
    if cmd == "mesh":
        names = ("Importing cameras", "Dense cloud", "Building mesh", "Refining mesh", "Texturing",
                 "Scale")  # fmt: skip
        return [Step(n, (s,)) for n, s in zip(names, MESH_STAGES, strict=True)]
    if cmd == "prepare":
        return [Step(*SINGLE[c]) for c in ("ingest", "backdrop", "aids")] + [
            Step("Grouping rings", ("group",)), Step(*SINGLE["previews"])]  # fmt: skip
    if cmd == "export":
        t = _arg(args, "--target") or "colmap"
        return [Step(f"Export ({t})", (f"export[{t}]",))]
    if cmd in SINGLE:
        return [Step(*SINGLE[cmd])]
    return []


def estimate(root: Path, steps: list[Step]) -> list[Step]:
    """Each step's expected time from the last run (in place; also returned): a unit that is up to
    date counts nothing; a step with no record at all stays unknown."""
    from turntable2mesh.app.jobs import project_states
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.status import load_manifests

    try:
        manifests, _ = load_manifests(Project.open(root))
    except Exception as e:  # noqa: BLE001 - no estimate is fine
        log.debug("progress estimate: %s", e)
        return steps
    states = project_states(root) or {}
    for st in steps:
        by_unit: dict[str | None, float] = {}
        seen = False
        for (stage, unit), m in manifests.items():
            if not st.covers(stage, unit):
                continue
            seen = True
            s = states.get((stage, unit))
            current = s is not None and s.state in ("done", "older code")
            secs = 0.0 if current else float(m.duration_s or 0.0)
            # mesh and splat run one mask mode / variant: the costliest one recorded
            key = unit if (stage.startswith("mesh_") or stage == "splat") else None
            by_unit[key] = by_unit.get(key, 0.0) + secs
        st.est_s = max(by_unit.values()) if seen else None
    return steps


def left_words(seconds: float, exact: bool) -> str:
    """ "about 40 min left" or "about 1 h 12 min left" (whole minutes: an estimate), "at least …",
    or "almost done"."""
    if exact and seconds < 60:
        return "almost done"
    hours, minutes = divmod(max(1, round(seconds / 60)), 60)
    words = f"{hours} h {minutes} min" if hours else f"{minutes} min"
    return f"{'about' if exact else 'at least'} {words} left"


def overall(steps: list[Step], timeline: list[tuple[str, str | None, float]],
            now: float | None = None, estimating: bool = False) -> str:  # fmt: skip
    """ "step i of n · about X left" from the stage starts seen so far ((stage, unit, epoch))."""
    if not steps:
        return ""
    now = time.time() if now is None else now
    cur, since = 0, None
    for stage, unit, t in timeline:
        for i, st in enumerate(steps):
            if st.covers(stage, unit) and i >= cur:
                if i > cur or since is None:
                    since = t
                cur = i
                break
    st = steps[cur]
    exact = all(s.est_s is not None for s in steps[cur:])
    left = sum(s.est_s or 0.0 for s in steps[cur + 1 :])
    if st.est_s is not None:
        left += max(0.0, st.est_s - (now - since if since is not None else 0.0))
    known = any(s.est_s is not None for s in steps[cur:])
    if estimating:
        words = "estimating…"
    else:
        words = left_words(left, exact) if known else "time unknown"
    if len(steps) == 1:
        return words
    return f"Step {cur + 1} of {len(steps)} · {words}"
