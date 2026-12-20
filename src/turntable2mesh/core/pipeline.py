"""The pipeline's steps in order, and the one text for "can't do X yet" (owner, 2026-11-20).

A command or app action blocked by steps that haven't run lists every missing step in pipeline
order, marks the ones that need the owner (confirming the grouping, clicking anchors), and says
what to run next. The CLI (through `NeedsInput` from `upstream_digest`) and the app (Process
screen) print the same text from `blocked_text`.

A step is "missing" when it has never finished (no manifest; for per-ring steps, a ring without
one). Stale steps are not missing: status reports those.
"""

from __future__ import annotations

from dataclasses import dataclass

from turntable2mesh.core.project import Project


@dataclass(frozen=True)
class Step:
    key: str
    label: str
    needs: tuple[str, ...] = ()  # direct prerequisites (step keys)
    how: str = ""  # what to run; "{p}" is the project folder
    owner: bool = False  # needs the owner, not just a command
    stage: str | None = None  # manifest stage name (None: owner steps, checked their own way)
    unit: str | None = None  # manifest unit; "rings": one per ring of the grouping


STEPS: tuple[Step, ...] = (
    Step("ingest", "ingest", (), "turntable2mesh ingest {p}", stage="ingest"),
    Step("backdrop", "backdrop", ("ingest",), "turntable2mesh backdrop {p}", stage="backdrop"),
    Step("aids", "aids (charts, markers)", ("ingest",), "turntable2mesh aids {p}", stage="aids"),
    Step("group", "group", ("ingest",), "turntable2mesh group {p}", stage="group"),
    Step("confirm", "confirm the grouping", ("group",),
         "the app's Groups page (Confirm), or turntable2mesh group {p} --yes", owner=True),
    Step("previews", "previews", ("backdrop", "confirm"), "turntable2mesh previews {p}",
         stage="previews"),
    Step("prompts", "anchor clicks", ("previews",), "turntable2mesh prompt {p}", owner=True),
    Step("cull", "cull", ("confirm",), "turntable2mesh cull {p}", stage="cull"),
    Step("mask", "mask", ("backdrop", "prompts"), "turntable2mesh mask {p}", stage="mask",
         unit="rings"),
    Step("solve", "solve", ("mask",), "turntable2mesh solve {p}", stage="solve"),
    Step("validate", "validate", ("solve",), "turntable2mesh validate {p}", stage="validate"),
    Step("audit", "audit", ("validate",), "turntable2mesh audit {p}", stage="audit"),
    Step("autofix", "autofix", ("audit",), "turntable2mesh autofix {p}", stage="autofix"),
    Step("flags", "flags", ("validate",), "turntable2mesh flags {p}", stage="flags"),
    Step("export_colmap", "export (colmap)", ("validate",), "turntable2mesh export {p}",
         stage="export", unit="colmap"),
    Step("fullres", "fullres export", ("export_colmap",), "turntable2mesh fullres {p}",
         stage="export", unit="fullres"),
    Step("photocatch", "export (photocatch)", ("fullres",),
         "turntable2mesh export {p} --target photocatch", stage="export", unit="photocatch"),
    Step("realityscan", "export (realityscan)", ("fullres",),
         "turntable2mesh export {p} --target realityscan", stage="export", unit="realityscan"),
    Step("splat", "splat", ("fullres",), "turntable2mesh splat {p}", stage="splat", unit="*"),
    Step("mesh", "mesh", ("fullres",), "turntable2mesh mesh {p}", stage="mesh_texture",
         unit="*"),
)  # fmt: skip
BY_KEY = {s.key: s for s in STEPS}
ORDER = {s.key: i for i, s in enumerate(STEPS)}

# (manifest stage, unit) -> step, for upstream_digest's "has not run yet"
_STAGE_STEP = {(s.stage, s.unit): s.key for s in STEPS if s.stage and s.unit not in ("*",)}
_MESH_STAGES = ("mesh_import", "mesh_densify", "mesh_reconstruct", "mesh_refine", "mesh_texture")


def step_for(stage: str, unit: str | None) -> str | None:
    """The step that writes manifest (stage, unit), or None when it isn't one of STEPS."""
    if (stage, unit) in _STAGE_STEP:
        return _STAGE_STEP[(stage, unit)]
    if stage == "mask":
        return "mask"
    if stage in _MESH_STAGES:
        return "mesh"
    if stage == "splat":
        return "splat"
    return None


def closure(key: str) -> list[str]:
    """Every step `key` needs, directly or not, in pipeline order (without `key`)."""
    seen: set[str] = set()
    todo = list(BY_KEY[key].needs)
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.add(k)
            todo.extend(BY_KEY[k].needs)
    return sorted(seen, key=ORDER.__getitem__)


def _ring_ids(project: Project) -> list[str] | None:
    from turntable2mesh.stages.group import load_grouping

    try:
        return [r.id for r in load_grouping(project).rings]
    except Exception:  # noqa: BLE001 - no or invalid grouping.toml: rings unknown
        return None


def missing_detail(project: Project, step: Step) -> str | None:
    """None when the step has run; otherwise "" or a detail (the rings still missing)."""
    from turntable2mesh.core.stage import load_manifest

    if step.key == "confirm":
        from turntable2mesh.stages.group import load_grouping

        try:
            return None if load_grouping(project).confirmed else ""
        except Exception:  # noqa: BLE001
            return ""
    if step.key == "prompts":
        from turntable2mesh.core import prompts as P

        rings = _ring_ids(project)
        if rings is None:
            return ""
        miss = P.missing(project, rings)
        return ", ".join(miss) if miss else None
    if step.unit == "rings":
        rings = _ring_ids(project)
        if rings is None:
            return ""
        miss = [r for r in rings if load_manifest(project, step.stage, r) is None]
        return ", ".join(miss) if miss else None
    if step.unit == "*":
        found = any(project.manifests_dir.glob(f"{step.stage}.*.json"))
        return None if found else ""
    return None if load_manifest(project, step.stage, step.unit) is not None else ""


def missing_steps(project: Project, key: str, include_target: bool = True
                  ) -> list[tuple[Step, str]]:  # fmt: skip
    """(step, detail) for every step `key` needs that hasn't run, in pipeline order, plus `key`
    itself when `include_target` and it hasn't run."""
    keys = closure(key) + ([key] if include_target else [])
    out = []
    for k in keys:
        d = missing_detail(project, BY_KEY[k])
        if d is not None:
            out.append((BY_KEY[k], d))
    return out


def blocked_text(project: Project, key: str, action: str | None = None,
                 include_target: bool = True) -> str | None:  # fmt: skip
    """The "can't do X yet" text, or None when nothing is missing."""
    miss = missing_steps(project, key, include_target)
    if not miss:
        return None
    n = len(miss)
    head = f"can't start {action} yet" if action else "blocked"
    lines = [f"{head}: {n} step{'s' if n > 1 else ''} "
             f"{'have' if n > 1 else 'has'} not run, in pipeline order:"]  # fmt: skip
    for i, (s, d) in enumerate(miss, 1):
        lines.append(f"  {i}. {s.label}" + (f": {d}" if d else "")
                     + ("  [needs you]" if s.owner else ""))  # fmt: skip
    first = miss[0][0]
    lines.append(f"next: {first.label}" + (" (needs you)" if first.owner else "")
                 + f": {first.how.format(p=project.root)}")  # fmt: skip
    return "\n".join(lines)


# The command being run (set by the CLI): a missing stage is then reported as everything that
# command's step needs, not only what the missing stage needs.
_TARGET: tuple[str, str] | None = None
COMMAND_STEPS = {s.key: s.key for s in STEPS if not s.owner} | {
    "export": "export_colmap", "export-photocatch": "photocatch",
    "export-realityscan": "realityscan", "prompt": "prompts",
}  # fmt: skip


def set_target(command: str | None) -> None:
    """The CLI command now running (None clears it); unknown commands clear it."""
    global _TARGET
    key = COMMAND_STEPS.get(command or "")
    label = "export (photocatch)" if command == "export-photocatch" else command
    _TARGET = (key, label or "") if key else None


class _MissingStageText:
    """Built only when read (status meets missing stages on every key check and mostly drops
    the text)."""

    def __init__(self, project: Project, stage: str, unit: str | None,
                 fallback: str | None = None) -> None:  # fmt: skip
        self.args = (project, stage, unit, fallback)
        self._text: str | None = None

    def __str__(self) -> str:
        if self._text is None:
            self._text = missing_stage_text(*self.args)
        return self._text


def missing_stage_text(project: Project, stage: str, unit: str | None,
                       fallback: str | None = None) -> str:  # fmt: skip
    """For `upstream_digest`: the full list up to and including the missing stage, or
    `fallback` (default: the old one-line text) when the stage isn't one of STEPS or the list
    comes out empty."""
    key = step_for(stage, unit)
    text = None
    if (
        _TARGET is not None
        and key is not None
        and (key == _TARGET[0] or key in closure(_TARGET[0]))
    ):
        try:
            text = blocked_text(project, _TARGET[0], action=_TARGET[1],
                                include_target=key == _TARGET[0])  # fmt: skip
        except Exception:  # noqa: BLE001
            text = None
    if text is None and key is not None:
        try:
            text = blocked_text(project, key, include_target=True)
        except Exception:  # noqa: BLE001 - never hide the original problem behind a new one
            text = None
    if text is None:
        name = stage if unit is None else f"{stage} ({unit})"
        return fallback or f"stage '{name}' has not run yet"
    return text
