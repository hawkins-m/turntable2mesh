"""A read-only overview of a project for the app: counts, grouping, and every stage unit's record.

Built only from files the CLI writes (project.toml, frames.json, grouping.toml, manifests/, the
running records); it never runs a stage or writes anything. No Qt here, so it is tested without a
display."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)

# the pipeline's order, for sorting rows; anything else follows alphabetically
ORDER = ["ingest", "aids", "group", "backdrop", "previews", "mask", "solve", "validate", "audit",
         "autofix", "flags", "cull", "export", "fullres", "splat", "mesh_import", "mesh_densify",
         "mesh_reconstruct", "mesh_refine", "mesh_texture", "mesh_scale"]  # fmt: skip


@dataclass
class StageRow:
    stage: str
    unit: str | None
    state: str  # "done", "stale", "running", "died", "failed", "cancelled", "unreadable"
    finished: str = ""
    duration_s: float | None = None
    warnings: int = 0
    note: str = ""
    warning_texts: list[str] = field(default_factory=list)


@dataclass
class Overview:
    root: Path
    name: str
    frames: int | None = None
    rings: int | None = None
    excluded: int | None = None
    grouping: str = "missing"  # "confirmed", "not confirmed", "missing", "invalid"
    stages: list[StageRow] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def is_project(folder: Path) -> bool:
    return (folder / "project.toml").is_file()


def _running(proj: Project) -> dict[tuple[str, str | None], dict]:
    try:
        from turntable2mesh.core.running import running_records

        return {(r["stage"], r["unit"]): r for r in running_records(proj)}
    except Exception as e:  # noqa: BLE001
        log.debug("running records: %s", e)
        return {}


def _sort_key(r: StageRow) -> tuple:
    i = ORDER.index(r.stage) if r.stage in ORDER else len(ORDER)
    return (i, r.stage, r.unit or "")


def load(folder: Path) -> Overview:
    proj = Project.open(folder)
    ov = Overview(root=proj.root, name=proj.name)
    try:
        from turntable2mesh.stages.ingest import load_frames

        ov.frames = len(load_frames(proj).frames)
    except FileNotFoundError:
        pass
    except (ValidationError, ValueError) as e:
        log.warning("frames.json unreadable: %s", e)
        ov.problems.append("frames.json unreadable. See log.")
    try:
        from turntable2mesh.stages import group

        g = group.load_grouping(proj)
        ov.rings, ov.excluded = len(g.rings), len(g.excluded)
        ov.grouping = "confirmed" if g.confirmed else "not confirmed"
    except Exception as e:  # noqa: BLE001 - NeedsInput (missing) or GroupError (invalid)
        ov.grouping = "missing" if not proj.grouping_toml.exists() else "invalid"
        if ov.grouping == "invalid":
            log.warning("grouping.toml: %s", e)
            ov.problems.append("grouping.toml unreadable. See log.")
    from turntable2mesh.core import status

    running = _running(proj)
    manifests, bad = status.load_manifests(proj)
    for b in bad:
        ov.stages.append(StageRow(b["stage"], None, "unreadable", note=f"{b['stage']}.json"))
    try:  # the CLI's rules: real keys, and a stale stage makes everything downstream stale
        states = status.unit_states(proj, manifests, running)
    except Exception as e:  # noqa: BLE001 - an overview shows what it can
        log.debug("unit states: %s", e)
        states = {}
    seen: set[tuple[str, str | None]] = set()
    for key, m in manifests.items():
        seen.add(key)
        us = states.get(key)
        row = StageRow(m.stage, m.unit, us.state if us else "done", m.finished, m.duration_s,
                       len(m.warnings), note=(us.reason or us.note) if us else "",
                       warning_texts=list(m.warnings))  # fmt: skip
        # a multi-start start near its memory budget (solve, owner 2026-12-05): shown up top
        ov.problems.extend(f"{m.stage}: {w}" for w in m.warnings if w.startswith("memory: "))
        r = running.get(key)
        if r:
            row.state, row.note = r["state"], f"PID {r['pid']}, started {r['started']}"
        ov.stages.append(row)
    for key, r in running.items():  # running with no manifest yet
        if key not in seen:
            ov.stages.append(StageRow(key[0], key[1], r["state"], note=f"PID {r['pid']}"))
    ov.stages.sort(key=_sort_key)
    return ov
