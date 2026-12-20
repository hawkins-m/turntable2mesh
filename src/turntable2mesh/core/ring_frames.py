"""The photos of each ring right now, for files that key clicks and cuts by photo (stem).

Prompts and per-frame cuts used to record frames by their index within the ring, so any change of
a ring's frames (a hand edit of grouping.toml, `group-edit`, `cull --apply`, an ingest that adds
photos inside a ring's range) moved clicks onto other photos. Since format 2 they key every entry
by stem and work out the index from the ring's current frames when read (`core/prompts.py`,
`core/frame_cuts.py`). This module answers "which photos are in ring R now", cached on the two
files it reads.
"""

from __future__ import annotations

import logging

from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)

_cache: dict[tuple, dict[str, list[str]] | None] = {}


def _stamp(project: Project) -> tuple:
    out = [str(project.root)]
    for p in (project.grouping_toml, project.frames_json):
        try:
            st = p.stat()
            out += [st.st_mtime_ns, st.st_size]
        except OSError:
            out += [None, None]
    return tuple(out)


def all_rings(project: Project) -> dict[str, list[str]] | None:
    """{ring id: its stems in capture order}, or None when the grouping can't be read."""
    key = _stamp(project)
    if key not in _cache:
        from turntable2mesh.stages.group import load_grouping

        try:
            g = load_grouping(project)
            _cache[key] = {r.id: list(r.frames) for r in g.rings}
        except Exception as e:  # noqa: BLE001 - no grouping yet, unreadable, not confirmed
            log.debug("ring frames unavailable: %s", e)
            _cache[key] = None
        if len(_cache) > 64:
            _cache.pop(next(iter(_cache)))
    return _cache[key]


def ring(project: Project, ring_id: str) -> list[str] | None:
    """The ring's stems now, or None (no readable grouping, or no such ring)."""
    rings = all_rings(project)
    return None if rings is None else rings.get(ring_id)
