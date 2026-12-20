"""The Process screen's Project panel (photos, rings, masks, anchors), read from the project's
files in a child process. Reading the masks' state decodes every mask and the solve (about 14 s
on a 300-photo project); in a thread of the window it still held the interpreter long enough to
stall clicks (ui2-7, mark A), so it runs here instead. Qt-free; read only.

usage: python -m turntable2mesh.app.panel_read <project>   (prints the values as JSON)"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def values(root: Path) -> dict[str, str]:
    """{"Photos", "Rings", "Masks", "Anchors"} as the panel shows them; missing ones left out."""
    vals: dict[str, str] = {}
    try:
        from turntable2mesh.app import overview
        from turntable2mesh.app import steps as ST
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project
        from turntable2mesh.stages.group import load_grouping

        ov = overview.load(root)
        if ov.frames is not None:
            vals["Photos"] = str(ov.frames)
        if ov.rings is not None:
            vals["Rings"] = f"{ov.rings} · {ov.grouping}"
        vals["Masks"] = ST.states(root)["Masks"].state
        proj = Project.open(root)
        rings = [r.id for r in load_grouping(proj).rings]
        vals["Anchors"] = f"{len(rings) - len(P.missing(proj, rings))}/{len(rings)}"
    except Exception:  # noqa: BLE001 - a readout never breaks the screen
        log.debug("project panel", exc_info=True)
    return vals


def read(root: Path, timeout: float = 600) -> dict[str, str]:
    """values(root), worked out in a child process (this checkout's code); {} if it fails.
    Blocks: call it from a background thread."""
    import turntable2mesh

    parent = str(Path(turntable2mesh.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": parent + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("TURNTABLE2MESH_EVENTS", None)
    argv = [sys.executable, "-m", "turntable2mesh.app.panel_read", str(root)]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=timeout)
        return dict(json.loads(r.stdout)) if r.returncode == 0 else {}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        log.debug("project panel read", exc_info=True)
        return {}


if __name__ == "__main__":
    print(json.dumps(values(Path(sys.argv[1]))))
