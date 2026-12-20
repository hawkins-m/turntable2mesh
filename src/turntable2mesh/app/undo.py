"""Undo the last save on the Fix page (ui-batch-1, stage 9). No Qt here.

Every save on the Fix page (a lasso, a per-frame cut, anchor clicks, an autofix suggestion)
snapshots the files it changes first (picker/saves.py). `turntable2mesh prompt <project> --undo
<save>` puts a save's files back and checks every one by hash; it refuses when the files changed
since (a later save or run). The page's Undo last save offers the newest save of the ring shown
that isn't undone yet and runs that command (the app changes projects only through the CLI).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

ACTIONS = {"frame_cut": "the frame cut", "save": "the lasso fix", "anchors": "the anchor points",
           "accept": "the accepted suggestion", "reject": "the rejected suggestion"}  # fmt: skip


def last_save(root: Path, ring: str | None) -> dict | None:
    """The newest save of `ring` not undone yet (the only one of the ring that can be undone
    first), or None."""
    if ring is None:
        return None
    from turntable2mesh.core.project import Project
    from turntable2mesh.picker import saves

    try:
        recs = saves.list_saves(Project.open(root))
    except Exception as e:  # noqa: BLE001 - no button rather than a broken page
        log.debug("saves of %s: %s", ring, e)
        return None
    mine = [r for r in recs if r.get("ring") == ring and not r.get("undone")]
    return mine[-1] if mine else None


def describe(rec: dict) -> str:
    """ "the per-frame cut on frame 5, saved at 02:14" """
    what = ACTIONS.get(str(rec.get("action", "")), "the edit")
    if what.startswith(("a ", "an ")):
        what = "the " + what.split(" ", 1)[1]
    frame = rec.get("frame")
    where = f" on frame {frame}" if isinstance(frame, int) else ""
    try:
        when = datetime.fromisoformat(str(rec.get("time"))).strftime("%H:%M")
    except ValueError:
        when = ""
    return f"{what}{where}" + (f", saved at {when}" if when else "")


def run_undo(root: Path, save_id: str) -> tuple[bool, str]:
    """`turntable2mesh prompt <root> --undo <save_id>` as a short child process: (ok, message)."""
    import turntable2mesh

    parent = str(Path(turntable2mesh.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": parent + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("TURNTABLE2MESH_EVENTS", None)
    argv = [sys.executable, "-m", "turntable2mesh.cli", "prompt", str(root), "--undo", save_id]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=600)
    except subprocess.TimeoutExpired:
        log.warning("undo %s: took too long and was stopped", save_id)
        return False, "Undo timed out."
    if r.returncode != 0:
        msg = (r.stderr.strip().splitlines() or ["the undo was refused"])[-1]
        log.warning("undo %s: %s", save_id, msg)
        return False, msg
    out = (r.stdout.strip().splitlines() or [f"undid {save_id}"])[-1]
    log.info("%s", out)
    return True, out


def refusal_words(msg: str) -> str:
    """The CLI's refusal in plain words."""
    if "files changed since save" in msg:
        return "Can't undo: changed since. Undo newer first."
    if "newer saves" in msg:
        return "Undo newer saves first."
    if "picker" in msg or "is open on" in msg:
        return "Edit open. Save or discard first."
    if msg == "Undo timed out.":
        return msg
    return "Not undone. See log."  # run_undo logged the CLI's message
