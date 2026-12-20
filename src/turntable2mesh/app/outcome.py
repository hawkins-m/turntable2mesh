"""What a finished job's outcome means, in plain words (ui-batch-1, stage 5). No Qt here.

When a job ends badly the window shows a banner (app/banner.py) with a title, a plain
explanation, a button to the fix and a button to the log. Four failure states, each with its own
banner (none says only "failed"):

- **failed**: the command stopped with an error (exit 1, or any code not below). The text is the
  command's own last error with advice by kind: something missing (Check setup), memory (start
  again when there is room), anything else (fix the cause, start again: finished steps are kept).
- **needs input**: the command stopped for the user (exit 3): the rings to confirm, anchor clicks
  to place. The button goes to the screen that fixes it (the same checks as the Process screen).
- **gate failed**: the camera positions didn't pass the quality check (exit 2). The text says
  which checks failed (50_reports/gate.json) and that the COLMAP export was still written.
- **out of time**: autofix stopped at its time limit during this job (its report,
  50_reports/autofix/autofix.json, written after the job started, says so). The button says how
  to allow more time (the project's settings file: `set` doesn't take autofix settings yet),
  opens the file and runs autofix again.

A job that ended without saying how ("died") gets a banner too; a cancelled or clean job none.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

EXIT_ERROR, EXIT_GATE, EXIT_NEEDS_INPUT = 1, 2, 3  # cli.py
FAILED, NEEDS_INPUT, GATE, OUT_OF_TIME, DIED = (
    "failed", "needs input", "gate failed", "out of time", "died")  # fmt: skip

# commands whose "needs input" is their normal answer until the rings are confirmed (every ring
# edit re-checks): the Groups screen already says so, no banner
QUIET_NEEDS_INPUT = ("group", "group-edit")

# the fix button's action: a screen name (steps.NAMES), or one of these
SETUP, MORE_TIME = "setup", "more time"


@dataclass
class Banner:
    kind: str  # FAILED / NEEDS_INPUT / GATE / OUT_OF_TIME / DIED
    title: str
    text: str
    fix_label: str  # the button's text
    fix: str  # a screen name, SETUP or MORE_TIME
    ring: str | None = None  # Fix: the ring to open
    log: str | None = None  # the job's log file
    minutes: float | None = None  # OUT_OF_TIME: the time limit it stopped at
    detail: str = ""  # the full explanation: the banner's tooltip and the log


# --- reading the project's reports -------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _since(path: Path, started: str) -> bool:
    """`path` was written after the job started (its ISO start time)."""
    try:
        t0 = datetime.fromisoformat(started).timestamp()
    except ValueError:
        return False
    try:
        return os.path.getmtime(path) >= t0 - 1.0
    except OSError:
        return False


def autofix_time_stop(root: Path, started: str) -> dict[str, Any] | None:
    """The autofix report when autofix stopped at its time limit during the job, else None."""
    p = root / "50_reports" / "autofix" / "autofix.json"
    rep = _read_json(p)
    if not rep or not (rep.get("time_limit") or {}).get("stopped") or not _since(p, started):
        return None
    return rep


def gate_reasons(root: Path) -> list[str]:
    """Which quality checks on the camera positions failed, in plain words (gate.json)."""
    res = _read_json(root / "50_reports" / "gate.json") or {}
    gate = res.get("gate") or {}
    if gate.get("reason") == "no model":
        return ["No camera positions found."]
    p = res.get("params") or {}
    out = []
    if gate.get("one_model") is False:
        out.append("Photos split into groups.")
    if gate.get("registered_ok") is False:
        need = round(100 * float(p.get("min_registered_ratio", 0.95)))
        out.append(f"Only {res.get('well_registered_pct', '?')} % placed ({need} % needed).")
    if gate.get("circularity_ok") is False:
        rings = ", ".join(res.get("bad_rings") or []) or "some rings"
        out.append(f"Camera path not round: {rings}.")
    if gate.get("reproj_ok") is False:
        px, lim = res.get("mean_reproj_px"), p.get("max_mean_reproj_px", 1.0)
        err = f"{px:.2f}" if isinstance(px, (int, float)) else "?"
        out.append(f"Camera error {err} px (max {lim}).")
    if gate.get("turn_ok") is False:
        rings = ", ".join(res.get("turn_failed") or []) or "some rings"
        out.append(f"Turn lost on {rings}.")
    if gate.get("left_out_ok") is False:
        share = res.get("left_out_share")
        pct = f"{100 * share:.0f} %" if isinstance(share, (int, float)) else "too many"
        out.append(f"{pct} of photos left out.")
    if gate.get("blocks_ok") is False:
        out.append("Some rings don't fit.")
    if gate.get("starts_ok") is False:
        out.append("No usable solve.")
    if not out:
        out.append("Reason unknown. See log.")
    return out


# the fix line of a "needs input" banner, by the screen that fixes it
NEEDS_SHORT = {"Groups": "Confirm the rings on Groups.", "Fix": "Place anchor points on Fix.",
               "Import": "Photos not grouped. Start on Import."}  # fmt: skip

# --- advice for an error message ---------------------------------------------------------------

MISSING_WORDS = ("not found", "openmvs", "weights", "exiftool", "colmap binary", "no such file",
                 "pyside6", "not installed", "fetch")  # fmt: skip
MEMORY_WORDS = ("ram", "memory", "out of memory", "oom")


def _has(msg: str, words: tuple[str, ...]) -> bool:
    """Any of `words` in `msg`: short words as whole words (RAM, not "program")."""
    import re

    low = msg.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", low) if len(w) <= 4 else w in low for w in words)


def _clean(msg: str) -> str:
    """One line, at most 400 characters, ending with a full stop (a sentence follows it on the
    banner)."""
    msg = " ".join(msg.split())
    msg = msg if len(msg) <= 400 else msg[:397] + "…"
    if msg and msg[-1] not in ".!?…":
        msg += "."
    return msg


def explain(root: Path | None, args: list[str], started: str, outcome: str, exit_code: int | None,
            errors: list[str], logfile: str | None) -> Banner | None:  # fmt: skip
    """The banner for a settled job, or None (done without trouble, cancelled, still running)."""
    from turntable2mesh.app.jobpanel import job_name

    name = job_name(args)
    command = args[0] if args else ""
    last = _clean(errors[-1]) if errors else ""
    if outcome in ("running", "cancelled", ""):
        return None
    if root is not None and command in ("run", "autofix") and outcome in ("done", FAILED):
        rep = autofix_time_stop(root, started)
        if rep is not None:
            limit_s = (rep.get("time_limit") or {}).get("limit_s")
            minutes = limit_s / 60 if isinstance(limit_s, (int, float)) and limit_s else None
            stop = _clean(str(rep.get("stop") or "it stopped at its time limit")).rstrip(".")
            gate = (" The camera positions then failed the quality check: allowing more time "
                    "may fix that too." if exit_code == EXIT_GATE else "")  # fmt: skip
            return Banner(
                OUT_OF_TIME, "Mask fixing ran out of time", "Allow more time.", "More time",
                MORE_TIME, log=logfile,
                minutes=float(minutes) if isinstance(minutes, (int, float)) else None,
                detail=f"It stopped before finishing ({stop}). The masks and camera positions are "
                f"from its last finished round.{gate} More time sets the limit to "
                f"{more_time_default(minutes if isinstance(minutes, (int, float)) else None)} min "
                "and runs it again.",
            )  # fmt: skip
    if outcome == "done":
        return None
    if outcome == "needs input" or exit_code == EXIT_NEEDS_INPUT:
        if command in QUIET_NEEDS_INPUT:
            return None
        screen, ring, text = "Process", None, last
        if root is not None:
            from turntable2mesh.app.process import blocker

            b = blocker(root, False)
            if b is not None:
                text, screen, ring = b[0], b[1] or "Process", b[2]
        text = text[:1].upper() + text[1:]  # standing alone: a sentence
        short = NEEDS_SHORT.get(screen, "Input needed. Then start again.")
        return Banner(NEEDS_INPUT, f"{name} needs you", short, f"Go to {screen}", screen, ring,
                      logfile, detail=(text or "Something needs your input before processing "
                                       "can go on.") + " Then start again: finished steps are "
                      "kept.")  # fmt: skip
    if exit_code == EXIT_GATE:
        reasons = gate_reasons(root) if root is not None else []
        return Banner(GATE, "Cameras didn't pass the checks", "Fix the flagged masks.", "Masks",
                      "Masks", log=logfile, detail=" ".join(reasons) + " The COLMAP export was "
                      "still written; the other outputs were skipped. Check the flagged frames "
                      "on Masks, fix them, and process again.")  # fmt: skip
    if outcome == DIED:
        return Banner(DIED, f"{name} stopped unexpectedly", "Start again from Process.",
                      "Process", "Process", log=logfile,
                      detail="It may have been stopped from outside or run out of memory. "
                      "Finished steps are kept: start again from Process.")  # fmt: skip
    # failed
    said = f"It said: {last}" if last else "It gave no message; the log has the details."
    if _has(last, MISSING_WORDS):
        return Banner(FAILED, f"{name}: tool missing", "Check setup.", "Check setup", SETUP,
                      log=logfile, detail=f"{said} Check setup shows what is missing and how "
                      "to get it.")  # fmt: skip
    if _has(last, MEMORY_WORDS):
        return Banner(FAILED, f"{name}: out of memory", "Close programs, start again.",
                      "Process", "Process", log=logfile,
                      detail=f"{said} Close other programs or wait for other work to finish, "
                      "then start again: finished steps are kept.")  # fmt: skip
    return Banner(
        FAILED,
        f"{name} stopped: error",
        "See log, start again.",
        "Process",
        "Process",
        log=logfile,
        detail=f"{said} Fix the cause and start again: finished steps are kept.",
    )


def more_time_default(minutes: float | None) -> int:
    """The suggested new time limit: twice the old one, at least 3 hours."""
    return int(max(180, 2 * (minutes or 90)))
