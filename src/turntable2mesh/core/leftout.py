"""Frames left out of splat training and every export profile by default
(P-frame exclusion).

P frames: the audit finds that more than `pose_misfit_max` of a frame's visible object points
land outside its mask beyond the edge band (the pose disagrees with the rest of the solve; flag
list class P). Their images would train a splat and feed a mesher at the wrong pose, so the
colmap export leaves them out (images, masks and the model) and every profile built on it
follows. Each one is listed by name with the reason.

Switch, in project.toml:

    [params.exports]
    include_pose_disagrees = true   # keep P frames in the exports anyway
"""

from __future__ import annotations

from turntable2mesh.core.project import Project

POSE_REASON = "pose disagrees with solve"


def include_pose_disagrees(project: Project) -> bool:
    return bool(project.params("exports").get("include_pose_disagrees", False))


def solve_left_out(project: Project) -> dict[str, str]:
    """stem -> reason for the frames the solve itself left out of the model (solve version 7:
    the turntable registration couldn't pose them to fit their masks).
    They aren't in the model, so the switch can't bring them back."""
    from turntable2mesh.core.stage import load_manifest

    m = load_manifest(project, "solve")
    lf = (m.summary or {}).get("left_out_frames") if m else None
    return {s: (v or {}).get("reason", POSE_REASON) for s, v in sorted((lf or {}).items())}


def pose_left_out(project: Project) -> dict[str, str]:
    """stem -> reason for the frames the exports leave out: the solve's left-out frames, and the
    audit's P frames unless the switch is on ({} before an audit that measured poses)."""
    from turntable2mesh.core.stage import load_manifest

    out = solve_left_out(project)
    if include_pose_disagrees(project):
        return out
    m = load_manifest(project, "audit")
    p = (m.summary or {}).get("pose_disagrees") if m else None
    return dict(sorted((out | {s: POSE_REASON for s in p or {}}).items()))
