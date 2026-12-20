"""P-frame exclusion (core/leftout.py): the audit's pose_disagrees list, and the project.toml
switch that keeps the frames in."""

from __future__ import annotations

from turntable2mesh.core import leftout
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
from turntable2mesh.stages import audit


def fake_audit(project: Project, pose: dict[str, float]) -> None:
    run_cached(
        project,
        CacheSpec("audit", audit.VERSION, audit.AuditParams(), {}, {}),
        lambda: UnitOutput([], summary={"pose_disagrees": pose}),
        force=True,
    )


def test_pose_frames_are_left_out_unless_the_switch_keeps_them(tmp_path, isolated_config):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    assert leftout.pose_left_out(proj) == {}  # no audit yet
    fake_audit(proj, {"IMG_0003": 0.12, "IMG_0001": 0.04})
    assert leftout.pose_left_out(proj) == {
        "IMG_0001": "pose disagrees with solve",
        "IMG_0003": "pose disagrees with solve",
    }
    proj.meta.setdefault("params", {})["exports"] = {"include_pose_disagrees": True}
    proj.save_meta()
    assert leftout.pose_left_out(Project.open(proj.root)) == {}


def test_audit_lists_frames_whose_pose_disagrees():
    rows = [
        {"stem": "A", "pose_unreliable": False, "misfit": 0.12},
        {"stem": "B", "pose_unreliable": False, "misfit": 0.01},
        {"stem": "C", "pose_unreliable": True, "misfit": 0.5},  # no pose to judge
        {"stem": "D", "pose_unreliable": False},
    ]
    assert audit.pose_disagrees(rows, audit.AuditParams()) == {"A": 0.12}
