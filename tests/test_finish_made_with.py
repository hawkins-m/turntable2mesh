"""A finished asset made with other settings than a run would use now is not "Up to date"
(release check 2026-12-15: made with Frames set to a list, then Frames back on All, the button
greyed out as "Up to date" while the asset on disk was still the list's)."""

from __future__ import annotations

import json
import os

import pytest

from turntable2mesh.core.outputs import finish_differs

LIST = ["DSC0001", "DSC0003"]


def _made(root, frames=None, sharpening=None, watertight=False, normal=True, level=1, faces=None):
    fin = root / "60_exports" / "finish" / "nearest"
    fin.mkdir(parents=True, exist_ok=True)
    s = {
        "working_mesh": {"faces": 99000, **({"watertight": {"filled": 3}} if watertight else {})},
        "frames": ({"file": "frames.txt", "count": len(frames), "of": 4, "frames": frames}
                   if frames else {"count": 4, "chosen": "every frame of the mesh's scene"}),
        "sharpening": ({"sharpness_weight": sharpening, "set": True} if sharpening is not None
                       else {"sharpness_weight": None, "set": False}),
        "texture": {"level": level},
        **({"normal": {"space": "tangent"}} if normal else {}),
    }  # fmt: skip
    (fin / "summary.json").write_text(json.dumps(s))
    if faces is not None:
        (root / "manifests").mkdir(exist_ok=True)
        (root / "manifests" / "finish_mesh.nearest.json").write_text(
            json.dumps({"params": {"target_faces": faces}}))  # fmt: skip
    return fin


def _list(root, names=LIST):
    f = root / "frames.txt"
    f.write_text("# by hand\n" + "\n".join(n + ".jpg" for n in names) + "\n")
    return f


DEFAULTS = {"texture_frames": "", "sharpness_weight": -1.0, "watertight": False,
            "normal_map": True, "texture_level": -1, "target_faces": 100000}  # fmt: skip


def test_frames_back_on_all_after_a_list_differs(tmp_path):
    _made(tmp_path, frames=LIST)
    assert finish_differs(tmp_path, "nearest", DEFAULTS) == ["texture_frames"]
    f = _list(tmp_path)
    assert finish_differs(tmp_path, "nearest", DEFAULTS | {"texture_frames": str(f)}) == []
    other = _list(tmp_path, ["DSC0002"])
    assert finish_differs(tmp_path, "nearest", DEFAULTS | {"texture_frames": str(other)}) == [
        "texture_frames"
    ]


def test_every_frame_matches_all_and_not_a_list(tmp_path):
    _made(tmp_path)
    assert finish_differs(tmp_path, "nearest", DEFAULTS) == []
    f = _list(tmp_path)
    assert finish_differs(tmp_path, "nearest", DEFAULTS | {"texture_frames": str(f)}) == [
        "texture_frames"
    ]
    gone = DEFAULTS | {"texture_frames": str(tmp_path / "gone.txt")}
    assert finish_differs(tmp_path, "nearest", gone) == ["texture_frames"]


def test_the_other_settings_that_change_the_asset(tmp_path):
    _made(tmp_path, sharpening=0.0, watertight=True, normal=False, level=1, faces=50000)
    assert finish_differs(tmp_path, "nearest", DEFAULTS) == [
        "sharpness_weight", "watertight", "normal_map", "target_faces"]  # fmt: skip
    same = DEFAULTS | {"sharpness_weight": 0.0, "watertight": True, "normal_map": False,
                       "target_faces": 50000}  # fmt: skip
    assert finish_differs(tmp_path, "nearest", same) == []
    assert finish_differs(tmp_path, "nearest", same | {"texture_level": 1}) == []  # level 1 made
    assert finish_differs(tmp_path, "nearest", same | {"texture_level": 0}) == ["texture_level"]


def test_no_finished_asset_differs_from_nothing(tmp_path):
    assert finish_differs(tmp_path, "nearest", DEFAULTS) == []


pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_finish_controls import _choose, _pick, _screen  # noqa: E402
from test_masks_screen import project  # noqa: E402,F401 - the synthetic project fixture


def test_frames_back_on_all_is_not_up_to_date(qtbot, project, monkeypatch):  # noqa: F811
    """The window: made from a list; Frames on the list reads Up to date (every unit current),
    Frames back on All does not, and the step list reads Process as next."""
    from turntable2mesh.app import jobs
    from turntable2mesh.app import steps as ST

    monkeypatch.setattr(jobs, "up_to_date", lambda states, targets: True)  # every unit current
    _made(project.root, frames=LIST)
    f = _list(project.root)
    win, ps, b = _screen(qtbot, project, monkeypatch)
    ps.phase = type("P", (), {"has_list": True, "next": None, "unfixed": []})()
    ps.ran_sets = {}  # a window opened after the asset was made
    _pick(monkeypatch, f)
    _choose(b.frames, "List file…")
    ps.ran_sets = ps.sets()  # made here with the list
    win.step_states = ST._with_process(ST.ProcessFacts(
        base={n: ST.StepState(ST.DONE) for n in ST.NAMES[:5]}, confirmed=True, no_anchors=False,
        has_list=True, need=0, busy_or_stale=False, made=frozenset({"colmap", "mesh", "finish"})),
        ps.targets(), ps.edits_pending())  # fmt: skip
    win._retick_steps()
    assert ps.made_differently() == [] and not ps.edits_pending()
    assert win.step_states["Process"].state == ST.DONE
    _choose(b.frames, "All")
    assert ps.command_line() == ["run", "--targets", "colmap,finish"]  # no --set
    ps.refresh()
    assert ps.made_differently() == ["texture_frames"]
    assert ps.start_btn.text() == "Make outputs" and ps.start_btn.isEnabled()
    assert win.step_states["Process"].state == ST.NEXT
    # the same after the window is opened again (nothing remembered from this session)
    ps.ran_sets = {}
    win._retick_steps()
    assert ps.start_btn.isEnabled() and win.step_states["Process"].state == ST.NEXT
