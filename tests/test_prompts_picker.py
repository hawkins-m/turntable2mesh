"""Prompts files and the picker's editing logic (no window, no GPU)."""

from __future__ import annotations

import pytest

from turntable2mesh.core import prompts as P
from turntable2mesh.core.project import Project
from turntable2mesh.picker.editor import Editor


@pytest.fixture
def project(tmp_path, isolated_config):
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def test_round_trip_validation_and_missing(project):
    rp = P.RingPrompts(
        ring="A_low",
        anchors=[
            P.FramePrompt(frame=0, pos=[(0.5, 0.4)], neg=[(0.5, 0.9)]),
            P.FramePrompt(frame=14, lasso=[[(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]]),
        ],
    )
    P.save(project, rp)
    back = P.load(project, "A_low")
    assert back == rp and back.usable
    with pytest.raises(ValueError, match="fraction"):
        P.FramePrompt(frame=0, pos=[(800, 400)])  # pixels instead of fractions
    P.save(project, P.RingPrompts(ring="B_low", anchors=[P.FramePrompt(frame=0)]))  # no clicks
    assert P.missing(project, ["A_low", "B_low", "C_low"]) == ["B_low", "C_low"]
    assert P.default_anchor_frames(28) == [0, 14] and P.default_anchor_frames(1, "image") == [0]
    assert P.to_px([(0.5, 0.25)], (1600, 1068)) == [[800.0, 267.0]]
    assert P.to_frac([(800, 267)], (1600, 1068)) == [(0.5, 0.25)]


def test_editor_clicks_lasso_undo_move():
    ed = Editor.for_ring("A_low", 28, "video", None)
    assert [a.frame for a in ed.anchors] == [0, 14] and not ed.dirty
    ed.add_click(0, 800, 534, True, (1600, 1068))
    ed.add_click(0, 800, 1000, False, (1600, 1068))
    ed.add_lasso(1, [(0, 0), (160, 0), (160, 106.8)], (1600, 1068))
    ed.add_lasso(1, [(0, 0), (1, 1)], (1600, 1068))  # too short: ignored
    assert ed.anchors[0].pos == [(0.5, 0.5)] and ed.anchors[0].neg == [(0.5, 0.93633)]
    assert ed.anchors[1].lasso == [[(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)]]
    assert ed.undo() == 1 and ed.anchors[1].lasso == []
    ed.move_anchor(1, +1)
    assert ed.anchors[1].frame == 15
    ed.move_anchor(1, -16)  # wraps around the ring, never onto frame 0
    assert ed.anchors[1].frame == 27
    ed.move_anchor(0, 5)
    assert ed.anchors[0].frame == 0
    ed.clear(0)
    assert ed.anchors[0].empty
    rp = ed.to_prompts()
    assert rp.ring == "A_low" and not rp.usable


def test_editor_prefills_from_same_side_template():
    tpl = P.RingPrompts(
        ring="B_high",
        anchors=[
            P.FramePrompt(frame=0, pos=[(0.4, 0.4)], neg=[(0.5, 0.9)]),
        ],
    )
    ed = Editor.for_ring("B_mid", 28, "video", None, template=tpl)
    assert ed.prefilled_from == "B_high" and ed.dirty
    assert [a.pos for a in ed.anchors] == [[(0.4, 0.4)], [(0.4, 0.4)]]
    assert [a.frame for a in ed.anchors] == [0, 14]
    own = P.RingPrompts(ring="B_mid", anchors=[P.FramePrompt(frame=0, pos=[(0.1, 0.1)])])
    ed2 = Editor.for_ring("B_mid", 28, "video", own, template=tpl)
    assert ed2.prefilled_from == "" and ed2.anchors[0].pos == [(0.1, 0.1)]


def test_template_rings_cross_a_height_split_but_not_a_flip():
    from turntable2mesh.picker.editor import template_rings
    from turntable2mesh.stages.group import Ring

    rings = [
        Ring(id="A_high", side="A", frames=["a"]),
        Ring(id="B_high", side="B", frames=["b"]),  # flipped: no `continues`
        Ring(id="C_mid", side="C", frames=["c"], continues="B_high"),
        Ring(id="D_low", side="D", frames=["d"], continues="C_mid"),
        Ring(id="E_low", side="E", frames=["e"], continues="gone"),  # renamed by hand
    ]
    assert template_rings(rings, 1) == []
    assert template_rings(rings, 2) == ["B_high"]
    assert template_rings(rings, 3) == ["C_mid", "B_high"]  # falls back along the chain
    assert template_rings(rings, 4) == []
    same = [
        Ring(id="A", side="A", frames=["a"]),
        Ring(id="B", side="A", frames=["b"], continues="A"),
    ]
    assert template_rings(same, 1) == ["A"]  # listed once


def test_cut_round_trip_and_old_files(project):
    rp = P.RingPrompts(
        ring="A_low",
        anchors=[
            P.FramePrompt(frame=0, pos=[(0.5, 0.4)], cut=[[(0.4, 0.5), (0.45, 0.5), (0.45, 0.55)]])
        ],
    )
    P.save(project, rp)
    back = P.load(project, "A_low")
    assert back == rp and back.anchors[0].mask_prompt and back.usable
    # a cut alone marks nothing as object: the anchor is still empty
    assert P.FramePrompt(frame=0, cut=[[(0, 0), (1, 0), (1, 1)]]).empty
    # files written before cuts existed load unchanged (no `cut` key)
    old = '{"version": 1, "ring": "B_low", "anchors": [{"frame": 0, "pos": [[0.5, 0.5]]}]}'
    P.prompts_path(project, "B_low").write_text(old)
    b = P.load(project, "B_low")
    assert b.anchors[0].cut == [] and not b.anchors[0].mask_prompt


def test_editor_cut_lasso_and_undo():
    ed = Editor.for_ring("A_low", 28, "video", None)
    ed.add_lasso(0, [(0, 0), (160, 0), (160, 106.8)], (1600, 1068), cut=True)
    ed.add_lasso(0, [(0, 0), (1, 1)], (1600, 1068), cut=True)  # too short: ignored
    assert ed.anchors[0].cut == [[(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)]]
    assert ed.anchors[0].lasso == [] and ed.dirty
    assert ed.undo() == 0 and ed.anchors[0].cut == []


class _Ev:
    def __init__(self, button, x, y, inaxes=None, key=None):
        self.button, self.x, self.y, self.key = button, x, y, key
        self.xdata, self.ydata, self.inaxes, self.modifiers = x, y, inaxes, frozenset()


def test_prefilled_clicks_stay_unconfirmed_until_confirmed_or_replaced():
    tpl = P.RingPrompts(
        ring="B_high", anchors=[P.FramePrompt(frame=0, pos=[(0.4, 0.4)], neg=[(0.5, 0.9)])]
    )
    ed = Editor.for_ring("B_mid", 28, "video", None, template=tpl)
    assert ed.unconfirmed == 4 and ed.pre == {0: (1, 1), 1: (1, 1)}
    ed.add_click(0, 10, 10, True, (100, 100))  # the owner's own click: not a pre-fill
    pre_p, pre_n, own_p, own_n = ed.split_clicks(0)
    assert (pre_p, pre_n, own_p, own_n) == ([(0.4, 0.4)], [(0.5, 0.9)], [(0.1, 0.1)], [])
    ed.clear(1)  # deleting an anchor's clicks deals with its pre-fills
    assert ed.unconfirmed == 2 and 1 not in ed.pre
    ed.undo()  # ...and undoing that brings them back unconfirmed
    assert ed.unconfirmed == 4
    ed.move_anchor(1, 1)  # moving the anchor to another frame clears it too
    assert ed.pre == {0: (1, 1)}
    assert ed.confirm_prefilled() == 2 and ed.unconfirmed == 0
    ed.undo()  # undo the move: those clicks were never confirmed
    assert ed.pre == {1: (1, 1)}
    ed.confirm_prefilled()
    ed.undo()  # undo the owner's click: the confirmation sticks
    assert ed.unconfirmed == 0 and ed.anchors[0].pos == [(0.4, 0.4)]


def test_prefilled_clicks_are_drawn_hollow_own_clicks_filled():
    import numpy as np

    from turntable2mesh.qa import overlay

    rgb = np.full((200, 320, 3), 128, np.uint8)
    fg = np.ones((200, 320), np.float32)
    im = np.asarray(overlay.overlay(rgb, fg, None, pos=[(60, 100)], pre_pos=[(200, 100)]))
    assert tuple(im[100, 60]) == (0, 255, 255)  # own click: a filled cyan dot
    assert tuple(im[100, 200]) == (0, 0, 0)  # pre-filled: black centre...
    ring = im[100, 200 - 6 : 200 - 3]  # ...inside a cyan ring, not a filled dot
    assert (ring == (0, 255, 255)).all(axis=1).any()
    assert not (im[90:111, 190:211] == (0, 255, 255)).all(axis=2).all()
