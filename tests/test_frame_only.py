"""Frame-only fixes (the Fix page's "This frame"): a refused lasso save saved on its own frame.

The prompts file and digest stay byte for byte as before when no correction is frame-only;
SAM 2 gives the fixed frame the result with the fix and every other frame the result without it;
the preview refuses any change to another frame and drops no automatic correction."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from test_autofix import project as project  # noqa: F401 (fixture)
from test_correction import CUT, FakeRemask, H, N, W, _setup, stems

from turntable2mesh.core import prompts as P
from turntable2mesh.ml.sam2 import lasso_mask
from turntable2mesh.picker import correction as C
from turntable2mesh.stages import mask


def _rp(only: bool = False) -> P.RingPrompts:
    return P.RingPrompts(
        ring="R",
        anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)], stem="IMG_0000")],
        corrections=[
            P.Correction(
                frame=3,
                cut=[[(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]],
                stem="IMG_0003",
                only_frame=only,
            )
        ],  # fmt: skip
    )


def test_prompts_without_a_frame_only_fix_read_as_before():
    rp = _rp()
    text = rp.model_dump_json(indent=1)
    assert "only_frame" not in text
    no_stem = {"__all__": {"stem"}}
    d = rp.model_dump(mode="json", exclude={"detached": True, "anchors": no_stem,
                                            "corrections": no_stem})  # fmt: skip
    assert "only_frame" not in json.dumps(d)
    assert P.RingPrompts.model_validate_json(text) == rp


def test_a_frame_only_fix_round_trips_and_changes_the_digest():
    rp = _rp(only=True)
    back = P.RingPrompts.model_validate_json(rp.model_dump_json())
    assert back.corrections[0].only_frame
    assert rp.digest != _rp().digest  # the ring re-masks when a fix becomes frame-only


def test_sam2_frame_only_changes_its_own_frame_only():
    from test_sam2_propagate import CLICK3, LASSO5, _run

    _, plain = _run([CLICK3])
    v, out = _run([CLICK3, LASSO5 | {"only": True}])
    for k in range(len(out)):
        if k != 5:
            assert np.array_equal(out[k], plain[k]), k
    assert out[5][5, 55] > 0.5 and plain[5][5, 55] < 0.5  # the lasso, on its frame only
    assert v.masks_in[5][30, 40]  # built on the frame's mask with the other corrections


def test_sam2_frame_only_with_no_other_correction():
    from test_sam2_propagate import LASSO5, _run

    _, plain = _run([])
    _, out = _run([LASSO5 | {"only": True}])
    assert all(np.array_equal(out[k], plain[k]) for k in range(len(out)) if k != 5)
    assert out[5][5, 55] > 0.5


class OnlyRemask(FakeRemask):
    """FakeRemask, with frame-only cuts applied to their own frame only (and `spill` px of
    them leaking onto frame 0, to test the guard)."""

    def __init__(self, spill: int = 0):
        super().__init__()
        self.spill = spill

    def __call__(self, project, ring: str) -> None:
        rp = P.load(project, ring)
        only = [c for c in rp.corrections if c.only_frame]
        P.save(project, rp.model_copy(update={"corrections": [c for c in rp.corrections
                                                             if not c.only_frame]}))  # fmt: skip
        super().__call__(project, ring)
        P.save(project, rp)
        rd = mask.ring_dir(project, ring) / "final"
        names = stems()
        for c in only:
            p = rd / f"{names[c.frame]}.png"
            m = np.asarray(Image.open(p)) > 127
            m &= ~lasso_mask((H, W), [P.to_px(pl, (W, H)) for pl in c.cut])
            Image.fromarray(m.astype(np.uint8) * 255).save(p)
        if only and self.spill:
            p = rd / f"{names[0]}.png"
            m = np.asarray(Image.open(p)) > 127
            m[44:45, : self.spill] = True
            Image.fromarray(m.astype(np.uint8) * 255).save(p)


def _only_cut(project, frame: int) -> P.RingPrompts:
    rp = P.load(project, "R")
    fix = P.Correction(frame=frame, cut=[CUT], source="user", only_frame=True)
    return rp.model_copy(update={"corrections": [*rp.corrections, fix]})


def test_a_frame_only_save_changes_its_frame_and_drops_nothing(project):
    _setup(project, auto=(6,))
    remask = OnlyRemask()
    before = C.load_finals(project, "R")
    pv = C.stage_edit(project, "R", 5, remask, new=_only_cut(project, 5), only=True)
    assert not pv.refused and pv.only and pv.dropped == []
    assert [c.frame for c in pv.prompts.corrections if c.source.startswith("auto:")] == [6]
    res = C.commit_edit(project, pv)
    after = C.load_finals(project, "R")
    changed = [k for k in range(N) if not np.array_equal(before[k], after[k])]
    assert changed == [5] and res.review == []
    assert any(c.only_frame for c in P.load(project, "R").corrections)


def test_a_frame_only_save_is_refused_if_any_other_frame_changes(project):
    _setup(project)
    pv = C.stage_edit(project, "R", 5, OnlyRemask(spill=1), new=_only_cut(project, 5), only=True)
    assert pv.refused and pv.review == [0]
    with pytest.raises(ValueError):
        C.commit_edit(project, pv)
    C.discard_staging(project, pv)


def test_the_editor_leaves_a_frame_only_fix_alone(project):
    _setup(project)
    rp = _only_cut(project, 5)
    ed = C.CorrectionEditor.from_prompts(rp, N)
    ed.goto(5)
    assert ed.saved() is None and [c.only_frame for c in ed.others()] == [True]
    ed.add_click(10, 10, True, (W, H))
    out = ed.to_prompts(rp)
    assert sorted(c.only_frame for c in out.corrections if c.frame == 5) == [False, True]
