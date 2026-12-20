"""Picker correction mode (decision 2026-11-09): save, propagation window, undo, candidates.

Synthetic 12-frame ring from test_autofix (window +/-2). The fake re-mask makes each final
mask from the prompts file: a base box; PART restored around every automatic or accepted
correction (within the window); a user cut removed around its frame (within the window).
`leak` adds a few pixels to a frame outside every window, standing in for SAM 2 propagation.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from test_autofix import PART, H, N, W, stems
from test_autofix import project as project  # noqa: F401 (fixture)

from turntable2mesh.core import prompts as P
from turntable2mesh.ml.sam2 import lasso_mask, ring_distance
from turntable2mesh.picker import correction as C
from turntable2mesh.stages import autofix, mask

DROPPED = {7, 8, 9}  # frames whose mask misses PART without a correction nearby
CUT = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.4), (0.0, 0.4)]  # upper-left: over the base box


class FakeRemask:
    def __init__(self, leak: dict[int, int] | None = None):
        self.calls = 0
        self.leak = leak or {}

    def __call__(self, project, ring: str) -> None:
        self.calls += 1
        rp = P.load(project, ring)
        rd = mask.ring_dir(project, ring) / "final"
        rd.mkdir(parents=True, exist_ok=True)
        user = [c for c in rp.corrections if c.source == "user"]
        restore = [c for c in rp.corrections if c.source != "user"]
        for k, s in enumerate(stems()):
            m = np.zeros((H, W), bool)
            m[8:40, 10:50] = True
            if k in DROPPED and not any(ring_distance(k, c.frame, N) <= 2 for c in restore):
                m[PART[1] : PART[3], PART[0] : PART[2]] = False
            for c in user:
                if ring_distance(k, c.frame, N) <= 2 and c.cut:
                    m &= ~lasso_mask((H, W), [P.to_px(p, (W, H)) for p in c.cut])
            if user and k in self.leak:
                m[44:46, : self.leak[k]] = True
            Image.fromarray(m.astype(np.uint8) * 255).save(rd / f"{s}.png")


def _setup(project, auto=(), candidate=False, clicks_item=False, leak=None) -> FakeRemask:
    rp = P.load(project, "R")
    rp.corrections = [P.Correction(frame=k, pos=[(0.7, 0.3)], source="auto:1") for k in auto]
    P.save(project, rp)
    review = []
    if candidate:
        cdir = autofix.candidates_dir(project) / "R"
        cdir.mkdir(parents=True, exist_ok=True)
        Image.new("L", (W, H), 255).save(cdir / "IMG_0005.png")
        review.append(
            {
                "ring": "R",
                "frame": 5,
                "stem": "IMG_0005",
                "kind": C.CANDIDATE_KIND,
                "candidate": project.rel(cdir / "IMG_0005.png"),
                "rim_gain_px": 900,
                "corrections": [
                    {"frame": 8, "pos": [[0.6, 0.6]], "source": "auto:1", "note": "x"},
                ],
            }
        )
    if clicks_item:
        review.append(
            {"ring": "R", "frame": 4, "kind": C.CLICKS_KIND, "clicks_not_placed": [[1, 1]]}
        )
    d = autofix.report_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    (d / "autofix.json").write_text(json.dumps({"review": review}))
    remask = FakeRemask(leak)
    remask(project, "R")
    remask.calls = 0
    return remask


def _cut_on(project, frame: int) -> P.RingPrompts:
    rp = P.load(project, "R")
    ed = C.CorrectionEditor.from_prompts(rp, N)
    ed.goto(frame)
    ed.add_lasso([(x * W, y * H) for x, y in CUT], (W, H), cut=True)
    return ed.to_prompts(rp)


def test_unchanged_save_does_not_remask(project):
    remask = _setup(project)
    res = C.apply_edit(project, "R", 5, remask, new=P.load(project, "R"))
    assert remask.calls == 0 and not any(r["changed_px"] for r in res.rows)


def _nothing_written(project, before_prompts):
    assert P.load(project, "R").digest == before_prompts
    assert C.load_edits(project)["log"] == []
    root = project.root / "70_corrections"
    assert not root.exists() or not any(root.iterdir())  # no snapshot, staging cleaned up


def test_save_is_refused_when_frames_outside_the_window_change(project):
    """Until windowed re-propagation, a save that changes a frame
    outside the window by more than 50 px (ML size) is refused, listing the frames; nothing is
    written. Below the threshold the change is shown and logged, not reviewed."""
    remask = _setup(project, auto=(10,), leak={0: 40, 1: 3})  # px wide, 2 rows: 80 and 6 px
    d0 = P.load(project, "R").digest
    finals = [p.read_bytes() for p in sorted((mask.ring_dir(project, "R") / "final").glob("*"))]
    with pytest.raises(ValueError, match=r"f0 80 px"):
        C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    _nothing_written(project, d0)
    assert finals == [
        p.read_bytes() for p in sorted((mask.ring_dir(project, "R") / "final").glob("*"))
    ]
    remask.leak = {1: 3}  # 6 px outside: allowed, logged
    res = C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    assert res.outside_changed == [1] and res.review == []
    assert not [r for r in autofix.review_items(project) if r["kind"] == C.OUTSIDE]


def test_save_that_drops_a_correction_reaching_outside_the_window_is_refused(project):
    remask = _setup(project, auto=(7,))  # dropping auto at 7 loses PART on 8 and 9 again
    d0 = P.load(project, "R").digest
    with pytest.raises(ValueError, match=r"f8 100 px, f9 100 px"):
        C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    _nothing_written(project, d0)


def test_editor_undo_goto_and_anchor_guard():
    rp = P.RingPrompts(
        ring="R",
        anchors=[
            P.FramePrompt(frame=0, pos=[(0.5, 0.5)]),
            P.FramePrompt(frame=6, pos=[(0.5, 0.5)]),
        ],
        corrections=[
            P.Correction(frame=3, pos=[(0.1, 0.1)], source="user"),
            P.Correction(frame=3, pos=[(0.2, 0.2)], source="auto:1"),
        ],
    )
    ed = C.CorrectionEditor.from_prompts(rp, N)
    assert ed.frame == 1 and not ed.dirty  # first non-anchor frame
    ed.goto(3)
    assert ed.work.pos == [(0.1, 0.1)]  # builds on the frame's stored user correction
    assert [c.source for c in ed.others()] == ["auto:1"]
    ed.add_click(32, 24, False, (W, H))
    ed.add_lasso([(0, 0), (10, 0), (10, 10)], (W, H), cut=True)
    ed.add_lasso([(0, 0), (10, 0)], (W, H))  # too few points: ignored
    assert len(ed.work.neg) == 1 and len(ed.work.cut) == 1 and ed.dirty
    with pytest.raises(ValueError, match="unsaved"):
        ed.goto(4)
    assert ed.undo() and ed.work.cut == []
    assert ed.undo() and ed.work.neg == [] and not ed.dirty
    assert not ed.undo()
    ed.goto(15)  # wraps around the ring
    assert ed.frame == 3
    ed.goto(6)
    with pytest.raises(ValueError, match="anchor"):
        ed.add_click(1, 1, True, (W, H))
    ed.goto(3)
    ed.add_click(5, 5, True, (W, H))
    new = ed.to_prompts(rp)
    assert new.anchors == rp.anchors
    user = [c for c in new.corrections if c.source == "user"]
    assert [len(c.pos) for c in user] == [2]
    assert [c.source for c in new.corrections if c.frame == 3].count("auto:1") == 1
    # undoing everything on a frame that had no user correction leaves none behind
    ed2 = C.CorrectionEditor.from_prompts(rp, N)
    ed2.goto(4)
    ed2.add_click(5, 5, True, (W, H))
    ed2.undo()
    assert [c.frame for c in ed2.to_prompts(rp).corrections if c.source == "user"] == [3]


def test_candidate_is_decided_before_a_correction(project):
    remask = _setup(project, candidate=True)
    assert C.pending_candidate(project, "R", 5)["rim_gain_px"] == 900
    with pytest.raises(ValueError, match="pending candidate"):
        C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    assert remask.calls == 0 and not P.load(project, "R").corrections
    res = C.apply_edit(project, "R", 5, remask, decision=True)  # accept: restores auto on 8
    assert res.action == "accept" and remask.calls == 1
    assert [(c.frame, c.source) for c in P.load(project, "R").corrections] == [
        (8, "accepted:auto:1")
    ]
    assert sorted(r["frame"] for r in res.rows if r["changed_px"]) == [7, 8, 9]  # PART back
    assert C.pending_candidate(project, "R", 5) is None
    # now the cut can be saved; the accepted correction on 8 is the owner's: never dropped
    C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    srcs = sorted((c.frame, c.source) for c in P.load(project, "R").corrections)
    assert srcs == [(5, "user"), (8, "accepted:auto:1")]


def test_rejected_candidate_keeps_the_mask(project):
    remask = _setup(project, candidate=True)
    res = C.apply_edit(project, "R", 5, remask, decision=False)
    assert res.action == "reject" and remask.calls == 0
    assert not any(r["changed_px"] for r in res.rows)
    assert C.pending_candidate(project, "R", 5) is None


def test_correction_answers_clicks_not_placed(project):
    remask = _setup(project, clicks_item=True)
    C.apply_edit(project, "R", 4, remask, new=_cut_on(project, 4))
    [it] = [r for r in autofix.review_items(project) if r["kind"] == C.CLICKS_KIND]
    assert it["status"] == "corrected"


def test_preview_applies_lasso_and_cut_to_the_frame():
    final = np.zeros((H, W), bool)
    final[10:30, 10:30] = True
    fg = np.ones((H, W), np.float32)
    fg[:, 50:] = 0  # backdrop: a lasso adds only inside it
    work = P.Correction(
        frame=1,
        lasso=[[(40 / W, 10 / H), (63 / W, 10 / H), (63 / W, 20 / H), (40 / W, 20 / H)]],
        cut=[[(0.0, 0.0), (20 / W, 0.0), (20 / W, 20 / H), (0.0, 20 / H)]],
    )
    out = C.preview_final(final, fg, work)
    assert out[15, 45] and not out[15, 55]  # lasso added inside the backdrop only
    assert not out[15, 15] and out[25, 25]  # cut removed


class _Ev:
    def __init__(self, button=None, x=0.0, y=0.0, inaxes=None, key=None, mods=()):
        self.button, self.x, self.y, self.key = button, x, y, key
        self.xdata, self.ydata, self.inaxes, self.modifiers = x, y, inaxes, frozenset(mods)


def _key(pk, key):
    pk._quiet_until = 0
    pk._on_key(_Ev(key=key))


def _right_drag(pk, poly):
    """A right-button drag: press, move far, release, then the cut selector's callback."""
    x0, y0 = poly[0]
    pk._on_press(_Ev(3, x0, y0, pk.ax))
    pk._on_motion(_Ev(None, x0 + 30, y0 + 30, pk.ax))
    pk._on_release(_Ev(3, x0 + 30, y0 + 30, pk.ax))
    pk._on_lasso(poly, cut=True, right=True)


# --- explicit lasso modes ---------------------------------------------------------

ADD = [(0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8)]


def _drag(pk, frac_poly, mods=()):
    """A left-button lasso stroke: press (with `mods`), then the left selector's callback."""
    poly = [(x * W, y * H) for x, y in frac_poly]
    pk._on_press(_Ev(1, *poly[0], pk.ax, mods=mods))
    pk._on_lasso(poly)


def test_save_writes_a_user_correction_and_changes_only_the_window(project):
    remask = _setup(project)
    anchors = P.load(project, "R").anchors
    res = C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    rp = P.load(project, "R")
    assert rp.anchors == anchors  # anchors and their prompts untouched
    [c] = rp.corrections
    assert (c.frame, c.source, len(c.cut)) == (5, "user", 1)
    assert remask.calls == 1
    changed = [r["frame"] for r in res.rows if r["changed_px"]]
    assert changed == [3, 4, 5, 6, 7]  # the +/-2 window, and nothing else
    assert all(r["lost_px"] > 0 and r["gained_px"] == 0 for r in res.rows if r["changed_px"])
    assert res.outside_changed == [] and res.review == []
    assert res.sheet is not None and res.sheet.exists()
    log = C.load_edits(project)["log"]
    assert [(e["frame"], e["action"]) for e in log] == [(5, "save")]
    assert sorted(map(int, log[0]["window_changed"])) == [3, 4, 5, 6, 7]
