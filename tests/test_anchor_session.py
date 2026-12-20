"""S10a: anchor edits in the canvas (`editing.AnchorSession`): SAM 2 clicks, the pre-filled-click
confirm, both anchors required, moving the second anchor, and the anchor picker's save path
(staging preview, snapshot, undo by hash). Synthetic project (test_mask), no Qt."""

from __future__ import annotations

import pytest
from test_fix_page import _tree_hash
from test_frame_cut import _ready
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app.editing import AnchorSession
from turntable2mesh.core import picker_lock as L
from turntable2mesh.core import prompts as P
from turntable2mesh.picker import correction as C
from turntable2mesh.picker import saves
from turntable2mesh.picker.editor import Editor

SIZE = (480, 320)


@pytest.fixture
def ready(mask_setup):  # noqa: F811
    proj, _ = mask_setup
    _ready(proj)  # anchors on frames 0 and 6, masks made once
    return proj


def test_rules_move_undo_and_both_anchors(ready):
    proj = ready
    s = AnchorSession(proj.root, "A_mid")
    assert s.open() is None and s.lock is not None and s.lock.exists()
    assert "picker" in (L.refused(proj, "A_mid") or "")  # the ring is held
    assert s.anchor_frames() == [0, 6]
    with pytest.raises(ValueError, match="isn't an anchor"):
        s.click(3, 10, 10, True, SIZE)
    with pytest.raises(ValueError, match="First anchor stays"):
        s.move(0, 1)
    assert s.move(6, 1) == 7  # Alt+Right: the second anchor moves, and is cleared
    assert s.anchor_frames() == [0, 7] and s.ed.anchors[1].empty
    assert "Other anchor needs points (frame 7)" in s.save_refusal()  # both anchors required
    with pytest.raises(ValueError, match="Other anchor needs points"):
        s.stage()
    s.undo()  # back to frame 6 with its click
    assert s.anchor_frames() == [0, 6] and s.save_refusal() is None
    lock = s.lock
    s.close()
    assert not lock.exists()


def test_click_previewed_cancelled_then_written_and_undone(ready):
    proj = ready
    before = _tree_hash(proj.root, "prompts", "20_masks")
    s = AnchorSession(proj.root, "A_mid", remask=C.default_remask(1))
    assert s.open() is None
    s.click(6, 200, 150, True, SIZE)
    assert [k for *_, k in s.markers(6, SIZE)] == ["pos", "pos"]
    pv = s.stage()
    assert pv.action == "anchors" and not pv.refused and pv.anchor_frames == [6]
    assert _tree_hash(proj.root, "prompts", "20_masks") == before  # staging only
    s.discard()
    assert _tree_hash(proj.root, "prompts", "20_masks") == before
    s.stage()
    sid = s.write()
    assert len(P.load(proj, "A_mid").anchors[1].pos) == 2
    assert [x["save_id"] for x in saves.list_saves(proj)] == [sid]
    s.close()
    C.undo_save(proj, sid)
    assert _tree_hash(proj.root, "prompts", "20_masks") == before  # restored, verified by hash


def test_prefilled_clicks_must_be_confirmed(ready):
    proj = ready
    s = AnchorSession(proj.root, "A_mid")
    tmpl = P.load(proj, "A_mid").model_copy(update={"ring": "other"})
    s.ed = Editor.for_ring("A_mid", 12, "video", None, tmpl)  # a ring pre-filled from another
    assert s.ed.unconfirmed == 2
    assert {k for *_, k in s.markers(0, SIZE)} == {"pre-pos"}  # drawn hollow
    assert "V confirms" in s.save_refusal()
    with pytest.raises(ValueError, match="V confirms"):
        s.stage()
    assert s.confirm() == 2 and s.save_refusal() is None
    assert {k for *_, k in s.markers(0, SIZE)} == {"pos"}


def test_open_refused_while_a_picker_holds_the_ring(ready):
    proj = ready
    with L.hold(proj, "correct", None):
        s = AnchorSession(proj.root, "A_mid")
        assert "picker" in (s.open() or "")


@pytest.mark.parametrize("order", ["add-then-cut", "cut-then-add"])
def test_anchor_lassos_the_later_shape_wins(ready, order):
    """Lassos on an anchor frame resolve with the anchor's lassos so far (owner, 2026-11-21):
    where they overlap the later one wins; each lasso is one undo step."""
    from turntable2mesh.app import shape_order as S
    from turntable2mesh.app.editing import mask_size

    proj = ready
    s = AnchorSession(proj.root, "A_mid")
    assert s.open() is None
    w, h = SIZE
    add = ([(0.1 * w, 0.2 * h), (0.6 * w, 0.2 * h), (0.6 * w, 0.8 * h), (0.1 * w, 0.8 * h)], False)
    cut = ([(0.4 * w, 0.2 * h), (0.9 * w, 0.2 * h), (0.9 * w, 0.8 * h), (0.4 * w, 0.8 * h)], True)
    for pts, c in (add, cut) if order == "add-then-cut" else (cut, add):
        s.lasso(6, pts, SIZE, cut=c)
    a = s.ed.anchors[1]
    msize = mask_size(proj.root, "A_mid", 6)
    fa = S.fill([P.to_px(p, msize) for p in a.lasso], msize)
    fc = S.fill([P.to_px(p, msize) for p in a.cut], msize)
    x, y = int(0.5 * msize[0]), int(0.5 * msize[1])  # in both shapes
    assert (fa[y, x], fc[y, x]) == ((False, True) if order == "add-then-cut" else (True, False))
    assert not (fa & fc).any()
    s.undo()  # the later lasso goes: the earlier one is whole again
    a = s.ed.anchors[1]
    first_cut = order == "cut-then-add"
    assert bool(a.cut) == first_cut and bool(a.lasso) == (not first_cut)
    s.close()


def test_clear_an_anchor_and_undo(ready):
    s = AnchorSession(ready.root, "A_mid")
    assert s.open() is None
    s.clear(6)
    assert s.ed.anchors[1].empty and "(frame 6)" in s.save_refusal()
    s.undo()
    assert not s.ed.anchors[1].empty and s.save_refusal() is None
    with pytest.raises(ValueError, match="isn't an anchor"):
        s.clear(3)
    s.close()


def test_correction_clicks_on_a_frame_that_is_not_an_anchor(ready):
    from turntable2mesh.app.editing import LassoSession

    proj = ready
    before = _tree_hash(proj.root, "prompts", "20_masks")
    s = LassoSession(proj.root, "A_mid", 3, remask=C.default_remask(1))
    assert s.take_lock() is None
    s.add_click(240, 160, True, SIZE)
    s.add_click(20, 20, False, SIZE)
    assert [k for *_, k in s.markers(SIZE)] == ["pos", "neg"]
    assert s.undo_click() and len(s.clicks) == 1
    pv = s.stage([], SIZE)
    assert not pv.refused
    assert _tree_hash(proj.root, "prompts", "20_masks") == before  # staging only
    sid = s.write()
    corr = [c for c in P.load(proj, "A_mid").corrections if c.frame == 3]
    assert corr and corr[0].pos == [(0.5, 0.5)] and corr[0].source == "user"
    assert corr[0].stem == "IMG_0003"
    s.close()
    C.undo_save(proj, sid)
    assert _tree_hash(proj.root, "prompts", "20_masks") == before


def test_autofix_suggestion_used_or_turned_down(ready, monkeypatch):
    from turntable2mesh.app.editing import CandidateSession

    proj = ready
    s = CandidateSession(proj.root, "A_mid", 3, remask=C.default_remask(1))
    seen = []
    monkeypatch.setattr(C, "stage_edit", lambda project, ring, frame, remask, decision=None, **k:
                        seen.append((ring, frame, decision)) or saves.Preview(
                            ring, frame, "accept" if decision else "reject", P.load(project, ring),
                            None))  # fmt: skip
    with pytest.raises(ValueError, match="lock"):
        s.stage(True)
    assert s.take_lock() is None
    assert "picker" in (L.refused(proj, "A_mid") or "")
    s.stage(True)
    s.stage(False)
    assert seen == [("A_mid", 3, True), ("A_mid", 3, False)] and s.accept is False
    s.close()
    assert L.refused(proj, "A_mid") is None


def test_fix_page_clicks_clear_and_suggestions(qtbot, ready, monkeypatch, tmp_path):
    """On the Fix page: A on a frame that isn't an anchor places correction points; Delete on an
    anchor clears it; a frame with a pending autofix suggestion shows the side by side, and its
    buttons start a preview of the decision."""
    pytest.importorskip("pytestqt")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt

    from turntable2mesh.app.editing import AnchorSession, CandidateSession, LassoSession
    from turntable2mesh.app.main import build

    proj = ready
    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.edit_frame("A_mid", 3)
    fp = win.fix_page
    assert not fp.review_box.isVisible() and not fp.clear_anchor_btn.isEnabled()
    fp._anchor_click(100, 100, True)  # frame 3 isn't an anchor: a correction point
    assert isinstance(fp.session, LassoSession) and len(fp.session.clicks) == 1
    assert "1 keep, 0 remove points" in fp.edit_status.text()
    assert fp.preview_btn.isEnabled()
    fp._page_key("undo")
    assert fp.session.clicks == []
    fp.drop_edit()
    assert fp.session is None
    win.edit_frame("A_mid", 6)
    assert fp.clear_anchor_btn.isEnabled()
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Delete)
    assert isinstance(fp.session, AnchorSession) and fp.session.ed.anchors[1].empty
    assert "cleared" in fp.edit_status.text()
    fp.drop_edit()
    # a pending suggestion on frame 3
    cand = tmp_path / "cand.png"
    from PIL import Image

    Image.new("L", (480, 320), 255).save(cand)
    monkeypatch.setattr(CandidateSession, "candidate_mask", lambda self: cand)
    started = []
    monkeypatch.setattr(fp, "_busy", lambda task, fn, text: started.append((task, text)))
    win.edit_frame("A_mid", 3)
    assert fp.review_box.isVisibleTo(fp) and not fp.review_now.pixmap().isNull()
    assert "Autofix suggests another mask" in fp.review_text.text()
    fp.use_btn.click()
    assert isinstance(fp.session, CandidateSession) and started[0][0] == "preview"
    assert "Previewing suggestion" in started[0][1]
    fp.drop_edit()


def test_prompt_opens_the_editor_at_ring_and_frame(qtbot, ready, monkeypatch):
    """prompt / --correct / --frame-cut open the app's Fix page (the old windows are retired)."""
    pytest.importorskip("pytestqt")
    from typer.testing import CliRunner

    from turntable2mesh.app import main as M
    from turntable2mesh.cli import app

    seen = []
    real = M.build

    def build(root, **kw):
        qapp, win = real(root, use_user_theme=False)
        qtbot.addWidget(win)
        monkeypatch.setattr(qapp, "exec", lambda: seen.append(  # restored after the test
            (win.fix_page.ring, win.fix_page.index, win.fix_page.canvas.tool)) or 0)  # fmt: skip
        return qapp, win

    monkeypatch.setattr(M, "build", build)
    run = CliRunner().invoke
    assert run(app, ["prompt", str(ready.root), "--ring", "A_mid", "--correct", "--frame", "3"]
               ).exit_code == 0  # fmt: skip
    assert run(app, ["prompt", str(ready.root), "--ring", "A_mid", "--frame-cut", "--frame", "5"]
               ).exit_code == 0  # fmt: skip
    r = run(app, ["prompt", str(ready.root), "--frame-cut"])
    assert r.exit_code != 0 and "--frame-cut needs --ring" in r.output
    assert seen == [("A_mid", 3, "clicks"), ("A_mid", 5, "framecut")]


def test_canvas_saves_write_photo_keyed_files(ready):
    from turntable2mesh.app.editing import LassoSession

    raw = P.prompts_path(ready, "A_mid")
    s = LassoSession(ready.root, "A_mid", 3, remask=C.default_remask(1))
    assert s.take_lock() is None
    s.add_click(240, 160, True, SIZE)
    s.stage([], SIZE)
    s.write()
    s.close()
    assert P.stored_format(raw) == 2
    import json

    stored = json.loads(raw.read_text())
    assert all(e["stem"] for e in stored["anchors"] + stored["corrections"])


def test_a_fresh_ring_previews_then_writes_its_first_prompts_by_photo(mask_setup):  # noqa: F811
    """A ring with no prompts file (a fresh project): the anchor frames are the defaults, S gives
    a first preview that writes nothing, Y writes the prompts in the photo-keyed format; both
    anchors can be saved one at a time while the ring has no masks."""
    from turntable2mesh.app.editing import FirstPreview, LassoSession, ring_anchor_frames
    from turntable2mesh.stages.group import load_grouping

    proj, _ = mask_setup
    assert P.load(proj, "A_mid") is None
    ring = next(r for r in load_grouping(proj).rings if r.id == "A_mid")
    want = P.default_anchor_frames(len(ring.frames), ring.mode)
    assert ring_anchor_frames(proj.root, "A_mid") == want == [0, len(ring.frames) // 2]
    assert LassoSession(proj.root, "A_mid", 0).is_anchor()  # frame 0 is an anchor, not a correction
    s = AnchorSession(proj.root, "A_mid")
    assert s.open() is None and s.anchor_frames() == want
    assert "No points yet" in s.save_refusal()
    s.click(0, 240, 160, True, SIZE)
    s.click(0, 20, 300, False, SIZE)
    assert s.live_prompt(0, (960, 640))["pos"] == [[480.0, 320.0]]
    assert s.live_prompt(want[1], SIZE) is None
    # a ring not masked yet is saved one anchor at a time (fix-page-flow, 2026-12-11); Process
    # still waits for the other anchor
    assert s.save_refusal() is None
    assert isinstance(s.stage(), FirstPreview)
    assert s.write() == "first"
    assert [a.empty for a in P.load(proj, "A_mid").anchors] == [False, True]
    assert P.missing(proj, ["A_mid"]) == ["A_mid"]
    s.click(want[1], 250, 150, True, SIZE)
    pv = s.stage()
    assert isinstance(pv, FirstPreview) and not pv.refused
    assert P.load(proj, "A_mid").anchors[1].empty  # S writes nothing
    s.discard()
    assert s.preview is None and P.load(proj, "A_mid").anchors[1].empty
    s.stage()
    assert s.write() == "first"
    rp = P.load(proj, "A_mid")
    assert [a.frame for a in rp.anchors] == want and rp.anchors[0].neg
    raw = P.prompts_path(proj, "A_mid").read_text()
    assert '"version": 2' in raw and f'"stem": "{ring.frames[0]}"' in raw  # keyed by photo
    s.close()
    assert L.refused(proj, "A_mid") is None


def test_keep_point_warning_on_the_turntable_or_the_backdrop():
    import numpy as np

    from turntable2mesh.app.anchor_live import keep_point_warning

    fg = np.ones((100, 200), np.float32)
    fg[:, :20] = 0.0  # backdrop on the left
    tt = np.zeros((50, 100), bool)
    tt[40:, :] = True  # turntable along the bottom (another resolution)
    size = (2000, 1000)
    assert keep_point_warning(1000, 300, size, fg, tt) is None
    assert "on turntable" in keep_point_warning(1000, 900, size, fg, tt)
    assert "Shift-click" in keep_point_warning(100, 300, size, fg, tt)  # the backdrop
    assert keep_point_warning(1000, 900, size, fg, None) is None  # no turntable known
