"""S10a: the per-frame cut in the Fix page canvas, behind the same rules as today's per-frame cut
window: the picker lock on the first shape, a preview in a staging copy, a snapshot before the
save, undo by hash; cancelling mid-edit leaves prompts/ and 20_masks/ byte-identical. Strokes are
vector paths in full-resolution pixels. Synthetic project (test_mask), offscreen."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image
from test_fix_page import _tree_hash
from test_frame_cut import _ready
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J
from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import picker_lock as L
from turntable2mesh.stages import mask

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def page(qtbot, mask_setup, tmp_path, monkeypatch):  # noqa: F811
    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    proj, _ = mask_setup
    _ready(proj)
    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    qtbot.waitUntil(lambda: win.masks_screen.view is not None, timeout=20000)
    win.edit_frame("A_mid", 5)
    yield proj, win, win.fix_page
    win.fix_page.shutdown()


def _draw_cut(qtbot, proj, fp, frac=0.5):
    """A box over the left part of frame 5's kept area, drawn with clicks (straight edges) and
    closed on the first point."""
    from PySide6.QtCore import QPointF, Qt

    cv = fp.canvas
    stem = f"IMG_{5:04d}"
    fin = np.asarray(Image.open(mask.ring_dir(proj, "A_mid") / "final" / f"{stem}.png")) > 127
    ys, xs = np.nonzero(fin)
    sx = cv.size_wh[0] / fin.shape[1]
    x0, x1 = xs.min() * sx, (xs.min() + (xs.max() - xs.min()) * frac) * sx
    y0, y1 = ys.min() * sx, ys.max() * sx
    cv.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)  # Shift+C
    assert cv.tool == "framecut" and fp.tool_buttons["framecut"].isChecked()
    vp = cv.viewport()
    pts = [QPointF(x0, y0), QPointF(x1, y0), QPointF(x1, y1), QPointF(x0, y1), QPointF(x0, y0)]
    for q in pts:
        v = cv.mapFromScene(q)
        qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=v)
        qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=v)
    return x0, y0, x1, y1


def test_cut_drawn_previewed_and_cancelled_leaves_no_trace(qtbot, page):
    from PySide6.QtCore import Qt

    proj, win, fp = page
    before = _tree_hash(proj.root, "prompts", "20_masks")
    _draw_cut(qtbot, proj, fp)
    cv = fp.canvas
    assert len(cv.shapes) == 1 and len(cv.shapes[0]) == 4  # closed on the first point
    # vector path in full-resolution scene pixels, drawn with a cosmetic pen (crisp at any zoom)
    assert cv.shape_items[0].pen().isCosmetic()
    # the first shape takes the ring's lock, as a per-frame cut window would
    rec = L.record_path(proj, "A_mid")
    assert rec.exists() and fp.session is not None and fp.session.lock == rec
    assert "picker is open on A_mid" in win.runner.start(proj.root, ["mask", str(proj.root)])
    assert "per-frame cut is open on A_mid" in L.refused(proj, "A_mid")
    # moving to another frame with an unsaved cut is refused
    fp.step(1)
    assert fp.index == 5 and "Frame 5 has unsaved edits" in fp.edit_status.text()
    # preview: staging copy only
    qtbot.keyClick(cv, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    pv = fp.session.preview
    assert pv.removed_px > 0 and not pv.refused and pv.staging.root.exists()
    assert fp.edit_status.text().startswith("Preview:")
    assert _tree_hash(proj.root, "prompts", "20_masks") == before
    # cancel mid-edit: back (Esc) discards the staging copy and keeps the shapes; then drop them
    qtbot.keyClick(cv, Qt.Key.Key_Escape)
    assert fp.session.preview is None and not pv.staging.root.exists() and len(cv.shapes) == 1
    fp.drop_edit()
    assert fp.session is None and not cv.shapes and not rec.exists()  # the ring released
    assert _tree_hash(proj.root, "prompts", "20_masks") == before  # byte-identical
    assert FC.load(proj, "A_mid") is None


def test_cut_written_with_a_snapshot_and_undone_by_hash(qtbot, page):
    from PySide6.QtCore import Qt

    from turntable2mesh.picker import correction as C
    from turntable2mesh.picker import saves

    proj, win, fp = page
    before = _tree_hash(proj.root, "prompts", "20_masks")
    _draw_cut(qtbot, proj, fp, frac=0.4)
    cv = fp.canvas
    qtbot.keyClick(cv, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    with qtbot.waitSignal(fp.saved, timeout=60000) as sig:
        qtbot.keyClick(cv, Qt.Key.Key_Y)
    assert sig.args[0] == "A_mid" and sig.args[1] == ["IMG_0005"]
    assert fp.session is None and not L.record_path(proj, "A_mid").exists()
    cuts = FC.load(proj, "A_mid")
    assert cuts is not None and [c.frame for c in cuts.cuts] == [5]
    snaps = saves.list_saves(proj)
    assert len(snaps) == 1 and snaps[0]["action"] == "frame_cut"
    text = fp.edit_status.text()
    assert text.startswith("Saved.") and "Undo save" in text  # the save id is in the log
    assert _tree_hash(proj.root, "prompts", "20_masks") != before
    assert "A_mid/5" in win.masks_screen.changed  # the Masks screen reloaded the ring
    C.undo_save(proj, snaps[0]["save_id"])
    assert _tree_hash(proj.root, "prompts", "20_masks") == before  # restored, verified by hash


def test_canvas_refuses_to_edit_while_a_picker_holds_the_ring(qtbot, page):
    proj, win, fp = page
    with L.hold(proj, "correct", "B"):  # a correction picker elsewhere: it holds every ring
        _draw_cut(qtbot, proj, fp)
        assert fp.session is None and not fp.canvas.shapes
        assert "Can't edit" in fp.edit_status.text() and "every ring" in fp.edit_status.text()


# --- the lasso: add / cut with SAM 2 re-propagation (correction mode) ----------------------


def _draw_lasso(qtbot, proj, fp, mods=None, box=(0.0, 0.5, 0.0, 1.0), frame=5, key=None):
    """A box over part of the frame's kept area (`box`: x and y fractions of its extent), drawn
    with the lasso (L, or `key`), closed on the first point; `mods` (Shift / Ctrl) held on every
    click makes it a cut. Returns the box in scene pixels."""
    from PySide6.QtCore import QPointF, Qt

    cv = fp.canvas
    stem = f"IMG_{frame:04d}"
    fin = np.asarray(Image.open(mask.ring_dir(proj, "A_mid") / "final" / f"{stem}.png")) > 127
    ys, xs = np.nonzero(fin)
    sx = cv.size_wh[0] / fin.shape[1]
    bx0, bx1, by0, by1 = box
    x0, x1 = [(xs.min() + (xs.max() - xs.min()) * f) * sx for f in (bx0, bx1)]
    y0, y1 = [(ys.min() + (ys.max() - ys.min()) * f) * sx for f in (by0, by1)]
    cv.setFocus()
    qtbot.keyClick(fp, key or Qt.Key.Key_L)
    assert cv.tool in ("lasso", "framecut")
    vp = cv.viewport()
    m = mods if mods is not None else Qt.KeyboardModifier.NoModifier
    for q in (QPointF(x0, y0), QPointF(x1, y0), QPointF(x1, y1), QPointF(x0, y1),
              QPointF(x0, y0)):  # fmt: skip
        v = cv.mapFromScene(q)
        qtbot.mousePress(vp, Qt.MouseButton.LeftButton, m, pos=v)
        qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, m, pos=v)
    return x0, y0, x1, y1


def test_lasso_cut_previewed_cancelled_then_written_and_undone(qtbot, page):
    from PySide6.QtCore import Qt

    from turntable2mesh.app.editing import LassoSession
    from turntable2mesh.core import prompts as P
    from turntable2mesh.picker import correction as C
    from turntable2mesh.picker import saves

    proj, win, fp = page
    before = _tree_hash(proj.root, "prompts", "20_masks")
    _draw_lasso(qtbot, proj, fp, Qt.KeyboardModifier.ShiftModifier)  # Shift held: a cut
    cv = fp.canvas
    assert cv.shape_kinds == ["cut"]
    assert isinstance(fp.session, LassoSession)
    assert "correction picker is open" in L.refused(proj, "A_mid")  # the ring's lock, mode correct
    assert "0 add, 1 cut" in fp.edit_status.text()
    # preview: the ring re-masked in a staging copy only
    qtbot.keyClick(cv, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    pv = fp.session.preview
    assert not pv.refused and pv.action == "save" and pv.frame == 5
    cor = [c for c in pv.prompts.corrections if c.frame == 5]
    assert len(cor) == 1 and len(cor[0].cut) == 1 and not cor[0].lasso
    assert fp.edit_status.text().startswith("Preview:")
    assert _tree_hash(proj.root, "prompts", "20_masks") == before
    qtbot.keyClick(cv, Qt.Key.Key_Escape)  # back: staging copy gone, shapes kept
    assert fp.session.preview is None and len(cv.shapes) == 1
    assert _tree_hash(proj.root, "prompts", "20_masks") == before
    # preview again and write: a snapshot first, then the prompts and masks
    qtbot.keyClick(cv, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    with qtbot.waitSignal(fp.saved, timeout=60000):
        qtbot.keyClick(cv, Qt.Key.Key_Y)
    assert fp.session is None and not L.record_path(proj, "A_mid").exists()
    rp = P.load(proj, "A_mid")
    assert [len(c.cut) for c in rp.corrections if c.frame == 5] == [1]
    snaps = saves.list_saves(proj)
    assert len(snaps) == 1 and snaps[0]["action"] == "save"
    C.undo_save(proj, snaps[0]["save_id"])
    assert _tree_hash(proj.root, "prompts", "20_masks") == before  # restored, verified by hash


def test_lasso_add_and_cut_in_one_edit_and_no_mixing_with_the_frame_cut(qtbot, page):
    from PySide6.QtCore import Qt

    proj, win, fp = page
    _draw_lasso(qtbot, proj, fp)  # plain: add
    _draw_lasso(qtbot, proj, fp, Qt.KeyboardModifier.ControlModifier, box=(0.6, 0.9, 0.0, 1.0))
    assert fp.canvas.shape_kinds == ["add", "cut"]
    shapes = fp.canvas.lasso_shapes()
    assert [cut for _, cut in shapes] == [False, True]
    new = fp.session.new_prompts(shapes, fp.canvas.size_wh)
    cor = next(c for c in new.corrections if c.frame == 5)
    assert len(cor.lasso) == 1 and len(cor.cut) == 1
    _draw_cut(qtbot, proj, fp)  # a per-frame cut shape now: refused, one edit at a time
    assert fp.canvas.shape_kinds == ["add", "cut"]
    assert "Save or discard first" in fp.edit_status.text()
    fp.drop_edit()
    assert not L.record_path(proj, "A_mid").exists()


def test_lasso_on_an_anchor_frame_is_an_anchor_edit(qtbot, page):
    from PySide6.QtCore import Qt

    from turntable2mesh.app.editing import AnchorSession

    proj, win, fp = page
    before = _tree_hash(proj.root, "prompts", "20_masks")
    fp.open_frame("A_mid", 6)  # an anchor of A_mid (_ready)
    qtbot.waitUntil(lambda: fp.index == 6, timeout=10000)
    _draw_lasso(qtbot, proj, fp, Qt.KeyboardModifier.ControlModifier, frame=6)  # Ctrl: a cut
    assert isinstance(fp.session, AnchorSession) and not fp.canvas.shapes  # moved into it
    assert len(fp.session.ed.anchors[1].cut) == 1
    assert "Anchor lasso (cut)" in fp.edit_status.text()
    fp.drop_edit()
    assert fp.session is None and _tree_hash(proj.root, "prompts", "20_masks") == before


def test_anchor_clicks_move_preview_write_and_undo(qtbot, page):
    from PySide6.QtCore import QPointF, Qt

    from turntable2mesh.app.editing import AnchorSession
    from turntable2mesh.core import prompts as P
    from turntable2mesh.picker import correction as C
    from turntable2mesh.picker import saves

    proj, win, fp = page
    before = _tree_hash(proj.root, "prompts", "20_masks")
    cv = fp.canvas
    fp.open_frame("A_mid", 6)
    qtbot.waitUntil(lambda: fp.index == 6, timeout=10000)
    cv.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)  # A: anchor clicks (owner, 2026-11-21; was W)
    assert cv.tool == "clicks"
    w, h = cv.size_wh
    v = cv.mapFromScene(QPointF(w * 0.5, h * 0.55))
    qtbot.mouseClick(cv.viewport(), Qt.MouseButton.LeftButton, pos=v)
    s = fp.session
    assert isinstance(s, AnchorSession) and len(s.ed.anchors[1].pos) == 2
    kinds = [it.data(0) for it in cv.marker_items if it.data(0)]
    assert kinds.count("pos") == 2  # the old click and the new one, drawn on the frame
    qtbot.mouseClick(cv.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier,
                     pos=v)  # fmt: skip
    assert len(s.ed.anchors[1].neg) == 1  # Ctrl+click: a remove click
    qtbot.mouseClick(cv.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
                     pos=v)  # fmt: skip
    assert len(s.ed.anchors[1].neg) == 2  # Shift+click too
    qtbot.keyClick(cv, Qt.Key.Key_U)
    assert len(s.ed.anchors[1].neg) == 1
    qtbot.keyClick(cv, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)  # move the anchor
    assert s.anchor_frames() == [0, 7] and fp.index == 7 and s.ed.anchors[1].empty
    assert (
        "Other anchor needs points (frame 7)" in fp.edit_status.text()
    )  # both anchors required before saving
    qtbot.keyClick(cv, Qt.Key.Key_U)  # undo the move: frame 6 with its clicks again
    assert s.anchor_frames() == [0, 6] and len(s.ed.anchors[1].neg) == 1
    fp.open_frame("A_mid", 6)
    qtbot.keyClick(cv, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: s.preview is not None and not fp.worker.busy, timeout=60000)
    assert not s.preview.refused and "frames change" in fp.edit_status.text()
    assert _tree_hash(proj.root, "prompts", "20_masks") == before
    with qtbot.waitSignal(fp.saved, timeout=60000):
        qtbot.keyClick(cv, Qt.Key.Key_Y)
    assert fp.session is None and len(P.load(proj, "A_mid").anchors[1].neg) == 1
    snaps = saves.list_saves(proj)
    assert len(snaps) == 1 and snaps[0]["action"] == "anchors"
    C.undo_save(proj, snaps[0]["save_id"])
    assert _tree_hash(proj.root, "prompts", "20_masks") == before


def test_full_resolution_overlay_above_the_mask_resolution(qtbot, tmp_path):
    from PySide6.QtGui import QImage

    from turntable2mesh.app import canvas as C

    full = np.zeros((800, 1000), np.uint8)
    full[200:600, 300:700] = 255  # kept, at full resolution
    fm = tmp_path / "f.jpg.png"
    Image.fromarray(full).save(fm)
    fg = np.zeros((80, 100), bool)
    fg[10:70, 20:80] = True  # the backdrop mask at mask resolution (10x smaller)
    img = C.full_overlay_image(fm, fg)
    assert img.format() == QImage.Format.Format_Indexed8 and (img.width(), img.height()) == (
        1000,
        800,
    )
    assert img.pixelIndex(500, 400) == 2 and img.pixelIndex(250, 400) == 1  # kept; SAM 2 removed
    assert img.pixelIndex(50, 50) == 0  # backdrop
    cv = C.EditCanvas()
    qtbot.addWidget(cv)
    cv.resize(500, 400)
    cv.show()
    low = C.overlay_image(fg.astype(float), np.zeros((80, 100)))
    cv.set_frame((10000, 8000), None, low)  # a big scene: the fit is 0.05
    cv.set_full_overlay(img, 1000)  # a 1000 px mask: they swap at 0.1
    cv.fit()  # a mask pixel = 0.5 screen px: the mask-resolution overlay
    assert cv.scale_ < 0.1 and cv.overlay_item.isVisible() and not cv.full_overlay_shown()
    cv.set_scale(0.5)  # a mask pixel = 5 screen px: the full-resolution one
    assert cv.full_overlay_shown() and not cv.overlay_item.isVisible()
    cv.show_overlay(False)
    assert not cv.full_overlay_shown() and not cv.overlay_item.isVisible()


# --- shape order, keys and the fixed hint line (owner's first edit session, 2026-11-21) ----


def _mask_point(proj, fx=0.5, fy=0.5, frame=5):
    """A point inside frame's kept area (fractions of its extent), on the mask's grid."""
    fin = np.asarray(Image.open(mask.ring_dir(proj, "A_mid") / "final" / f"IMG_{frame:04d}.png"))
    ys, xs = np.nonzero(fin > 127)
    return (int(xs.min() + (xs.max() - xs.min()) * fx), int(ys.min() + (ys.max() - ys.min()) * fy),
            (fin.shape[1], fin.shape[0]))  # fmt: skip


def _kept_in_overlay(cv, x, y) -> bool:
    c = cv.overlay_item.levels[0].pixelColor(x, y)
    return c.green() > 150 and c.red() < 100  # the overlay's green: kept


@pytest.mark.parametrize("order", ["add-then-cut", "cut-then-add"])
def test_lasso_overlap_the_later_shape_wins(qtbot, page, order):
    """An add over part of the frame and a cut overlapping it: where they overlap, the later
    shape wins in what is drawn, in the overlay and in the prompts sent to SAM 2."""
    from PySide6.QtCore import Qt

    from turntable2mesh.app import shape_order as S
    from turntable2mesh.core import prompts as P

    proj, win, fp = page
    cv = fp.canvas
    a = dict(box=(0.0, 0.6, 0.2, 0.8))
    c = dict(mods=Qt.KeyboardModifier.ShiftModifier, box=(0.4, 1.0, 0.2, 0.8))
    for kw in (a, c) if order == "add-then-cut" else (c, a):
        _draw_lasso(qtbot, proj, fp, **kw)
    assert cv.shape_kinds == (["add", "cut"] if order == "add-then-cut" else ["cut", "add"])
    x, y, msize = _mask_point(proj, 0.5, 0.5)  # inside both shapes
    want = "cut" if order == "add-then-cut" else "add"
    # drawn: the resolved shapes, one region per kind, never stacked
    res = cv.resolved()
    scene = {k: S.fill(S.scale(v, cv.size_wh, msize), msize) for k, v in res.items()}
    assert scene[want][y, x] and not scene["add" if want == "cut" else "cut"][y, x]
    assert not (scene["add"] & scene["cut"]).any()
    assert {it.data(0) for it in cv.shape_items} == {"add", "cut"}
    # the overlay shows the result: kept where the add won, removed where the cut won
    assert _kept_in_overlay(cv, x, y) == (want == "add")
    # what goes to SAM 2: the frame's correction, resolved the same way
    new = fp.session.new_prompts(cv.lasso_shapes(), cv.size_wh)
    cor = next(cr for cr in new.corrections if cr.frame == 5)
    add = S.fill([P.to_px(p, msize) for p in cor.lasso], msize)
    cut = S.fill([P.to_px(p, msize) for p in cor.cut], msize)
    assert (add[y, x], cut[y, x]) == ((False, True) if want == "cut" else (True, False))
    # undo the later shape: the earlier one shows whole again
    qtbot.keyClick(cv, Qt.Key.Key_U)
    first = "add" if order == "add-then-cut" else "cut"
    assert list(cv.resolved()) and cv.resolved()[first] and not cv.resolved()[want]
    assert _kept_in_overlay(cv, x, y) == (first == "add")
    fp.drop_edit()
    assert not L.record_path(proj, "A_mid").exists()


@pytest.mark.parametrize("order", ["cut-then-keep", "keep-then-cut"])
def test_frame_cut_keep_shapes_the_later_wins(qtbot, page, order):
    """The per-frame cut: Shift or Ctrl held makes a keep shape, which takes back the part of an
    earlier cut it covers; a cut drawn after a keep covers it."""
    from PySide6.QtCore import Qt

    from turntable2mesh.app import shape_order as S

    proj, win, fp = page
    cv = fp.canvas
    cut = dict(box=(0.0, 0.6, 0.2, 0.8), key=Qt.Key.Key_C)
    keep = dict(box=(0.4, 1.0, 0.2, 0.8), key=Qt.Key.Key_C,
                mods=Qt.KeyboardModifier.ControlModifier)  # fmt: skip
    for kw in (cut, keep) if order == "cut-then-keep" else (keep, cut):
        cv.setFocus()
        qtbot.keyClick(fp, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)
        kw = dict(kw)
        kw.pop("key")
        _draw_lasso(qtbot, proj, fp, key=Qt.Key.Key_Shift, **kw)
    assert cv.tool == "framecut"
    assert sorted(cv.shape_kinds) == ["framecut", "keep"]
    x, y, msize = _mask_point(proj, 0.5, 0.5)
    polys = fp.session.cut_polys(cv.shape_list(), cv.size_wh)  # full-resolution pixels
    from turntable2mesh.picker import frame_cut as FCut

    full = FCut.full_size(proj, "IMG_0005")  # the frame of reference of per-frame cuts
    area = FC.rasterize(polys, full, (msize[1], msize[0]))
    assert area[y, x] == (order == "keep-then-cut")
    xl, yl, _ = _mask_point(proj, 0.1, 0.5)
    assert area[yl, xl]  # the cut outside the keep stays
    assert _kept_in_overlay(cv, x, y) == (order == "cut-then-keep")
    assert not _kept_in_overlay(cv, xl, yl)
    assert {it.data(0) for it in cv.shape_items} <= set(S.FRAME_CUT)
    fp.drop_edit()


def test_keys_l_lasso_a_anchor_clicks_shift_or_ctrl_cuts(qtbot, page):
    """Owner's keys (2026-11-21): L lasso (adds; Shift or Ctrl held while drawing cuts, the
    outline red at once), A anchor clicks; no C / W tool keys; Shift+C is the per-frame cut, but
    not while a lasso shape is open (Shift is held for a cut then)."""
    from PySide6.QtCore import QPointF, Qt

    from turntable2mesh.app.canvas import HINTS, SHAPE_COLOURS

    proj, win, fp = page
    cv = fp.canvas
    cv.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    assert cv.tool == "clicks" and fp.tool_buttons["clicks"].isChecked()
    qtbot.keyClick(fp, Qt.Key.Key_L)
    assert cv.tool == "lasso" and fp.hint.text() == HINTS["lasso"]
    for k in (Qt.Key.Key_C, Qt.Key.Key_W):
        qtbot.keyClick(fp, k)
        assert cv.tool == "lasso"  # not tool keys any more
    vp = cv.viewport()
    w, h = cv.size_wh
    for q in (QPointF(w * 0.3, h * 0.3), QPointF(w * 0.5, h * 0.3)):
        v = cv.mapFromScene(q)
        qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=v)
        qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=v)
    assert cv.draw_kind() == "add"
    assert cv.open_item.pen().color().name() == SHAPE_COLOURS["add"]
    qtbot.keyPress(cv, Qt.Key.Key_Shift)  # held mid-shape: the shape becomes a cut, shown at once
    assert cv.draw_kind() == "cut" and cv.open_item.pen().color().name() == SHAPE_COLOURS["cut"]
    assert fp.hint.text() == HINTS["lasso-mod"]
    qtbot.keyClick(fp, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)
    assert cv.tool == "lasso" and cv.open_pts  # Shift+C ignored while drawing
    qtbot.keyRelease(cv, Qt.Key.Key_Shift)
    assert cv.draw_kind() == "cut"  # held at any time while drawing: stays a cut
    v = cv.mapFromScene(QPointF(w * 0.4, h * 0.5))
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=v)
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=v)
    qtbot.keyClick(cv, Qt.Key.Key_Return)
    assert cv.shape_kinds == ["cut"] and cv.draw_kind() == "add"  # the next shape adds again
    fp.drop_edit()
    qtbot.keyClick(fp, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)
    assert cv.tool == "framecut"


def test_hint_and_edit_lines_never_move_the_page(qtbot, page):
    """The hint line and the edit status are two lines high whatever they say: hovering the rail
    or drawing changes no widget's place; longer text ends in "…" with the full text as the
    tooltip."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    from turntable2mesh.app.widgets import ELLIPSIS

    proj, win, fp = page
    QApplication.processEvents()
    geo = lambda: [w.geometry() for w in (fp.canvas, fp.hint, fp.edit_bar, fp.strip)]  # noqa: E731
    before, hint_h = geo(), fp.hint.height()
    assert fp.edit_bar.isVisible()  # always there, so a first shape doesn't push the canvas
    for b in fp.tool_buttons.values():
        QApplication.sendEvent(b, QEvent(QEvent.Type.Enter))
        QApplication.processEvents()
        assert fp.hint.text() == b.property("hint") and geo() == before
        QApplication.sendEvent(b, QEvent(QEvent.Type.Leave))
    long = "a very long hint " * 60
    fp.hint.setText(long)
    QApplication.processEvents()
    assert fp.hint.height() == hint_h and geo() == before
    assert fp.hint.shown().endswith(ELLIPSIS) and fp.hint.toolTip() == long
    assert fp.hint.shown().count("\n") == 1  # two lines
    _draw_lasso(qtbot, proj, fp)
    QApplication.processEvents()
    assert geo() == before and fp.edit_status.height() == fp.edit_status.sizeHint().height()
    fp.drop_edit()


def test_a_refused_lasso_saves_on_this_frame_only(qtbot, page, monkeypatch):
    """A lasso save refused for far frames offers "This frame" (short line, details in the
    tooltip); it previews the edit as a frame-only fix and Save writes it, every other frame's
    mask byte-identical."""
    from PySide6.QtCore import Qt

    from turntable2mesh.core import prompts as P
    from turntable2mesh.picker import correction as C

    orig = C.compare

    def far_moves(before, after, frame, win, dropped, review_px=C.REVIEW_PX):
        rows = orig(before, after, frame, win, dropped, review_px)
        if win:  # an ordinary save: pretend frame 0 moves by 99 px
            rows[0] |= {"in_window": False, "changed_px": 99, "review": True, "cause": "x"}
        return rows

    monkeypatch.setattr(C, "compare", far_moves)
    proj, win, fp = page
    final = mask.ring_dir(proj, "A_mid") / "final"
    before = {p.name: p.read_bytes() for p in final.iterdir()}
    _draw_lasso(qtbot, proj, fp, Qt.KeyboardModifier.ShiftModifier)
    qtbot.mouseClick(fp.write_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    assert fp.session.preview.refused
    assert fp.edit_status.text() == "Far frames would change. Try This frame."
    assert "f0 99 px" in fp.edit_status.toolTip()
    assert (
        fp.only_btn.isVisible() and fp.only_btn.isEnabled() and fp.only_btn.text() == "This frame"
    )
    assert not fp.write_btn.isEnabled()
    qtbot.mouseClick(fp.only_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    pv = fp.session.preview
    assert pv.only and not pv.refused and not fp.only_btn.isVisible()
    assert fp.edit_status.text().startswith("This frame: ") and fp.write_btn.isEnabled()
    with qtbot.waitSignal(fp.saved, timeout=60000):
        qtbot.mouseClick(fp.write_btn, Qt.MouseButton.LeftButton)
    after = {p.name: p.read_bytes() for p in final.iterdir()}
    assert [n for n in before if before[n] != after[n]] == ["IMG_0005.png"]
    fixes = [c for c in P.load(proj, "A_mid").corrections if c.frame == 5]
    assert [(c.only_frame, len(c.cut)) for c in fixes] == [(True, 1)]
