"""The Fix page as Layout 1 (owner, 2026-12-11): Blender's image editor. One canvas with the
ring's frame strip along the bottom, the tools on the left, folding property panels on the right,
Tab / Shift+Tab for the next and previous flagged frame, B flipping the canvas between before and
after, and the status bar saying what the mouse and keys do. Synthetic project; offscreen."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from PIL import Image
from test_masks_screen import project as masks_project  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def win(qtbot, masks_project, tmp_path, monkeypatch):  # noqa: F811
    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    fl = masks_project.reports_dir / "flags" / "flags.json"
    d = json.loads(fl.read_text())
    d["frames"].append({"ring": "A_high", "frame": 2, "stem": "F003", "zoom": False,
                        "A": {"a3": {"points": 9}, "untrusted": True}})  # fmt: skip
    fl.write_text(json.dumps(d))
    _, w = build(masks_project.root, use_user_theme=False)
    qtbot.addWidget(w)
    w.resize(1920, 1080)
    w.show()
    qtbot.waitUntil(lambda: w.masks_screen.view is not None, timeout=20000)
    yield w
    w.fix_page.shutdown()


def _open(qtbot, win, ring, frame):
    fp = win.fix_page
    win.edit_frame(ring, frame)
    qtbot.waitUntil(lambda: fp.ring == ring and fp.index == frame, timeout=10000)
    return fp


def test_layout_one_regions_and_strip_along_the_bottom(qtbot, win):
    fp = _open(qtbot, win, "A_high", 0)
    top = lambda w: w.mapTo(fp, w.rect().topLeft()).y()  # noqa: E731
    left = lambda w: w.mapTo(fp, w.rect().topLeft()).x()  # noqa: E731
    assert top(fp.header) < top(fp.canvas) < top(fp.strip)  # header, canvas, strip below
    assert left(fp.rail) < left(fp.canvas) < left(fp.sections["edit"])  # tools, canvas, panels
    assert fp.strip.isVisible() and fp.strip.count() == 4
    assert fp.canvas.width() > 0.6 * fp.width()  # one big canvas
    assert set(fp.sections) == {"frame", "edit", "suggestion", "overlay"}
    for s in fp.sections.values():  # every panel folds
        s.set_open(False)
        assert not s.frame.isVisible()
        s.set_open(True)


def test_tab_and_shift_tab_walk_the_flagged_frames(qtbot, win):
    from PySide6.QtCore import Qt

    fp = _open(qtbot, win, "A_high", 0)
    assert fp.flag_order() == [("A_high", 1), ("A_high", 2)]  # needs a human; C is only noted
    assert fp.flag_label.text() == "2 flagged"
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Tab)
    assert (fp.ring, fp.index) == ("A_high", 1) and fp.flag_label.text() == "Flag 1 of 2"
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Tab)
    assert fp.index == 2 and fp.flag_label.text() == "Flag 2 of 2"
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Tab)  # wraps round
    assert fp.index == 1
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    assert fp.index == 2
    fp.write_btn.setFocus()  # Tab from elsewhere on the page walks the flags too, not the focus
    qtbot.keyClick(fp.write_btn, Qt.Key.Key_Tab)
    assert fp.index == 1 and fp.canvas.hasFocus()
    qtbot.mouseClick(fp.next_flag_btn, Qt.MouseButton.LeftButton)  # the header's arrows
    assert fp.index == 2


def test_flag_reason_shown_for_the_frame_on(qtbot, win):
    fp = _open(qtbot, win, "A_high", 1)
    assert "\N{BLACK FLAG}" in fp.info_reason.text() and fp.info_reason.toolTip()
    assert "\N{BLACK FLAG}" in fp.frame_label.text()
    fp = _open(qtbot, win, "A_high", 0)
    assert fp.info_reason.text() == "Not flagged" and "\N{BLACK FLAG}" not in fp.frame_label.text()
    assert fp.info_where.text() == "A_high · frame 1 of 4"


def _px(item, fx=0.5, fy=0.5):
    img = item.levels[0]
    return img.pixelColor(int(img.width() * fx), int(img.height() * fy)).getRgb()


def test_b_flips_between_before_and_after(qtbot, win, masks_project):  # noqa: F811
    from PySide6.QtCore import Qt

    fp = _open(qtbot, win, "A_high", 0)
    cv = fp.canvas
    before_px = _px(cv.overlay_item)
    # the saved mask changes (as a save would); the frame opens again: "after" is the new mask
    f = masks_project.masks_dir / "A_high" / "final" / "F001.png"
    Image.fromarray(np.zeros((120, 180), np.uint8)).save(f)
    _open(qtbot, win, "A_high", 1)
    fp = _open(qtbot, win, "A_high", 0)
    assert _px(cv.overlay_item) != before_px
    assert cv.overlay_item.isVisible() and not cv.before_item.isVisible()
    qtbot.keyClick(cv, Qt.Key.Key_B)
    assert fp.before_btn.isChecked() and cv.before_on
    assert cv.before_item.isVisible() and not cv.overlay_item.isVisible()
    assert _px(cv.before_item) == before_px  # as it was when first opened
    qtbot.keyClick(cv, Qt.Key.Key_B)
    assert not cv.before_on and cv.overlay_item.isVisible()
    qtbot.keyClick(cv, Qt.Key.Key_B)
    assert fp.before_btn.isChecked()
    cv.clicked.emit(10.0, 10.0, True)  # an edit flips back to after: edits go to the current mask
    assert not fp.before_btn.isChecked()
    fp.drop_edit()


def test_status_bar_and_tooltips_show_the_keys(qtbot, win):
    fp = _open(qtbot, win, "A_high", 0)
    win.show_hints()
    shown = win.hint_bar.texts()
    for want in ("Tab next flag", "Shift Tab previous flag", "B before / after"):
        assert want in shown
    fp.choose_tool("clicks")
    assert "keep point" in " ".join(win.hint_bar.texts())
    assert "<code>Tab</code>" in fp.next_flag_btn.toolTip()
    assert "<code>Shift Tab</code>" in fp.prev_flag_btn.toolTip()
    assert "<code>B</code>" in fp.before_btn.toolTip()
    assert "<code>Y</code>" in fp.write_btn.toolTip()
    assert "<code>N</code>" in fp.next_btn.toolTip()
    keys = {"hand": "H", "zoom": "Z", "lasso": "L", "clicks": "A", "framecut": "Shift+C"}
    for tid, b in fp.tool_buttons.items():
        assert f"<code>{keys[tid]}</code>" in b.toolTip()


def test_every_tool_of_the_old_page_is_still_reachable(qtbot, win):
    from PySide6.QtCore import Qt

    fp = _open(qtbot, win, "A_high", 0)
    edit = fp.sections["edit"]
    for b in (fp.write_btn, fp.preview_btn, fp.back_btn, fp.drop_btn, fp.undo_btn,
              fp.clear_anchor_btn):  # fmt: skip
        assert edit.isAncestorOf(b) and b.isVisibleTo(fp)
    for b in (fp.use_btn, fp.keep_btn):  # accept / reject an autofix suggestion
        assert fp.sections["suggestion"].isAncestorOf(b)
    for tool in ("lasso", "clicks", "framecut"):  # lasso (its clicks draw pen edges), cut
        assert fp.tool_buttons[tool].isVisibleTo(fp)
    qtbot.keyClick(fp.canvas, Qt.Key.Key_L)
    assert fp.canvas.tool == "lasso"
    qtbot.keyClick(fp.canvas, Qt.Key.Key_C, Qt.KeyboardModifier.ShiftModifier)
    assert fp.canvas.tool == "framecut"
    qtbot.keyClick(fp.canvas, Qt.Key.Key_A)
    assert fp.canvas.tool == "clicks"


def test_panels_remember_folding_and_regions_their_sizes(qtbot):
    from PySide6.QtWidgets import QLabel, QSplitter

    from turntable2mesh.app.panels import Section, keep_sizes, recall

    s = Section("Overlay", QLabel("x"), key="t.overlay")
    qtbot.addWidget(s)
    s.set_open(False)
    s2 = Section("Overlay", QLabel("x"), key="t.overlay")
    qtbot.addWidget(s2)
    assert not s2.is_open()
    sp = QSplitter()
    qtbot.addWidget(sp)
    sp.addWidget(QLabel("a"))
    sp.addWidget(QLabel("b"))
    sp.resize(400, 100)
    sp.show()
    keep_sizes(sp, "t.split")
    sp.splitterMoved.emit(120, 1)
    assert recall("split.t.split") == sp.sizes()


def test_many_rings_leave_the_window_1280_wide(qtbot, win):
    """First-run (2026-12-13): one mark per ring in one line held a 15-ring project's window over
    1280 px. The marks wrap; the window can be 1280 wide with 40 of them."""
    fp = _open(qtbot, win, "A_high", 0)
    marks = " ".join(f'<a href="R{i}">\N{WHITE CIRCLE}</a>' for i in range(40))
    fp.ring_ticks.setText(marks)
    win.resize(1280, 800)
    qtbot.wait(50)
    assert win.minimumSizeHint().width() <= 1280
    assert win.width() == 1280
