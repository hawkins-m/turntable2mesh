"""The Fix page's edit canvas (cursor-anchored zoom, panning, the tool rail, the overlay) and the
Masks screen's way into it. (The old picker windows and their jobs were retired 2026-11-22.)
Synthetic projects in tmp_path; offscreen; no GPU."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_mask import setup as mask_setup  # noqa: F401 (fixture)
from test_masks_screen import _snapshot
from test_masks_screen import project as masks_project  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture
def jobs_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    monkeypatch.setenv("PYTHONPATH", SRC)
    return tmp_path / "jobs"


def _tree_hash(root: Path, *parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        for p in sorted((root / part).rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(root)).encode())
                h.update(p.read_bytes())
    return h.hexdigest()


# --- picker jobs: logic ----------------------------------------------------------------------


def _with_fullres(proj):
    d = proj.root / "60_exports" / "fullres" / "images"
    d.mkdir(parents=True)
    a = np.zeros((960, 1440, 3), np.uint8)
    a[::2, ::2] = 255  # a fine checkerboard: crisp vs smoothed is visible
    for i in range(1, 5):
        Image.fromarray(a).save(d / f"F{i:03d}.jpg", quality=95)


def test_masks_button_opens_fix(qtbot, masks_project, jobs_tmp):  # noqa: F811
    from turntable2mesh.app.main import build

    _, win = build(masks_project.root, use_user_theme=False)
    qtbot.addWidget(win)
    ms = win.masks_screen
    assert [b.text() for b in ms.action_buttons] == ["Fix frame"]  # the old tools are gone
    assert ms.edit_btn.objectName() == "primary"
    ms.grid.itemDoubleClicked.emit(ms.frame_items()[2])
    assert win.steps.currentItem().text() == "Fix"
    fp = win.fix_page
    assert fp.ring == "A_high" and fp.index == 2 and fp.ring_label.text() == "A_high"
    assert fp.strip.count() == 4 and fp.strip.currentRow() == 2


def test_fix_canvas_zoom_pan_rail_and_overlay_write_nothing(qtbot, masks_project, jobs_tmp):  # noqa: F811
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtWidgets import QApplication

    from turntable2mesh.app import canvas as C
    from turntable2mesh.app.main import build

    _with_fullres(masks_project)
    before = _snapshot(masks_project.root)
    _, win = build(masks_project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    win.edit_frame("A_high", 1)
    fp, cv = win.fix_page, win.fix_page.canvas
    qtbot.waitUntil(lambda: fp.full_s is not None, timeout=20000)
    assert cv.size_wh == (1440, 960) and cv.image_item is not None and cv.proxy_item is None
    assert len(cv.image_item.levels) == 3  # 1440, 720, 360
    assert "1440 × 960" in fp.source_label.text()
    # fit, then the wheel zooms in small steps anchored at the cursor
    cv.fit()
    fit = cv.scale_
    assert fit == pytest.approx(cv.fit_scale())
    at = QPointF(cv.viewport().width() * 0.3, cv.viewport().height() * 0.6)
    under = cv.mapToScene(at.toPoint())
    cv.zoom_by(C.NOTCH, at)
    assert cv.scale_ / fit == pytest.approx(2 ** (1 / 5), rel=1e-6)  # a small step
    after = cv.mapToScene(at.toPoint())
    assert abs(after.x() - under.x()) * cv.scale_ < 1.5  # the point stayed under the cursor
    assert abs(after.y() - under.y()) * cv.scale_ < 1.5
    for _ in range(60):
        cv.zoom_by(C.NOTCH, at)
    assert cv.scale_ == C.MAX_SCALE >= 8.0  # at least 800 %
    for _ in range(80):
        cv.zoom_by(1 / C.NOTCH, at)
    assert cv.scale_ == pytest.approx(cv.min_scale())  # down to fit, no further
    # crisp pixels above 100 %: the full-size level, no smoothing
    lv = cv.image_item.level_for
    assert lv(2.0) == 0 and lv(1.0) == 0 and lv(0.3) == 1 and lv(0.2) == 2  # never upscaled
    # keys: Ctrl+1 100 %, Ctrl+0 fit, Ctrl++ / Ctrl+-
    cv.setFocus()
    qtbot.keyClick(cv, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
    assert cv.scale_ == pytest.approx(1.0) and fp.zoom_label.text() == "100 %"
    qtbot.keyClick(cv, Qt.Key.Key_Equal, Qt.KeyboardModifier.ControlModifier)
    assert cv.scale_ == pytest.approx(2**0.5)
    qtbot.keyClick(cv, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert cv.scale_ == pytest.approx(fit)
    for k in ("Ctrl+0", "Ctrl+1", "Ctrl++"):
        assert k in fp.zoom_label.toolTip()
    # panning: middle drag, Space + left drag, the hand tool
    cv.set_scale(2.0)
    c0 = QPointF(cv.center)
    vp = cv.viewport()
    qtbot.mousePress(vp, Qt.MouseButton.MiddleButton, pos=QPoint(400, 300))
    qtbot.mouseMove(vp, QPoint(440, 320))
    qtbot.mouseRelease(vp, Qt.MouseButton.MiddleButton, pos=QPoint(440, 320))
    assert cv.center.x() == pytest.approx(c0.x() - 20)
    assert cv.center.y() == pytest.approx(c0.y() - 10)
    cv.set_tool("zoom")
    assert fp.tool_buttons["zoom"].isChecked() and not fp.tool_buttons["hand"].isChecked()
    qtbot.keyPress(cv, Qt.Key.Key_Space)
    assert cv.panning_tool()  # a temporary hand
    c1 = QPointF(cv.center)
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=QPoint(400, 300))
    qtbot.mouseMove(vp, QPoint(380, 300))
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=QPoint(380, 300))
    qtbot.keyRelease(cv, Qt.Key.Key_Space)
    assert cv.center.x() == pytest.approx(c1.x() + 10) and cv.tool == "zoom"
    assert not cv.panning_tool()
    s = cv.scale_
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=QPoint(400, 300))  # zoom tool: in
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=QPoint(400, 300))
    assert cv.scale_ == pytest.approx(s * 2**0.5)
    qtbot.keyClick(cv, Qt.Key.Key_H)
    assert cv.tool == "hand" and fp.tool_buttons["hand"].isChecked()
    # the rail: one button per tool, name and shortcut on hover; no separate add / cut modes
    tips = {t: b.toolTip() for t, b in fp.tool_buttons.items()}
    assert list(tips) == ["hand", "zoom", "lasso", "clicks", "framecut"]
    assert "<b>Hand</b>" in tips["hand"] and "<code>H</code>" in tips["hand"]
    assert "<code>Z</code>" in tips["zoom"] and "<code>A</code>" in tips["clicks"]
    assert "<code>L</code>" in tips["lasso"] and "Shift or Ctrl" in tips["lasso"]
    assert all(b.isEnabled() for b in fp.tool_buttons.values())
    assert not hasattr(fp, "old_picker_btn")  # retired with the old windows
    # overlay toggle and opacity
    assert cv.overlay_item is not None and cv.overlay_item.isVisible()
    fp.opacity.setValue(40)
    assert cv.overlay_item.opacity() == pytest.approx(0.4)
    qtbot.keyClick(cv, Qt.Key.Key_O)  # the O key, from the canvas
    assert not fp.overlay_box.isChecked() and not cv.overlay_item.isVisible()
    # previous / next frame, keeping the zoom
    cv.set_scale(3.0)
    qtbot.keyClick(cv, Qt.Key.Key_Right)
    assert fp.index == 2 and cv.scale_ == pytest.approx(3.0)
    qtbot.keyClick(cv, Qt.Key.Key_Left)
    qtbot.keyClick(cv, Qt.Key.Key_Left)
    assert fp.index == 0
    QApplication.processEvents()
    qtbot.waitUntil(lambda: fp.full_s is not None, timeout=20000)
    win.grab()  # paints every item
    assert _snapshot(masks_project.root) == before  # the canvas writes nothing


def test_sigterm_during_a_save_waits_for_the_save():
    """core/cancel.deferred: a SIGTERM that arrives while a picker save or undo is being written
    is held until the block ends; then the cancel goes ahead (exit 143)."""
    import signal

    from turntable2mesh.core import cancel

    cancel.install()
    done = []
    try:
        with pytest.raises(cancel.Cancelled) as e:
            with cancel.deferred():
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.05)  # the handler has run by now: it waited
                done.append("whole save written")
        assert done == ["whole save written"] and e.value.code == 143
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def test_zoom_tool_modifiers_box_hint_line_and_disabled_tooltips(qtbot, masks_project, jobs_tmp):  # noqa: F811
    """The owner's first hands-on test (2026-11-20): Ctrl / Alt switch the zoom tool to zoom
    out with a minus magnifier; a drag zooms to the box; a hint line always says the current
    tool's controls; every rail button, disabled or not, shows its name and key on hover."""
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QToolTip

    from turntable2mesh.app.canvas import HINTS
    from turntable2mesh.app.main import build

    _with_fullres(masks_project)
    _, win = build(masks_project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    win.edit_frame("A_high", 1)
    fp, cv = win.fix_page, win.fix_page.canvas
    vp = cv.viewport()
    assert fp.hint.text() == HINTS["hand"] and "Drag: pan" in fp.hint.text()
    cv.setFocus()
    qtbot.keyClick(cv, Qt.Key.Key_Z)
    assert fp.hint.text().startswith(
        "Click: zoom in · Ctrl/Alt+click: zoom out · Drag: zoom to box"
    )
    assert cv.cursor_sign() == "+"
    # Ctrl held: minus magnifier and the hint says so; released: back to plus
    for key in (Qt.Key.Key_Control, Qt.Key.Key_Alt):
        qtbot.keyPress(cv, key)
        assert cv.cursor_sign() == "-" and fp.hint.text().startswith("Click: zoom out")
        qtbot.keyRelease(cv, key)
        assert cv.cursor_sign() == "+" and fp.hint.text() == HINTS["zoom"]
    # click = in, Ctrl+click = out, Alt+click = out
    cv.set_scale(2.0)
    for mods, factor in ((Qt.KeyboardModifier.NoModifier, 2**0.5),
                         (Qt.KeyboardModifier.ControlModifier, 2**-0.5),
                         (Qt.KeyboardModifier.AltModifier, 2**-0.5)):  # fmt: skip
        s = cv.scale_
        qtbot.mousePress(vp, Qt.MouseButton.LeftButton, mods, QPoint(300, 200))
        qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, mods, QPoint(300, 200))
        assert cv.scale_ == pytest.approx(s * factor), mods
    # drag = zoom to the box: the box's scene rectangle fills the view
    cv.fit()
    mid = cv.mapFromScene(QPointF(cv.size_wh[0] / 2, cv.size_wh[1] / 2))  # inside the image
    a, b = mid - QPoint(80, 60), mid + QPoint(80, 60)
    want_center = (cv.mapToScene(a) + cv.mapToScene(b)) / 2
    vw, vh = cv.viewport().width(), cv.viewport().height()
    want_scale = cv.scale_ * min(vw / 160, vh / 120)  # the 160 x 120 px box fills the view
    qtbot.mousePress(vp, Qt.MouseButton.LeftButton, pos=a)
    qtbot.mouseMove(vp, mid)
    qtbot.mouseMove(vp, b)
    qtbot.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=b)
    assert cv.scale_ == pytest.approx(want_scale, rel=0.02) and cv.scale_ > cv.fit_scale() * 2
    assert abs(cv.center.x() - want_center.x()) < 2 and abs(cv.center.y() - want_center.y()) < 2
    assert not cv.band.isVisible()
    # Space: a temporary hand, said in the hint line
    qtbot.keyPress(cv, Qt.Key.Key_Space)
    assert fp.hint.text().startswith("Space held: drag to pan")
    qtbot.keyRelease(cv, Qt.Key.Key_Space)
    assert fp.hint.text() == HINTS["zoom"]
    # PgDn / PgUp: next / previous ring
    qtbot.keyClick(cv, Qt.Key.Key_PageDown)
    # B_high has no anchors yet: it opens on its first anchor frame (a click elsewhere would be
    # a correction); a ring with anchors keeps the frame number
    from turntable2mesh.app.editing import ring_anchor_frames

    first = ring_anchor_frames(fp.root, "B_high")[0]
    assert fp.ring == "B_high" and fp.index == (1 if fp.anchor_state["B_high"] else first)
    qtbot.keyClick(cv, Qt.Key.Key_PageUp)
    assert fp.ring == "A_high"
    # tooltips on disabled buttons: the event Qt hands to the rail shows the child's tooltip
    clicks = fp.tool_buttons["clicks"]
    clicks.setEnabled(False)  # every tool is enabled now; check the rail's tooltip relay anyway
    pos = clicks.geometry().center()
    ev = QHelpEvent(QEvent.Type.ToolTip, pos, fp.rail.mapToGlobal(pos))
    QApplication.sendEvent(fp.rail, ev)
    assert (
        QToolTip.isVisible()
        and "<b>Clicks</b>" in QToolTip.text()
        and "<code>A</code>" in QToolTip.text()
    )
    assert fp.hint.text().startswith("Clicks (A): ")
    QToolTip.hideText()
    clicks.setEnabled(True)
    # sent to a disabled button itself, Qt passes it to the rail: same result
    for b in fp.tool_buttons.values():
        b.setEnabled(False)
    for tid in ("lasso", "clicks", "framecut"):
        b = fp.tool_buttons[tid]
        QApplication.sendEvent(b, QHelpEvent(QEvent.Type.ToolTip, QPoint(5, 5),
                                             b.mapToGlobal(QPoint(5, 5))))  # fmt: skip
        assert QToolTip.isVisible() and b.toolTip() == QToolTip.text(), tid
        QToolTip.hideText()
    for b in fp.tool_buttons.values():
        b.setEnabled(True)
    QApplication.sendEvent(fp.rail, QEvent(QEvent.Type.Leave))
    assert fp.hint.text() == HINTS["zoom"]
    keys = {t: b.toolTip() for t, b in fp.tool_buttons.items()}
    assert "<code>Shift+C</code>" in keys["framecut"] and "<code>A</code>" in keys["clicks"]
