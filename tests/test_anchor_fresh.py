"""The first anchors of a fresh project in the Fix page (owner, 2026-11-22: the canvas couldn't
place them, and gave no feedback while clicking): anchor frames known without a prompts file,
the live SAM 2 preview after each click (a fake server here), S then Y writing the first
prompts, N between the anchor frames, clear and undo, and the keep-point warning."""

from __future__ import annotations

import os
import threading

import numpy as np
import pytest
from PIL import Image
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J
from turntable2mesh.core import prompts as P

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class FakeServer:
    """SAM 2's preview server, faked: the object is a disc of radius 40 ML px around each keep
    point. Counts its requests."""

    def __init__(self):
        self.requests: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def request(self, req: dict) -> dict:
        with self.lock:
            self.requests.append(req)
        w, h = Image.open(req["image"]).size
        yy, xx = np.mgrid[0:h, 0:w]
        m = np.zeros((h, w), bool)
        for x, y in req["prompt"]["pos"]:
            m |= (xx - x) ** 2 + (yy - y) ** 2 <= 40**2
        for x, y in req["prompt"]["neg"]:
            m &= (xx - x) ** 2 + (yy - y) ** 2 > 15**2
        Image.fromarray(m.astype(np.uint8) * 255).save(req["out"])
        return {"ok": True, "s": 0.01}


@pytest.fixture
def fresh(qtbot, mask_setup, tmp_path, monkeypatch):  # noqa: F811
    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    proj, _ = mask_setup
    assert P.load(proj, "A_mid") is None  # no prompts file: a fresh ring
    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    qtbot.waitUntil(lambda: win.masks_screen.view is not None, timeout=20000)
    fp = win.fix_page
    fp.live_server_factory = server = FakeServer()
    win.edit_frame("A_mid", 0)
    qtbot.waitUntil(lambda: fp.ring == "A_mid" and fp.index == 0, timeout=10000)
    yield proj, win, fp, server
    fp.shutdown()


def _click(qtbot, fp, fx, fy, mods=None):
    from PySide6.QtCore import QPointF, Qt

    cv = fp.canvas
    w, h = cv.size_wh
    v = cv.mapFromScene(QPointF(w * fx, h * fy))
    qtbot.mouseClick(cv.viewport(), Qt.MouseButton.LeftButton,
                     mods or Qt.KeyboardModifier.NoModifier, pos=v)  # fmt: skip


def _kept(fp, fx, fy) -> bool:
    img = fp.canvas.overlay_item.levels[0]
    c = img.pixelColor(int(img.width() * fx), int(img.height() * fy))
    return c.green() > 150 and c.red() < 100  # the overlay's green: kept


def test_first_anchors_with_live_preview_saved_by_photo(qtbot, fresh):
    from PySide6.QtCore import Qt

    from turntable2mesh.app.editing import AnchorSession
    from turntable2mesh.stages.group import load_grouping

    proj, win, fp, server = fresh
    cv = fp.canvas
    ring = next(r for r in load_grouping(proj).rings if r.id == "A_mid")
    second = len(ring.frames) // 2
    cv.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    assert cv.tool == "clicks" and fp.legend.isVisible() and "green +" in fp.legend.text()
    assert fp._on_anchor_frame()  # frame 0 is an anchor before any prompts exist
    _click(qtbot, fp, 0.5, 0.5)
    s = fp.session
    assert isinstance(s, AnchorSession), "a click on a fresh anchor frame is an anchor edit"
    qtbot.waitUntil(lambda: len(server.requests) == 1 and not fp._live_busy(), timeout=10000)
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.5), timeout=5000)  # the live overlay: kept, green
    _click(qtbot, fp, 0.5, 0.5, Qt.KeyboardModifier.ShiftModifier)  # a remove point there
    qtbot.waitUntil(lambda: len(server.requests) >= 2 and not fp._live_busy(), timeout=10000)
    qtbot.waitUntil(lambda: not _kept(fp, 0.5, 0.5), timeout=5000)
    assert server.requests[-1]["prompt"]["neg"]
    qtbot.keyClick(cv, Qt.Key.Key_U)  # undo the remove point: kept again
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.5), timeout=5000)
    kinds = [it.data(0) for it in cv.marker_items if it.data(0)]
    assert kinds == ["pos"]
    assert P.load(proj, "A_mid") is None  # nothing saved by clicking
    qtbot.keyClick(fp, Qt.Key.Key_N)  # N: to the other anchor frame
    qtbot.waitUntil(lambda: fp.index == second, timeout=5000)
    _click(qtbot, fp, 0.5, 0.45)
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.45), timeout=10000)
    qtbot.keyClick(cv, Qt.Key.Key_Delete)  # clear this anchor, then U brings it back
    assert s.ed.anchors[1].empty
    qtbot.keyClick(cv, Qt.Key.Key_U)
    assert not s.ed.anchors[1].empty
    qtbot.keyClick(cv, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: s.preview is not None and not fp.worker.busy, timeout=20000)
    assert "Anchor preview" in fp.edit_status.text() and P.load(proj, "A_mid") is None
    qtbot.keyClick(cv, Qt.Key.Key_Y)
    qtbot.waitUntil(lambda: fp.session is None and not fp.worker.busy, timeout=20000)
    assert fp.edit_status.text().startswith("A_mid saved. 1/1 rings anchored.")
    rp = P.load(proj, "A_mid")
    assert [a.frame for a in rp.anchors] == [0, second] and len(rp.anchors[0].pos) == 1
    assert f'"stem": "{ring.frames[0]}"' in P.prompts_path(proj, "A_mid").read_text()
    # the saved points and overlay stay (owner, 2026-11-22: a saved ring looked blank); the
    # overlay comes from the live masks kept at the save, or SAM 2 works the anchor out again
    assert fp.session is None and [it.data(0) for it in cv.marker_items if it.data(0)] == ["pos"]
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.45), timeout=10000)


def test_keep_point_on_the_backdrop_warns_with_undo(qtbot, fresh):
    from PySide6.QtCore import Qt

    proj, win, fp, server = fresh
    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    fg = np.asarray(Image.open(fp.files.fg))  # find a backdrop pixel of the synthetic frame
    ys, xs = np.nonzero(fg < 128)
    fx, fy = (xs[0] + 0.5) / fg.shape[1], (ys[0] + 0.5) / fg.shape[0]
    _click(qtbot, fp, fx, fy)
    assert fp.warn_bar.isVisible() and "Shift-click" in fp.warn_label.text()
    qtbot.mouseClick(fp.warn_undo, Qt.MouseButton.LeftButton)
    assert not fp.warn_bar.isVisible() and fp.session.ed.anchors[0].empty
    _click(qtbot, fp, fx, fy, Qt.KeyboardModifier.ShiftModifier)  # a remove point: no warning
    assert not fp.warn_bar.isVisible()


def test_click_cursor_shows_plus_or_minus(qtbot, fresh):
    from PySide6.QtCore import Qt

    proj, win, fp, server = fresh
    cv = fp.canvas
    cv.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    plus = cv.viewport().cursor().pixmap().toImage()
    qtbot.keyPress(cv, Qt.Key.Key_Shift)
    minus = cv.viewport().cursor().pixmap().toImage()
    qtbot.keyRelease(cv, Qt.Key.Key_Shift)
    assert plus != minus and cv.viewport().cursor().pixmap().toImage() == plus


def test_switching_rings_in_the_fix_page(qtbot, mask_setup, tmp_path, monkeypatch):  # noqa: F811
    """Two fresh rings: moving to the other ring (PgDn) opens it; the strip used to re-enter
    open_frame while it refilled, until the app crashed (2026-11-22)."""
    from PySide6.QtCore import Qt
    from test_mask import N

    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    proj, _ = mask_setup
    half = N // 2
    proj.grouping_toml.write_text(
        'confirmed = true\n[[ring]]\nid = "A_mid"\nside = "A"\nmode = "video"\n'
        f'frames = ["IMG_0000-IMG_{half - 1:04d}"]\n'
        '[[ring]]\nid = "B_mid"\nside = "B"\nmode = "video"\n'
        f'frames = ["IMG_{half:04d}-IMG_{N - 1:04d}"]\n'
    )
    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    qtbot.waitUntil(lambda: win.masks_screen.view is not None, timeout=20000)
    fp = win.fix_page
    fp.live_server_factory = FakeServer()
    win.edit_frame("A_mid", 0)
    qtbot.waitUntil(lambda: fp.ring == "A_mid", timeout=10000)
    fp.canvas.setFocus()
    qtbot.keyClick(fp.canvas, Qt.Key.Key_PageDown)
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)
    assert fp.index == 0 and fp.strip.count() == N - half
    win.edit_frame("A_mid", 2)
    qtbot.waitUntil(lambda: fp.ring == "A_mid" and fp.index == 2, timeout=10000)
    assert fp.strip.count() == half and fp.strip.currentRow() == 2
    fp.shutdown()
