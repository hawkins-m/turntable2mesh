"""The Fix page's point flow (owner, 2026-12-11): "half of the time I have to hold V to confirm
something ... I hit next and it shows 0 points, I place my first point and all the automatic
points from last session populate". Cause: a ring with no saved points opened empty, and the
first click opened the anchor edit pre-filled with the nearest same-side ring's points (hollow,
unconfirmed: Save refused until V). Now the flow is always: place points, Save, Next.

Fixture: one side, two rings: A_low (points saved) then A_mid (none), not masked yet."""

from __future__ import annotations

import os

import pytest
from test_anchor_fresh import FakeServer, _click
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J
from turntable2mesh.core import prompts as P

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def side(qtbot, mask_setup, tmp_path, monkeypatch):  # noqa: F811
    from test_mask import N

    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    proj, _ = mask_setup
    half = N // 2
    proj.grouping_toml.write_text(
        'confirmed = true\n[[ring]]\nid = "A_low"\nside = "A"\nmode = "video"\n'
        f'frames = ["IMG_0000-IMG_{half - 1:04d}"]\n'
        '[[ring]]\nid = "A_mid"\nside = "A"\nmode = "video"\n'
        f'frames = ["IMG_{half:04d}-IMG_{N - 1:04d}"]\n'
    )
    second = half // 2
    P.save(proj, P.RingPrompts(ring="A_low", anchors=[
        P.FramePrompt(frame=0, pos=[(0.3, 0.3), (0.6, 0.6)], neg=[(0.1, 0.9)]),
        P.FramePrompt(frame=second, pos=[(0.4, 0.4)], neg=[(0.9, 0.1)])]))  # fmt: skip
    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    qtbot.waitUntil(lambda: win.masks_screen.view is not None, timeout=20000)
    fp = win.fix_page
    fp.live_server_factory = FakeServer()
    yield proj, win, fp, second
    fp.shutdown()


def _kinds(fp) -> list[str]:
    return sorted(it.data(0) for it in fp.canvas.marker_items if it.data(0))


def _stored(proj, ring: str, k: int) -> int:
    rp = P.load(proj, ring)
    return len(rp.anchors[k].pos) + len(rp.anchors[k].neg) if rp else 0


def _open(qtbot, win, fp, ring: str, frame: int) -> None:
    win.edit_frame(ring, frame)
    qtbot.waitUntil(lambda: fp.ring == ring and fp.index == frame and bool(fp.canvas.size_wh),
                    timeout=10000)  # fmt: skip


def _save(qtbot, fp) -> None:
    """Save, nothing else: no S, no V held."""
    from PySide6.QtCore import Qt

    assert fp.write_btn.isEnabled()
    qtbot.mouseClick(fp.write_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: fp.session is None and not fp.worker.busy, timeout=20000)


def _next(qtbot, fp) -> None:
    from PySide6.QtCore import Qt

    at = (fp.ring, fp.index)
    assert fp.next_btn.isVisible() and fp.next_btn.isEnabled()
    qtbot.mouseClick(fp.next_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: (fp.ring, fp.index) != at, timeout=10000)


def test_a_fresh_ring_shows_its_points_and_a_click_brings_in_nothing(qtbot, side):
    """Fault (b): 0 points on opening, then the first click brought A_low's 3 + 2 points."""
    from PySide6.QtCore import Qt

    proj, win, fp, second = side
    _open(qtbot, win, fp, "A_mid", 0)
    assert _kinds(fp) == [] and _stored(proj, "A_mid", 0) == 0  # shown = stored, at once
    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    _click(qtbot, fp, 0.5, 0.5)
    assert _kinds(fp) == ["pos"], "only the point placed, nothing copied in"
    assert fp.session.ed.prefilled_from == "" and fp.session.ed.unconfirmed == 0
    assert all(a.empty for a in fp.session.ed.anchors[1:])  # the other anchor got nothing


def test_a_saved_ring_shows_its_points_on_opening(qtbot, side):
    from PySide6.QtCore import Qt

    proj, win, fp, second = side
    for frame, k in ((0, 0), (second, 1)):
        _open(qtbot, win, fp, "A_low", frame)
        assert len(_kinds(fp)) == _stored(proj, "A_low", k)  # before any click
    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    _click(qtbot, fp, 0.5, 0.5)
    assert len(_kinds(fp)) == _stored(proj, "A_low", 1) + 1 and "pre-pos" not in _kinds(fp)


def test_place_save_next_without_v_or_preview(qtbot, side):
    """Fault (a): Save was refused until V confirmed the copied points, and needed S first."""
    from PySide6.QtCore import Qt

    proj, win, fp, second = side
    _open(qtbot, win, fp, "A_mid", 0)
    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    _click(qtbot, fp, 0.5, 0.5)
    _save(qtbot, fp)
    assert _stored(proj, "A_mid", 0) == 1 and P.missing(proj, ["A_mid"]) == ["A_mid"]
    assert _kinds(fp) == ["pos"]  # the saved point stays drawn
    _next(qtbot, fp)
    assert (fp.ring, fp.index) == ("A_mid", second) and _kinds(fp) == []
    _click(qtbot, fp, 0.5, 0.45)
    _click(qtbot, fp, 0.1, 0.1, Qt.KeyboardModifier.ShiftModifier)
    _save(qtbot, fp)
    assert _stored(proj, "A_mid", 1) == 2 and P.missing(proj, ["A_mid"]) == []
    # the last ring's last anchor, every ring anchored: Next goes to Process
    assert fp.next_btn.text() == "Process" and fp.next_label.text() == "Next: Process"
    fp.next_btn.click()
    from turntable2mesh.app.steps import NAMES

    assert win.steps.currentRow() == NAMES.index("Process")


def test_v_copies_only_when_asked_and_only_onto_an_empty_anchor(qtbot, side):
    from PySide6.QtCore import Qt

    proj, win, fp, second = side
    _open(qtbot, win, fp, "A_mid", 0)
    fp.canvas.setFocus()
    qtbot.keyClick(fp.canvas, Qt.Key.Key_V)
    assert _kinds(fp) == ["neg", "pos", "pos"]  # A_low's first anchor, as the owner's points
    assert "copied from A_low" in fp.edit_status.text()
    qtbot.keyClick(fp.canvas, Qt.Key.Key_V)  # the anchor has points now: nothing more
    assert _kinds(fp) == ["neg", "pos", "pos"]
    qtbot.keyClick(fp.canvas, Qt.Key.Key_U)  # one undo step takes the copy back
    assert _kinds(fp) == []
    qtbot.keyClick(fp.canvas, Qt.Key.Key_V)
    _save(qtbot, fp)  # copied points save like placed ones: no confirm step
    assert _stored(proj, "A_mid", 0) == 3


def test_save_alone_writes_the_same_bytes_as_preview_then_save(qtbot, side):
    """Pass mark 4 at test scale: the same points, saved with S then Y (the old flow) and with
    Save alone, give byte-identical prompt files."""
    from PySide6.QtCore import Qt

    proj, win, fp, second = side

    def place_both():
        _open(qtbot, win, fp, "A_mid", 0)
        fp.canvas.setFocus()
        qtbot.keyClick(fp, Qt.Key.Key_A)
        _click(qtbot, fp, 0.5, 0.5)
        fp.open_frame("A_mid", second, keep_zoom=True)
        _click(qtbot, fp, 0.5, 0.45)

    place_both()
    qtbot.keyClick(fp.canvas, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy,
                    timeout=20000)  # fmt: skip
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Y)
    qtbot.waitUntil(lambda: fp.session is None and not fp.worker.busy, timeout=20000)
    old = P.prompts_path(proj, "A_mid").read_bytes()
    P.prompts_path(proj, "A_mid").unlink()
    win.masks_screen.reload() if hasattr(win.masks_screen, "reload") else None
    place_both()
    _save(qtbot, fp)
    assert P.prompts_path(proj, "A_mid").read_bytes() == old
