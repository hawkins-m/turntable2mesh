"""Ring navigation on the Fix page (owner, 2026-11-22, the first real anchoring session): PgDn
after a save didn't change ring, a saved ring was redrawn blank, and the click that brought its
points back counted as an unsaved edit, so every ring change (PgDn, Masks' Fix this frame)
silently stayed on the first ring. Here: save ring 1, PgDn, ring 2 in the header, save, two
prompt files; the saved points and overlay stay; a redraw makes no edit; a refused ring change
is said where it was asked; the ring selector and the second-anchor button."""

from __future__ import annotations

import os

import pytest
from test_anchor_fresh import FakeServer, _click, _kept
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J
from turntable2mesh.app import steps as ST
from turntable2mesh.core import prompts as P

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def two(qtbot, mask_setup, tmp_path, monkeypatch):  # noqa: F811
    """A fresh project with two rings (A_mid, B_mid), no prompts, the Fix page on A_mid 0."""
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
    fp.live_server_factory = server = FakeServer()
    win.edit_frame("A_mid", 0)
    qtbot.waitUntil(lambda: fp.ring == "A_mid" and fp.index == 0, timeout=10000)
    yield proj, win, fp, server, half // 2
    fp.shutdown()


def _anchor_both(qtbot, fp, second: int) -> None:
    """Clicks on both anchor frames of the ring shown (frame 0, then the second)."""
    from PySide6.QtCore import Qt

    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    if fp.index != 0:
        fp.open_frame(fp.ring, 0)
    _click(qtbot, fp, 0.5, 0.5)
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.5) and not fp._live_busy(), timeout=10000)
    qtbot.keyClick(fp, Qt.Key.Key_N)
    qtbot.waitUntil(lambda: fp.index == second, timeout=5000)
    _click(qtbot, fp, 0.5, 0.5)
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.5) and not fp._live_busy(), timeout=10000)


def _save_with_buttons(qtbot, fp) -> None:
    """S then Y by the buttons (the focus ends on the Save button, as when the owner clicked)."""
    from PySide6.QtCore import Qt

    qtbot.mouseClick(fp.preview_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=20000)
    fp.write_btn.setFocus()
    qtbot.mouseClick(fp.write_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: fp.session is None and not fp.worker.busy, timeout=20000)


def _kinds(fp) -> list[str]:
    return [it.data(0) for it in fp.canvas.marker_items if it.data(0)]


def test_save_ring_pgdn_next_ring_save_two_prompt_files(qtbot, two):
    """The owner's sequence: save A_mid, PgDn, the header says B_mid, save, two prompt files.
    PgDn arrives while the Save button has the focus."""
    from PySide6.QtCore import Qt

    proj, win, fp, server, second = two
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    assert P.prompts_path(proj, "A_mid").is_file()
    assert fp.edit_status.text().startswith("A_mid saved. 1/2 rings anchored. PgDn: B_mid.")
    qtbot.keyClick(fp.focusWidget() or fp, Qt.Key.Key_PageDown)  # wherever the focus is
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)
    assert fp.ring_label.text() == "B_mid" and fp.ring_combo.currentData() == "B_mid"
    assert fp.index == 0, "a ring needing anchors opens on its first anchor frame"
    assert fp.ring_progress.text() == "Ring 2 of 2 · 1 left"
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    assert P.prompts_path(proj, "B_mid").is_file() and P.prompts_path(proj, "A_mid").is_file()
    assert sorted(p.name for p in P.prompts_path(proj, "A_mid").parent.glob("*.json")) == [
        "A_mid.json",
        "B_mid.json",
    ]
    assert "2/2 rings anchored" in fp.edit_status.text()
    # the Save button kept the focus: PgUp still goes back (the page catches it too)
    fp.write_btn.setFocus()
    qtbot.keyClick(fp.write_btn, Qt.Key.Key_PageUp)
    qtbot.waitUntil(lambda: fp.ring == "A_mid", timeout=10000)
    assert fp.index == second, "a ring with anchors: the same frame number"


def test_saved_ring_keeps_points_and_overlay_and_a_redraw_makes_no_edit(qtbot, two):
    """After Y: the points and the live overlay stay; moving between frames (redraws) opens no
    edit, so the ring change that follows isn't refused."""
    from PySide6.QtCore import Qt

    proj, win, fp, server, second = two
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    assert fp.index == second
    assert _kinds(fp) == ["pos"], "the saved point is still drawn"
    assert _kept(fp, 0.5, 0.5), "the saved anchor's overlay is still shown"
    fp.canvas.setFocus()
    fp.open_frame("A_mid", 0)  # the other anchor frame (N now goes on to the next ring)
    qtbot.waitUntil(lambda: fp.index == 0, timeout=5000)
    assert _kinds(fp) == ["pos"] and _kept(fp, 0.5, 0.5)
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Right)
    assert _kinds(fp) == []  # not an anchor frame
    qtbot.keyClick(fp.canvas, Qt.Key.Key_Left)
    assert _kinds(fp) == ["pos"]
    fp.set_view(win.masks_screen.view)  # the Masks screen reloading: one more redraw
    assert fp.session is None and _kinds(fp) == ["pos"]
    win.steps.setCurrentRow(ST.NAMES.index("Masks"))
    win.edit_frame("B_mid", 0)  # Fix this frame from Masks: not refused
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)
    assert win.refusal_box is None
    assert win.steps.currentRow() == ST.NAMES.index("Fix")


def test_refused_ring_change_is_said_where_it_was_asked(qtbot, two):
    """Unsaved anchor edits on A_mid: PgDn says so on the Fix page (the selector stays on
    A_mid); Masks' Fix this frame says so on Masks, with the way to the edit."""
    from PySide6.QtCore import Qt

    proj, win, fp, server, second = two
    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    _click(qtbot, fp, 0.5, 0.5)
    qtbot.keyClick(fp.canvas, Qt.Key.Key_PageDown)
    assert fp.ring == "A_mid" and fp.ring_combo.currentData() == "A_mid"
    assert "A_mid has unsaved anchors" in fp.edit_status.text()
    fp.ring_combo.setCurrentIndex(1)  # the selector: refused the same way, and put back
    fp.ring_combo.activated.emit(1)
    assert fp.ring == "A_mid" and fp.ring_combo.currentData() == "A_mid"
    masks = ST.NAMES.index("Masks")
    win.steps.setCurrentRow(masks)
    win.masks_screen.edit_requested.emit("B_mid", 0)
    assert win.steps.currentRow() == masks, "stays where it was asked"
    box = win.refusal_box
    assert box is not None and box.isVisible()
    assert "A_mid has unsaved anchors" in box.text()
    assert "unsaved anchors" in win.statusBar().currentMessage()
    go = next(b for b in box.buttons() if b.text() == "Show the unsaved edits")
    qtbot.mouseClick(go, Qt.MouseButton.LeftButton)
    assert win.steps.currentRow() == ST.NAMES.index("Fix") and fp.ring == "A_mid"
    assert fp.session is not None, "nothing was dropped"


def test_ring_selector_states_and_second_anchor_button(qtbot, two):
    from PySide6.QtCore import Qt

    proj, win, fp, server, second = two
    items = [fp.ring_combo.itemText(i) for i in range(fp.ring_combo.count())]
    assert items == ["A_mid  ·  needs anchors", "B_mid  ·  needs anchors"]
    assert fp.ring_label.text() == "A_mid"
    assert not fp.jump_btn.isVisible()
    fp.canvas.setFocus()
    qtbot.keyClick(fp, Qt.Key.Key_A)
    _click(qtbot, fp, 0.5, 0.5)
    # the second anchor is empty: the button says so, and Save works anyway (fix-page-flow: a
    # ring not masked yet is saved one anchor at a time)
    assert fp.write_btn.isEnabled()
    assert fp.jump_btn.isVisible() and fp.jump_btn.text() == "Go to the second anchor (N)"
    qtbot.mouseClick(fp.jump_btn, Qt.MouseButton.LeftButton)
    assert fp.index == second and not fp.jump_btn.isVisible()
    _click(qtbot, fp, 0.5, 0.5)
    qtbot.waitUntil(lambda: not fp._live_busy(), timeout=10000)
    _save_with_buttons(qtbot, fp)
    items = [fp.ring_combo.itemText(i) for i in range(fp.ring_combo.count())]
    assert items == ["A_mid  ·  \N{CHECK MARK} anchors saved", "B_mid  ·  needs anchors"]
    fp.ring_combo.setCurrentIndex(1)
    fp.ring_combo.activated.emit(1)
    assert fp.ring == "B_mid" and fp.ring_label.text() == "B_mid"
    assert fp.canvas.hasFocus() or not fp.isActiveWindow()  # keys go back to the canvas


def test_saved_anchors_show_after_discard(qtbot, two):
    """Owner, 13:28: Discard edits hid the saved anchors too. After it: the saved point and its
    overlay, not the discarded one."""
    from PySide6.QtCore import Qt

    proj, win, fp, server, second = two
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    # an edit on the saved ring (a remove point over the kept object), then dropped
    _click(qtbot, fp, 0.5, 0.5, Qt.KeyboardModifier.ShiftModifier)
    assert fp.session is not None and _kinds(fp) == ["pos", "neg"]
    qtbot.waitUntil(lambda: not _kept(fp, 0.5, 0.5) and not fp._live_busy(), timeout=10000)
    qtbot.mouseClick(fp.drop_btn, Qt.MouseButton.LeftButton)
    assert fp.session is None and _kinds(fp) == ["pos"]
    qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.5), timeout=10000)
    qtbot.keyClick(fp.canvas, Qt.Key.Key_PageDown)  # nothing holds the page
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)


def test_saved_anchors_show_when_a_saved_ring_is_opened(qtbot, two):
    """Owner, 13:28: a ring with saved anchors (no masks yet) opened in a new window showed
    neither points nor overlay. From the moment the frame opens: the points, then SAM 2's mask
    of the saved anchor; no edit is opened."""
    from turntable2mesh.app.main import build

    proj, win, fp, server, second = two
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    fp.shutdown()
    _, win2 = build(proj.root, use_user_theme=False)  # the app opened again
    qtbot.addWidget(win2)
    win2.resize(1400, 900)
    win2.show()
    qtbot.waitUntil(lambda: win2.masks_screen.view is not None, timeout=20000)
    fp2 = win2.fix_page
    fp2.live_server_factory = server2 = FakeServer()
    try:
        win2.edit_frame("A_mid", second)
        qtbot.waitUntil(lambda: fp2.ring == "A_mid" and fp2.index == second, timeout=10000)
        assert _kinds(fp2) == ["pos"], "the points from the moment the frame opens"
        qtbot.waitUntil(lambda: _kept(fp2, 0.5, 0.5), timeout=10000)
        assert len(server2.requests) == 1 and fp2.session is None
        assert fp2.ring_combo.currentText() == "A_mid  ·  \N{CHECK MARK} anchors saved"
        fp2.open_frame("A_mid", 0)
        assert _kinds(fp2) == ["pos"]
        qtbot.waitUntil(lambda: _kept(fp2, 0.5, 0.5), timeout=10000)
        fp2.open_frame("A_mid", second)  # kept: not worked out again
        assert _kept(fp2, 0.5, 0.5) and len(server2.requests) == 2
    finally:
        fp2.shutdown()


def test_all_rings_saved_shown_in_masks_and_the_sidebar(qtbot, two):
    """Owner, 13:49: all 8 rings saved and the sidebar still said Fix "needs you", Masks
    "waiting" (a ring's first save emits no `saved`, so nothing refreshed). Each save updates
    the Masks screen's ring states and the sidebar at once."""
    from turntable2mesh.app.steps import NEEDS, NEXT, WAITING

    proj, win, fp, server, second = two
    ms = win.masks_screen
    st = win.step_states
    assert st["Fix"].state == NEEDS and "2 of 2 ring(s)" in st["Fix"].why
    assert "0/2 anchored" in ms.summary.text()
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    st = win.step_states
    assert st["Fix"].state == NEEDS and "1 of 2 ring(s): B_mid" in st["Fix"].why
    assert "1/2 anchored" in ms.summary.text()
    assert ms.ring_filter.itemText(1) == "A_mid  ·  \N{CHECK MARK} anchors saved"
    assert ms.ring_filter.itemText(2) == "B_mid  ·  needs anchors"
    assert ms.ring_headers["A_mid"].text() == "A_mid\n\N{CHECK MARK} anchors saved"
    fp.step_ring(1)
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    st = win.step_states
    # no flag list yet: neither Fix nor Masks is done (Check makes the list)
    assert st["Fix"].state == WAITING and st["Fix"].why == (
        "every ring has anchors (2 of 2); no flag list yet"
    )
    assert st["Masks"].state == WAITING and "no flag list yet" in st["Masks"].why
    assert st["Process"].state == NEXT
    assert [n for n, s in st.items() if s.state == NEXT] == ["Process"]
    assert "2/2 anchored" in ms.summary.text()
    assert ms.ring_filter.itemText(0) == "all rings (2 of 2 have anchors)"
    assert ms.ring_headers["B_mid"].text() == "B_mid\n\N{CHECK MARK} anchors saved"
    items = [fp.ring_combo.itemText(i) for i in range(fp.ring_combo.count())]
    assert all("anchors saved" in t for t in items)


def test_masks_step_after_processing(two):
    """Masks shows its real state: done once every ring has masks and nothing is flagged; a
    flagged frame that needs a human makes it "needs you" (and Fix too)."""
    from turntable2mesh.app import masks as M
    from turntable2mesh.app import steps as S

    proj, win, fp, server, second = two
    v = M.load(proj.root)
    v.anchors = {r: True for r in v.rings}
    for r in v.rings:
        P.save(proj, P.RingPrompts(ring=r, anchors=[
            P.FramePrompt(frame=0, pos=[(0.5, 0.5)]),
            P.FramePrompt(frame=second, pos=[(0.5, 0.5)])]))  # fmt: skip
    v.masked_rings = list(v.rings)
    st = S.states(proj.root, v)  # every ring masked, but no flag list: not done
    assert st["Masks"].state == S.WAITING and st["Fix"].state == S.WAITING
    from turntable2mesh.app import checkflow as CF

    CF.flags_path(proj.root).parent.mkdir(parents=True, exist_ok=True)
    CF.flags_path(proj.root).write_text('{"frames": []}')
    v.flags_state = ""  # the flag list, with nothing flagged
    st = S.states(proj.root, v)
    assert st["Masks"].state == S.DONE and st["Fix"].state == S.DONE
    v.flagged = [M.FlagRow(v.frames[0], "needs a human", "A", "r", None, [])]
    st = S.states(proj.root, v)
    assert st["Masks"].state == S.NEEDS and st["Fix"].state == S.NEEDS


def test_process_stops_asking_for_anchors_once_saved(qtbot, two):
    """First-run (2026-12-13): every ring anchored and saved, Process still asked for anchors
    and Check stayed grey until the project was reopened. Now it follows each save at once."""
    proj, win, fp, server, second = two
    ps = win.process_screen
    assert ps.block is not None and "need anchors" in ps.block[0]
    assert not ps.check_btn.isEnabled()
    qtbot.waitUntil(lambda: ps.project_vals["Anchors"].text() == "0/2", timeout=20000)
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    assert "1 ring need anchors" in ps.block[0]
    # the Project panel's count follows too (real window, 2026-12-14: it still read 5/6)
    qtbot.waitUntil(lambda: ps.project_vals["Anchors"].text() == "1/2", timeout=20000)
    fp.press_next()
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)
    assert ps.block is None or "anchors" not in ps.block[0]
    assert ps.check_btn.isEnabled(), "Check is ready without reopening the project"


def _fresh_window(qtbot, proj):
    from turntable2mesh.app.main import build

    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1400, 900)
    win.show()
    qtbot.waitUntil(lambda: win.masks_screen.view is not None, timeout=20000)
    win.fix_page.live_server_factory = FakeServer()
    return win


def test_fix_from_the_step_list_opens_a_ring(qtbot, two):
    """First-run: Fix opened from the step list showed no ring. It opens on the first ring that
    needs the user (on its first anchor frame), or on the first ring when none does."""
    proj, win, fp, server, second = two
    _anchor_both(qtbot, fp, second)
    _save_with_buttons(qtbot, fp)  # A_mid anchored, B_mid not
    fp.shutdown()
    win.close()
    win = _fresh_window(qtbot, proj)
    try:
        assert win.fix_page.ring is None
        win.steps.setCurrentRow(ST.NAMES.index("Fix"))
        qtbot.waitUntil(lambda: win.fix_page.ring is not None, timeout=10000)
        assert (win.fix_page.ring, win.fix_page.index) == ("B_mid", 0)
    finally:
        win.fix_page.shutdown()
    win.close()


def test_fix_from_the_step_list_opens_the_first_ring_when_none_needs(qtbot, two):
    proj, win, fp, server, second = two
    for _ in range(2):
        _anchor_both(qtbot, fp, second)
        _save_with_buttons(qtbot, fp)
        fp.press_next()
        qtbot.wait(200)
    assert P.missing(proj, ["A_mid", "B_mid"]) == []
    fp.shutdown()
    win.close()
    win = _fresh_window(qtbot, proj)
    try:
        win.steps.setCurrentRow(ST.NAMES.index("Fix"))
        qtbot.waitUntil(lambda: win.fix_page.ring is not None, timeout=10000)
        assert (win.fix_page.ring, win.fix_page.index) == ("A_mid", 0)
    finally:
        win.fix_page.shutdown()


def test_a_jump_to_a_frame_wins_over_the_default_ring(qtbot, two):
    """Masks' Fix this frame shows the page and opens its frame: the default ring doesn't."""
    proj, win, fp, server, second = two
    win.steps.setCurrentRow(ST.NAMES.index("Masks"))
    win.edit_frame("B_mid", 3)
    qtbot.wait(100)
    assert (fp.ring, fp.index) == ("B_mid", 3)
