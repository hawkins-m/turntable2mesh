"""Moving between rings on the Fix page: getting through used to depend on knowing
PgDn. Now Next reads "Next ring" on a ring's last frame and goes to the next ring that needs
attention, "Process" after the last one; a ring counter ("Ring 2 of 3 · 2 left") with a tick per
finished ring is always shown, with a line saying what Next does; PgUp / PgDn are in the status
bar and the ring controls' tooltips. Here: a first-time path through three rings with the mouse
only, the screen's readouts at every point, and the wording rule on all of it."""

from __future__ import annotations

import os

import pytest
from test_anchor_fresh import FakeServer, _click, _kept
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app import jobs as J
from turntable2mesh.core import prompts as P

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
RINGS = ["A_mid", "B_mid", "C_mid"]


@pytest.fixture
def three(qtbot, mask_setup, tmp_path, monkeypatch):  # noqa: F811
    """A fresh project with three rings, no prompts, the Fix page on A_mid 0."""
    from test_mask import N

    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    proj, _ = mask_setup
    k = N // 3
    spans = [(0, k - 1), (k, 2 * k - 1), (2 * k, N - 1)]
    text = "confirmed = true\n"
    for ring, (a, b) in zip(RINGS, spans, strict=True):
        text += (f'[[ring]]\nid = "{ring}"\nside = "{ring[0]}"\nmode = "video"\n'
                 f'frames = ["IMG_{a:04d}-IMG_{b:04d}"]\n')  # fmt: skip
    proj.grouping_toml.write_text(text)
    _, win = build(proj.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    qtbot.waitUntil(lambda: win.masks_screen.view is not None, timeout=20000)
    fp = win.fix_page
    fp.live_server_factory = FakeServer()
    win.edit_frame("A_mid", 0)
    qtbot.waitUntil(lambda: fp.ring == "A_mid" and fp.index == 0, timeout=10000)
    yield proj, win, fp
    fp.shutdown()


def _readouts(fp) -> dict[str, str]:
    return {"counter": fp.ring_progress.text(), "next": fp.next_btn.text(),
            "says": fp.next_label.text(), "ring": fp.ring_combo.currentData()}  # fmt: skip


def _wording_ok(fp) -> None:
    from turntable2mesh.app import wording

    assert not wording.breaks(fp.next_btn.text(), "button"), fp.next_btn.text()
    for text in fp.ring_progress.text().split(" · ") + [fp.next_label.text()]:
        assert not wording.breaks(text, "label"), text


def test_three_rings_with_the_mouse_only(qtbot, three):
    """M(i)-(iii) at test scale: no key pressed from the first ring to the Process screen."""
    from PySide6.QtCore import Qt

    from turntable2mesh.app.steps import NAMES

    proj, win, fp = three
    seen = []
    qtbot.mouseClick(fp.tool_buttons["clicks"], Qt.MouseButton.LeftButton)  # the click tool
    for n, ring in enumerate(RINGS, 1):
        frames = sorted(fp._anchor_frames_of(ring))
        assert fp.ring == ring and fp.index == frames[0]
        for j, frame in enumerate(frames):
            assert fp.index == frame
            r = _readouts(fp)
            seen.append(r)
            # (ii) which ring, how many remain, what the next press does
            assert r["counter"] == f"Ring {n} of 3 · {4 - n} left"
            if j + 1 < len(frames):
                assert r["says"] == f"Next: frame {frames[j + 1]}"
            else:  # the ring's last frame, not saved yet: Next leaves for the next ring
                assert r["says"] == f"Next: {RINGS[n]}, frame 0" if n < 3 else r["says"]
            _wording_ok(fp)
            _click(qtbot, fp, 0.5, 0.5)
            qtbot.waitUntil(lambda: _kept(fp, 0.5, 0.5) and not fp._live_busy(), timeout=10000)
            if j + 1 < len(frames):
                assert fp.next_btn.text() == "Next"
                qtbot.mouseClick(fp.next_btn, Qt.MouseButton.LeftButton)
                qtbot.waitUntil(lambda f=frames[j + 1]: fp.index == f, timeout=10000)
        qtbot.mouseClick(fp.write_btn, Qt.MouseButton.LeftButton)  # Save alone
        qtbot.waitUntil(lambda: fp.session is None and not fp.worker.busy, timeout=20000)
        assert P.missing(proj, [ring]) == []
        r = _readouts(fp)
        seen.append(r)
        _wording_ok(fp)
        ticks = fp.ring_ticks.text()
        assert ticks.count("\N{CHECK MARK}") == n - 1  # the ones before; this one is "here"
        if n < 3:
            nxt = RINGS[n]
            assert r["next"] == "Next ring" and r["says"] == f"Next: {nxt}, frame 0"
            assert r["counter"] == f"Ring {n} of 3 · {3 - n} left"
            qtbot.mouseClick(fp.next_btn, Qt.MouseButton.LeftButton)
            qtbot.waitUntil(lambda nxt=nxt: fp.ring == nxt, timeout=10000)
        else:
            assert r["next"] == "Process" and r["says"] == "Next: Process"
            assert r["counter"] == "Ring 3 of 3 · all done"
            assert fp.ring_ticks.text().count("\N{CHECK MARK}") == 2
            qtbot.mouseClick(fp.next_btn, Qt.MouseButton.LeftButton)
            assert win.steps.currentRow() == NAMES.index("Process")
    assert all(r["counter"] and r["next"] and r["says"] for r in seen)


def test_next_ring_skips_finished_rings_and_wraps_to_one_left_behind(qtbot, three):
    proj, win, fp = three
    for ring in ("B_mid",):  # B is finished already
        frames = fp._anchor_frames_of(ring)
        P.save(proj, P.RingPrompts(ring=ring, anchors=[
            P.FramePrompt(frame=f, pos=[(0.5, 0.5)]) for f in frames]))  # fmt: skip
    fp._refresh_rings()
    last = max(fp._anchor_frames_of("A_mid"))
    fp.open_frame("A_mid", last)
    assert fp.next_action() == ("ring", "C_mid", 0)  # B needs nothing: skipped
    assert fp.next_btn.text() == "Next ring" and fp.ring_progress.text() == "Ring 1 of 3 · 2 left"
    fp.open_frame("C_mid", max(fp._anchor_frames_of("C_mid")))
    assert fp.next_action() == ("ring", "A_mid", 0)  # A was left behind: back to it


def test_pgup_pgdn_shown_in_the_status_bar_and_ring_tooltips(qtbot, three):
    proj, win, fp = three
    assert any("PgUp PgDn" in k and what == "ring" for _m, k, what in fp.hints())
    assert "PgUp" in fp.ring_combo.toolTip() and "PgDn" in fp.ring_combo.toolTip()
    assert "PgUp" in fp.ring_progress.toolTip() and "PgDn" in fp.ring_ticks.toolTip()
    fp.open_frame("A_mid", max(fp._anchor_frames_of("A_mid")))
    assert fp.next_btn.text() == "Next ring" and "PgDn" in fp.next_btn.toolTip()


def _mark_spans(qtbot, fp) -> dict[str, int]:
    """Ring -> an x on its mark in the ring row, found by moving the mouse along the row."""
    from PySide6.QtCore import QPoint

    lab = fp.ring_ticks
    hovered: list[str] = []
    lab.linkHovered.connect(hovered.append)
    spans: dict[str, int] = {}
    y = lab.height() // 2
    for x in range(0, lab.width(), 2):
        n = len(hovered)
        qtbot.mouseMove(lab, QPoint(x, y))
        if len(hovered) > n and hovered[-1]:
            spans.setdefault(hovered[-1], x)
    lab.linkHovered.disconnect(hovered.append)
    return spans


def test_ring_marks_are_clickable(qtbot, three):
    """ui2-7 E: a tick opens that ring; a dot or circle opens the ring's first frame that needs
    attention; the pointer is a hand over the row; the tooltips obey the wording rule. Mouse
    only."""
    from PySide6.QtCore import QPoint, Qt

    from turntable2mesh.app import wording

    proj, win, fp = three
    # B_mid finished (anchors saved): a tick; C_mid still needs its anchors: a circle
    P.save(proj, P.RingPrompts(ring="B_mid", anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)])]))
    fp._load_anchor_state()
    fp._ring_counter()
    marks = fp.ring_ticks.text()
    assert marks.count("<a href=") == 3 and "\N{CHECK MARK}" in marks
    spans = _mark_spans(qtbot, fp)
    assert set(spans) == set(RINGS), spans
    qtbot.mouseMove(fp.ring_ticks, QPoint(spans["C_mid"], fp.ring_ticks.height() // 2))
    assert fp.ring_ticks.cursor().shape() == Qt.CursorShape.PointingHandCursor
    # a circle: C_mid's first frame that needs attention (its first anchor frame)
    first_c = fp.ring_attention()["C_mid"][0]
    qtbot.mouseClick(fp.ring_ticks, Qt.MouseButton.LeftButton,
                     pos=QPoint(spans["C_mid"], fp.ring_ticks.height() // 2))  # fmt: skip
    qtbot.waitUntil(lambda: fp.ring == "C_mid" and fp.index == first_c, timeout=10000)
    # a tick: B_mid opens
    spans = _mark_spans(qtbot, fp)
    qtbot.mouseClick(fp.ring_ticks, Qt.MouseButton.LeftButton,
                     pos=QPoint(spans["B_mid"], fp.ring_ticks.height() // 2))  # fmt: skip
    qtbot.waitUntil(lambda: fp.ring == "B_mid", timeout=10000)
    # the dot here (yellow while the ring needs attention): its first such frame
    fp.open_frame("A_mid", 0)
    qtbot.waitUntil(lambda: fp.ring == "A_mid", timeout=10000)
    first_a = fp.ring_attention()["A_mid"][0]
    fp.open_frame("A_mid", first_a + 1 if first_a + 1 < 5 else 0)
    spans = _mark_spans(qtbot, fp)
    qtbot.mouseClick(fp.ring_ticks, Qt.MouseButton.LeftButton,
                     pos=QPoint(spans["A_mid"], fp.ring_ticks.height() // 2))  # fmt: skip
    qtbot.waitUntil(lambda: fp.ring == "A_mid" and fp.index == first_a, timeout=10000)
    # the tooltips, line by line, are labels under the wording rule
    texts = [fp.ring_ticks.toolTip(), *fp._ring_tick_tips.values()]
    for t in texts:
        for line in wording.plain(t.replace("<br>", "\n")).splitlines():
            assert not wording.breaks(line, "label"), line
