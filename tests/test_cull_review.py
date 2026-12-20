"""ui3-2: cull review on the Groups screen (owner, 2026-12-11). The frames the cull found or
dropped, each with its reason; a Drop tick per frame drops a kept frame or keeps a dropped one
(a ring edit, as Exclude and Put back are); a frame put back by hand stays in its ring through
`cull --apply`; nothing culled, no panel. Synthetic project; offscreen."""

from __future__ import annotations

import json
import os

from test_groups_screen import TOML, project, screen  # noqa: F401 (fixtures)

from turntable2mesh.app import groups as G
from turntable2mesh.stages import cull as C
from turntable2mesh.stages import group_edit as GE

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROWS = [
    {"stem": "F002", "ring": "A_high", "reason": "soft", "score": 2.1, "drop": True,
     "detail": "median tile score 0.51 of its neighbours'"},
    {"stem": "F002", "ring": "A_high", "reason": "partly soft", "score": 0.4, "drop": False,
     "detail": "42% of its tiles under 70%", "info": True},
    {"stem": "F010", "ring": "B_high", "reason": "duplicate", "score": 3.0, "drop": True,
     "detail": "proxy differs from F009 by 6% of the ring's step"},
    {"stem": "F006", "ring": "A_low", "reason": "partly soft", "score": 0.3, "drop": False,
     "detail": "37% of its tiles under 70%", "info": True},
    {"stem": "F011", "ring": "B_high", "reason": "soft", "score": 1.5, "drop": False,
     "detail": "median tile score 0.62 of its neighbours'", "kept_why": "coverage"},
]  # fmt: skip


def _proposal(project, rows=ROWS):  # noqa: F811
    d = C.report_dir(project)
    (d / "crops").mkdir(parents=True, exist_ok=True)
    (d / "proposal.json").write_text(json.dumps(rows))
    from PIL import Image

    Image.new("RGB", (40, 30), (90, 90, 90)).save(d / "crops" / "000_F002.jpg")


def _states(gs):
    return {gs.cull.item(i, 1).text(): (gs.cull.item(i, 0).checkState().value == 2,
                                        gs.cull.item(i, 3).text(), gs.cull.item(i, 4).text())
            for i in range(gs.cull.rowCount())}  # fmt: skip


def _click_tick(qtbot, gs, stem):
    """Click the Drop tick of `stem`'s row with the mouse, on the box."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QStyle

    row = next(i for i in range(gs.cull.rowCount()) if gs.cull.item(i, 1).text() == stem)
    rect = gs.cull.visualItemRect(gs.cull.item(row, 0))
    st = gs.cull.style()
    w = st.pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth)
    m = st.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin) + 1
    pos = QPoint(rect.left() + m + w // 2, rect.center().y())
    qtbot.mouseClick(gs.cull.viewport(), Qt.MouseButton.LeftButton, pos=pos)


def test_nothing_culled_shows_no_panel(screen, project):  # noqa: F811
    """G3: no proposal and no cull drop: no Cull panel, not an empty one."""
    gs, seen, asked = screen
    gs.reload()
    assert gs.view.cull == []
    assert not gs.cull_section.isVisible() and gs.cull_section.isHidden()
    _proposal(project, [])  # the cull ran and found nothing
    gs.reload()
    assert gs.cull_section.isHidden()


def test_findings_and_drops_with_their_reasons(screen, project):  # noqa: F811
    """G1: every frame the cull found or dropped, its reason and state; a drop made earlier
    (reason "cull: ...") shows even when the proposal no longer lists it."""
    gs, seen, asked = screen
    _proposal(project)
    t = TOML + '\n[[excluded]]\nframes = ["F004"]\nreason = "cull: motion blur (horizontal 0.52)"\n'
    project.grouping_toml.write_text(t.replace('frames = ["F001-F004"]', 'frames = ["F001-F003"]'))
    gs.reload()
    assert not gs.cull_section.isHidden()
    assert _states(gs) == {
        "F004": (True, "motion blur", "Dropped"),
        "F002": (False, "soft", "Proposed"),  # the worst of its two findings
        "F010": (False, "duplicate", "Proposed"),
        "F006": (False, "partly soft", "Kept"),
        "F011": (False, "soft", "Kept"),
    }
    assert [gs.cull.item(i, 1).text() for i in range(5)][:1] == ["F004"]  # dropped first
    assert gs.cull_section.head.text() == "Cull · 1 dropped · 2 proposed · 2 kept"
    r = next(i for i in range(5) if gs.cull.item(i, 1).text() == "F011")
    assert "kept: coverage" in gs.cull.item(r, 3).toolTip()
    r = next(i for i in range(5) if gs.cull.item(i, 1).text() == "F002")
    assert "000_F002.jpg" in gs.cull.item(r, 1).toolTip()  # the crop, one hover away
    r = next(i for i in range(5) if gs.cull.item(i, 1).text() == "F004")
    assert "horizontal 0.52" in gs.cull.item(r, 3).toolTip()


def test_mouse_tick_drops_a_kept_frame_and_keeps_a_dropped_one(qtbot, screen, project):  # noqa: F811
    """G2 (the window's half): a click on the Drop tick asks, then runs the ring edit as a job;
    the tick shows the frame's state until the job ends."""
    gs, seen, asked = screen
    win = gs.window()
    win.resize(1280, 800)
    win.show()
    from turntable2mesh.app.steps import NAMES

    win.steps.setCurrentRow(NAMES.index("Groups"))
    _proposal(project)
    t = TOML + '\n[[excluded]]\nframes = ["F004"]\nreason = "cull: motion blur (horizontal 0.52)"\n'
    project.grouping_toml.write_text(t.replace('frames = ["F001-F004"]', 'frames = ["F001-F003"]'))
    gs.reload()
    gs.cull_section.set_open(True)
    qtbot.wait(20)
    _click_tick(qtbot, gs, "F002")  # kept (proposed) -> drop
    assert seen[-1] == ["group-edit", str(project.root), "exclude", "F002", "--reason",
                        "cull: soft (median tile score 0.51 of its neighbours')"]  # fmt: skip
    assert asked[-1][0] == "Change rings?"
    assert _states(gs)["F002"][0] is False  # unchanged until the job has run
    gs.choose = lambda title, label, items: "A_high"  # F004 lies between two rings
    _click_tick(qtbot, gs, "F004")  # dropped -> keep
    assert seen[-1] == ["group-edit", str(project.root), "include", "F004", "--ring", "A_high"]
    gs.ask = lambda *a, **k: False  # cancelled: nothing asked for, tick as it was
    n = len(seen)
    _click_tick(qtbot, gs, "F011")
    assert len(seen) == n and _states(gs)["F011"][0] is False
    gs.set_busy(True)
    assert not gs.cull.isEnabled()


def test_choices_hold_through_cull_and_apply(screen, project):  # noqa: F811
    """G2 (the files' half): the edits the ticks run, then the cull's own apply: the frame put
    back by hand stays in its ring, the frame dropped by hand stays out, and the screen reads
    the hand keep as such."""
    from turntable2mesh.stages.group import load_grouping

    gs, seen, asked = screen
    _proposal(project)
    GE.apply(project, GE.plan(project, "exclude", ["F010"], reason=C.drop_reason(ROWS[2])))
    GE.apply(project, GE.plan(project, "include", ["F010"], ring="B_high"))  # kept by hand
    GE.apply(project, GE.plan(project, "exclude", ["F011"], reason="cull: soft (by hand)"))
    assert C.kept_by_hand(project.grouping_toml.read_text()) == {"F010"}
    dropped = C.apply(project)  # the terminal's cull --apply
    assert dropped == ["F002"]  # the other proposal; F010 left in its ring
    g = load_grouping(project)
    assert "F010" in next(r for r in g.rings if r.id == "B_high").frames
    assert set(g.excluded) >= {"F002", "F011"}
    assert g.excluded["F002"] == "cull: soft (median tile score 0.51 of its neighbours')"
    gs.reload()
    st = _states(gs)
    assert st["F010"] == (False, "duplicate", "Kept by hand")
    assert st["F002"] == (True, "soft", "Dropped") and st["F011"] == (True, "soft", "Dropped")


def test_cull_panel_words_and_folding(qtbot, screen, project):  # noqa: F811
    """W1 and W2 on Groups: the panel's texts keep the wording rule; folded or open, no empty
    band taller than one row between the panel and what is above it, or below it."""
    from turntable2mesh.app.steps import NAMES
    from turntable2mesh.app.wording import breaks

    gs, seen, asked = screen
    win = gs.window()
    _proposal(project)
    gs.reload()
    for size in ((1280, 800), (1920, 1080)):
        win.resize(*size)
        win.show()
        win.steps.setCurrentRow(NAMES.index("Groups"))
        for open_ in (True, False, True):
            gs.cull_section.set_open(open_)
            qtbot.wait(30)
            row = gs.cull_section.head.height()
            above = gs.putback_btn.mapTo(gs, gs.putback_btn.rect().bottomLeft()).y()
            top = gs.cull_section.mapTo(gs, gs.cull_section.rect().topLeft()).y()
            last = gs.cull if open_ else gs.cull_section.head
            bottom = last.mapTo(gs, last.rect().bottomLeft()).y()
            assert top - above <= row, (size, open_, top - above)
            assert gs.height() - bottom <= row + 12, (size, open_, gs.height() - bottom)
    texts = [gs.cull_section.head.text()] + [gs.cull.horizontalHeaderItem(j).text()
                                             for j in range(gs.cull.columnCount())]  # fmt: skip
    texts += [gs.cull.item(i, j).text() for i in range(gs.cull.rowCount()) for j in (3, 4)]
    assert [t for t in texts if breaks(t, "label")] == []
    assert all(len(r.split()) <= 6 for r in G.CULL_STATES)
