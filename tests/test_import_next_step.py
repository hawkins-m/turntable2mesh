"""The Import screen's done line names the same next step as the step list, in every state
(release check 2026-12-15: it said "next: Fix" with every ring anchored while the step list said
Process: it worked out its own states, without the ticks and settings, and only when the
overview was read again, not when Fix saved anchors)."""

from __future__ import annotations

import itertools
import os

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_masks_screen import project  # noqa: E402,F401 - the synthetic project fixture

from turntable2mesh.app import steps as ST  # noqa: E402


def _summary_next(win) -> str | None:
    text = win.import_screen.done_line.text()
    tail = text.rsplit(" · ", 1)[-1]
    assert tail == "all done" or tail.startswith("next: "), text
    return None if tail == "all done" else tail[len("next: ") :]


def _list_next(win) -> str | None:
    """The step the step list points at, as painted: the first row that needs you or is next."""
    from turntable2mesh.app.window import STATE_ROLE

    for i, name in enumerate(ST.NAMES):
        if win.steps.item(i).data(STATE_ROLE).state in (ST.NEEDS, ST.NEXT):
            return name
    return None


def _win(qtbot, root):
    from turntable2mesh.app.main import build

    _, win = build(root, use_user_theme=False)
    qtbot.addWidget(win)
    return win


def _anchor(proj, ring, stems):
    from turntable2mesh.core import prompts as P

    P.save(proj, P.RingPrompts(ring=ring, anchors=[P.FramePrompt(frame=0, stem=stems[0],
                                                                 pos=[(0.5, 0.5)])]))  # fmt: skip


def test_saving_the_last_anchors_moves_both_on(qtbot, project):  # noqa: F811
    """The reported case: Fix saves the last ring's anchors; the done line follows at once."""
    project.set_turntable_diameter("19 cm")
    project.save_meta()
    (project.reports_dir / "flags" / "flags.json").unlink()  # before Check: no flagged frames
    _anchor(project, "A_high", ["F001"])
    win = _win(qtbot, project.root)
    assert win.step_states["Fix"].state == ST.NEEDS
    assert _summary_next(win) == _list_next(win) == "Fix"
    _anchor(project, "B_high", ["F005"])
    win.fix_page.saved.emit("B_high", [])  # what Fix sends after a save
    assert win.step_states["Fix"].state != ST.NEEDS
    assert _list_next(win) == "Process"  # ready to check
    assert _summary_next(win) == _list_next(win)


def test_ticks_and_settings_move_both(qtbot, project, monkeypatch):  # noqa: F811
    from test_process_done import _facts, _row

    win = _win(qtbot, project.root)
    win.step_states = ST._with_process(_facts([_row("export", "colmap")]), ["colmap"])
    win._show_step_states()
    ps = win.process_screen
    for n, b in ps.boxes.items():
        b.check.setChecked(n == "colmap")
    assert _summary_next(win) == _list_next(win) is None  # all done
    ps.boxes["finish"].check.click()  # a ticked output not made yet
    assert _summary_next(win) == _list_next(win) == "Process"
    ps.boxes["finish"].check.click()
    monkeypatch.setattr(ps, "sets", lambda: {"colmap": {"x": 1}})  # a changed setting
    ps.ticks_changed.emit()
    assert _summary_next(win) == _list_next(win) == "Process"


BASES = {
    "Setup": [ST.DONE, ST.NEEDS],
    "Groups": [ST.DONE, ST.NEEDS, ST.WAITING],
    "Masks": [ST.DONE, ST.NEEDS, ST.WAITING],
    "Fix": [ST.DONE, ST.NEEDS, ST.WAITING],
}
FACTS = [  # (confirmed, no_anchors, has_list, need, made, stale)
    (False, False, False, 0, frozenset(), False),
    (True, True, False, 0, frozenset(), False),
    (True, False, False, 0, frozenset(), False),
    (True, False, True, 2, frozenset(), False),
    (True, False, True, 0, frozenset(), False),
    (True, False, True, 0, frozenset({"colmap"}), False),
    (True, False, True, 0, frozenset({"colmap"}), True),
    (True, False, True, 0, frozenset({"colmap", "mesh", "finish"}), False),
]
TICKS = [None, [], ["colmap"], ["finish"], ["colmap", "mesh", "finish"]]


def test_every_state_names_the_same_next_step(qtbot, project):  # noqa: F811
    """Every combination of the earlier steps' states, Process's facts, the ticks and a changed
    setting (2,160 states), and no project open: the done line's next step is the step list's."""
    win = _win(qtbot, project.root)
    n = 0
    for vals in itertools.product(*BASES.values()):
        base = {"Import": ST.StepState(ST.DONE)} | {
            k: ST.StepState(v) for k, v in zip(BASES, vals, strict=True)
        }
        for (conf, noanc, has_list, need, made, stale), ticked, edited in itertools.product(
            FACTS, TICKS, (False, True)
        ):
            f = ST.ProcessFacts(base=dict(base), confirmed=conf, no_anchors=noanc,
                                has_list=has_list, need=need, busy_or_stale=stale, made=made,
                                present=made)  # fmt: skip
            win.step_states = ST._with_process(f, ticked, edited)
            win._show_step_states()
            case = (vals, conf, noanc, has_list, need, sorted(made), stale, ticked, edited)
            assert _summary_next(win) == _list_next(win), case
            n += 1
    assert n == 2 * 3 * 3 * 3 * len(FACTS) * len(TICKS) * 2
    # no project open: Import is next on both (the done line is empty then)
    win.root = None
    win.refresh_steps()
    assert _list_next(win) == "Import"
