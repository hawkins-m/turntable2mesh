"""ui2-7 B (mark 4c): Process is done only when every ticked output is written and up to date.
The sidebar said "done" for 13 minutes while a ticked output wasn't on disk yet: the old rule
looked at the export stage and stale stages, not at the ticks."""

from __future__ import annotations

import os
from types import SimpleNamespace as NS

import pytest

from turntable2mesh.app import steps as S


def _row(stage, unit=None, state="done"):
    return NS(stage=stage, unit=unit, state=state)


def _facts(rows, **kw):
    base = {n: S.StepState(S.DONE) for n in S.NAMES if n != "Process"}
    shared, outs = S.pending(rows)
    f = dict(base=base, confirmed=True, no_anchors=False, has_list=True, need=0,
             busy_or_stale=shared, pending_outputs=outs,
             made=S.made_outputs(rows))  # fmt: skip
    f.update(kw)
    return S.ProcessFacts(**f)


def test_made_outputs_needs_every_row_current():
    rows = [_row("export", "colmap"), _row("export", "photocatch", "running"),
            _row("finish_bake", "nearest"), _row("finish_bake", "guided", "stale")]  # fmt: skip
    assert S.made_outputs(rows) == {"colmap"}
    assert S.made_outputs([_row("finish_bake", "nearest"), _row("export", "photocatch",
                                                                 "older code")]) == {
        "finish", "photocatch"}  # fmt: skip


def test_process_done_only_when_each_ticked_output_is_written():
    only_colmap = [_row("export", "colmap")]
    out = S._with_process(_facts(only_colmap), ["colmap"])
    assert out["Process"].state == S.DONE
    # the 4a case: photocatch ticked, the outputs job hasn't written it yet
    out = S._with_process(_facts(only_colmap), ["colmap", "photocatch"])
    assert out["Process"].state == S.NEXT and "PhotoCatch package" in out["Process"].why
    # while it is being written
    rows = only_colmap + [_row("export", "photocatch", "running")]
    assert S._with_process(_facts(rows), ["colmap", "photocatch"])["Process"].state == S.NEXT
    rows = only_colmap + [_row("export", "photocatch")]
    assert S._with_process(_facts(rows), ["colmap", "photocatch"])["Process"].state == S.DONE
    # a ticked output that is out of date keeps Process from done
    stale_pc = only_colmap + [_row("export", "photocatch", "stale")]
    f = _facts(stale_pc, present=frozenset({"colmap", "photocatch"}))
    assert S._with_process(f, ["colmap", "photocatch"])["Process"].why == (
        "out of date: PhotoCatch package"
    )
    # ui3-3: an unticked output out of date on disk doesn't (the run won't make it)
    assert S._with_process(f, ["colmap"])["Process"].state == S.DONE
    rows += [_row("splat", "x", "stale")]
    assert S._with_process(_facts(rows), ["colmap"])["Process"].state == S.DONE
    assert S._with_process(_facts(rows), ["colmap", "splat"])["Process"].state == S.NEXT
    # nothing ticked: not done
    assert S._with_process(_facts(only_colmap), [])["Process"].state == S.NEXT


def test_only_ticked_outputs_and_what_they_need_count():
    """ui3-3 (a): stale rows of unticked outputs are left out; a ticked output's own stale rows,
    the rows of what it is made from (finish: the mesh) and shared stages still count."""
    made = [_row("export", "colmap"), _row("finish_bake", "nearest"),
            _row("mesh_texture", "nearest"), _row("export", "photocatch")]  # fmt: skip
    cases = [  # (extra rows, ticked, done?)
        ([_row("mesh_refine", "nearest", "stale")], ["colmap"], True),
        ([_row("mesh_refine", "nearest", "stale")], ["colmap", "finish"], False),  # finish's mesh
        ([_row("finish_uv", "nearest", "stale")], ["colmap", "photocatch"], True),
        ([_row("finish_uv", "nearest", "stale")], ["finish"], False),
        ([_row("export", "fullres", "stale")], ["colmap"], True),
        ([_row("export", "fullres", "stale")], ["colmap", "photocatch"], False),
        ([_row("splat", "rgba", "running")], ["colmap"], True),
        ([_row("solve", None, "stale")], ["colmap"], False),  # every output rests on the solve
        ([_row("flags", None, "running")], ["finish"], False),
        ([_row("export", "colmap", "stale")], ["colmap"], False),  # ticked, out of date
    ]
    for extra, ticked, done in cases:
        st = S._with_process(_facts(made + extra), ticked)["Process"].state
        assert (st == S.DONE) is done, (extra[0], ticked, st)
    assert S.owners("mesh_import", "nearest") == {"mesh", "finish"}
    assert S.owners("ingest", None) is None


def test_retick_reads_no_file():
    st = S._with_process(_facts([_row("export", "colmap")]), ["colmap"])
    assert st["Process"].state == S.DONE
    st2 = S.retick(st, ["colmap", "finish"])
    assert st2["Process"].state == S.NEXT and "Finished asset" in st2["Process"].why
    assert S.retick(st2, ["colmap"])["Process"].state == S.DONE


def test_changed_settings_keep_process_next():
    """First-run: a setting changed on Process read "1 setting changed" while the sidebar said
    done. A changed setting on a ticked output keeps Process next until it is made."""
    f = _facts([_row("export", "colmap")])
    assert S._with_process(f, ["colmap"])["Process"].state == S.DONE
    st = S._with_process(f, ["colmap"], edited=True)
    assert st["Process"].state == S.NEXT and st["Process"].why == "settings changed: make outputs"
    assert S.retick(st, ["colmap"])["Process"].state == S.DONE
    assert S.retick(st, ["colmap"], edited=True)["Process"].state == S.NEXT


pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_sidebar_follows_the_ticks_at_once(qtbot, project, monkeypatch):  # noqa: F811
    """A tick on Process changes the sidebar's Process state without reading the project."""
    from turntable2mesh.app.main import build

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    facts = _facts([_row("export", "colmap")])
    win.step_states = S._with_process(facts, ["colmap"])
    calls = []
    monkeypatch.setattr(S, "states", lambda *a, **k: calls.append(a) or {})
    ps = win.process_screen
    for n, b in ps.boxes.items():
        b.check.setChecked(n == "colmap")
    assert win.step_states["Process"].state == S.DONE
    ps.boxes["finish"].check.click()
    assert win.step_states["Process"].state == S.NEXT
    ps.boxes["finish"].check.click()
    assert win.step_states["Process"].state == S.DONE
    assert calls == []


from test_masks_screen import project  # noqa: E402, F401 (fixture)


def test_sidebar_follows_a_changed_setting_until_made(qtbot, project, monkeypatch):  # noqa: F811
    from turntable2mesh.app.main import build

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.step_states = S._with_process(_facts([_row("export", "colmap")]), ["colmap"])
    ps = win.process_screen
    for n, b in ps.boxes.items():
        b.check.setChecked(n == "colmap")
    assert win.step_states["Process"].state == S.DONE
    edits = {"colmap": {"x": 1}}
    monkeypatch.setattr(ps, "sets", lambda: edits)  # a setting changed on the ticked output
    ps.ticks_changed.emit()
    assert ps.edits_pending() and win.step_states["Process"].state == S.NEXT
    # Make outputs started here with that setting, ended cleanly: done again
    ps._run_sets = dict(edits)
    ps.job_ended(True)
    win._retick_steps()
    assert not ps.edits_pending() and win.step_states["Process"].state == S.DONE
    # changed again, and the run fails: still next
    edits = {"colmap": {"x": 2}}
    ps.ticks_changed.emit()
    ps._run_sets = dict(edits)
    ps.job_ended(False)
    win._retick_steps()
    assert win.step_states["Process"].state == S.NEXT
