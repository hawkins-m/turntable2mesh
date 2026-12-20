"""Safe picker saves (CP7c): staging never writes the project; snapshot; undo by hash."""

from __future__ import annotations

import hashlib

import pytest
from test_autofix import project as project  # noqa: F401 (fixture)
from test_correction import _cut_on, _setup

from turntable2mesh.core import prompts as P
from turntable2mesh.picker import correction as C
from turntable2mesh.picker import saves


def _tree(project) -> dict[str, str]:
    """SHA-256 of every project file outside 70_corrections (where staging lives)."""
    out = {}
    for f in sorted(project.root.rglob("*")):
        if f.is_file() and "70_corrections" not in f.parts:
            out[str(f.relative_to(project.root))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def test_staging_preview_never_writes_the_project(project):
    remask = _setup(project)
    (project.root / "review.json").write_text("{}\n")
    before = _tree(project)
    pv = C.stage_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    assert remask.calls == 1 and pv.staging is not None and not pv.refused
    assert _tree(project) == before  # the re-mask wrote only into staging
    st = pv.staging.root
    assert (st / "10_proxy").is_symlink() and (st / "20_masks" / "fg").is_symlink()
    assert any(r["changed_px"] for r in pv.rows)
    C.discard_staging(project, pv)
    assert _tree(project) == before and not any(saves.root(project).iterdir())


def test_save_snapshots_first_and_undo_restores_exactly(project):
    remask = _setup(project)
    (project.root / "review.json").write_text("{}\n")
    before = _tree(project)
    res = C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    assert any(r["changed_px"] for r in res.rows)
    [rec] = saves.list_saves(project)
    assert rec["ring"] == "R" and rec["frame"] == 5 and rec["after"]
    snap = saves.root(project) / rec["save_id"] / "before"
    assert (snap / "prompts" / "R.json").exists()
    assert _tree(project) != before
    C.undo_save(project, "latest")
    after_undo = _tree(project)
    assert after_undo.pop("edits.json")  # the log keeps the save and the undo
    sheets = [k for k in after_undo if k.startswith("50_reports/corrections/")]
    assert len(sheets) == 1  # the save's before / after sheet stays as history
    for k in sheets:
        after_undo.pop(k)
    assert after_undo == {k: v for k, v in before.items() if k != "edits.json"}
    log = C.load_edits(project)["log"]
    assert [e["action"] for e in log] == ["save", "undo"]
    assert saves.list_saves(project)[0]["undone"]
    with pytest.raises(ValueError, match="no save to undo"):
        C.undo_save(project)


def test_undo_refuses_when_files_changed_since_the_save(project):
    remask = _setup(project)
    C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    rp = P.load(project, "R")
    rp.corrections[0].note = "edited after the save"
    P.save(project, rp)
    with pytest.raises(ValueError, match="changed since save"):
        C.undo_save(project)


def test_undo_newest_first(project):
    remask = _setup(project)
    C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    first = saves.list_saves(project)[0]["save_id"]
    C.apply_edit(project, "R", 4, remask, new=_cut_on(project, 4))
    with pytest.raises(ValueError, match="newer saves"):
        C.undo_save(project, first)
    C.undo_save(project)  # the newest
    C.undo_save(project)  # then the first
    assert P.load(project, "R").corrections == []


def test_cli_lists_and_undoes_saves(project):
    from typer.testing import CliRunner

    from turntable2mesh.cli import app

    remask = _setup(project)
    d0 = P.load(project, "R").digest
    C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    r = CliRunner().invoke(app, ["prompt", str(project.root), "--saves"])
    assert r.exit_code == 0 and "R_f005_001_save" in r.output and "can be undone" in r.output
    r = CliRunner().invoke(app, ["prompt", str(project.root), "--undo", "latest"])
    assert r.exit_code == 0 and "verified by hash" in r.output
    assert P.load(project, "R").digest == d0
    r = CliRunner().invoke(app, ["prompt", str(project.root), "--undo", "latest"])
    assert r.exit_code != 0 and "no save to undo" in r.output


def _with_anchors(project, *frames: int, edit_first: bool = False) -> P.RingPrompts:
    """The ring's prompts plus a copy of anchor 0 on each of `frames`; optionally anchor 0
    gets an extra add click."""
    rp = P.load(project, "R").model_copy(deep=True)
    a0 = rp.anchors[0]
    rp.anchors += [a0.model_copy(update={"frame": f}, deep=True) for f in frames]
    if edit_first:
        rp.anchors[0].pos = [*rp.anchors[0].pos, (0.21, 0.31)]
    return rp


def test_anchor_save_id_names_the_edited_anchor_frame(project):
    """CP7c: an anchor save on f14 was listed as `..._f000_..._anchors`."""
    remask = _setup(project)
    pv = C.stage_edit(project, "R", 0, remask, new=_with_anchors(project, 7), anchors=True)
    assert pv.anchor_frames == [7]
    C.commit_edit(project, pv)
    [rec] = saves.list_saves(project)
    assert rec["save_id"] == "R_f007_001_anchors" and rec["anchor_frames"] == [7]
    assert C.load_edits(project)["log"][-1]["frame"] == 7


def test_anchor_save_id_names_every_edited_anchor(project):
    remask = _setup(project)
    new = _with_anchors(project, 9, edit_first=True)
    pv = C.stage_edit(project, "R", 0, remask, new=new, anchors=True)
    C.commit_edit(project, pv)
    assert saves.list_saves(project)[0]["save_id"] == "R_f000+f009_001_anchors"
    # removing the f9 anchor again names f9, not the unchanged f0
    rp = P.load(project, "R")
    rp.anchors = rp.anchors[:1]
    C.commit_edit(project, C.stage_edit(project, "R", 0, remask, new=rp, anchors=True))
    assert saves.list_saves(project)[-1]["save_id"] == "R_f009_002_anchors"


def test_cli_saves_listing_writes_no_prompt_log(project):
    from typer.testing import CliRunner

    from turntable2mesh.cli import app

    remask = _setup(project)
    C.apply_edit(project, "R", 5, remask, new=_cut_on(project, 5))
    logs = project.reports_dir / "logs"
    before = sorted(logs.glob("prompt-*.log")) if logs.exists() else []
    r = CliRunner().invoke(app, ["prompt", str(project.root), "--saves"])
    assert r.exit_code == 0 and "R_f005_001_save" in r.output
    after = sorted(logs.glob("prompt-*.log")) if logs.exists() else []
    assert after == before
