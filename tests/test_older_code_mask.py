"""Masks built with older code are left alone by Process (decided before SAM 2), and in a
project with added photos the rings the solve holds are guarded."""

from __future__ import annotations

import pytest
from test_mask import setup  # noqa: F401 - the synthetic ring with SAM 2 faked

from turntable2mesh.core import prompts as P
from turntable2mesh.core import sources
from turntable2mesh.core.stage import (
    CacheSpec,
    NeedsInput,
    UnitOutput,
    run_cached,
    set_code_changes,
)
from turntable2mesh.stages import mask
from turntable2mesh.stages.ingest import IngestParams


def _prompts(proj, extra=()):
    P.save(proj, P.RingPrompts(ring="A_mid", anchors=[
        P.FramePrompt(frame=0, pos=[(0.5, 0.4), *extra]),
        P.FramePrompt(frame=6, pos=[(0.5, 0.4)])]))  # fmt: skip


def _mask_bytes(proj) -> dict:
    d = mask.ring_dir(proj, "A_mid")
    return {p.relative_to(d): p.read_bytes() for p in sorted(d.rglob("*.png"))}


@pytest.fixture(autouse=True)
def _process_mode(monkeypatch):
    monkeypatch.delenv("TURNTABLE2MESH_CODE_CHANGES", raising=False)
    monkeypatch.delenv("TURNTABLE2MESH_INCLUDE", raising=False)
    yield


def test_older_code_ring_is_left_alone_and_sam2_never_runs(setup, monkeypatch):  # noqa: F811
    proj, calls = setup
    _prompts(proj)
    (first,) = mask.run(proj, gpu=1)
    assert first.status == "done" and calls == ["sam2_rings"]
    before = _mask_bytes(proj)
    # a newer mask version whose SAM 2 part changed too (undeclared: "may")
    monkeypatch.setattr(mask, "VERSION", mask.VERSION + 1)
    monkeypatch.setattr(mask, "SAM_VERSION", mask.SAM_VERSION + 1)
    set_code_changes("skip")  # what `run` and the app's Process use
    (res,) = mask.run(proj, gpu=1)
    assert res.status == "skipped" and calls == ["sam2_rings"]  # SAM 2 didn't run
    assert _mask_bytes(proj) == before
    set_code_changes("skip", ["mask[A_mid]"])  # ticked: made again
    (again,) = mask.run(proj, gpu=1)
    assert again.status == "done" and calls == ["sam2_rings", "sam2_rings"]


def _added_project(proj, monkeypatch, held=("A_mid",), new=()):
    monkeypatch.setattr(sources, "has_added_photos", lambda p: True)
    out = proj.root / "solve.out"
    out.write_bytes(b"s")
    summary = {"ring_inputs": {r: "x" for r in (*held, *new)}, "register": {"new_rings": list(new)}}
    run_cached(proj, CacheSpec("solve", 1, IngestParams(), {}, {}),
               lambda: UnitOutput([out], summary=summary))  # fmt: skip


def test_remasking_every_held_ring_is_refused_before_anything_is_written(setup, monkeypatch):  # noqa: F811
    proj, calls = setup
    _prompts(proj)
    mask.run(proj, gpu=1)
    before = _mask_bytes(proj)
    _added_project(proj, monkeypatch)
    _prompts(proj, extra=[(0.45, 0.45)])  # an edit: the ring's inputs change
    with pytest.raises(NeedsInput, match="every ring the solve holds .*--replace-held"):
        mask.run(proj, gpu=1)
    assert calls == ["sam2_rings"] and _mask_bytes(proj) == before
    assert not (proj.root / "70_backups").exists()
    (res,) = mask.run(proj, gpu=1, replace_held=True)  # the explicit choice
    assert res.status == "done" and calls == ["sam2_rings", "sam2_rings"]
    (bk,) = (proj.root / "70_backups").iterdir()
    saved = bk / mask.ring_dir(proj, "A_mid").relative_to(proj.root)
    assert {p.relative_to(saved): p.read_bytes() for p in sorted(saved.rglob("*.png"))} == before
    assert (bk / P.prompts_path(proj, "A_mid").relative_to(proj.root)).exists()


def test_some_held_rings_are_backed_up_and_new_rings_are_not_guarded(setup, monkeypatch):  # noqa: F811
    proj, _ = setup
    _prompts(proj)
    mask.run(proj, gpu=1)
    _added_project(proj, monkeypatch, held=("A_mid", "B_mid"), new=("J_level",))
    assert mask.held_rings(proj) == ["A_mid", "B_mid"]
    assert mask.held_guard(proj, ["J_level"]) is None  # a new ring being fixed: no backup
    d = mask.held_guard(proj, ["A_mid", "J_level"])  # B_mid stays held: allowed, backed up
    assert d is not None and (d / mask.ring_dir(proj, "A_mid").relative_to(proj.root)).is_dir()
    with pytest.raises(NeedsInput):
        mask.held_guard(proj, ["B_mid"], covered=["A_mid"])  # with A_mid: all held rings
    monkeypatch.setattr(sources, "has_added_photos", lambda p: False)
    assert mask.held_rings(proj) == []  # no added photos: no guard


def test_add_suggests_stage_commands_when_held_rings_have_older_masks(tmp_path):
    from turntable2mesh.stages import add

    class _P:
        root = tmp_path / "proj"

    lines = add.next_steps(_P, {"old_masks_current": {"A_mid": "code", "B_mid": "done"}})
    text = "\n".join(lines)
    assert " run " not in text and "A_mid keep masks built with older code" in text
    assert f"turntable2mesh fullres {_P.root}" in text and "--gpu 0" in text
    assert add.next_steps(_P, {"old_masks_current": {"A_mid": "done"}}) == [
        f"photos added. next: turntable2mesh run {_P.root} --targets ..."
    ]
