"""Data fingerprints: what a downstream unit records for an upstream unit
ignores run-variable data (report files, logs, timing fields), old-formula digests keep
working, and a re-run that produces the same data keeps units built on it done."""

from __future__ import annotations

import json

import pytest

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    Digest,
    UnitOutput,
    data_digest_of,
    digest_set,
    freshness,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages.ingest import IngestParams


class P(IngestParams):
    pass


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def _export(project, data: bytes, wall: float, version: int = 1, extra: dict | None = None):
    """A fullres-like unit: one data file plus the provenance report with a timing in it."""
    d = project.root / "60_exports" / "fullres"
    d.mkdir(parents=True, exist_ok=True)

    def body():
        (d / "images").mkdir(exist_ok=True)
        (d / "images" / "a.jpg").write_bytes(data)
        rep = {"frames": 1, "wall_clock_s": wall, **(extra or {})}
        (d / "manifest.json").write_text(json.dumps(rep))
        return UnitOutput([d / "images", d / "manifest.json"])

    return run_cached(project, CacheSpec("export", version, P(), {}, {}, unit="fullres"), body)


def _downstream_spec(project):
    return CacheSpec("mesh_import", 1, P(), {"fullres": upstream_digest(project, "export",
                                                                         "fullres")}, {},
                     unit="nearest")  # fmt: skip


def _downstream(project, old_form: bool = False):
    spec = _downstream_spec(project)
    if old_form:  # as recorded before 2026-11-20: the upstream's old-formula output digest
        old = load_manifest(project, "export", "fullres").output_digest
        spec = CacheSpec(spec.stage, 1, P(), {"fullres": old}, {}, unit="nearest")
    out = project.root / "mesh.out"
    out.write_text("mesh")
    run_cached(project, spec, lambda: UnitOutput([out]))


def test_what_the_fingerprint_leaves_out(project):
    from turntable2mesh.core.stage import FileRecord

    def rec(sha):
        return FileRecord(sha256=sha, size=1, mtime_ns=1)

    base = {"60_exports/fullres/images/a.jpg": rec("aa")}
    fp = data_digest_of(project, base)
    with_reports = base | {"60_exports/fullres/manifest.json": rec("r1"),
                           "60_exports/colmap/manifest.json": rec("r2"),
                           "60_exports/splat-brush/rgba/brush.log": rec("l1")}  # fmt: skip
    assert data_digest_of(project, with_reports) == fp  # reports and logs don't count
    assert data_digest_of(project, {"60_exports/fullres/images/a.jpg": rec("bb")}) != fp
    # timing fields of a JSON output don't count; other fields do
    r = project.root / "60_exports" / "splat-brush" / "rgba"
    r.mkdir(parents=True)
    rel = "60_exports/splat-brush/rgba/result.json"
    fps = []
    for doc in (
        {"psnr": 30.1, "wall_clock_s": 12.0, "training": {"steps": 9, "train_s": 5.0}},
        {"psnr": 30.1, "wall_clock_s": 99.0, "training": {"steps": 9, "train_s": 7.0}},
        {"psnr": 30.2, "wall_clock_s": 99.0, "training": {"steps": 9, "train_s": 7.0}},
    ):
        (r / "result.json").write_text(json.dumps(doc))
        fps.append(data_digest_of(project, {rel: rec("whatever")}))
    assert fps[0] == fps[1] != fps[2]


def test_identical_rerun_keeps_downstream_done(project):
    """The binchoutan case: a re-run (new stage version, new timings, a provenance block
    added to the report) produces the same data; the unit built on it stays done."""
    _export(project, b"pixels", wall=286.0)
    _downstream(project)
    assert freshness(project, _downstream_spec(project)) == "done"
    first = load_manifest(project, "export", "fullres")
    _export(project, b"pixels", wall=297.8, version=3, extra={"masks": {"upsample": "nearest"}})
    m = load_manifest(project, "export", "fullres")
    assert m.output_digest != first.output_digest  # the old formula sees the report change
    assert m.data_digest == first.data_digest  # the data fingerprint doesn't
    assert first.output_digest in m.same_data_as
    assert freshness(project, _downstream_spec(project)) == "done"


def test_old_form_inputs_still_match_and_survive_a_rerun(project):
    """Manifests from before the change recorded the old formula: still done, and still done
    after the upstream re-runs with the same data (no migration run needed)."""
    _export(project, b"pixels", wall=1.0)
    _downstream(project, old_form=True)
    stored = load_manifest(project, "mesh_import", "nearest").inputs["fullres"]
    assert stored == load_manifest(project, "export", "fullres").output_digest
    assert freshness(project, _downstream_spec(project)) == "done"
    _export(project, b"pixels", wall=2.0, version=2)  # same data, new timing and version
    assert freshness(project, _downstream_spec(project)) == "done"
    # run_cached agrees with status: the unit is skipped, not re-run
    out = project.root / "mesh.out"
    res = run_cached(project, _downstream_spec(project), lambda: UnitOutput([out]))
    assert res.status == "cached"


def test_changed_data_makes_downstream_stale(project):
    _export(project, b"pixels", wall=1.0)
    _downstream(project, old_form=True)
    _export(project, b"other pixels", wall=1.0, version=2)
    m = load_manifest(project, "export", "fullres")
    assert m.same_data_as == []
    assert freshness(project, _downstream_spec(project)) == "stale"


def test_digest_set_accepts_the_all_old_form():
    a, b = Digest("newA", {"oldA"}, old="oldA"), Digest("newB", {"oldB"}, old="oldB")
    s = digest_set({"A": a, "B": b})
    from turntable2mesh.core.hashing import digest

    assert str(s) == digest({"A": "newA", "B": "newB"})
    assert digest({"A": "oldA", "B": "oldB"}) in s.accepted


def test_status_reads_old_and_new_forms_the_same(project):
    from turntable2mesh.core.status import unit_states

    _export(project, b"pixels", wall=1.0)
    _downstream(project, old_form=True)
    assert unit_states(project)[("mesh_import", "nearest")].state == "done"
    _export(project, b"pixels", wall=5.0, version=2)
    assert unit_states(project)[("mesh_import", "nearest")].state == "done"
    _export(project, b"changed", wall=5.0, version=3)
    st = unit_states(project)[("mesh_import", "nearest")]
    assert st.state == "stale" and st.kind == "inputs"


QA_HEAD = "frame,stem,area,flag_a,qa_a_blob_bbox,window_px,flag_w\n"


def _mask_unit(project, mask_bytes: bytes, window: str, version: int = 1, cuts: str = ""):
    """A mask-like unit: one mask, the QA folder (qa.csv with window columns, sheets) and,
    optionally, frame_cuts.csv (read by the full-res export)."""
    m = project.root / "20_masks" / "R" / "final"
    q = project.root / "50_reports" / "masks" / "R"

    def body():
        m.mkdir(parents=True, exist_ok=True)
        q.mkdir(parents=True, exist_ok=True)
        (m / "F001.png").write_bytes(mask_bytes)
        flag_w = "True" if window and int(window) > 50 else "False"
        (q / "qa.csv").write_text(QA_HEAD + f"0,F001,1234,False,,{window},{flag_w}\n")
        (q / "contact_sheet.jpg").write_bytes(b"sheet " + window.encode())
        (q / "flagged_sheet.jpg").write_bytes(b"flagged " + window.encode())
        paths = [m, q / "qa.csv", q / "contact_sheet.jpg", q / "flagged_sheet.jpg"]
        if cuts:
            (q / "frame_cuts.csv").write_text(cuts)
            paths.append(q / "frame_cuts.csv")
        return UnitOutput(paths)

    return run_cached(project, CacheSpec("mask", version, P(), {}, {}, unit="R"), body)


def _solve_spec(project):
    return CacheSpec("solve", 1, P(), {"masks": upstream_digest(project, "mask", "R")}, {})


def _solve(project):
    out = project.root / "solve.out"
    out.write_text("model")
    run_cached(project, _solve_spec(project), lambda: UnitOutput([out]))


def test_mask_qa_window_columns_and_sheets_dont_count(project):
    """The msigeforcegtx1060-cp7b case: a correction save leaves qa.csv's window columns
    empty, a plain mask run fills them; same masks, so the solve stays done."""
    _mask_unit(project, b"mask", window="")
    _solve(project)
    first = load_manifest(project, "mask", "R")
    _mask_unit(project, b"mask", window="120", version=2)
    m = load_manifest(project, "mask", "R")
    assert m.output_digest != first.output_digest  # the files did change
    assert m.data_digest == first.data_digest  # the data the solve reads did not
    assert freshness(project, _solve_spec(project)) == "done"


def test_mask_qa_parts_other_stages_read_still_count(project):
    _mask_unit(project, b"mask", window="", cuts="cut,applied\n")
    _solve(project)
    _mask_unit(project, b"mask", window="", cuts="cut,flagged\n", version=2)  # full-res reads it
    assert freshness(project, _solve_spec(project)) == "stale"
    _solve(project)
    q = project.root / "50_reports" / "masks" / "R" / "qa.csv"
    _mask_unit(project, b"mask", window="", cuts="cut,flagged\n", version=3)
    q.write_text(q.read_text().replace(",False,,", ",True,[1,2,3,4],"))  # flags reads flag_a
    from turntable2mesh.core.stage import FileRecord

    m = load_manifest(project, "mask", "R")
    rel = "50_reports/masks/R/qa.csv"
    recs = dict(m.outputs) | {rel: FileRecord(sha256="changed", size=1, mtime_ns=1)}
    assert data_digest_of(project, recs) != m.data_digest
    _mask_unit(project, b"other mask", window="", cuts="cut,flagged\n", version=4)
    assert freshness(project, _solve_spec(project)) == "stale"  # masks changed: stale


def test_a_fingerprint_from_before_the_qa_change_survives(project, monkeypatch):
    """Downstream units recorded the mask unit's fingerprint under the formula before the QA
    exclusion: they stay done as they are, and after a re-run of the same data."""
    import turntable2mesh.core.stage as S

    real = S.data_digest_of
    monkeypatch.setattr(S, "data_digest_of", lambda pr, o, before_mask_qa=False: real(pr, o, True))
    _mask_unit(project, b"mask", window="")
    _solve(project)
    stored = load_manifest(project, "mask", "R").data_digest
    monkeypatch.setattr(S, "data_digest_of", real)
    assert freshness(project, _solve_spec(project)) == "done"  # read as stored
    _mask_unit(project, b"mask", window="77", version=2)
    m = load_manifest(project, "mask", "R")
    assert m.data_digest != stored and stored in m.same_data_as
    assert freshness(project, _solve_spec(project)) == "done"
    # a manifest from before stored fingerprints: the old formula is accepted too
    m2 = m.model_copy(update={"data_digest": "", "same_data_as": []})
    assert real(project, m2.outputs, True) in S.accepted_digests(project, m2)
