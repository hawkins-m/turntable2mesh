"""Stage caching: skip when unchanged, re-run on param/input/output changes, crash safety."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    NeedsInput,
    UnitOutput,
    freshness,
    load_manifest,
    manifest_path,
    run_cached,
    upstream_digest,
)


class P(BaseModel):
    factor: int = 2


@pytest.fixture
def project(tmp_path, isolated_config):
    src = tmp_path / "photos"
    src.mkdir()
    return Project.create(tmp_path / "proj", src)


def make_stage(project, calls):
    """Toy two-stage pipeline: 'a' writes a.txt from an input file, 'b' doubles it."""
    inp = project.root / "input.txt"

    def run_a(params: P, force=False):
        spec = CacheSpec("a", 1, params, {"input": inp.read_text()}, {"tool": "1.0"})

        def body():
            calls.append("a")
            out = project.root / "out_a" / "a.txt"
            out.parent.mkdir(exist_ok=True)
            out.write_text(str(int(inp.read_text()) * params.factor))
            return UnitOutput([out.parent], summary={"value": out.read_text()})

        return run_cached(project, spec, body, force=force)

    def run_b(params: P):
        spec = CacheSpec("b", 1, params, {"a": upstream_digest(project, "a")}, {})

        def body():
            calls.append("b")
            a = (project.root / "out_a" / "a.txt").read_text()
            out = project.root / "b.txt"
            out.write_text(str(int(a) * 2))
            return UnitOutput([out])

        return run_cached(project, spec, body)

    inp.write_text("3")
    return run_a, run_b


def test_second_run_is_cached(project):
    calls = []
    run_a, run_b = make_stage(project, calls)
    assert run_a(P()).status == "done"
    assert run_b(P()).status == "done"
    assert run_a(P()).status == "cached"
    assert run_b(P()).status == "cached"
    assert calls == ["a", "b"]
    assert (project.root / "b.txt").read_text() == "12"


def test_param_change_reruns_downstream_only_when_output_changes(project):
    calls = []
    run_a, run_b = make_stage(project, calls)
    run_a(P())
    run_b(P())
    run_a(P(factor=5))  # a's output changes -> b's input digest changes
    assert run_b(P()).status == "done"
    assert (project.root / "b.txt").read_text() == "30"
    assert calls == ["a", "b", "a", "b"]


def test_edited_input_invalidates(project):
    calls = []
    run_a, _ = make_stage(project, calls)
    run_a(P())
    (project.root / "input.txt").write_text("4")
    assert run_a(P()).status == "done"
    assert calls == ["a", "a"]


def test_modified_or_deleted_output_is_stale(project):
    calls = []
    run_a, _ = make_stage(project, calls)
    run_a(P())
    out = project.root / "out_a" / "a.txt"
    out.write_text("999")
    spec = CacheSpec("a", 1, P(), {"input": "3"}, {"tool": "1.0"})
    assert freshness(project, spec) == "stale"
    assert run_a(P()).status == "done"
    out.unlink()
    assert freshness(project, spec) == "stale"


def test_failed_unit_leaves_no_manifest(project):
    spec = CacheSpec("c", 1, P(), {}, {})
    ok = project.root / "c.txt"
    ok.write_text("x")
    run_cached(project, spec, lambda: UnitOutput([ok]))
    assert manifest_path(project, "c").exists()

    def boom():
        raise RuntimeError("crash mid-way")

    with pytest.raises(RuntimeError):
        run_cached(project, spec, boom, force=True)
    assert not manifest_path(project, "c").exists()
    assert freshness(project, spec) == "missing"


def test_manifest_round_trip_and_relative_paths(project):
    calls = []
    run_a, _ = make_stage(project, calls)
    run_a(P())
    m = load_manifest(project, "a")
    assert m is not None
    assert list(m.outputs) == ["out_a/a.txt"]
    assert m.params == {"factor": 2}
    raw = json.loads(manifest_path(project, "a").read_text())
    assert str(project.root) not in json.dumps(raw)


def test_upstream_missing_needs_input(project):
    with pytest.raises(NeedsInput):
        upstream_digest(project, "nothing")


def test_per_unit_manifests(project):
    for ring in ("R0", "R1"):
        f = project.root / f"{ring}.txt"
        f.write_text(ring)
        spec = CacheSpec("mask", 1, P(), {}, {}, unit=ring)
        run_cached(project, spec, lambda f=f: UnitOutput([f]))
    assert manifest_path(project, "mask", "R0").name == "mask.R0.json"
    assert load_manifest(project, "mask", "R1").unit == "R1"
