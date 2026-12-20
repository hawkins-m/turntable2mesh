"""core/pipeline.py: every missing step in order, the owner's steps marked, what to run next;
one text for the CLI and the app."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import pipeline
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import MissingStage, NeedsInput, upstream_digest
from turntable2mesh.stages import ingest


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames = [ingest.Frame(stem=f"IMG_{i:04d}", kind="raw", lens_group="g", proxy_size=(300, 200),
                           focal_px=600.0,
                           exif=ingest.ExifInfo(camera="Cam X", lens="Lens 50", focal_mm=50.0))
              for i in range(3)]  # fmt: skip
    ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                           exposure_scale=1, exposure_stat=0, lens_groups={},
                           warning_counts={}, frames=frames)  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    return proj


def _fake_manifest(proj: Project, stage: str, unit: str | None = None) -> None:
    """A finished synthetic unit with one output file."""
    from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached

    out = proj.root / f"{stage}.{unit}.out"
    out.write_text(stage)
    run_cached(proj, CacheSpec(stage, 1, ingest.IngestParams(), {}, {}, unit=unit),
               lambda: UnitOutput([out]))  # fmt: skip


def test_steps_are_in_order_and_needs_point_backwards():
    for s in pipeline.STEPS:
        for n in s.needs:
            assert pipeline.ORDER[n] < pipeline.ORDER[s.key], (s.key, n)
    assert pipeline.closure("export_colmap") == [
        "ingest", "backdrop", "group", "confirm", "previews", "prompts", "mask", "solve",
        "validate",
    ]  # fmt: skip


def test_blocked_text_lists_every_missing_step_and_the_owner_ones(project):
    text = pipeline.blocked_text(project, "export_colmap")
    lines = text.splitlines()
    assert lines[0] == "blocked: 10 steps have not run, in pipeline order:"
    assert [ln.split(". ", 1)[1].split(":")[0].split("  ")[0] for ln in lines[1:-1]] == [
        "ingest", "backdrop", "group", "confirm the grouping", "previews", "anchor clicks",
        "mask", "solve", "validate", "export (colmap)",
    ]  # fmt: skip
    assert "confirm the grouping  [needs you]" in text and "anchor clicks  [needs you]" in text
    assert lines[-1] == f"next: ingest: turntable2mesh ingest {project.root}"
    for st in ("ingest", "backdrop", "group", "previews"):
        _fake_manifest(project, st)
    text = pipeline.blocked_text(project, "export_colmap", action="COLMAP export")
    assert text.startswith("can't start COLMAP export yet: 6 steps")
    assert text.splitlines()[-1].startswith("next: confirm the grouping (needs you): the app's")


def test_nothing_missing_is_none(project):
    for st in ("ingest",):
        _fake_manifest(project, st)
    assert pipeline.blocked_text(project, "backdrop", include_target=False) is None
    assert pipeline.blocked_text(project, "backdrop").count("\n") == 2  # backdrop itself only


def test_upstream_digest_raises_the_full_list_lazily(project):
    with pytest.raises(MissingStage) as ei:
        upstream_digest(project, "validate")
    assert isinstance(ei.value, NeedsInput)
    text = str(ei.value)
    assert text.startswith("blocked: 9 steps") and "  9. validate" in text
    with pytest.raises(NeedsInput, match="stage 'mesh_scale' has not run yet"):
        upstream_digest(project, "mesh_scale")  # not a pipeline step: the old one-liner


def test_cli_prints_the_list(project):
    _fake_manifest(project, "ingest")
    r = CliRunner().invoke(app, ["validate", str(project.root)])
    assert r.exit_code == 3, r.output
    assert "1. backdrop" in r.output and "anchor clicks  [needs you]" in r.output
    assert "next: backdrop: turntable2mesh backdrop" in r.output


def test_process_screen_lists_every_step_in_pipeline_order():
    pytest.importorskip("PySide6")
    from turntable2mesh.app.window import ProcessScreen

    keys = [ProcessScreen.STEP_KEYS.get(n, a[0]) for n, a in ProcessScreen.COMMANDS]
    jobs = [s.key for s in pipeline.STEPS if not s.owner]
    assert keys == jobs  # every non-owner step, same order


def test_app_pre_check_is_the_cli_text(project):
    pytest.importorskip("PySide6")
    from turntable2mesh.app.window import blocked_reason

    assert blocked_reason(project.root, "solve", "solve") == pipeline.blocked_text(
        project, "solve", action="solve", include_target=False
    )
    assert blocked_reason(project.root, "nonsense", "x") is None
