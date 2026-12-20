"""`turntable2mesh prepare` / `group` / `status` on a synthetic photo folder."""

from __future__ import annotations

import pytest
from fixtures.synth import write_photo_folder
from typer.testing import CliRunner

from turntable2mesh.cli import EXIT_NEEDS_INPUT, app


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


@pytest.mark.exiftool
def test_prepare_group_confirm_flow(tmp_path, isolated_config, monkeypatch):
    from turntable2mesh import cli

    # GPU steps are tested on their own (test_backdrop, test_previews); here only the flow
    monkeypatch.setattr(cli, "_backdrop", lambda proj, gpu, force: 0)
    monkeypatch.setattr(cli, "_previews_and_prompts_check", lambda proj, g, f: None)
    photos = tmp_path / "photos"
    write_photo_folder(photos, heights=(1.0, 1.8), n_frames=8, size=(240, 160))
    proj = tmp_path / "proj"
    prep = ("prepare", photos, "--project", proj, "--workers", "0")

    r = run(*prep)
    assert r.exit_code == EXIT_NEEDS_INPUT, r.output
    assert "ingest: done" in r.output and "grouping.toml: created" in r.output
    assert "A_mid" in r.output and "B_high" in r.output and "set confirmed = true" in r.output
    toml = proj / "grouping.toml"
    assert "confirmed = false" in toml.read_text()

    # the user edits the file: re-running keeps their version
    text = toml.read_text().replace('id = "A_mid"', 'id = "A_bottom"')
    toml.write_text(text)
    r = run(*prep)
    assert r.exit_code == EXIT_NEEDS_INPUT and "kept (edited)" in r.output
    assert "A_bottom" in r.output

    r = run(*prep, "--yes")
    assert r.exit_code == 0, r.output
    assert "grouping confirmed" in r.output and "confirmed = true" in toml.read_text()
    assert 'id = "A_bottom"' in toml.read_text()  # edits survive confirmation
    r = run(*prep)
    assert r.exit_code == 0 and "ingest: up to date" in r.output and "kept (confirmed)" in r.output

    r = run("status", proj)
    assert r.exit_code == 0 and "confirmed" in r.output and "2 rings" in r.output

    r = run("run", proj)  # no prompts yet: needs input, before any GPU is picked
    assert r.exit_code == EXIT_NEEDS_INPUT
    assert "anchor clicks: A_bottom, B_high  [needs you]" in r.output

    # an invalid edit is reported, not silently replaced
    toml.write_text(toml.read_text().replace("IMG_1007", "IMG_9999"))
    r = run("group", proj)
    assert r.exit_code == 1 and "unknown frame 'IMG_9999'" in r.output
    r = run("group", proj, "--regroup")
    assert r.exit_code == EXIT_NEEDS_INPUT and "replaced (old file saved as" in r.output
    assert list(proj.glob("grouping.toml.bak-*"))

    (photos / "IMG_1001.JPG").write_bytes(b"tampered")
    r = run("status", proj)
    assert r.exit_code == 1 and "refusing to run" in r.output


def test_prepare_default_project_location(tmp_path, isolated_config):
    from turntable2mesh import cli

    photos = tmp_path / "my_set"
    photos.mkdir()
    assert cli._project_root(photos, None) == (tmp_path / "projects" / "my_set").resolve()
