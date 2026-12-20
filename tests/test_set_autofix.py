"""`set params.autofix.<key>`: the autofix section (not a target) validated by the autofix
stage's own params model, stored in project.toml [params.autofix], removable with --unset.
Synthetic project."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import settings as S
from turntable2mesh.core.project import Project
from turntable2mesh.stages import autofix


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def test_autofix_section_uses_the_stage_model():
    assert S.param_model("autofix") is autofix.AutofixParams
    assert "params.autofix.time_limit_minutes" in S.param_names()
    assert S.parse_param("params.autofix.time_limit_minutes", ["120"]) == (
        "autofix", "time_limit_minutes", 120.0)  # fmt: skip


def test_set_read_back_refuse_and_unset(project):
    before = project.project_toml.read_text()
    r = run("set", project.root, "params.autofix.time_limit_minutes", "120", "--json")
    assert r.exit_code == 0, r.output
    assert json.loads(r.output) == {"params.autofix.time_limit_minutes": 120.0}
    text = project.project_toml.read_text()
    assert "[params.autofix]" in text and "time_limit_minutes = 120" in text
    assert all(ln in text for ln in before.splitlines() if ln.startswith("#"))  # comments kept
    proj = Project.open(project.root)
    assert autofix.params_for(proj).time_limit_minutes == 120.0
    assert S.current(proj)["params.autofix.time_limit_minutes"] == 120.0
    r = run("set", project.root, "--json")
    assert json.loads(r.output)["params.autofix.time_limit_minutes"] == 120.0
    r = run("set", project.root, "params.autofix.time_limit_minutes", "two hours")
    assert r.exit_code != 0 and "time_limit_minutes" in r.output
    assert run("set", project.root, "params.autofix.no_such_key", "1").exit_code != 0
    assert autofix.params_for(Project.open(project.root)).time_limit_minutes == 120.0
    r = run("set", project.root, "params.autofix.time_limit_minutes", "--unset")
    assert r.exit_code == 0, r.output
    proj = Project.open(project.root)
    assert autofix.params_for(proj).time_limit_minutes == 90.0
    assert "params.autofix.time_limit_minutes" not in S.current(proj)
