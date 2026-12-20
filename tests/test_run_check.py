"""`run --check`: the shared chain (mask, solve with the base-fit second pass, validate, audit,
autofix), then the flag list, and stop: no COLMAP export, no fullres, no targets. Same exit
codes as run; the last line counts the frames needing a human. Fake stages."""

from __future__ import annotations

import pytest
from test_targets import _result, fake_run  # noqa: F401 (fixture)
from typer.testing import CliRunner

from turntable2mesh.cli import app, needs_human

FLAGS = {"frames": [{"stem": "a", "A": {"x": 1}}, {"stem": "b", "B": {"x": 1}},
                    {"stem": "c", "A": {"x": 1}, "B": {"x": 1}}, {"stem": "d", "C": {"x": 1}},
                    {"stem": "e", "P": {"misfit": 2}}]}  # fmt: skip


@pytest.fixture
def check_run(fake_run, monkeypatch):  # noqa: F811 (the imported fixture)
    from turntable2mesh.exporters import photocatch
    from turntable2mesh.stages import flags, mask

    proj, calls = fake_run
    monkeypatch.setattr(flags, "load", lambda p: FLAGS)

    def no_target(*a, **kw):
        raise AssertionError("a target ran")

    monkeypatch.setattr(photocatch, "run_project", no_target)
    monkeypatch.setattr(mask, "base_fit_pending", lambda p: False)
    return proj, calls


def test_needs_human_counts_a_and_b():
    assert needs_human(FLAGS) == 3 and needs_human(None) == 0 and needs_human({}) == 0


def test_check_runs_the_chain_and_the_flags_only(check_run):
    proj, calls = check_run
    r = CliRunner().invoke(app, ["run", str(proj.root), "--check"])
    assert r.exit_code == 0, r.output
    assert [c for c in calls if c != "validate"] == ["mask", "solve", "audit", "autofix", "flags"]
    assert "validate" in calls and "export" not in calls and "fullres" not in calls
    last = r.output.strip().splitlines()[-1]
    assert last.startswith("check done: 3 frames flagged as needing a human")
    assert "gate passed" in r.output
    assert not list((proj.reports_dir / "logs").glob("run-targets-*.json"))  # no targets


def test_check_takes_the_base_fit_second_pass(check_run, monkeypatch):
    from turntable2mesh.stages import mask

    proj, calls = check_run
    pending = iter([True])
    monkeypatch.setattr(mask, "base_fit_pending", lambda p: next(pending, False))
    r = CliRunner().invoke(app, ["run", str(proj.root), "--check"])
    assert r.exit_code == 0, r.output
    assert [c for c in calls if c != "validate"] == ["mask", "solve", "mask", "solve", "audit",
                                                     "autofix", "flags"]  # fmt: skip


def test_check_failed_gate_still_writes_flags_and_exits_2(check_run, monkeypatch):
    from turntable2mesh.stages import validate

    proj, calls = check_run
    monkeypatch.setattr(validate, "run", lambda p, force=False:
                        _result("validate", None, {"gate": {"pass": False}}))  # fmt: skip
    r = CliRunner().invoke(app, ["run", str(proj.root), "--check"])
    assert r.exit_code == 2, r.output
    assert "flags" in calls and "export" not in calls
    assert "check done: 3 frames flagged" in r.output and "gate FAILED" in r.output


def test_check_failed_gate_without_a_model(check_run, monkeypatch):
    from turntable2mesh.stages import flags, validate

    proj, calls = check_run
    monkeypatch.setattr(validate, "run", lambda p, force=False:
                        _result("validate", None, {"gate": {"pass": False}}))  # fmt: skip

    def no_model(p, force=False):
        raise RuntimeError("no solved model")

    monkeypatch.setattr(flags, "run", no_model)
    r = CliRunner().invoke(app, ["run", str(proj.root), "--check"])
    assert r.exit_code == 2, r.output
    assert "check done: no flag list" in r.output


def test_check_needs_input_exits_3(check_run, monkeypatch):
    from turntable2mesh.core import prompts

    proj, calls = check_run
    monkeypatch.setattr(prompts, "missing", lambda p, rings: ["A"])
    r = CliRunner().invoke(app, ["run", str(proj.root), "--check"])
    assert r.exit_code == 3 and calls == []


def test_check_refuses_targets(check_run):
    proj, calls = check_run
    r = CliRunner().invoke(app, ["run", str(proj.root), "--check", "--targets", "colmap"])
    assert r.exit_code == 1 and "--check makes no outputs" in r.output and calls == []
