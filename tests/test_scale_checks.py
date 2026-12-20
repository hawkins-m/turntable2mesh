"""[[scale.check]] entries in project.toml: store, list, remove."""

from __future__ import annotations

import json
import tomllib

import pytest
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import scale_checks as SC
from turntable2mesh.core.project import Project

BASE = '# owner note\nname = "x"\n\n[turntable]\ndiameter = "19 cm"  # ruler\n'


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def test_add_appends_and_keeps_everything_else():
    c = SC.ScaleCheck("base bottom diameter", "11.1 cm", "diameter", "base", reliable=True)
    t = SC.add_check(BASE, c)
    assert t.startswith(BASE.rstrip("\n"))  # every earlier line as it was, comments included
    assert SC.load_checks(tomllib.loads(t)) == [c]
    assert SC.load_checks(tomllib.loads(t))[0].mm == pytest.approx(111.0)
    t2 = SC.add_check(t, SC.ScaleCheck("sword length", "13.7 cm"))
    assert [x.name for x in SC.load_checks(tomllib.loads(t2))] == [
        "base bottom diameter",
        "sword length",
    ]
    assert 'kind = "length"' in t2  # the default is written, so the file reads on its own
    assert "reliable = true" in t2 and t2.count("reliable") == 1


def test_add_refuses_bad_entries():
    with pytest.raises(ValueError, match="exists"):
        SC.add_check(SC.add_check(BASE, SC.ScaleCheck("a", "1 cm")), SC.ScaleCheck("a", "2 cm"))
    with pytest.raises(ValueError):
        SC.add_check(BASE, SC.ScaleCheck("a", "17"))  # no unit
    with pytest.raises(ValueError, match="kind"):
        SC.add_check(BASE, SC.ScaleCheck("a", "1 cm", "width"))
    with pytest.raises(ValueError):
        SC.add_check(BASE, SC.ScaleCheck("", "1 cm"))


def test_remove_drops_only_that_block():
    t = BASE
    for name in ("a", "b", "c"):
        t = SC.add_check(t, SC.ScaleCheck(name, "1 cm"))
    t += "\n[later]\nkey = 1  # kept\n"
    out = SC.remove_check(t, "b")
    assert [x.name for x in SC.load_checks(tomllib.loads(out))] == ["a", "c"]
    assert "key = 1  # kept" in out and out.startswith(BASE.rstrip("\n"))
    with pytest.raises(KeyError):
        SC.remove_check(out, "b")


def test_no_checks_is_an_empty_list():
    assert SC.load_checks(tomllib.loads(BASE)) == []


def test_cli_add_list_remove(tmp_path, isolated_config):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    before = proj.project_toml.read_text()
    r = run("scale-check", "add", proj.root, "base top diameter", "9.7 cm",
            "--kind", "diameter", "--part", "base", "--reliable")  # fmt: skip
    assert r.exit_code == 0, r.output
    assert run("scale-check", "add", proj.root, "spear length", "20.7 cm").exit_code == 0
    assert run("scale-check", "add", proj.root, "bad", "20.7").exit_code != 0  # no unit
    assert run("scale-check", "add", proj.root, "spear length", "1 cm").exit_code != 0  # dup
    r = run("scale-check", "list", proj.root, "--json")
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)
    assert [x["name"] for x in rows] == ["base top diameter", "spear length"]
    assert rows[0]["mm"] == pytest.approx(97.0) and rows[0]["reliable"] is True
    r = run("scale-check", "list", proj.root)
    assert "9.7 cm" in r.output and "part base, reliable" in r.output
    assert proj.project_toml.read_text().startswith(before.rstrip("\n"))
    assert run("scale-check", "remove", proj.root, "spear length").exit_code == 0
    assert run("scale-check", "remove", proj.root, "spear length").exit_code != 0
    assert [c.name for c in SC.load_checks(Project.open(proj.root).meta)] == ["base top diameter"]
