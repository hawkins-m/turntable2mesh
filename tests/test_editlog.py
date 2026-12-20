"""Picker edit log: scripted picker sessions with the fake re-mask give the
expected event lists; `--saves` alone writes nothing; undo and review decisions are logged."""

from __future__ import annotations

from test_autofix import H, W
from test_autofix import project as project  # noqa: F401 (fixture)
from test_correction import CUT, _setup
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import editlog


def _events(pk) -> list[dict]:
    return editlog.read(pk.log.path)


def _brief(evs: list[dict]) -> list[tuple]:
    return [(e["event"], e.get("ring"), e.get("frame")) for e in evs]


def _invoke(*args):
    import logging

    res = CliRunner().invoke(app, [str(a) for a in args])
    root = logging.getLogger()  # the console handler holds the runner's (now closed) stream
    for h in [h for h in root.handlers if getattr(h, "_t2m_console", False)]:
        root.removeHandler(h)
    return res


def _files(project):
    d = editlog.logs_dir(project.reports_dir)
    return sorted(d.iterdir()) if d.exists() else []


def test_saves_alone_writes_nothing_undo_is_logged(project, monkeypatch):
    from turntable2mesh.core import prompts as P
    from turntable2mesh.picker import correction as C

    remask = _setup(project)
    rp = P.load(project, "R")  # a correction save (a cut on frame 5), as the editor makes it
    ed = C.CorrectionEditor.from_prompts(rp, len(C.ring_stems(project, "R")))
    ed.goto(5)
    ed.add_lasso([(x * W, y * H) for x, y in CUT], (W, H), cut=True)
    C.commit_edit(project, C.stage_edit(project, "R", 5, remask, new=ed.to_prompts(rp)))
    before = _files(project)
    r = _invoke("prompt", project.root, "--saves")
    assert r.exit_code == 0, r.output
    assert _files(project) == before  # a listing writes no log of any kind
    r = _invoke("prompt", project.root, "--undo", "latest")
    assert r.exit_code == 0, r.output
    new = [p for p in _files(project) if p not in before and p.suffix == ".jsonl"]
    [ev] = editlog.read(new[0])
    assert (ev["tool"], ev["event"], ev["ring"]) == ("undo", "undo_save", "R")


def test_review_decisions_are_logged(project):
    _setup(project, candidate=True)
    r = _invoke("review", project.root, "--reject", "R:5")
    assert r.exit_code == 0, r.output
    [path] = editlog.all_logs(project.reports_dir, "review")
    [ev] = editlog.read(path)
    assert (ev["event"], ev["ring"], ev["frame"], ev["accept"]) == ("decision", "R", 5, False)
    assert ev["status"] == "rejected" and ev["tool"] == "review"
    r = _invoke("review", project.root)  # a listing: no new log
    assert editlog.all_logs(project.reports_dir, "review") == [path]
