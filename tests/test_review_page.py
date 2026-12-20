"""Review stopgaps (owner, 2026-11-09): undone-round items hidden, repeats merged, comma form
for --accept / --reject, and the HTML review page."""

from __future__ import annotations

from test_autofix import project as project  # noqa: F401 (fixture)
from test_correction import _setup
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import prompts as P
from turntable2mesh.stages import autofix


def _item(ring, frame, kind, rnd, **kw):
    return {"ring": ring, "frame": frame, "kind": kind, "round": rnd} | kw


def test_undone_round_items_are_hidden_and_repeats_merged():
    """Figure CP7b: round 2 was undone, but its items stayed in the report, so A_mid:1 and
    C_low:10 were listed twice and B_mid:4/9 offered round-2 candidates."""
    clicks, cand = "clicks near turntable", "possible turntable"
    rep = {
        "rounds": [
            {"round": 0},
            {"round": 1, "outcome": "kept (142 -> 111 flagged)"},
            {"round": 2, "outcome": "no improvement (111 -> 111): round undone"},
        ],
        "review": [
            _item("A_mid", 1, clicks, 1),
            _item("B_mid", 5, cand, 1, candidate="c5.png"),
            _item("A_mid", 1, clicks, 2),
            _item("B_mid", 4, cand, 2, candidate="c4.png"),
        ],
    }
    got = [(r["ring"], r["frame"], r["kind"], r["round"]) for r in autofix.report_review(rep)]
    assert got == [("A_mid", 1, clicks, 1), ("B_mid", 5, cand, 1)]
    # both rounds kept (GPU set): the same item once, the latest round's
    rep["rounds"][2]["outcome"] = "kept (90 -> 90 flagged)"
    got = [(r["frame"], r["round"]) for r in autofix.report_review(rep)]
    assert sorted(got) == [(1, 2), (4, 2), (5, 1)]
    # a failed gate restores round 0: nothing from any round up to it applies
    rep["rounds"][2]["outcome"] = "gate failed: restored the pre-correction masks and solve"
    assert autofix.report_review(rep) == []
    assert autofix.report_review(None) == []


def _cli(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def test_comma_form_decides_every_frame(project):
    _setup(project, candidate=True, clicks_item=True)  # candidate on 5, clicks item on 4
    res = _cli("review", project.root, "--reject", "R:4,5")
    assert res.exit_code == 0, res.output
    st = {r["frame"]: r["status"] for r in autofix.review_items(project)}
    assert st == {4: "rejected", 5: "rejected"}


def test_bad_comma_item_decides_nothing(project):
    _setup(project, candidate=True, clicks_item=True)
    for bad in ("R:5,x", "R:", "5"):
        res = _cli("review", project.root, "--accept", "R:5", "--reject", bad)
        assert res.exit_code == 1 and "RING:FRAME" in res.output, res.output
    assert all(r["status"] == "pending" for r in autofix.review_items(project))
    assert P.load(project, "R").corrections == []


def test_sheet_lists_every_pending_item_with_its_commands(project):
    _setup(project, candidate=True, clicks_item=True)
    res = _cli("review", project.root, "--sheet")
    assert res.exit_code == 0, res.output
    page = project.reports_dir / "review" / "index.html"
    text = page.read_text()
    assert "2 pending: 1 candidates" in text
    assert text.index("Candidates") < text.index("R:5") < text.index("Clicks near the turntable")
    assert "--accept R:5</code>" in text and "--reject R:5</code>" in text
    assert "--reject R:4</code>" in text  # clicks item without a candidate
    assert "restores the corrections on f8" in text
    imgs = sorted(p.name for p in page.parent.glob("*.jpg"))
    assert imgs == [
        "R_4_clicks.jpg",
        "R_5_cand.jpg",
        "R_5_cand_zoom.jpg",
        "R_5_cur.jpg",
        "R_5_cur_zoom.jpg",
    ]
    for name in imgs:
        assert f"src='{name}'" in text
    # deciding removes the item from the next page
    _cli("review", project.root, "--reject", "R:5")
    _cli("review", project.root, "--sheet")
    text = page.read_text()
    assert "R:5" not in text and "1 pending" in text


def test_zoom_centres_on_the_rim_gain_not_the_whole_change():
    """CP7b limit: a candidate that restores a big part and touches the rim zoomed on the
    whole object. The zoom now centres on what it adds in the rim band (why it's in review)."""
    import numpy as np

    from turntable2mesh.qa.review_page import zoom_box

    h, w = 600, 900
    cur = np.zeros((h, w), bool)
    cand = cur.copy()
    cand[50:250, 50:350] = True  # a restored part, far from the rim
    cand[500:510, 700:720] = True  # a small gain in the rim band
    band = np.zeros((h, w), bool)
    band[480:540, 600:880] = True
    box, what = zoom_box(cur, cand, band)
    assert what == "rim gain" and box[0] > 400 and box[1] > 300  # bottom right only
    box, what = zoom_box(cur, cand, None)  # no turntable fit: everything that changed
    assert what == "all changes" and box[0] < 100
    assert zoom_box(cur, cur, band) == (None, "")


def test_accepting_an_item_from_an_undone_round_is_refused(project):
    """Figure CP7b: the owner accepted B_mid:4 and :9, candidates of the undone round 2,
    before stale items were hidden. Even if such an item turns up, accept refuses it."""
    import json

    _setup(project, candidate=True)  # round-1 candidate on 5 (valid)
    rp = autofix.report_dir(project) / "autofix.json"
    rep = json.loads(rp.read_text())
    stale = dict(rep["review"][0], frame=9, stem="IMG_0009", round=2)
    rep["review"].append(stale)
    rep["rounds"] = [
        {"round": 1, "outcome": "kept (3 -> 2 flagged)"},
        {"round": 2, "outcome": "no improvement (2 -> 2): round undone"},
    ]
    rp.write_text(json.dumps(rep))
    assert [r["frame"] for r in autofix.review_items(project)] == [5]  # hidden
    res = _cli("review", project.root, "--accept", "R:9")
    assert res.exit_code == 1 and "round 2, which was undone" in res.output, res.output
    assert P.load(project, "R").corrections == []  # nothing restored
    assert not autofix.decisions_path(project).exists()
    assert autofix.decide(project, "R", 5, accept=True)["status"] == "accepted"  # valid one


def test_new_review_list_archives_decisions_and_marks_previous_ones(project):
    """Owner, 2026-11-09: a new autofix run starts a fresh review list; an item on a frame
    decided in the archived list is marked "previously accepted / kept on <date>" as
    information, and stays pending."""
    import json
    from datetime import date

    _setup(project, candidate=True, clicks_item=True)  # candidate on 5, clicks on 4
    _cli("review", project.root, "--accept", "R:5", "--reject", "R:4")
    old = json.loads(autofix.decisions_path(project).read_text())
    assert all(v["date"] == date.today().isoformat() for v in old.values())
    arch = autofix.archive_decisions(project)
    assert arch is not None and not autofix.decisions_path(project).exists()
    saved = json.loads(arch.read_text())
    assert saved["decisions"] == old and len(saved["items"]) == 2
    # the "new run" lists items on the same frames again: pending, with the old decision as
    # information only
    st = {
        r["frame"]: (r["status"], autofix.previously_text(r)) for r in autofix.review_items(project)
    }
    today = date.today().isoformat()
    assert st == {
        5: ("pending", f"previously accepted on {today}"),
        4: ("pending", f"previously kept on {today}"),
    }
    out = _cli("review", project.root).output
    assert f"[previously accepted on {today}]" in out and "2 pending, 0 decided" in out
    _cli("review", project.root, "--sheet")
    page = (project.reports_dir / "review" / "index.html").read_text()
    assert f"previously kept on {today} (information, not a decision)" in page
    # nothing to archive: no new file
    assert autofix.archive_decisions(project) is None


def test_archive_dates_legacy_decisions_and_takes_correction_items(project):
    import json
    import os

    _setup(project, candidate=True)
    p = autofix.decisions_path(project)
    p.write_text(json.dumps({"R:5:possible turntable": {"status": "rejected"}}))  # no date
    os.utime(p, (1762646400, 1762646400))  # 2025-11-09 UTC
    autofix.edits_path(project).write_text(
        json.dumps({"items": [{"ring": "R", "frame": 8, "kind": autofix.OUTSIDE_KIND}], "log": [1]})
    )
    arch = json.loads(autofix.archive_decisions(project).read_text())
    assert arch["decisions"]["R:5:possible turntable"]["date"].startswith("2025-11-0")
    assert [r["frame"] for r in arch["items"]] == [5, 8]
    edits = json.loads(autofix.edits_path(project).read_text())
    assert edits == {"items": [], "log": [1]}  # the log stays, its review items are archived


def test_autofix_run_archives_but_a_cached_run_does_not(project):
    from test_autofix import World, fake_steps, prepare

    world = World(drop={4})
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.decisions_path(project).write_text(
        '{"R:1:clicks near turntable": {"status": "rejected"}}'
    )
    autofix.run(project, 0, steps=steps)
    assert not autofix.decisions_path(project).exists()
    assert len(list(project.root.glob("review.*.json"))) == 1
    autofix.decisions_path(project).write_text(
        '{"R:4:clicks near turntable": {"status": "rejected"}}'
    )
    assert autofix.run(project, 0, steps=steps).status == "cached"
    assert autofix.decisions_path(project).exists()  # an up-to-date stage keeps the decisions
