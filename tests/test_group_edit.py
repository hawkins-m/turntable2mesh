"""Slice S5b: grouping.toml edits that keep comments, validate, back up, and keep clicks on their
photos (`stages/group_edit.py`, `turntable2mesh group-edit`). Synthetic projects only."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.core.project import Project
from turntable2mesh.stages import group_edit as GE
from turntable2mesh.stages import ingest
from turntable2mesh.stages.group import parse_grouping

TOML = """# test grouping: the owner's header comment
confirmed = true

# A_high: first ring
[[ring]]
id = "A_high"
side = "A"
height = "high"
mode = "video"
solve = true
frames = ["F001-F004"]
# 4 frames, camera elevation ~30°
# PCB up

[[ring]]
id = "A_low"
side = "A"
height = "high"
mode = "video"
solve = false
frames = ["F005-F007"]  # blurry ring
continues = "A_high"

[[ring]]
id = "B_high"
side = "B"
height = "low"
mode = "video"
solve = true
continues = "A_low"
frames = ["F009-F012"]
# heatsink up

# Capture aids: a loose section comment

# a note above the aid
[[aid]]
kind = "clean_plate"
frames = ["F013"]
ring = "B_high"

[[excluded]]
frames = ["F008"]
reason = "too dark"
"""


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames = [ingest.Frame(stem=f"F{i:03d}", kind="raw", lens_group="g", proxy_size=(320, 212),
                           ml=f"10_proxy/ml/F{i:03d}.jpg", exif=ingest.ExifInfo())
              for i in range(1, 14)]  # fmt: skip
    ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                           exposure_scale=1, exposure_stat=0, lens_groups={},
                           warning_counts={}, frames=frames)  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    proj.grouping_toml.write_text(TOML)
    proj.prompts_dir.mkdir(parents=True, exist_ok=True)
    return proj


def frames_of(proj: Project) -> list:
    return ingest.load_frames(proj).frames


def edit(proj: Project, action: str, *args: str, confirm: bool = False, **kw) -> GE.Edit:
    ed = GE.plan(proj, action, list(args), **kw)
    GE.apply(proj, ed, confirm=confirm)
    return ed


def clicks(proj: Project, ring: str, *frames: int) -> None:
    anchors = [P.FramePrompt(frame=k, pos=[(0.5, 0.5)]) for k in frames]
    P.save(proj, P.RingPrompts(ring=ring, anchors=anchors))


def grouping(proj: Project):
    return parse_grouping(proj.grouping_toml.read_text(), frames_of(proj))


def rings(proj: Project) -> dict[str, list[str]]:
    return {r.id: r.frames for r in grouping(proj).rings}


def test_blocks_join_back_to_the_same_text():
    top, blocks = GE.split_blocks(TOML)
    assert GE.join_blocks(top, blocks) == TOML
    assert [b.kind for b in blocks] == ["ring", "ring", "ring", "aid", "excluded"]
    assert blocks[0].lead == ["# A_high: first ring"]
    assert blocks[0].body[-1] == "# PCB up"  # trailing comments are the ring's own
    assert blocks[2].tail == ["", "# Capture aids: a loose section comment", ""]
    assert blocks[3].lead == ["# a note above the aid"]


def test_merge_keeps_comments_and_repoints_references(project):
    edit(project, "merge", "A_low", "A_high")  # either order: the ring shot first survives
    text = project.grouping_toml.read_text()
    assert rings(project) == {"A_high": [f"F{i:03d}" for i in range(1, 8)],
                              "B_high": ["F009", "F010", "F011", "F012"]}  # fmt: skip
    assert 'continues = "A_high"' in text  # B_high continued A_low, which is gone
    assert "# 7 frames, camera elevation ~30°" in text and "# PCB up" in text
    assert "are one ring. Notes that were A_low's:\n# (was A_low) blurry ring\n" in text
    assert "\n\n\n" not in text
    assert "confirmed = false" in text  # the owner confirms the new grouping
    for kept in ("# test grouping: the owner's header comment", "# Capture aids: a loose "
                 "section comment", "# a note above the aid", 'reason = "too dark"'):  # fmt: skip
        assert kept in text
    backups = list(project.root.glob("grouping.toml.bak-*"))
    assert len(backups) == 1 and backups[0].read_text() == TOML


def test_merge_drops_a_part_turn_mark_and_split_keeps_it(project):
    text = project.grouping_toml.read_text()
    project.grouping_toml.write_text(
        text.replace("solve = false\n", 'solve = false\nturn = "part"\n')
    )
    edit(project, "merge", "A_low", "A_high")  # two pieces may make a full turn
    text = project.grouping_toml.read_text()
    assert "turn =" not in text.split("[[ring]]")[1].split("frames")[0]
    assert 'set turn = "part" if it still' in text
    assert [r.turn for r in grouping(project).rings] == ["full", "full"]
    t = project.grouping_toml.read_text()
    project.grouping_toml.write_text(t.replace('id = "B_high"\n', 'id = "B_high"\nturn = "part"\n'))
    edit(project, "split", "B_high", "F011")
    assert [r.turn for r in grouping(project).rings] == ["full", "part", "part"]


def test_merge_refuses_different_camera_heights(project, monkeypatch):
    # A_low and B_high are neighbours (F008 excluded between) at different heights
    with pytest.raises(GE.EditError, match="different camera heights. Merging is for one ring "
                       "split by a pause at the same height"):  # fmt: skip
        GE.plan(project, "merge", ["A_low", "B_high"])
    # recorded apart but the photos look like the same camera position: the owner decides
    monkeypatch.setattr(GE, "_position_distance", lambda *a: 5.0)
    ed = GE.plan(project, "merge", ["A_low", "B_high"])
    assert ed.needs_confirm and "look like the same camera position" in ed.checks[0]
    with pytest.raises(GE.ConfirmNeeded):
        GE.apply(project, ed)
    GE.apply(project, ed, confirm=True)
    assert "B_high" not in rings(project)
    monkeypatch.setattr(GE, "_position_distance", lambda *a: 80.0)
    project.grouping_toml.write_text(TOML)
    with pytest.raises(GE.EditError, match="different camera heights"):
        GE.plan(project, "merge", ["A_low", "B_high"])


def test_merge_refuses_rings_that_are_not_neighbours(project):
    with pytest.raises(GE.EditError, match="A_low lies between"):
        GE.plan(project, "merge", ["A_high", "B_high"])
    with pytest.raises(GE.EditError, match="no ring 'Z'"):
        GE.plan(project, "merge", ["A_high", "Z"])
    assert project.grouping_toml.read_text() == TOML


def test_split_at_a_frame(project):
    ed = edit(project, "split", "A_high", "F003")
    assert "A_high keeps 2 frames, A_high_2 has 2" in ed.message
    r = rings(project)
    assert list(r) == ["A_high", "A_high_2", "A_low", "B_high"]
    assert r["A_high"] == ["F001", "F002"] and r["A_high_2"] == ["F003", "F004"]
    g = {x.id: x for x in grouping(project).rings}
    assert g["A_high_2"].side == "A" and g["A_high_2"].solve and not g["A_high_2"].continues
    with pytest.raises(GE.EditError, match="first frame"):
        GE.plan(project, "split", ["A_low", "F005"])


def test_exclude_and_put_back_with_the_reason(project):
    with pytest.raises(GE.EditError, match="say why"):
        GE.plan(project, "exclude", ["F002"])
    edit(project, "exclude", "F002", reason="blurred")
    g = grouping(project)
    assert g.excluded == {"F008": "too dark", "F002": "blurred"}
    assert 'frames = ["F001", "F003-F004"]' in project.grouping_toml.read_text()
    # F008 sits between A_low and B_high: the ring must be named
    with pytest.raises(GE.NeedsRing, match="between rings A_low and B_high") as e:
        GE.plan(project, "include", ["F008"])
    assert e.value.choices == ["A_low", "B_high"]
    ed = edit(project, "include", "F008", ring="A_low")
    assert ed.message == "put F008 back into A_low (it was excluded: too dark)"
    edit(project, "include", "F002")  # between two A_high frames: no need to say
    assert rings(project)["A_high"] == ["F001", "F002", "F003", "F004"]
    assert grouping(project).excluded == {}
    assert "[[excluded]]" not in project.grouping_toml.read_text()
    with pytest.raises(GE.EditError, match="isn't excluded"):
        GE.plan(project, "include", ["F002"])


def test_mark_and_unmark_a_clean_plate(project):
    edit(project, "plate", "F012")
    g = grouping(project)
    assert [(a.frames, a.ring) for a in g.aids] == [(["F013"], "B_high"), (["F012"], "B_high")]
    assert rings(project)["B_high"] == ["F009", "F010", "F011"]
    edit(project, "unplate", "F013", reason="not a plate: hand in frame")
    assert grouping(project).excluded["F013"] == "not a plate: hand in frame"
    edit(project, "unplate", "F012")
    assert rings(project)["B_high"] == ["F009", "F010", "F011", "F012"]
    assert grouping(project).aids == []


def test_clicks_follow_their_photos(project):
    clicks(project, "A_high", 0, 2)
    cut = FC.FrameCut(id="c1", frame=3, stem="F004", polygons=[], full_size=(320, 212),
                      removed_frac=0.0)  # fmt: skip
    FC.save(project, FC.RingCuts(ring="A_high", cuts=[cut]))
    before = P.prompts_path(project, "A_high").read_text()
    ed = edit(project, "exclude", "F002", reason="blurred")
    assert ed.moves == [] and not ed.parked  # keyed by photo: nothing to move
    assert P.prompts_path(project, "A_high").read_text() == before  # the file isn't rewritten
    assert [a.frame for a in P.load(project, "A_high").anchors] == [0, 1]  # F001, F003
    assert [c.frame for c in FC.load(project, "A_high").cuts] == [2]  # F004
    edit(project, "include", "F002")  # and back again
    assert [a.frame for a in P.load(project, "A_high").anchors] == [0, 2]


def test_merge_carries_the_other_rings_clicks_over(project):
    clicks(project, "A_high", 0, 2)
    clicks(project, "A_low", 0, 1)  # F005, F006
    ed = edit(project, "merge", "A_high", "A_low")
    assert not ed.needs_confirm  # nothing lost: the clicks go with their photos
    assert "The clicks you placed on A_low's photos carry over to A_high." in ed.moves
    rp = P.load(project, "A_high")
    assert [a.frame for a in rp.anchors] == [0, 2]
    note = "anchor of A_low before the merge"
    assert [(c.frame, c.note) for c in rp.corrections] == [(4, note), (5, note)]
    assert P.load(project, "A_low") is None  # moved to its backup
    assert len(list(project.prompts_dir.glob("A_low.json.bak-*"))) == 1


def test_split_takes_clicks_to_the_new_ring(project):
    clicks(project, "A_high", 0, 3)  # F001, F004
    ed = edit(project, "split", "A_high", "F003")
    assert "A_high_2 needs its own anchor clicks before masking." in ed.moves
    assert [a.frame for a in P.load(project, "A_high").anchors] == [0]
    new = P.load(project, "A_high_2")
    assert new.anchors == [] and [c.frame for c in new.corrections] == [1]  # F004
    assert P.missing(project, ["A_high", "A_high_2"]) == ["A_high_2"]


def test_clicks_on_a_photo_left_out_are_parked_and_come_back(project):
    clicks(project, "A_high", 0, 2)
    ed = GE.plan(project, "exclude", ["F003"], reason="blurred")
    assert not ed.needs_confirm
    assert ed.parked == ["The clicks you placed on F003 (A_high) aren't used while the photo is "
                         "out of the rings; they come back if you put it back."]  # fmt: skip
    GE.apply(project, ed)
    rp = P.load(project, "A_high")
    assert [a.stem for a in rp.anchors] == ["F001"] and rp.detached[0]["stem"] == "F003"
    edit(project, "include", "F003")
    got = [(a.frame, a.stem) for a in P.load(project, "A_high").anchors]
    assert got == [(0, "F001"), (2, "F003")]


def test_format1_files_read_by_position_and_convert_on_write_with_a_backup(project):
    anchors = [{"frame": 0, "pos": [[0.5, 0.5]]}, {"frame": 2, "pos": [[0.4, 0.5]]}]
    raw = {"version": 1, "ring": "A_high", "anchors": anchors}
    P.prompts_path(project, "A_high").write_text(json.dumps(raw))
    old_digest = P.RingPrompts.model_validate(raw).digest
    rp = P.load(project, "A_high")
    assert rp.version == 1 and [a.stem for a in rp.anchors] == ["F001", "F003"]
    assert rp.digest == old_digest  # the mask key is the same either way
    P.save(project, rp)
    stored = json.loads(P.prompts_path(project, "A_high").read_text())
    assert stored["version"] == 2 and [a["stem"] for a in stored["anchors"]] == ["F001", "F003"]
    kept = list(project.prompts_dir.glob("A_high.json.format1-*"))
    assert len(kept) == 1 and json.loads(kept[0].read_text()) == raw
    assert P.load(project, "A_high").digest == old_digest


def test_group_edit_converts_format1_before_the_rings_change(project):
    raw = {"version": 1, "ring": "A_high", "anchors": [{"frame": 2, "pos": [[0.4, 0.5]]}]}
    P.prompts_path(project, "A_high").write_text(json.dumps(raw))
    ed = GE.plan(project, "exclude", ["F002"], reason="blurred")
    res = GE.apply(project, ed)
    assert res["converted"] == ["A_high"]
    a = P.load(project, "A_high").anchors[0]
    assert (a.frame, a.stem) == (1, "F003")  # still on F003, now one position earlier


def test_convert_command_keeps_mask_keys(project):
    from turntable2mesh.core import click_format

    raw = {"version": 1, "ring": "A_low", "anchors": [{"frame": 1, "pos": [[0.4, 0.5]]}]}
    P.prompts_path(project, "A_low").write_text(json.dumps(raw))
    cut = {"id": "c1", "frame": 0, "stem": "F001", "polygons": [], "full_size": [320, 212],
           "removed_frac": 0.0}  # fmt: skip
    FC.cuts_path(project, "A_high").write_text(json.dumps({"version": 1, "ring": "A_high",
                                                           "cuts": [cut]}))  # fmt: skip
    before = (P.load(project, "A_low").digest, FC.load(project, "A_high").digest)
    rows = {r.ring: r for r in click_format.convert(project, dry_run=True)}
    assert rows["A_low"].prompts == "would convert" and rows["A_high"].cuts == "would convert"
    assert P.stored_format(P.prompts_path(project, "A_low")) == 1  # dry run: nothing written
    rows = {r.ring: r for r in click_format.convert(project)}
    assert all(r.same_key for r in rows.values())
    assert (P.load(project, "A_low").digest, FC.load(project, "A_high").digest) == before
    assert P.stored_format(P.prompts_path(project, "A_low")) == 2


def test_a_changed_file_is_not_overwritten(project):
    ed = GE.plan(project, "exclude", ["F002"], reason="blurred")
    project.grouping_toml.write_text(TOML.replace('reason = "too dark"', 'reason = "dark"'))
    with pytest.raises(GE.EditError, match="changed since"):
        GE.apply(project, ed)


def test_cli_dry_run_writes_nothing(project):
    from turntable2mesh.cli import app

    r = CliRunner().invoke(app, ["group-edit", str(project.root), "merge", "A_high", "A_low",
                                 "--dry-run"])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "merge A_low into A_high: 7 frames (F001-F007)" in r.output
    assert project.grouping_toml.read_text() == TOML
    r = CliRunner().invoke(app, ["group-edit", str(project.root), "merge", "A_high", "B_high"])
    assert r.exit_code != 0 and project.grouping_toml.read_text() == TOML


def test_refused_while_a_picker_is_open():
    from turntable2mesh.core.picker_lock import blocks_job

    assert "close it before changing the rings" in blocks_job(["group-edit"], {"A_high"})
    assert blocks_job(["group-edit"], set()) is None


@pytest.mark.parametrize("fmt", [1, 2])
def test_cull_apply_keeps_every_click_on_its_photo(project, fmt):
    from turntable2mesh.stages import cull

    if fmt == 1:
        raw = {"version": 1, "ring": "A_high", "anchors": [{"frame": 0, "pos": [[0.5, 0.5]]},
                                                           {"frame": 2, "pos": [[0.4, 0.5]]}],
               "corrections": [{"frame": 3, "pos": [[0.3, 0.5]], "source": "user"}]}  # fmt: skip
        P.prompts_path(project, "A_high").write_text(json.dumps(raw))
    else:
        clicks(project, "A_high", 0, 2)
    cut = FC.FrameCut(id="c1", frame=3, stem="F004", polygons=[], full_size=(320, 212),
                      removed_frac=0.0)  # fmt: skip
    FC.save(project, FC.RingCuts(ring="A_high", cuts=[cut]))
    rd = cull.report_dir(project)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "proposal.json").write_text(json.dumps([{"stem": "F002", "ring": "A_high", "drop": True,
                                                   "score": 0.9, "reason": "soft",
                                                   "detail": "test"}]))  # fmt: skip
    assert cull.apply(project) == ["F002"]
    assert rings(project)["A_high"] == ["F001", "F003", "F004"]
    rp = P.load(project, "A_high")
    assert [(a.frame, a.stem) for a in rp.anchors] == [(0, "F001"), (1, "F003")]
    assert [(c.frame, c.stem) for c in FC.load(project, "A_high").cuts] == [(2, "F004")]
    if fmt == 1:
        assert [(c.frame, c.stem) for c in rp.corrections] == [(2, "F004")]
        assert list(project.prompts_dir.glob("A_high.json.format1-*"))  # kept, not silent


def test_picker_saves_keep_parked_clicks(project):
    """A save from the correction picker / canvas or the anchor picker keeps clicks parked on a
    photo that is out of the rings."""
    from turntable2mesh.picker import correction as C
    from turntable2mesh.picker.editor import Editor

    clicks(project, "A_high", 0, 2)
    edit(project, "exclude", "F003", reason="blurred")  # F003's anchor is parked
    rp = P.load(project, "A_high")
    assert [d["stem"] for d in rp.detached] == ["F003"]
    ed = C.CorrectionEditor.from_prompts(rp, 3)
    ed.goto(1)
    ed.add_click(10, 10, True, (320, 212))
    assert [d["stem"] for d in ed.to_prompts(rp).detached] == ["F003"]
    a = Editor.for_ring("A_high", 3, "video", rp)
    assert [d["stem"] for d in a.to_prompts().detached] == ["F003"]
    P.save(project, a.to_prompts())
    edit(project, "include", "F003")
    assert [x.stem for x in P.load(project, "A_high").anchors] == ["F001", "F003"]


def test_rename_moves_the_clicks_and_follows_references(project):
    clicks(project, "B_high", 0)
    cut = FC.FrameCut(id="c1", frame=1, stem="F010", polygons=[], full_size=(320, 212),
                      removed_frac=0.0)  # fmt: skip
    FC.save(project, FC.RingCuts(ring="B_high", cuts=[cut]))
    ed = GE.plan(project, "rename", ["B_high", "B_top"])
    assert "The clicks and cuts you placed on B_high move with it." in ed.moves
    assert any("made again under the new name" in m for m in ed.moves)
    GE.apply(project, ed)
    g = grouping(project)
    assert [r.id for r in g.rings] == ["A_high", "A_low", "B_top"]
    assert g.aids[0].ring == "B_top"  # the clean plate follows
    assert P.load(project, "B_high") is None and FC.load(project, "B_high") is None
    rp, rc = P.load(project, "B_top"), FC.load(project, "B_top")
    assert rp.ring == "B_top" and [a.stem for a in rp.anchors] == ["F009"]
    assert rc.ring == "B_top" and [c.stem for c in rc.cuts] == ["F010"]
    assert list(project.prompts_dir.glob("B_high.json.bak-*"))
    with pytest.raises(GE.EditError, match="already a ring"):
        GE.plan(project, "rename", ["A_high", "A_low"])
    edit(project, "rename", "A_low", "A_second")
    assert 'continues = "A_second"' in project.grouping_toml.read_text()  # B_top continued it


def test_rename_refuses_a_name_with_leftover_click_files(project):
    clicks(project, "Old_ring", 0)  # a file from an earlier ring of that name
    with pytest.raises(GE.EditError, match="exists already"):
        GE.plan(project, "rename", ["A_high", "Old_ring"])


def test_relabel_placements(project):
    text = TOML.replace('id = "B_high"\nside = "B"', 'id = "B_high"\nside = "D"')
    project.grouping_toml.write_text(text)
    ed = edit(project, "relabel")
    assert ed.message == "relabel placements D to B"
    assert [r.side for r in grouping(project).rings] == ["A", "A", "B"]
    assert [r.id for r in grouping(project).rings] == ["A_high", "A_low", "B_high"]
    with pytest.raises(GE.EditError, match="already run A, B, C"):
        GE.plan(project, "relabel", [])
    edit(project, "relabel", "B", "C")
    assert [r.side for r in grouping(project).rings] == ["A", "A", "C"]
    with pytest.raises(GE.EditError, match="exists already"):
        GE.plan(project, "relabel", ["C", "A"])


def test_cli_relabel_takes_no_names(project):
    from turntable2mesh.cli import app

    project.grouping_toml.write_text(TOML.replace('side = "B"', 'side = "E"'))
    r = CliRunner().invoke(app, ["group-edit", str(project.root), "relabel", "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "relabel placements E to B" in r.output


# --- merge safety and undo (MSI, 2026-11-26: two placements merged by accident, no undo) -----


def _with(proj: Project, old: str, new: str) -> None:
    proj.grouping_toml.write_text(proj.grouping_toml.read_text().replace(old, new, 1))


def test_merge_of_two_placements_needs_confirming(project):
    _with(project, 'height = "low"', 'height = "high"')  # B_high at the same camera height
    ed = GE.plan(project, "merge", ["A_low", "B_high"])
    assert ed.needs_confirm
    assert any("placement A" in q and "placement B" in q for q in ed.checks)
    assert any("SAM 2 would carry one mask" in q for q in ed.checks)
    with pytest.raises(GE.ConfirmNeeded):
        GE.apply(project, ed)
    GE.apply(project, ed, confirm=True)
    assert "B_high" not in rings(project)


def test_merge_across_a_clean_plate_needs_confirming(project):
    _with(project, '[[excluded]]\nframes = ["F008"]\nreason = "too dark"',
          '[[aid]]\nkind = "clean_plate"\nframes = ["F008"]\nring = "A_low"')  # fmt: skip
    _with(project, 'side = "B"\nheight = "low"', 'side = "A"\nheight = "high"')
    ed = GE.plan(project, "merge", ["A_low", "B_high"])
    assert any("clean plate (F008)" in q for q in ed.checks)
    assert not any("placement A and" in q for q in ed.checks)  # same letter now


def _ml(proj: Project, stem: str, rgb: tuple[int, int, int], shift: int) -> None:
    import numpy as np
    from PIL import Image

    a = np.full((107, 160, 3), 225, np.uint8)  # bright backdrop
    a[30:80, 40 + shift : 110 + shift] = rgb  # the object
    p = proj.root / "10_proxy" / "ml" / f"{stem}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(p, quality=95)


def test_merge_warns_when_the_object_turns_over_inside(project, monkeypatch):
    # the fixture's rings are short (7 frames): a 2-frame window, and a ratio that 7 frames can
    # reach (the real thresholds are calibrated on full rings, see group_edit.TURN_RATIO)
    monkeypatch.setattr(GE, "TURN_WINDOW", 2)
    monkeypatch.setattr(GE, "TURN_RATIO", 1.5)
    red, black = (150, 40, 35), (40, 42, 45)
    for i in range(1, 8):  # A_high F001-F004 shows the red side; A_low F005-F007 the black one
        _ml(project, f"F{i:03d}", red if i <= 4 else black, shift=i)
    ed = GE.plan(project, "merge", ["A_high", "A_low"])
    assert any("changes colour for good where A_low starts, at F005" in q for q in ed.checks)
    assert ed.needs_confirm
    for i in range(1, 8):  # the same side throughout (glare on one frame): no warning
        _ml(project, f"F{i:03d}", (185, 70, 62) if i == 3 else red, shift=i)
    assert not GE.plan(project, "merge", ["A_high", "A_low"]).checks


def test_undo_puts_back_the_rings_and_the_clicks(project):
    clicks(project, "A_high", 0, 2)
    clicks(project, "A_low", 0, 1)
    g0 = project.grouping_toml.read_bytes()
    a0 = P.prompts_path(project, "A_high").read_bytes()
    b0 = P.prompts_path(project, "A_low").read_bytes()
    edit(project, "merge", "A_high", "A_low")
    assert GE.last_undoable(project)["message"].startswith("merge A_low into A_high")
    res = GE.undo(project)
    assert res["message"].startswith("merge A_low into A_high")
    assert project.grouping_toml.read_bytes() == g0
    assert P.prompts_path(project, "A_high").read_bytes() == a0
    assert P.prompts_path(project, "A_low").read_bytes() == b0
    assert GE.last_undoable(project) is None
    with pytest.raises(GE.EditError, match="nothing to undo"):
        GE.undo(project)


def test_undo_goes_back_one_edit_at_a_time(project):
    g0 = project.grouping_toml.read_bytes()
    edit(project, "split", "A_high", "F003")
    g1 = project.grouping_toml.read_bytes()
    edit(project, "exclude", "F006", reason="blurred")
    GE.undo(project)
    assert project.grouping_toml.read_bytes() == g1
    GE.undo(project)
    assert project.grouping_toml.read_bytes() == g0


def test_undo_never_overwrites_a_later_change(project):
    edit(project, "split", "A_high", "F003")
    project.grouping_toml.write_text(project.grouping_toml.read_text() + "\n# by hand\n")
    last = GE.last_undoable(project)
    assert last["blocked"] == ["grouping.toml"]
    with pytest.raises(GE.EditError, match="changed since then: grouping.toml"):
        GE.undo(project)
    assert project.grouping_toml.read_text().endswith("# by hand\n")


def test_cli_undo(project, monkeypatch):
    import turntable2mesh.cli as C
    from turntable2mesh.cli import app

    monkeypatch.setattr(C, "_group_and_confirm", lambda *a, **k: None)  # no group stage here

    g0 = project.grouping_toml.read_text()
    edit(project, "split", "A_high", "F003")
    r = CliRunner().invoke(app, ["group-edit", str(project.root), "undo", "--dry-run"])
    assert r.exit_code == 0 and "would undo: split A_high" in r.output
    r = CliRunner().invoke(app, ["group-edit", str(project.root), "undo"])
    assert r.exit_code == 0 and "undone: split A_high" in r.output
    assert project.grouping_toml.read_text() == g0
