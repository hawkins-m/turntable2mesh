"""Slices S5 and S5b, the Groups screen: the grid of rings by placement, the frames outside rings,
Re-check / Confirm through `group`, edits through `group-edit`. Synthetic projects; offscreen."""

from __future__ import annotations

import os

import pytest
from PIL import Image

from turntable2mesh.app import groups as G
from turntable2mesh.core.project import Project
from turntable2mesh.stages import ingest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

TOML = """# test grouping
confirmed = false

[[ring]]
id = "A_high"
side = "A"
height = "high"
level = "high"
level_rank = 1
mode = "video"
solve = true
frames = ["F001-F004"]
# PCB up

[[ring]]
id = "A_low"
side = "A"
height = "low"
level = "low"
level_rank = 1
mode = "video"
solve = false
frames = ["F005-F007"]  # blurry ring
continues = "A_high"

[[ring]]
id = "B_high"
side = "B"
height = "high"
level = "high"
level_rank = 1
mode = "video"
solve = true
frames = ["F009-F012"]
# heatsink up

# a note above the aid, not about B_high
[[aid]]
kind = "clean_plate"
frames = ["F013"]
height = "high"

[[excluded]]
frames = ["F008"]
reason = "too dark: black frame or blocked lens (19% of the set's median brightness)"
"""


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    ml = proj.root / "10_proxy" / "ml"
    ml.mkdir(parents=True)
    frames = []
    for i in range(1, 14):
        stem = f"F{i:03d}"
        Image.new("RGB", (160, 106), (20 * i % 255, 90, 140)).save(ml / f"{stem}.jpg")
        frames.append(ingest.Frame(stem=stem, kind="raw", lens_group="g", proxy_size=(320, 212),
                                   ml=f"10_proxy/ml/{stem}.jpg",
                                   exif=ingest.ExifInfo()))  # fmt: skip
    ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                           exposure_scale=1, exposure_stat=0, lens_groups={},
                           warning_counts={}, frames=frames)  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    proj.grouping_toml.write_text(TOML)
    return proj


def test_ring_comments_stop_at_the_blank_line():
    notes = G.ring_comments(TOML)
    assert notes == {"A_high": "PCB up", "A_low": "blurry ring", "B_high": "heatsink up"}


def test_load_reads_rings_by_placement(project):
    v = G.load(project.root)
    assert v.state == "not confirmed" and v.sides == ["A", "B"]
    assert [(r.side, r.ring, r.height, r.frames, r.first, r.last, r.solve) for r in v.rings] == [
        ("A", "A_high", "high", 4, "F001", "F004", True),
        ("A", "A_low", "low", 3, "F005", "F007", False),
        ("B", "B_high", "high", 4, "F009", "F012", True)]  # fmt: skip
    assert v.rings[1].note == "blurry ring; continues A_high"
    assert v.rings[0].plates == ["F013"] and v.rings[1].plates == []  # by camera height
    assert v.rings[0].thumb.endswith("10_proxy/ml/F001.jpg")
    assert v.aids == [("clean plate", "F013", "height high")]
    assert list(v.excluded) == ["F008"]
    assert G.summary(v) == ("3 rings, 2 placements · 2 heights · 11 frames · "
                            "1 not solved · 1 clean plate · 1 excluded")  # fmt: skip


def test_missing_and_invalid(project):
    project.grouping_toml.write_text(TOML.replace('frames = ["F009-F012"]', 'frames = ["X1"]'))
    v = G.load(project.root)
    assert v.state == "invalid" and v.error and "unreadable" in G.summary(v)
    project.grouping_toml.unlink()
    assert G.load(project.root).state == "missing"


def test_screen_shows_the_grid_read_only_and_confirms_through_group(qtbot, project,
                                                                     monkeypatch):  # fmt: skip
    pytest.importorskip("pytestqt")
    from PySide6.QtWidgets import QAbstractItemView

    from turntable2mesh.app.main import build

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    gs = win.groups_screen
    t = gs.table
    assert t.rowCount() == 3 and t.item(0, 1).text() == "A" and t.item(2, 2).text() == "B_high"
    assert t.item(1, 8).text() == "no" and not t.item(0, 0).icon().isNull()  # thumbnail
    assert t.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert gs.state.text() == "Grouping not confirmed" and gs.confirm_btn.isEnabled()
    out = [(gs.outside.item(i, 0).text(), gs.outside.item(i, 1).text(),
            gs.outside.item(i, 2).text()) for i in range(gs.outside.rowCount())]  # fmt: skip
    assert out == [("F008", "Excluded", "too dark: black frame or blocked lens (19% of the set's "
                    "median brightness)"), ("F013", "Clean plate", "for height high")]  # fmt: skip
    seen = []
    monkeypatch.setattr(win.runner, "start", lambda root, cmd, gpu=0, options=None:
                        seen.append((cmd, gpu)))  # fmt: skip
    gs.confirm_btn.click()
    gs.recheck_btn.click()
    assert seen == [(["group", str(project.root), "--yes"], None),
                    (["group", str(project.root)], None)]  # fmt: skip
    project.grouping_toml.write_text(TOML.replace("confirmed = false", "confirmed = true"))
    gs.reload()
    assert gs.state.text() == "Grouping confirmed" and not gs.confirm_btn.isEnabled()


@pytest.fixture
def screen(qtbot, project, monkeypatch):
    pytest.importorskip("pytestqt")
    from turntable2mesh.app.main import build

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    seen: list = []
    monkeypatch.setattr(win.runner, "start", lambda root, cmd, gpu=0, options=None:
                        seen.append(cmd))  # fmt: skip
    gs = win.groups_screen
    asked: list = []
    gs.ask = lambda title, text, warn=False: asked.append((title, text, warn)) or True
    gs.tell = lambda text: asked.append(("tell", text, False))
    return gs, seen, asked


def test_merge_the_selected_ring_with_the_next(screen, project):
    gs, seen, asked = screen
    assert not gs.merge_btn.isEnabled()  # nothing selected
    gs.table.selectRow(2)  # B_high: no ring after it
    assert not gs.merge_btn.isEnabled() and gs.split_btn.isEnabled()
    gs.table.selectRow(0)
    assert gs.merge_btn.isEnabled()
    project.grouping_toml.write_text(TOML.replace('height = "low"', 'height = "high"'))
    gs.merge_btn.click()
    assert seen == [["group-edit", str(project.root), "merge", "A_high", "A_low"]]
    title, text, warn = asked[0]
    assert title == "Change rings?" and not warn
    assert text.startswith("Merge A_low into A_high: 7 frames (F001-F007).")
    assert "backed up first" in text
    assert "Merge" not in project.grouping_toml.read_text()  # the job writes, not the screen
    gs.set_busy(True)
    assert not gs.merge_btn.isEnabled() and not gs.exclude_btn.isEnabled()


def test_clicks_on_a_photo_left_out_are_a_plain_note(screen, project):
    from turntable2mesh.core import prompts as P

    gs, seen, asked = screen
    P.save(
        project, P.RingPrompts(ring="A_high", anchors=[P.FramePrompt(frame=1, pos=[(0.5, 0.5)])])
    )
    gs.dialog = lambda dlg: ("F002", "blurred", "")
    gs.exclude_btn.click()
    title, text, warn = asked[0]
    assert title == "Change rings?" and not warn
    assert ("The clicks you placed on F002 (A_high) aren't used while the photo is out of the "
            "rings; they come back if you put it back.") in text  # fmt: skip
    assert "orphan" not in text.lower()
    assert seen == [["group-edit", str(project.root), "exclude", "F002", "--reason", "blurred"]]


def test_merge_across_camera_heights_is_refused(screen, project):
    gs, seen, asked = screen
    text = project.grouping_toml.read_text().replace(
        'id = "A_low"\nside = "A"\nheight = "low"', 'id = "A_low"\nside = "A"\nheight = "high"'
    )
    project.grouping_toml.write_text(text)
    gs.reload()
    gs.table.selectRow(1)  # A_low (high now); next is B_high (high): allowed, with a warning
    gs.merge_btn.click()  # (another placement: B) and the go-ahead
    assert seen == [["group-edit", str(project.root), "merge", "A_low", "B_high", "--confirm"]]
    assert asked[-1][0] == "Please check" and asked[-1][2]
    project.grouping_toml.write_text(TOML)
    gs.reload()
    gs.table.selectRow(0)  # A_high (high) with A_low (low): refused, nothing started
    gs.merge_btn.click()
    assert len(seen) == 1 and asked[-1][0] == "tell"
    assert "different camera heights" in asked[-1][1]


def test_put_back_asks_which_ring_between_two(screen, project):
    gs, seen, asked = screen
    assert not gs.putback_btn.isEnabled()
    gs.outside.selectRow(0)  # F008, excluded, between A_low and B_high
    assert gs.putback_btn.isEnabled() and not gs.unplate_btn.isEnabled()
    choices = []
    gs.choose = lambda title, label, items: choices.append(items) or "B_high"
    gs.putback_btn.click()
    assert choices == [["A_low", "B_high"]]
    assert seen == [["group-edit", str(project.root), "include", "F008", "--ring", "B_high"]]
    assert "it was excluded: too dark" in asked[0][1]


def test_exclude_split_and_plates_through_dialogs(screen, project):
    gs, seen, asked = screen
    gs.table.selectRow(0)
    gs.dialog = lambda dlg: ("F002", "blurred", "")
    gs.exclude_btn.click()
    gs.dialog = lambda dlg: ("F003", "", "A_top")
    gs.split_btn.click()
    gs.dialog = lambda dlg: ("F004", "", "")
    gs.plate_btn.click()
    gs.outside.selectRow(1)  # F013, the clean plate: next to B_high only
    assert gs.unplate_btn.isEnabled()
    gs.unplate_btn.click()
    root = str(project.root)
    assert seen == [["group-edit", root, "exclude", "F002", "--reason", "blurred"],
                    ["group-edit", root, "split", "A_high", "F003", "--new-id", "A_top"],
                    ["group-edit", root, "plate", "F004"],
                    ["group-edit", root, "unplate", "F013"]]  # fmt: skip


def test_frame_dialog_needs_a_reason(qtbot):
    pytest.importorskip("pytestqt")
    from PySide6.QtWidgets import QDialogButtonBox, QWidget

    parent = QWidget()
    qtbot.addWidget(parent)
    dlg = G.FrameDialog(parent, "Exclude a frame", "Frame", [("F002  (A_high)", "F002")],
                        reason=True)  # fmt: skip
    ok = dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    dlg.reason.setText("blurred")
    assert ok.isEnabled() and dlg.values() == ("F002", "blurred", "")


def test_rename_and_renumber_through_the_screen(screen, project):
    gs, seen, asked = screen
    assert not gs.rename_btn.isEnabled()  # nothing selected
    assert not gs.relabel_btn.isEnabled()  # A, A, B already
    gs.table.selectRow(2)
    gs.text_input = lambda title, label, value: "B_top"
    gs.rename_btn.click()
    root = str(project.root)
    assert seen[-1] == ["group-edit", root, "rename", "B_high", "B_top"]
    assert "made again under the new name" in asked[-1][1]
    project.grouping_toml.write_text(TOML.replace('side = "B"', 'side = "D"'))
    gs.reload()
    assert gs.relabel_btn.isEnabled()
    gs.relabel_btn.click()
    assert seen[-1] == ["group-edit", root, "relabel"]
    assert asked[-1][1].startswith("Relabel placements D to B.")


def test_undo_button_puts_back_the_last_change(screen, project):
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import group_edit as GE

    gs, seen, asked = screen
    assert not gs.undo_btn.isEnabled() and "Nothing to undo" in gs.undo_btn.toolTip()
    proj = Project.open(project.root)
    GE.apply(proj, GE.plan(proj, "split", ["A_high", "F003"]))  # as the edit job does
    gs.reload()
    assert gs.undo_btn.isEnabled() and "split A_high" in gs.undo_btn.toolTip()
    gs.undo_btn.click()
    assert seen == [["group-edit", str(project.root), "undo"]]
    title, text, warn = asked[0]
    assert title == "Undo last change?" and "split A_high" in text and not warn
    project.grouping_toml.write_text(project.grouping_toml.read_text() + "# by hand\n")
    gs.reload()  # changed since: no undo over it
    assert not gs.undo_btn.isEnabled() and "changed since then" in gs.undo_btn.toolTip()
    gs.set_busy(True)
    assert not gs.undo_btn.isEnabled()


def test_merge_of_two_placements_asks_with_a_warning(screen, project):
    gs, seen, asked = screen
    project.grouping_toml.write_text(TOML.replace('height = "low"', 'height = "high"'))
    gs.reload()
    gs.table.selectRow(1)  # A_low; the next ring is B_high, another placement
    gs.merge_btn.click()
    title, text, warn = asked[0]
    assert title == "Please check" and warn
    assert "placement A" in text and "placement B" in text
    assert seen == [["group-edit", str(project.root), "merge", "A_low", "B_high", "--confirm"]]
