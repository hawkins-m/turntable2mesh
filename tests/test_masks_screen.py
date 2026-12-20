"""Slice S6, the Masks screen: flagged frames first with ring and reason, every frame filterable
by ring, the pickers' three-colour overlay as thumbnails loaded lazily, read-only (nothing
written; mask-changing actions disabled with their slice). Synthetic project; offscreen."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from PIL import Image

from turntable2mesh.app import masks as M
from turntable2mesh.core.project import Project
from turntable2mesh.stages import ingest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

GROUPING = """confirmed = true

[[ring]]
id = "A_high"
side = "A"
height = "high"
level = "high"
level_rank = 1
mode = "video"
solve = true
frames = ["F001-F004"]

[[ring]]
id = "B_high"
side = "B"
height = "high"
level = "high"
level_rank = 1
mode = "video"
solve = true
frames = ["F005-F008"]
"""


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    ml = proj.root / "10_proxy" / "ml"
    ml.mkdir(parents=True)
    fg = proj.masks_dir / "fg"
    fg.mkdir(parents=True)
    fin = proj.masks_dir / "A_high" / "final"  # only ring A is masked
    fin.mkdir(parents=True)
    frames = []
    yy, xx = np.mgrid[0:120, 0:180]
    obj = (abs(xx - 90) < 30) & (abs(yy - 60) < 30)  # the object
    table = (abs(xx - 90) < 70) & (yy > 70)  # turntable: foreground for the backdrop model
    for i in range(1, 9):
        stem = f"F{i:03d}"
        Image.new("RGB", (180, 120), (120, 120, 120)).save(ml / f"{stem}.jpg")
        Image.fromarray(((obj | table) * 255).astype(np.uint8)).save(fg / f"{stem}.png")
        if i <= 4:
            Image.fromarray((obj * 255).astype(np.uint8)).save(fin / f"{stem}.png")
        frames.append(ingest.Frame(stem=stem, kind="raw", lens_group="g", proxy_size=(360, 240),
                                   ml=f"10_proxy/ml/{stem}.jpg",
                                   exif=ingest.ExifInfo()))  # fmt: skip
    ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                           exposure_scale=1, exposure_stat=0, lens_groups={},
                           warning_counts={}, frames=frames)  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    proj.grouping_toml.write_text(GROUPING)
    fl = proj.reports_dir / "flags"
    (fl / "zoom").mkdir(parents=True)
    Image.new("RGB", (60, 50), (200, 50, 50)).save(fl / "zoom" / "F002.jpg")
    rows = [
        {"ring": "A_high", "frame": 3, "stem": "F004", "C": {"hits": 12}, "zoom": False},
        {"ring": "A_high", "frame": 1, "stem": "F002", "zoom": True,
         "A": {"a3": {"points": 24}, "untrusted": True}},
    ]  # fmt: skip
    (fl / "flags.json").write_text(json.dumps({"summary": {}, "frames": rows}))
    return proj


def _snapshot(root):
    return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")
                  if p.is_file())  # fmt: skip


def test_model_puts_flagged_frames_first_with_reasons(project):
    v = M.load(project.root)
    assert v.state == "ok" and v.rings == ["A_high", "B_high"] and v.masked_rings == ["A_high"]
    assert len(v.frames) == 8 and v.frames[1].label == "A_high 1 · F002"
    assert [(r.frame.stem, r.kind, r.classes) for r in v.flagged] == [
        ("F002", "needs a human", "A"), ("F004", "noted", "C")]  # fmt: skip
    assert v.flagged[0].reason == ("A turntable kept: keeps 24 solved points the other frames "
                                   "remove (untrusted: no clean plate)")  # fmt: skip
    assert v.flagged[0].plain == [
        ("this frame keeps 24 solved 3D points that the other frames' masks remove, so it "
         "probably kept some turntable or background", "A3"),
        ("no clean plate to compare against, so the turntable's outline is estimated and this "
         "check may be wrong", "A")]  # fmt: skip
    assert v.flagged[1].plain[0][1] == "C" and "for information" in v.flagged[1].plain[0][0]
    assert v.flagged[0].zoom is not None and v.flagged[1].zoom is None
    assert v.summary() == "8 frames · 2 rings · 0/2 anchored · 1 masked · 1 need you · 1 noted"
    (project.reports_dir / "flags" / "flags.json").unlink()
    assert "no flag list yet" in M.load(project.root).summary()


def test_thumbnail_is_the_pickers_three_colour_overlay(project):
    v = M.load(project.root)
    a = M.render(v.frames[0], (180, 120)).astype(int)  # ring A: masked
    obj, table, back = a[60, 90], a[110, 90], a[5, 5]
    assert obj[1] > obj[0] and obj[1] > obj[2]  # green: kept
    assert table[0] > table[1] and table[0] > table[2]  # red: removed by SAM 2
    assert back[2] > back[0] and back[2] > back[1]  # blue: removed by the backdrop model
    b = M.render(v.frames[5], (180, 120)).astype(int)  # ring B: no final mask yet
    assert b[5, 5][2] > b[5, 5][0] and abs(b[60, 90][0] - b[60, 90][1]) < 5  # backdrop layer only


def test_screen_is_read_only_and_loads_thumbnails_lazily(qtbot, project):
    pytest.importorskip("pytestqt")
    from turntable2mesh.app.main import build

    before = _snapshot(project.root)
    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    ms = win.masks_screen
    assert ms.flagged.rowCount() == 2 and ms.flagged.item(0, 2).text() == "A_high"
    assert ms.flagged.item(0, 4).text() == "needs you"
    assert ms.flagged.item(0, 4).toolTip() == "flag class A"
    cell = ms.flagged.cellWidget(0, 5)
    assert cell.text() == "kept background?"  # short on screen, the whole reason in the tooltip
    tip = ms.flagged.item(0, 5).toolTip()
    assert tip.startswith("This frame keeps 24 solved 3D points") and "font-size:small" in tip
    assert ">A3</span>" in tip and "No clean plate to compare against" in tip
    assert "untrusted: no clean plate" in tip and cell.toolTip() == tip  # the stage's words
    assert not ms.flagged.item(0, 1).icon().isNull()  # the flags stage's zoom
    labels = [b.text() for b in ms.action_buttons]
    assert labels == ["Fix frame"]  # one button (the old tools' More menu is retired)
    assert not any(b.isEnabled() for b in ms.action_buttons)  # nothing selected yet
    qtbot.waitUntil(lambda: ms.load_s is not None, timeout=20000)
    assert len(ms.loader.done) == 8 and ms.loader.first_s is not None
    assert ms.load_label.text() == "8 thumbnails" and " in " in ms.load_label.toolTip()
    tiles = ms.frame_items()
    assert len(tiles) == 8 and all(not it.icon().isNull() for it in tiles)
    heads = ms.ring_headers
    assert [h.text() for h in heads.values()] == ["A_high\nneeds anchors", "B_high\nneeds anchors"]
    ms.show_ring("B_high")
    assert [it.isHidden() for it in tiles] == [True] * 4 + [False] * 4
    assert heads["A_high"].isHidden() and not heads["B_high"].isHidden()
    assert _snapshot(project.root) == before  # nothing written anywhere in the project


def test_edit_this_frame_and_double_click_open_fix(qtbot, project):
    pytest.importorskip("pytestqt")
    from turntable2mesh.app.main import build

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    ms = win.masks_screen
    ms.grid.setCurrentItem(ms.frame_items()[5])  # B_high 1
    assert ms.edit_btn.isEnabled()
    with qtbot.waitSignal(ms.edit_requested) as sig:
        ms.edit_btn.click()
    assert sig.args == ["B_high", 1] and win.fix_target == ("B_high", 1)
    assert win.steps.currentItem().text() == "Fix"
    ms.flagged.selectRow(0)
    assert ms.selected == "A_high/1" and not ms.grid.selectedItems()
    with qtbot.waitSignal(ms.edit_requested) as sig:
        ms.grid.itemDoubleClicked.emit(ms.frame_items()[2])
    assert sig.args == ["A_high", 2]


def test_visible_thumbnails_go_first(qtbot):
    pytest.importorskip("pytestqt")
    from turntable2mesh.app.masksview import ThumbLoader

    loader = ThumbLoader()
    loader.timer.stop()
    loader.refs = {k: None for k in ("a", "b", "c", "d")}
    loader.order = ["a", "b", "c", "d"]
    loader.want(["c", "d"])
    assert loader.urgent == ["c", "d"]
    loader.done["c"] = None
    loader.want(["d", "a"])
    assert loader.urgent == ["d", "a"]
    loader.shutdown()
