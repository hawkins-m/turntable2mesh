"""Mask-changes report: two synthetic mask sets with known differences give
the expected counts and sheet entries; a first run says there's nothing to compare."""

from __future__ import annotations

import csv

import numpy as np
from PIL import Image
from test_autofix import H, N, W, stems
from test_autofix import project as project  # noqa: F401 (fixture)

from turntable2mesh.qa import mask_changes as MC
from turntable2mesh.stages import mask
from turntable2mesh.stages.group import load_grouping


def _write(project, edits: dict[int, tuple[int, int]] | None = None) -> None:
    """Final masks for ring R: a 30 x 20 box (rows 5-24); edits = {frame: (gained, lost)} as
    full rows of pixels added below the box / removed from its top (multiples of 30)."""
    d = mask.ring_dir(project, "R") / "final"
    d.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(stems()):
        m = np.zeros((H, W), bool)
        m[5:25, 10:40] = True
        g, lo = (edits or {}).get(k, (0, 0))
        m[25 : 25 + g // 30, 10:40] = True
        m[5 : 5 + lo // 30, 10:40] = False
        Image.fromarray(m.astype(np.uint8) * 255).save(d / f"{s}.png")


def _paths(project):
    return {s: project.root / f"10_proxy/ml/{s}.jpg" for s in stems()}


def test_first_run_says_so(project):
    rings = load_grouping(project).rings
    assert MC.snapshot(project, rings) == 0
    _write(project)
    s = MC.report(project, rings, _paths(project))
    assert s["first_run"] and "nothing to compare" in MC.describe(s) and s["sheets"] == []


def test_known_differences(project):
    rings = load_grouping(project).rings
    _write(project)
    assert MC.snapshot(project, rings) == N
    _write(project, {2: (600, 0), 5: (0, 300), 9: (300, 360)})  # 600 / 300 / 660 px changed
    s = MC.report(project, rings, _paths(project), threshold=500)
    assert not s["first_run"] and s["changed"] == 3 and s["frames"] == N
    assert s["over_threshold"] == ["R:2", "R:9"]
    assert s["rings"]["R"] == {
        "frames": N,
        "changed": 3,
        "over": 2,
        "gained_px": 900,
        "lost_px": 660,
    }
    rows = {
        int(r["frame"]): r for r in csv.DictReader(open(MC.report_dir(project) / "changes.csv"))
    }
    assert (rows[2]["gained_px"], rows[2]["lost_px"]) == ("600", "0")
    assert (rows[9]["gained_px"], rows[9]["lost_px"], rows[9]["changed_px"]) == (
        "300",
        "360",
        "660",
    )
    assert rows[0]["changed_px"] == "0"
    [sheet] = s["sheets"]
    im = Image.open(project.root / sheet)
    assert im.width == 1288 and im.height >= 2 * 48  # two tiles (full frame + zoom), one column
    assert "2 by more than 500 px: R:2, R:9" in MC.describe(s)
    # the next run compares with the masks at its own start
    MC.snapshot(project, rings)
    s2 = MC.report(project, rings, _paths(project))
    assert s2["changed"] == 0 and s2["sheets"] == []


def test_against_any_mask_folder(project, tmp_path):
    """`turntable2mesh mask-changes --against`: compare with a saved project's masks (the CP7c
    scratch script's job)."""
    import shutil

    from typer.testing import CliRunner

    from turntable2mesh.cli import app

    rings = load_grouping(project).rings
    _write(project)
    saved = tmp_path / "backup" / "20_masks"
    shutil.copytree(project.masks_dir, saved)
    _write(project, {3: (900, 0)})
    s = MC.report(project, rings, _paths(project), against=tmp_path / "backup")
    assert s["over_threshold"] == ["R:3"] and s["baseline"] == str(tmp_path / "backup")
    r = CliRunner().invoke(app, ["mask-changes", str(project.root), "--against", str(saved)])
    assert r.exit_code == 0 and "1 by more than 500 px: R:3" in r.output
