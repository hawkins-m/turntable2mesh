"""The R3 skeleton window, offscreen (pytest-qt; needs the `app` group: uv sync --group app)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from turntable2mesh.app import overview  # noqa: E402
from turntable2mesh.core.project import Project  # noqa: E402
from turntable2mesh.core.stage import Manifest  # noqa: E402


def _manifest(proj: Project, stage: str, unit: str | None = None, warnings=()) -> None:
    m = Manifest(stage=stage, unit=unit, stage_version=1, key="k", params={}, inputs={},
                 tools={}, outputs={}, output_digest="d", started="2026-11-20T00:00:00",
                 finished="2026-11-20T00:05:00", duration_s=300.0,
                 warnings=list(warnings))  # fmt: skip
    name = stage if unit is None else f"{stage}.{unit}"
    proj.manifests_dir.mkdir(exist_ok=True)
    (proj.manifests_dir / f"{name}.json").write_text(m.model_dump_json())


@pytest.fixture
def project(tmp_path) -> Project:
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    _manifest(proj, "mask", "B_mid", warnings=["one"])
    _manifest(proj, "mask", "A_low")
    _manifest(proj, "mesh_densify", "nearest")
    (proj.manifests_dir / "broken.json").write_text("{not json")
    return proj


def test_overview_reads_manifests_only(project):
    before = sorted(p.name for p in project.root.rglob("*"))
    ov = overview.load(project.root)
    assert ov.name == "proj" and ov.frames is None and ov.grouping == "missing"
    rows = [(r.stage, r.unit, r.state) for r in ov.stages]
    # pipeline order: mask before mesh; units sorted; an unreadable manifest is shown, not hidden
    assert rows[:3] == [("mask", "A_low", "done"), ("mask", "B_mid", "done"),
                        ("mesh_densify", "nearest", "done")]  # fmt: skip
    assert ("broken", None, "unreadable") in rows
    assert next(r for r in ov.stages if r.unit == "B_mid").warnings == 1
    assert sorted(p.name for p in project.root.rglob("*")) == before  # wrote nothing


def test_a_start_near_its_memory_budget_is_shown(qtbot, project):
    """Owner 2026-12-05: a solve's memory warning (a start over 80 % of its budget) is listed
    with the project's problems, and every stage's warnings are the warnings cell's tooltip."""
    from turntable2mesh.app.main import build

    w = (
        "memory: start s03 of proj (325 frames) used 6.0 GiB of its 6.9 GiB budget (87 %, over "
        "80 %): COLMAP 3.5 of 4.4, Python 2.5 of 2.5 (shared over 4 at once); no join"
    )
    _manifest(project, "solve", warnings=[w])
    ov = overview.load(project.root)
    assert f"solve: {w}" in ov.problems
    assert not any("one" == p for p in ov.problems)  # other warnings stay in their row
    _app, win = build()
    qtbot.addWidget(win)
    screen = win.import_screen
    screen.show_overview(ov)
    row = next(i for i, r in enumerate(ov.stages) if r.stage == "solve")
    assert screen.table.item(row, 5).toolTip() == w
    assert w in screen.problems.text()


def test_theme_user_overrides_and_neutral_default(tmp_path):
    from turntable2mesh.app import theme

    user = tmp_path / "theme.toml"
    user.write_text('[fonts]\nui = "Some Font"\n[dark]\naccent = "#123456"\n')
    mine = theme.tokens(user)
    assert mine["accent"] == "#123456" and mine["fonts"]["ui"] == "Some Font"
    assert mine["bg"] == "#303030"  # untouched keys come from theme/default.toml
    neutral = theme.tokens(user, use_user=False)
    assert neutral["accent"] == "#37b3a1"


def test_window_steps_and_open_project(qtbot, project):
    from turntable2mesh.app.main import build
    from turntable2mesh.app.steps import STEPS

    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    assert [win.steps.item(i).text() for i in range(win.steps.count())] == [s[0] for s in STEPS]
    assert [s[0] for s in STEPS] == ["Import", "Setup", "Groups", "Masks", "Fix", "Process"]
    assert win.open_project(project.root)
    t = win.import_screen.table
    assert t.rowCount() == 4 and t.item(0, 0).text() == "mask" and t.item(0, 2).text() == "done"
    assert "opened" in win.log_view.toPlainText()
    assert win.windowTitle() == "turntable2mesh: proj"
    win.steps.setCurrentRow(5)
    assert win.stack.currentIndex() == 5


def test_import_stage_table_folded_under_details(qtbot, project):
    """Stage 5 (owner, 2026-12-11): a short done / next line; the stage table under Details,
    folded until opened."""
    from turntable2mesh.app import wording
    from turntable2mesh.app.main import build
    from turntable2mesh.app.window import done_line

    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    assert win.open_project(project.root)
    s = win.import_screen
    assert s.details.head.text() == "Details" and not s.details.head.isChecked()
    assert not s.table.isVisible()  # folded
    line = s.done_line.text()
    ov = overview.load(project.root)
    done = sum(1 for r in ov.stages if r.state == "done")
    assert line.startswith(f"{done} of 4 parts done") and line.endswith(" · next: Setup")
    assert not wording.breaks(line, "label")
    s.details.head.click()
    assert s.table.isVisible() and s.table.rowCount() == 4
    for r in ov.stages:
        r.state = "done"
    ov.stages[0].state = "stale"
    assert done_line(ov).startswith("3 of 4 parts done · 1 to re-run · ")
    ov.stages = []
    assert done_line(ov).startswith("Nothing run yet · ")


def test_not_a_project_folder(qtbot, tmp_path):
    from turntable2mesh.app.main import build

    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    assert not win.open_project(tmp_path)
    assert "Not a project folder" in win.import_screen.path_label.text()


def test_screenshots_one_png_per_screen(qtbot, project, tmp_path):
    from turntable2mesh.app.main import build, screenshots

    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    paths = screenshots(win, tmp_path / "shots")
    assert [p.name for p in paths] == ["01_import.png", "02_setup.png", "03_groups.png",
                                       "04_masks.png", "05_fix.png", "06_process.png"]  # fmt: skip
    assert all(p.stat().st_size > 1000 for p in paths)


def test_cli_app_command_offscreen(project, tmp_path):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}  # fmt: skip
    out = tmp_path / "cli_shots"
    r = subprocess.run([sys.executable, "-m", "turntable2mesh.cli", "app", str(project.root),
                        "--screenshot", str(out), "--default-theme"],
                       capture_output=True, text=True, env=env, timeout=120)  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(list(out.glob("*.png"))) == 6
    assert json.dumps(r.stdout).count(".png") == 6
