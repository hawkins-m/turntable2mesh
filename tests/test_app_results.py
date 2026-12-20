"""Survey stage 2 (a first draft): the Results window lists what a project made, one card per
output with Open folder, Open in Blender for a mesh when Blender is set up, previews and key
numbers; a failed gate is explained in plain words. Synthetic outputs, offscreen."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from PIL import Image

from turntable2mesh.app import jobs as J
from turntable2mesh.app import results as R
from turntable2mesh.core.project import Project

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def _png(p: Path, size=(600, 400), colour=(180, 60, 40)) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(p)


def make_outputs(root: Path, gate_pass: bool = True, finished: bool = True) -> None:
    """A COLMAP export, a finished asset, full-size photos and a gate report, all synthetic."""
    ex = root / "60_exports"
    col = ex / "colmap"
    col.mkdir(parents=True)
    (col / "manifest.json").write_text(json.dumps({
        "images": 269, "registered": 267, "mean_reproj_px": 0.7791,
        "not_solved_rings": {"A_low": ["IMG_1"]}}))  # fmt: skip
    for ring in ("A_mid", "B_mid"):
        _png(root / "50_reports" / "previews" / f"{ring}.jpg", colour=(60, 120, 200))
    fin = ex / "finish" / "nearest"
    fin.mkdir(parents=True)
    obj = "v 0 0 0\nvt 0 0\n" + "f 1/1 1/1 1/1\n" * 99437  # the summary's 100,000: pre-repair
    (fin / "asset.obj").write_text(obj)
    (fin / "asset_mm.obj").write_text(obj)
    _png(fin / "colour.png", (2048, 2048))
    _png(fin / "uv_layout.png", (512, 512), (240, 240, 240))
    if finished:
        (fin / "summary.json").write_text(json.dumps({
            "units": "mm", "working_mesh": {"faces": 100000, "watertight": False},
            "uv": {"atlas": 8192}, "texture": {"level": 1},
            "normal": {"space": "tangent"}}))  # fmt: skip
    full = ex / "fullres" / "images"
    full.mkdir(parents=True)
    for i in range(3):
        (full / f"IMG_{i}.jpg").write_bytes(b"x" * 1500)
    gate = {"one_model": True, "registered_ok": True, "circularity_ok": True,
            "reproj_ok": gate_pass, "pass": gate_pass}  # fmt: skip
    (root / "50_reports" / "gate.json").write_text(json.dumps({
        "gate": gate, "params": {"max_mean_reproj_px": 1.0}, "mean_reproj_px": 1.42}))  # fmt: skip


def test_outputs_read_in_plain_words(project):
    make_outputs(project.root)
    outs = R.outputs(project.root)
    assert [o.title for o in outs] == ["Finished asset", "COLMAP", "Full-size photos"]
    fin, col, full = outs
    assert fin.numbers == ["99,437 faces", "not watertight", "texture 8192² from 1/2-size photos",
                           "normal map", "millimetres"]  # fmt: skip
    assert fin.mesh is not None and fin.mesh.name == "asset_mm.obj" and len(fin.previews) == 2
    assert col.numbers == ["267/269 placed", "error 0.78 px", "left out: A_low"]
    assert len(col.previews) == 2 and col.mesh is None
    assert full.numbers == ["3 files · 4.5 KB"] and full.mesh is None
    assert R.gate_note(project.root) is None


def test_unfinished_asset_says_so(project):
    make_outputs(project.root, finished=False)
    fin = R.outputs(project.root)[0]
    assert fin.problem.startswith("Not finished") and fin.numbers == []


def test_screen_cards_buttons_and_previews(qtbot, project, monkeypatch):
    make_outputs(project.root)
    opened, started = [], []
    monkeypatch.setattr(R, "open_folder", lambda f: opened.append(f) or True)
    monkeypatch.setattr(R, "start_detached", lambda argv: started.append(argv) or True)
    monkeypatch.setattr(R, "blender", lambda root: None)  # not set up
    s = R.ResultsScreen()
    qtbot.addWidget(s)
    s.set_project(project.root)
    s.show()
    assert s.title.text() == "Results · proj" and not s.gate.isVisible()
    assert not s.empty.isVisible() and len(s.cards) == 3
    # the card's face count is the saved OBJ's (release check 2026-12-15)
    from turntable2mesh.app.wording import widget_texts

    texts = " ".join(t for _, t, _ in widget_texts(s.cards[0]))
    assert "99,437 faces" in texts and "100,000" not in texts
    assert not any(c.blender_btn.isVisible() for c in s.cards)  # no Blender: no button
    qtbot.waitUntil(lambda: s.cards[0].pic_labels[0].pixmap() is not None
                    and not s.cards[0].pic_labels[0].pixmap().isNull())  # fmt: skip
    pm = s.cards[0].pic_labels[0].pixmap()
    assert max(pm.width(), pm.height()) <= R.PREVIEW  # loaded small
    s.cards[1].folder_btn.click()
    assert opened == [project.root / "60_exports" / "colmap"]


# a stand-in Blender: as the build (-b) it saves a scene file and prints the read-back line;
# FAIL makes the build exit 1 with nothing saved, as an import that fails its poll does
FAKE_BLENDER = """#!/bin/sh
if [ "$1" = "-b" ]; then
  [ -n "$FAIL" ] && { echo "RuntimeError: Operator bpy.ops.wm.obj_import.poll() failed"; exit 1; }
  blend="$7"
  printf BLENDER > "$blend"
  echo "check: meshes=1 faces=99437 colour=1 normal=1 smooth=1 light=1 file=$(basename "$blend")" \\
    > "$blend.check"
fi
"""


def _blender_set_up(project, isolated_config, tmp_path, monkeypatch):
    prog = tmp_path / "blender"
    prog.write_text(FAKE_BLENDER)
    prog.chmod(0o755)
    isolated_config.write_text(isolated_config.read_text() + f'[binaries]\nblender = "{prog}"\n')
    # a cache folder that doesn't exist yet (blender-button, 2026-12-15: the build's log went
    # into a missing folder, and the import then ran inside the user's own Blender)
    monkeypatch.setenv("T2M_CACHE_DIR", str(tmp_path / "no-such" / "cache"))
    return prog


def test_open_in_blender_when_set_up(qtbot, project, monkeypatch, isolated_config, tmp_path):
    make_outputs(project.root)
    prog = _blender_set_up(project, isolated_config, tmp_path, monkeypatch)
    assert R.blender(project.root) == str(prog)
    started = []
    monkeypatch.setattr(R, "start_detached", lambda argv: started.append(argv) or True)
    s = R.ResultsScreen()
    qtbot.addWidget(s)
    s.set_project(project.root)
    s.show()
    fin = s.cards[0]
    assert fin.blender_btn.isVisible() and not s.cards[1].blender_btn.isVisible()
    fin.blender_btn.click()
    # first the build: a background Blender with factory settings, never the user's own
    build = fin.build
    assert build is not None and build.program() == str(prog)
    args = build.arguments()
    assert args[:4] == ["-b", "--factory-startup", "--python", args[3]]
    assert args[3].endswith("blender_scene.py") and args[5].endswith("asset_mm.obj")
    blend = R.scene_path(Path(args[5]))
    assert args[6] == str(blend) and blend.suffix == ".blend"
    assert started == [] and fin.scene_note.text() == R.SCENE_MAKING
    # then, once the saved file's read-back holds the mesh, the saved file is opened
    qtbot.waitUntil(lambda: bool(started), timeout=10000)
    assert started == [[str(prog), str(blend)]] and blend.is_file()
    assert not fin.scene_note.isVisible() and fin.blender_btn.isEnabled()
    # once built (newer than the mesh and its textures), the button opens it directly
    fin.blender_btn.click()
    assert fin.build is None and started[-1] == [str(prog), str(blend)]
    # a scene an older version of blender_scene.py built (unversioned name) is never opened
    from turntable2mesh.finish.blender_scene import SCENE_VERSION

    assert blend.name.endswith(f"-v{SCENE_VERSION}.blend") and SCENE_VERSION >= 3


def test_blender_not_opened_when_the_build_fails(qtbot, project, monkeypatch, isolated_config,
                                                 tmp_path):  # fmt: skip
    from turntable2mesh.app.wording import widget_texts

    make_outputs(project.root)
    prog = _blender_set_up(project, isolated_config, tmp_path, monkeypatch)
    monkeypatch.setenv("FAIL", "1")
    started = []
    monkeypatch.setattr(R, "start_detached", lambda argv: started.append(argv) or True)
    s = R.ResultsScreen()
    qtbot.addWidget(s)
    s.set_project(project.root)
    s.show()
    fin = s.cards[0]
    fin.blender_btn.click()
    qtbot.waitUntil(lambda: fin.build is None, timeout=10000)
    assert started == []  # no Blender window
    assert fin.scene_note.isVisible() and fin.scene_note.text() == R.SCENE_PROBLEM
    assert len(R.SCENE_PROBLEM.split()) <= 10 and fin.scene_note.objectName() == "problem"
    assert any(t == R.SCENE_PROBLEM for _, t, _ in widget_texts(fin))
    blend = R.scene_path(fin.output.mesh)
    assert "poll() failed" in R.scene_log(blend).read_text()  # the detail is in the log
    assert str(R.scene_log(blend)) in fin.scene_note.toolTip()
    # a stale or broken scene file is never opened either: no check line, no opening
    blend.write_bytes(b"BLENDER")
    R.scene_check(blend).write_text("Traceback\n")
    assert R.scene_problem(blend).startswith("no check line")
    fin.blender_btn.click()
    qtbot.waitUntil(lambda: fin.build is None, timeout=10000)
    assert started == [] and fin.blender_btn.isEnabled()
    # a Blender that cannot start at all says the same
    monkeypatch.delenv("FAIL")
    (tmp_path / "blender").unlink()
    fin.open_blender(str(prog))
    qtbot.waitUntil(lambda: fin.build is None, timeout=10000)
    assert started == [] and fin.scene_note.text() == R.SCENE_PROBLEM


def test_scene_check_line(tmp_path):
    blend = tmp_path / "a-v3.blend"
    assert R.scene_problem(blend).startswith("no scene file")
    blend.write_bytes(b"BLENDER")
    R.scene_check(blend).write_text("scene: ...\ncheck: meshes=0 faces=0 file=a-v3.blend\n")
    assert R.scene_problem(blend) == "scene holds 0 mesh(es), 0 faces"
    R.scene_check(blend).write_text("check: meshes=1 faces=12 file=other.blend\n")
    assert "not a-v3.blend" in R.scene_problem(blend)
    R.scene_check(blend).write_text("check: meshes=1 faces=12 colour=1 file=a-v3.blend\n")
    assert R.scene_problem(blend) == ""


def test_failed_gate_explained_and_goes_to_masks(qtbot, project):
    make_outputs(project.root, gate_pass=False)
    s = R.ResultsScreen()
    qtbot.addWidget(s)
    s.set_project(project.root)
    s.show()
    assert s.gate.isVisible()
    text = s.gate_text.text()
    assert "didn't pass the checks" in text and "Camera error 1.42 px" in text
    assert "didn't pass the quality checks" in s.gate.toolTip()  # the full words, one hover away
    assert "failed" not in text.lower().replace("what failed", "")  # never the bare word
    with qtbot.waitSignal(s.go_to) as sig:
        s.gate_btn.click()
    assert sig.args == ["Masks"]


def test_nothing_made_yet(qtbot, project):
    s = R.ResultsScreen()
    qtbot.addWidget(s)
    s.set_project(project.root)
    s.show()
    assert s.empty.isVisible() and not s.cards and not s.gate.isVisible()


def test_window_opens_results_from_the_process_screen(qtbot, project, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from turntable2mesh.app import steps as ST
    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "jobs")
    make_outputs(project.root, gate_pass=False)
    _, win = build(project.root, use_user_theme=False)
    qtbot.addWidget(win)
    win.show()
    win.steps.setCurrentRow(ST.NAMES.index("Process"))
    ps = win.process_screen
    assert ps.results_btn.isVisible() and ps.results_btn.objectName() != "primary"
    primary = [b for b in ps.findChildren(QPushButton)
               if b.objectName() == "primary" and b.isVisible()]  # fmt: skip
    assert len(primary) <= 1
    ps.results_btn.click()
    assert win.results is not None and win.results.isVisible() and len(win.results.cards) == 3
    win.results.gate_btn.click()
    assert win.steps.currentRow() == ST.NAMES.index("Masks")


def test_finished_asset_says_texture_once():
    """The facts line names the texture once: its size and the photos it came from (ui2-7 G)."""
    facts = {"faces": 1000, "watertight": True, "atlas": 8192, "texture_level": 1}
    words = R._numbers("finish", {**facts, "normal_map": True, "millimetres": True})
    line = " · ".join(words)
    assert line.count("texture") == 1
    assert "texture 8192² from 1/2-size photos" in words
    assert "texture from full-size photos" in R._numbers("finish", {"texture_level": 0})
    assert not any("texture" in w for w in R._numbers("finish", {"faces": 5}))
