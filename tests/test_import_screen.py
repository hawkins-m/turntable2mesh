"""Slice S3, the Import screen: scan a photo folder (counts, EXIF warnings), plan the project
folder, and Prepare as a job that opens the new project. Synthetic folders; offscreen."""

from __future__ import annotations

import os
import shutil
import signal
import sys
from pathlib import Path

import pytest
from fixtures.waits import JOB_MS

from turntable2mesh.app import importer as I
from turntable2mesh.core import exif
from turntable2mesh.core.project import Project

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _photos(d: Path, raws=6, pairs=6, lone_jpg=2, sub=True) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for i in range(raws):
        (d / f"IMG_{i:04d}.CR3").write_bytes(b"raw")
    for i in range(pairs):
        (d / f"IMG_{i:04d}.JPG").write_bytes(b"jpg")
    for i in range(lone_jpg):
        (d / f"IMG_{100 + i:04d}.JPG").write_bytes(b"jpg")
    (d / "notes.txt").write_text("not a photo")
    if sub:
        (d / "rejects").mkdir()
        (d / "rejects" / "IMG_9999.JPG").write_bytes(b"jpg")
    return d


def _fake_exif(monkeypatch, infos):
    monkeypatch.setattr(
        exif, "read_tags", lambda paths, exiftool="exiftool": list(range(len(paths)))
    )
    monkeypatch.setattr(exif, "to_info", lambda i: infos[i % len(infos)])


def test_scan_counts_and_exif_warnings(tmp_path, monkeypatch):
    good = exif.ExifInfo(camera="Canon EOS R8", lens="RF50mm F1.8 STM", focal_mm=50.0,
                         sensor_long_mm=36.0, exif_long_px=6000, exposure_program="Manual",
                         focus_label="0.60-0.67 m")  # fmt: skip
    auto = good.model_copy(update={"exposure_program": "Aperture-priority AE",
                                   "focus_label": "0.54-0.60 m"})  # fmt: skip
    bare = exif.ExifInfo(camera="Canon EOS R8", lens="RF50mm F1.8 STM")
    _fake_exif(monkeypatch, [good, good, auto, bare])
    sc = I.scan(_photos(tmp_path / "shoot"))
    assert sc.ok and sc.files == 8 and (sc.raw, sc.images, sc.pairs) == (6, 8, 6)
    assert sc.kinds == {".cr3": 6, ".jpg": 8} and sc.sampled == 8
    w = "\n".join(sc.warnings)
    assert "2 without RAW" in w
    assert "exposure program Aperture-priority AE (not Manual): 2/8 sampled" in w
    assert "No focal length in EXIF: 2/8 sampled" in w
    assert "2 focal lengths in sample" in w  # 50 mm and unknown
    assert "Focus varies (2 distances)" in w
    assert any("rejects" in n for n in sc.notes) and any("6 RAW pairs" in n for n in sc.notes)


def test_scan_samples_a_spread_and_survives_missing_exiftool(tmp_path, monkeypatch):
    seen = {}

    def tags(paths, exiftool="exiftool"):
        seen["paths"] = [p.name for p in paths]
        raise FileNotFoundError("exiftool")

    monkeypatch.setattr(exif, "read_tags", tags)
    d = tmp_path / "big"
    d.mkdir()
    for i in range(100):
        (d / f"F{i:03d}.jpg").write_bytes(b"x")
    sc = I.scan(d, sample=5)
    assert seen["paths"] == ["F000.jpg", "F025.jpg", "F050.jpg", "F074.jpg", "F099.jpg"]
    assert sc.ok and sc.sampled == 0 and any("EXIF unread" in w for w in sc.warnings)


def test_scan_refuses_empty_or_missing(tmp_path):
    (tmp_path / "empty").mkdir()
    assert I.scan(tmp_path / "empty").error == "No photos found."
    assert I.scan(tmp_path / "nope").error == "Not a folder."


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="needs ExifTool")
def test_scan_reads_real_exif(tmp_path):
    from PIL import Image

    d = tmp_path / "real"
    d.mkdir()
    for i in range(3):
        img = Image.new("RGB", (32, 24), (i * 40, 90, 120))
        ex = Image.Exif()
        ex[0x010F], ex[0x0110] = "Canon", "Canon EOS R8"  # Make, Model
        img.save(d / f"IMG_{i}.jpg", exif=ex)
    sc = I.scan(d)
    assert sc.sampled == 3 and list(sc.cameras) == ["Canon EOS R8"]
    assert any("No focal length in EXIF" in w for w in sc.warnings)
    assert any("No RAWs" in w for w in sc.warnings)


def test_plan_checks_the_project_folder(tmp_path):
    photos = _photos(tmp_path / "shoot", sub=False)
    cfg = {"paths": {"projects_root": str(tmp_path / "projects")}}
    p = I.plan(photos, config=cfg)
    assert p.root == tmp_path / "projects" / "shoot" and not p.error and not p.existing
    assert I.plan(photos, config={}).error == I.NO_ROOT
    assert "inside photos" in I.plan(photos, photos / "proj").error
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    assert "not empty" in I.plan(photos, tmp_path / "full").error
    Project.create(tmp_path / "mine", photos)
    assert I.plan(photos, tmp_path / "mine").existing
    other = _photos(tmp_path / "other", sub=False)
    assert "another project" in I.plan(other, tmp_path / "mine").error


def test_prepare_command_and_diameter(tmp_path):
    p = I.Plan(tmp_path / "shoot", tmp_path / "proj")
    assert I.prepare_command(p, False) == ["prepare", str(p.folder), "--project", str(p.root)]
    assert I.prepare_command(p, True, " 19 cm ")[-3:] == ["--copy", "--turntable-diameter", "19 cm"]
    assert I.check_diameter("") == "" and I.check_diameter("7.5 in") == ""
    assert I.check_diameter("19") != ""


# --- the panel and Prepare (pytest-qt, offscreen) ------------------------------------------

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Stands in for `turntable2mesh prepare`: creates the project, then stops for input (exit 3)
FAKE_PREPARE = """
import sys
from pathlib import Path
from turntable2mesh.core import events
from turntable2mesh.core.project import Project

a = sys.argv[1:]
events.configure(a[1])
events.emit("command", command=a[2], argv=a)
root = Path(a[a.index("--project") + 1])
Project.create(root, Path(a[3]), copy="--copy" in a)
print("project:", root, flush=True)
print("argv:", " ".join(a[2:]), flush=True)
events.emit("exit", exit_code=3)
sys.exit(3)
"""


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch, isolated_config):
    from turntable2mesh.app import jobpanel
    from turntable2mesh.app import jobs as J
    from turntable2mesh.app.main import build

    monkeypatch.setattr(J, "jobs_dir", lambda: tmp_path / "cache" / "jobs")
    monkeypatch.setenv("PYTHONPATH", SRC)
    script = tmp_path / "fake_prepare.py"
    script.write_text(FAKE_PREPARE)
    orig = jobpanel.JobRunner.start
    started: list[int] = []

    def start(self, root, command, gpu=0):
        self.cli = [sys.executable, str(script)]
        why = orig(self, root, command, gpu)
        if self.job is not None:
            started.append(self.job.pid)
        return why

    monkeypatch.setattr(jobpanel.JobRunner, "start", start)
    good = exif.ExifInfo(camera="Canon EOS R8", lens="RF50mm", focal_mm=50.0, sensor_long_mm=36.0,
                         exif_long_px=6000, exposure_program="Manual",
                         white_balance="Auto")  # fmt: skip
    _fake_exif(monkeypatch, [good])
    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    yield win
    for pid in started:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_length_fields_and_helpers():
    assert I.length_text("19", "cm") == ("19 cm", "")
    assert I.length_text(" 7.5 ", "in") == ("7.5 in", "")
    assert I.length_text("1,2", "m") == ("1.2 m", "")
    assert I.length_text("", "mm") == (None, "")
    assert "not a number" in I.length_text("abc", "cm")[1]
    assert "over 0" in I.length_text("0", "cm")[1]
    assert "over 0" in I.length_text("-3", "cm")[1]
    assert I.split_length("7.5 in") == ("7.5", "in") and I.split_length('8"') == ("8", "in")
    assert I.split_length("205 mm") == ("205", "mm") and I.split_length("junk") == ("", "cm")
    from turntable2mesh.core.units import parse_length

    assert parse_length("1.2 m") == 1200.0  # metres, for the dropdown (and `set`)


def test_panel_shows_the_scan_and_checks_inputs(window, tmp_path):
    photos = _photos(tmp_path / "shoot")
    panel = window.import_screen.new_panel
    assert panel.isHidden()
    panel.load(photos, tmp_path / "projects" / "shoot")
    assert not panel.isHidden() and panel.prepare_btn.isEnabled()
    assert "8 photos" in panel.summary.text() and "Canon EOS R8" in panel.summary.text()
    assert "white balance Auto: 8/8 sampled" in panel.warnings.text()
    assert panel.message.text() == "Prepare makes shoot."
    assert "Prepare creates" in panel.message.toolTip()
    d = panel.diameter
    assert d.unit.currentText() == "cm" and [d.unit.itemText(i) for i in range(4)] == [
        "in", "cm", "mm", "m"]  # fmt: skip
    d.fields[0].setText("abc")  # refused inline
    assert not panel.prepare_btn.isEnabled() and "not a number" in panel.message.text()
    d.fields[0].setText("0")
    assert not panel.prepare_btn.isEnabled() and "over 0" in panel.message.text()
    d.fields[0].setText("19")
    assert panel.prepare_btn.isEnabled() and d.values() == (["19 cm"], "")
    panel.dims.fields[0].setText("8")
    panel.dims.fields[1].setText("-1")
    assert not panel.prepare_btn.isEnabled()
    panel.dims.fields[1].setText("")
    panel.dims.fields[0].setText("")
    panel.root.setText(str(photos / "inside"))
    panel.replan()
    assert not panel.prepare_btn.isEnabled() and "inside photos" in panel.message.text()


def test_project_folder_follows_the_photos_unless_typed(window, tmp_path, monkeypatch):
    from turntable2mesh.app import importer

    a, b, c = (_photos(tmp_path / n, sub=False) for n in ("alpha", "beta", "gamma"))

    def suggest(folder, config=None):
        return tmp_path / "projects" / folder.name

    monkeypatch.setattr(importer, "suggested_root", suggest)
    panel = window.import_screen.new_panel
    panel.load(a)
    assert panel.root.text() == str(tmp_path / "projects" / "alpha")
    panel.load(b)  # a new photo folder: the suggestion follows
    assert panel.root.text() == str(tmp_path / "projects" / "beta")
    panel.root.setText("")
    from PySide6.QtTest import QTest

    QTest.keyClicks(panel.root, str(tmp_path / "mine"))  # the owner types his own
    panel.replan()
    panel.load(c)
    assert panel.root.text() == str(tmp_path / "mine")


def test_copy_box_follows_media_or_the_existing_project(window, tmp_path, monkeypatch):

    photos = _photos(tmp_path / "shoot", sub=False)
    panel = window.import_screen.new_panel
    panel.load(photos, tmp_path / "new")
    assert not panel.copy.isChecked() and panel.copy.isEnabled()  # not removable media
    monkeypatch.setattr("turntable2mesh.core.sources.is_removable", lambda p: True)
    panel.replan()
    assert panel.copy.isChecked()
    Project.create(tmp_path / "old", photos, copy=False)  # recorded copy = false
    panel.root.setText(str(tmp_path / "old"))
    panel.replan()
    assert panel.plan.existing and not panel.copy.isChecked() and not panel.copy.isEnabled()


def test_prepare_runs_as_a_job_and_opens_the_new_project(window, qtbot, tmp_path):
    photos = _photos(tmp_path / "shoot")
    root = tmp_path / "projects" / "shoot"
    panel = window.import_screen.new_panel
    panel.load(photos, root)
    panel.diameter.unit.setCurrentText("in")
    panel.diameter.fields[0].setText("7.5")
    panel.dims.unit.setCurrentText("in")
    panel.dims.fields[0].setText("8")
    panel.dims.fields[2].setText("1.6")  # length and height only
    panel.copy.setChecked(True)
    panel.prepare_btn.click()
    r = window.runner
    assert r.job is not None, panel.message.text()
    assert r.job.command == "prepare" and r.job.gpu == 0
    assert r.job.args == ["prepare", str(photos), "--project", str(root), "--copy",
                          "--turntable-diameter", "7.5 in", "--gpu", "0"]  # fmt: skip
    assert not panel.prepare_btn.isEnabled()  # one job at a time
    qtbot.waitUntil(lambda: r.outcome == "needs input", timeout=JOB_MS)
    assert window.job_panel.state.text() == "needs you"
    proj = Project.open(root)
    assert proj.meta["source"]["copy"] is True
    assert proj.meta["object"]["dimensions"] == ["8 in", "1.6 in"]  # written with `set`
    assert window.root == root.resolve() and window.windowTitle() == "turntable2mesh: shoot"
    assert panel.isHidden()
    assert "argv: prepare" in window.log_view.toPlainText()
    assert Path(r.job.log).parent.name == "job-logs"  # no project yet when it started


def test_setup_screen_edits_sizes_through_set(window, tmp_path):
    photos = _photos(tmp_path / "shoot", sub=False)
    proj = Project.create(tmp_path / "p", photos)
    proj.project_toml.write_text(proj.project_toml.read_text() + '\n[turntable]\ndiameter = '
                                 '"19 cm"  # ruler\n\n[object]\ndimensions = ["205 mm", '
                                 '"11.2 cm"]\n')  # fmt: skip
    assert window.open_project(proj.root)
    st = window.setup_screen
    assert st.diameter.values() == (["19 cm"], "")
    assert st.dims.unit.currentText() == "mm" and st.dims.values() == (["205 mm", "112 mm"], "")
    assert not st.save_btn.isEnabled()  # nothing changed yet
    st.diameter.unit.setCurrentText("in")
    st.diameter.fields[0].setText("7.5")
    st.dims.fields[0].setText("")
    st.dims.fields[1].setText("")  # emptied: removed
    assert st.save_btn.isEnabled()
    done = st.save()
    meta = Project.open(proj.root).meta
    assert meta["turntable"]["diameter"] == "7.5 in" and "dimensions" not in meta.get("object", {})
    assert "# ruler" in proj.project_toml.read_text()  # `set` keeps the comment
    assert len(done) == 2 and "Saved" in st.message.text()
    st.diameter.fields[0].setText("x")
    assert not st.save_btn.isEnabled() and "not a number" in st.message.text()


def test_one_size_value_is_the_length(window, tmp_path):
    """Owner, 2026-11-20: Width and Height wait for Length (the longest side); one value is the
    Length, two are the two longest sides."""
    from turntable2mesh.app.lengths import SIZE_HINT, SIZE_TIP

    assert SIZE_HINT == "Length = longest side."
    assert SIZE_TIP == ("Length is the longest side. One value? Use Length. Measure between "
                        "clear end points.")  # fmt: skip
    panel = window.import_screen.new_panel
    panel.load(_photos(tmp_path / "shoot"), tmp_path / "projects" / "shoot")
    d = panel.dims
    assert not d.fields[1].isEnabled() and not d.fields[2].isEnabled()
    assert "Length first" in d.fields[1].toolTip()
    d.fields[0].setText("21")
    assert d.fields[1].isEnabled() and d.fields[2].isEnabled()
    d.fields[1].setText("12")
    assert d.values() == (["21 cm", "12 cm"], "")
    d.fields[0].setText("")  # Length emptied: the others wait again and don't count
    assert not d.fields[1].isEnabled() and d.values() == ([], "")
    from turntable2mesh.core import settings

    assert "the first the longest side" in settings.SETTINGS["object.dimensions"].help
