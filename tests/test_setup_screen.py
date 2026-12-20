"""Slice S4, the Setup screen: camera, lens and focal length from EXIF with overrides written
through `set`, the focal-length warning, and Process's notice. Synthetic projects; offscreen."""

from __future__ import annotations

import os
import tomllib

import pytest

from turntable2mesh.core.project import Project
from turntable2mesh.stages import ingest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _project(tmp_path, frames=True) -> Project:
    (tmp_path / "photos").mkdir(exist_ok=True)
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    if frames:
        fr = [ingest.Frame(stem=f"IMG_{i:04d}", kind="raw", lens_group="g", proxy_size=(300, 200),
                           focal_px=600.0,
                           exif=ingest.ExifInfo(camera="Cam X", lens="Lens 50", focal_mm=50.0))
              for i in range(3)]  # fmt: skip
        ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                               exposure_scale=1, exposure_stat=0, lens_groups={},
                               warning_counts={}, frames=fr)  # fmt: skip
        proj.frames_json.write_text(ff.model_dump_json())
    return proj


@pytest.fixture
def window(qtbot, isolated_config, monkeypatch):
    from turntable2mesh.app.main import build

    monkeypatch.setenv("PYTHONPATH", SRC)  # `set` runs as a CLI subprocess from this checkout
    _, win = build(use_user_theme=False)
    qtbot.addWidget(win)
    return win


def test_focal_text():
    from turntable2mesh.app.setup import focal_text

    assert focal_text("70") == ("70", "") and focal_text(" 35,5 ") == ("35.5", "")
    assert focal_text("") == (None, "")
    assert "not a number" in focal_text("wide")[1]
    assert "over 0" in focal_text("0")[1] and "2000" in focal_text("2500")[1]


def test_camera_fields_show_exif_and_save_overrides(window, tmp_path):
    proj = _project(tmp_path)
    assert window.open_project(proj.root)
    st = window.setup_screen
    assert st.exif_label.text() == "EXIF: Cam X · Lens 50 · 50 mm"
    assert st.focal.placeholderText() == "EXIF: 50" and st.lens.placeholderText() == "EXIF: Lens 50"
    assert st.focal.isEnabled() and not st.save_btn.isEnabled()
    saved = []
    st.saved.connect(lambda: saved.append(1))
    st.lens.setText("Other lens")  # a label: nothing goes stale
    st.save()
    meta = tomllib.loads(proj.project_toml.read_text())
    assert meta["camera"]["lens"] == "Other lens" and "focal_mm" not in meta["camera"]
    assert meta["camera"]["exif"] == {"model": "Cam X", "lens": "Lens 50", "focal_mm": 50.0}
    assert st.stale_note.text() == "" and saved == [1]
    st.focal.setText("0")
    assert not st.save_btn.isEnabled() and "over 0" in st.message.text()
    st.focal.setText("70")
    assert st.save_btn.isEnabled()
    st.save()
    meta = tomllib.loads(proj.project_toml.read_text())
    assert meta["camera"]["focal_mm"] == 70.0
    assert st.stale_note.text() == "Focal length changed. Solve re-runs."
    assert "every stage after it are now stale" in st.stale_note.toolTip()
    assert st.focal.text() == "70" and not st.save_btn.isEnabled()
    st.focal.setText("")  # back to EXIF
    st.lens.setText("")
    st.save()
    meta = tomllib.loads(proj.project_toml.read_text())
    assert "focal_mm" not in meta["camera"] and "lens" not in meta["camera"]
    assert meta["camera"]["exif"]["focal_mm"] == 50.0  # the originals stay recorded


def test_camera_fields_wait_for_exif(window, tmp_path):
    proj = _project(tmp_path, frames=False)
    assert window.open_project(proj.root)
    st = window.setup_screen
    assert not st.focal.isEnabled() and not st.model.isEnabled()
    assert st.exif_label.text() == "No EXIF yet. Run Prepare."
    assert "once Prepare has read the photos" in st.exif_label.toolTip()
    st.diameter.fields[0].setText("19")  # sizes don't need EXIF
    assert st.save_btn.isEnabled()


def test_process_says_a_focal_override_reruns_the_solve(window, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from turntable2mesh.app import jobs as J
    from turntable2mesh.core import status

    proj = _project(tmp_path)
    stale = SimpleNamespace(
        state="stale", reason="inputs changed: camera_overrides", kind="inputs", effect=""
    )
    monkeypatch.setattr(status, "unit_states", lambda p: {("solve", None): stale})
    assert J.camera_override_pending(proj.root)
    assert window.open_project(proj.root)
    assert "re-runs the solve" in window.process_screen.camera_note.text()
    stale.reason = "inputs changed: masks"
    assert not J.camera_override_pending(proj.root)
    window.process_screen.load_skipped()
    assert window.process_screen.camera_note.text() == ""
