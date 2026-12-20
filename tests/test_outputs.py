"""What a project made (core/outputs.py, Qt-free): one entry per output folder under 60_exports/
(a finished asset per mask mode), the same texts as the Results window, reported by `status
--json`. Synthetic export folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import outputs as O
from turntable2mesh.core.project import Project

KEYS = {"key", "title", "what_for", "folder", "exists", "made", "numbers", "previews", "mesh",
        "problem", "facts"}  # fmt: skip


@pytest.fixture
def project(tmp_path, isolated_config) -> Project:
    (tmp_path / "photos").mkdir()
    return Project.create(tmp_path / "proj", tmp_path / "photos")


def _manifest(root: Path, name: str, finished: str) -> None:
    (root / "manifests").mkdir(exist_ok=True)
    (root / "manifests" / f"{name}.json").write_text(json.dumps({"finished": finished}))


def make_outputs(root: Path, finished: bool = True, modes: tuple[str, ...] = ("nearest",)) -> None:
    ex = root / "60_exports"
    col = ex / "colmap"
    col.mkdir(parents=True)
    (col / "manifest.json").write_text(json.dumps({
        "images": 269, "registered": 267, "mean_reproj_px": 0.7791,
        "exported": "2026-12-01T10:00:00", "not_solved_rings": {"A_low": ["IMG_1"]}}))  # fmt: skip
    prev = root / "50_reports" / "previews"
    prev.mkdir(parents=True)
    for ring in ("A_mid", "B_mid"):
        (prev / f"{ring}.jpg").write_bytes(b"jpg")
    for mode in modes:
        fin = ex / "finish" / mode
        fin.mkdir(parents=True)
        for f in ("asset.obj", "asset_mm.obj"):  # 99,437 faces; the summary's is pre-repair
            (fin / f).write_text("v 0 0 0\nvt 0 0\n" + "f 1/1 1/1 1/1\n" * 99437)
        for f in ("colour.png", "uv_layout.png"):
            (fin / f).write_bytes(b"png")
        if finished:
            (fin / "summary.json").write_text(json.dumps({
                "units": "mm", "working_mesh": {"faces": 100000, "watertight": False},
                "uv": {"atlas": 8192}, "texture": {"level": 1},
                "normal": {"space": "tangent"}}))  # fmt: skip
            _manifest(root, f"finish_uv.{mode}", "2026-12-02T09:00:00")
            _manifest(root, f"finish_bake.{mode}", "2026-12-02T11:00:00")
    full = ex / "fullres" / "images"
    full.mkdir(parents=True)
    for i in range(3):
        (full / f"IMG_{i}.jpg").write_bytes(b"x" * 1500)
    _manifest(root, "export.fullres", "2026-12-01T12:00:00")


def test_entries_read_as_the_results_window(project):
    make_outputs(project.root)
    outs = O.outputs(project.root)
    assert all(set(o) == KEYS for o in outs)
    assert [o["key"] for o in outs] == ["finish/nearest", "colmap", "fullres"]
    fin, col, full = outs
    assert fin["title"] == "Finished asset" and fin["what_for"].startswith("A light mesh")
    assert fin["numbers"] == ["99,437 faces", "not watertight", "texture 8192 × 8192",
                              "texture from photos at 1/2 size", "normal map",
                              "in millimetres"]  # fmt: skip
    root = project.root.resolve()
    assert fin["folder"] == str(root / "60_exports" / "finish" / "nearest") and fin["exists"]
    assert fin["mesh"] == fin["folder"] + "/asset_mm.obj" and len(fin["previews"]) == 2
    assert fin["made"] == "2026-12-02T11:00:00" and fin["problem"] == ""
    assert col["numbers"] == ["267 of 269 photos placed", "average error 0.78 px",
                              "rings left out: A_low"]  # fmt: skip
    assert col["made"] == "2026-12-01T10:00:00" and col["mesh"] is None
    assert col["previews"] == [str(root / "50_reports" / "previews" / f"{r}.jpg")
                               for r in ("A_mid", "B_mid")]  # fmt: skip
    assert full["numbers"] == ["3 files · 4.5 KB"] and full["mesh"] is None
    assert full["made"] == "2026-12-01T12:00:00" and full["title"] == "Full-size photos"
    assert fin["facts"] == {"faces": 99437, "watertight": False, "atlas": 8192, "normal_map": True,
                            "texture_level": 1, "millimetres": True}  # fmt: skip
    assert col["facts"] == {"images": 269, "registered": 267, "mean_reproj_px": 0.7791,
                            "not_solved_rings": ["A_low"]}  # fmt: skip
    assert full["facts"] == {"files": 3, "bytes": 4500}
    json.dumps(outs)  # plain JSON


def test_unfinished_asset_and_several_modes(project):
    make_outputs(project.root, finished=False, modes=("nearest", "soft"))
    fins = [o for o in O.outputs(project.root) if o["key"].startswith("finish/")]
    assert [o["title"] for o in fins] == ["Finished asset (nearest)", "Finished asset (soft)"]
    assert all(o["problem"].startswith("Not finished") and o["numbers"] == [] for o in fins)
    assert all(o["made"] is None and o["mesh"].endswith("asset_mm.obj") for o in fins)


def test_nothing_made_and_unknown_folders(project):
    assert O.outputs(project.root) == []
    other = project.root / "60_exports" / "mystery"
    other.mkdir(parents=True)
    (other / "thing.ply").write_bytes(b"ply")
    (o,) = O.outputs(project.root)
    assert o["key"] == "mystery" and o["title"] == "mystery" and o["what_for"] == ""
    assert o["mesh"].endswith("thing.ply") and o["made"] is None


def test_status_json_reports_the_outputs(project):
    r = CliRunner().invoke(app, ["status", str(project.root), "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["outputs"] == []
    make_outputs(project.root)
    r = CliRunner().invoke(app, ["status", str(project.root), "--json"])
    assert r.exit_code == 0, r.output
    st = json.loads(r.output)
    assert [o["key"] for o in st["outputs"]] == ["finish/nearest", "colmap", "fullres"]
    assert st["outputs"] == O.outputs(project.root)


def test_the_results_window_reads_these_entries(project, monkeypatch):
    """The window words the entries its own way (shorter), but reads nothing else: with the
    entries replaced, its cards follow them, folder, mesh and previews included."""
    pytest.importorskip("PySide6")
    from turntable2mesh.app import results as R

    make_outputs(project.root)
    assert [o.key for o in R.outputs(project.root)] == [o["key"] for o in O.outputs(project.root)]
    fake = [{"key": "colmap", "title": "x", "what_for": "y", "folder": "/f", "exists": True,
             "made": None, "numbers": [], "previews": ["/p.jpg"], "mesh": "/m.obj",
             "problem": "", "facts": {"images": 9, "registered": 8}}]  # fmt: skip
    monkeypatch.setattr(O, "outputs", lambda root: fake)
    (o,) = R.outputs(project.root)
    assert (o.key, o.title, o.folder, o.mesh) == ("colmap", R.KNOWN["colmap"][0], Path("/f"),
                                                  Path("/m.obj"))  # fmt: skip
    assert o.previews == [Path("/p.jpg")] and o.numbers == ["8/9 placed"]
