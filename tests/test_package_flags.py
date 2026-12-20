"""The packages' "Frames to look at" (owner decision after the Radeon run, 2026-11-22): the flag
list's A and B frames; "flag list not made" when there is none, never "none"; a flag list that
appears or changes rewrites the README and manifest (and an existing zip) without re-exporting
the photos; `run` makes the flag list before the targets."""

from __future__ import annotations

import json
import zipfile

import pytest
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_photocatch import exported  # noqa: F401 (fixture)

from turntable2mesh.exporters import photocatch, realityscan
from turntable2mesh.stages import flags

PNG = photocatch.PhotocatchParams(fmt="png")


def _flag_list(proj, rows: list[dict]) -> None:
    d = flags.report_dir(proj)
    d.mkdir(parents=True, exist_ok=True)
    (d / "flags.json").write_text(json.dumps({"summary": {}, "frames": rows}))


def _a_row(stem: str) -> dict:
    a1 = {"run_px": 212.0, "run_frac": 0.11, "bbox": [0, 0, 1, 1]}
    return {"stem": stem, "ring": "A_mid", "frame": 0, "flag_masks": True, "flag_rgba": True,
            "A": {"a1": a1, "untrusted": False}}  # fmt: skip


def _photos(out):
    return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in (out / "images").iterdir()}


@pytest.mark.parametrize("pkg", [photocatch, realityscan])
def test_no_flag_list_says_so_then_the_list_rewrites_only_the_readme(exported, pkg):  # noqa: F811
    proj = exported
    assert pkg.run_project(proj, workers=0).status == "done"
    out = pkg.export_dir(proj)
    readme = (out / "README.txt").read_text()
    assert "Flag list not made" in readme and "None:" not in readme
    assert json.loads((out / "manifest.json").read_text())["flagged"] is None
    pkg.zip_folder(out)
    photos = _photos(out)

    stem = sorted(p.stem for p in (out / "images").glob("*.*") if ".mask" not in p.name)[0]
    _flag_list(proj, [_a_row(stem)])
    res = pkg.run_project(proj, workers=0)
    assert res.status == "done" and res.summary["readme_only"] and res.summary["flagged"] == 1
    assert _photos(out) == photos  # not re-exported
    readme = (out / "README.txt").read_text()
    assert f"{stem} (A_mid, class A): A turntable kept" in readme
    assert "Flag list not made" not in readme
    m = json.loads((out / "manifest.json").read_text())
    assert [f["stem"] for f in m["flagged"]] == [stem] and m["summary"]["flagged"] == 1
    with zipfile.ZipFile(out.with_suffix(".zip")) as z:  # the zip holds the new README
        assert z.read(f"{out.name}/README.txt").decode() == readme
    assert pkg.run_project(proj, workers=0).status == "cached"

    _flag_list(proj, [])  # a flag list with no A or B frame: now "none" is true
    assert pkg.run_project(proj, workers=0).summary["readme_only"]
    assert "None: the flag list has no class A or B frame here." in (out / "README.txt").read_text()
    assert _photos(out) == photos


def test_an_old_package_whose_list_read_none_is_updated_without_re_export(exported):  # noqa: F811
    """Packages written before this change recorded "no flag list" as []; their key, recomputed
    from the manifest's own list, still matches, so only the README changes."""
    proj = exported
    out = photocatch.export_dir(proj)
    _flag_list(proj, [])
    photocatch.run(proj, out, PNG, workers=0, force=True)  # recorded flagged = [] (as before)
    photos = _photos(out)
    stem = sorted(p.stem for p in (out / "images").iterdir())[1]
    _flag_list(proj, [_a_row(stem)])
    res = photocatch.run(proj, out, PNG, workers=0)
    assert res.summary["readme_only"] and _photos(out) == photos
    assert stem in (out / "README.txt").read_text()


def test_a_changed_photo_still_re_exports(exported):  # noqa: F811
    proj = exported
    out = photocatch.export_dir(proj)
    photocatch.run(proj, out, PNG, workers=0, force=True)
    first = next((out / "images").iterdir())
    first.write_bytes(first.read_bytes()[:100])  # damaged: sizes no longer match
    _flag_list(proj, [])
    res = photocatch.run(proj, out, PNG, workers=0)
    assert res.status == "done" and "readme_only" not in res.summary


def test_run_makes_the_flag_list_before_the_targets(monkeypatch):
    from turntable2mesh import cli
    from turntable2mesh.core import targets as T
    from turntable2mesh.core.stage import StageResult
    from turntable2mesh.exporters import fullres

    order: list[str] = []

    def fake(name):
        def f(*a, **k):
            order.append(name)
            return StageResult(stage=name, unit=None, status="cached", key="", output_digest="")

        return f

    monkeypatch.setattr(fullres, "run", fake("fullres"))
    monkeypatch.setattr(flags, "run", fake("flags"))
    monkeypatch.setattr(photocatch, "run_project", fake("photocatch"))
    monkeypatch.setattr(realityscan, "run_project", fake("realityscan"))
    monkeypatch.setattr(cli, "_report", lambda r: None)
    res = T.resolve({}, ["photocatch", "realityscan"], None, {})
    cli._run_targets(None, res, True, False, {})
    assert order == ["fullres", "flags", "photocatch", "realityscan"]
