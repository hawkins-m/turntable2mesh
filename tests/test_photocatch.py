"""PhotoCatch package (DESIGN.md §4.9): pure black background, object pixels kept above black,
EXIF kept, culled frames and clean plates left out. Synthetic project from test_fullres."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.exporters import fullres, photocatch
from turntable2mesh.stages import ingest

PNG = photocatch.PhotocatchParams(fmt="png")
EXIF = dict(
    camera="Canon EOS R8",
    lens="RF24-50mm F4.5-6.3 IS STM",
    focal_mm=50.0,
    sensor_long_mm=35.9,
    fnumber=16.0,
    shutter_s=0.3,
    iso=100.0,
    time_str="2026:11:07 10:00:00.00-08:00",
)


@pytest.fixture
def exported(fullres_project):  # noqa: F811
    ff = ingest.load_frames(fullres_project)
    for f in ff.frames:
        f.exif = ingest.ExifInfo(**EXIF)
    fullres_project.frames_json.write_text(ff.model_dump_json())
    fullres.run(fullres_project, workers=0)
    return fullres_project


def test_apply_mask_black_background_and_floor():
    img = np.array(
        [[[0, 0, 0], [2, 9, 9], [50, 60, 70]], [[0, 0, 0], [1, 1, 1], [3, 3, 3]]], np.uint8
    )
    keep = np.array([[False, True, True], [True, True, False]])
    out, raised = photocatch.apply_mask(img, keep, 3)
    assert (out[~keep] == 0).all()
    assert out[keep].min() >= 3 and raised == 3  # (2,9,9), (0,0,0) kept, (1,1,1)
    assert out[0, 1].tolist() == [3, 9, 9] and out[0, 2].tolist() == [50, 60, 70]


def test_png_package_is_exact(exported, tmp_path):
    out = tmp_path / "pc"
    res = photocatch.run(exported, out, PNG, workers=0)
    src = fullres.export_dir(exported)
    raised = 0
    for s in ("IMG_0000", "IMG_0001"):
        img = np.asarray(Image.open(src / "images" / f"{s}.jpg").convert("RGB"))
        keep = np.asarray(Image.open(src / "masks" / f"{s}.jpg.png")) > 127
        got = np.asarray(Image.open(out / "images" / f"{s}.png").convert("RGB"))
        assert (got[~keep] == 0).all(), "background must be pure black"
        assert got[keep].min() >= 3, "no object pixel may be near black"
        assert (got[keep] == np.maximum(img[keep], 3)).all()
        raised += int((keep & (img.min(axis=2) < 3)).sum())
    assert raised > 0 and res.summary["raised_px"] == raised
    assert res.summary["decoded_object_black_px"] == 0
    assert res.summary["decoded_background_not_black_px"] == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["mask_mode"] == "nearest" and [f["stem"] for f in m["frames"]] == [
        "IMG_0000",
        "IMG_0001",
    ]
    assert set(m["frames"][0]["sha256"]) == {"image", "mask", "output"}
    assert (out / "README.txt").read_text().startswith("Masked photos for PhotoCatch")


@pytest.mark.parametrize("fmt", ["jpeg", "png"])
def test_exif_kept(exported, tmp_path, fmt):
    out = tmp_path / fmt
    photocatch.run(exported, out, photocatch.PhotocatchParams(fmt=fmt), workers=0)
    f = next((out / "images").iterdir())
    ex = Image.open(f).getexif()
    ifd = ex.get_ifd(0x8769)
    assert ex[0x010F] == "Canon" and ex[0x0110] == "Canon EOS R8"
    assert ifd[0xA434] == EXIF["lens"] and float(ifd[0x920A]) == 50.0
    assert ifd[0xA405] == 50 and float(ifd[0x829D]) == 16.0 and ifd[0x8827] == 100
    assert ifd[0x9003] == "2026:11:07 10:00:00"


def test_png_is_the_default():
    assert photocatch.PhotocatchParams().fmt == "png"


def test_jpeg_background_black_object_never_black(exported, tmp_path):
    jpeg = photocatch.PhotocatchParams(fmt="jpeg")
    res = photocatch.run(exported, tmp_path / "j", jpeg, workers=0)
    assert res.summary["format"] == "jpeg" and res.summary["decoded_object_black_px"] == 0
    assert not any("pure black" in w for w in res.warnings)


def _regroup(project, extra: str, ring: str = "IMG_0000-IMG_0000") -> None:
    project.grouping_toml.write_text(
        f'confirmed = true\n[[ring]]\nid = "R"\nside = "A"\nframes = ["{ring}"]\n{extra}'
    )


def test_culled_frame_left_out(exported, tmp_path):
    _regroup(exported, '[[excluded]]\nframes = ["IMG_0001"]\nreason = "cull: soft (0.52)"\n')
    out = tmp_path / "c"
    res = photocatch.run(exported, out, PNG, workers=0)
    m = json.loads((out / "manifest.json").read_text())
    assert res.summary["frames"] == 1 and [f["stem"] for f in m["frames"]] == ["IMG_0000"]
    assert m["left_out"] == {"IMG_0001": "excluded: cull: soft (0.52)"}
    assert sorted(p.name for p in (out / "images").iterdir()) == ["IMG_0000.png"]


def test_clean_plate_left_out(exported, tmp_path):
    _regroup(exported, '[[aid]]\nkind = "clean_plate"\nframes = ["IMG_0001"]\nring = "R"\n')
    out = tmp_path / "p"
    photocatch.run(exported, out, PNG, workers=0)
    m = json.loads((out / "manifest.json").read_text())
    assert [f["stem"] for f in m["frames"]] == ["IMG_0000"]
    assert m["left_out"] == {"IMG_0001": "aid: clean_plate"}


def test_rerun_is_cached_and_regroup_reruns(exported, tmp_path):
    out = tmp_path / "k"
    assert photocatch.run(exported, out, PNG, workers=0).status == "done"
    assert photocatch.run(exported, out, PNG, workers=0).status == "cached"
    _regroup(exported, '[[excluded]]\nframes = ["IMG_0001"]\nreason = "cull: soft"\n')
    assert photocatch.run(exported, out, PNG, workers=0).status == "done"


def test_package_goes_to_60_exports_with_a_copy_in_out(exported, tmp_path):
    from turntable2mesh.core.stage import load_manifest

    args = ["export", str(exported.root), "--target", "photocatch", "--workers", "0"]
    res = CliRunner().invoke(app, [*args, "--out", str(tmp_path / "o"), "--zip"])
    assert res.exit_code == 0, res.output
    pkg = exported.root / "60_exports" / "photocatch"
    assert photocatch.export_dir(exported) == pkg
    assert sorted(p.name for p in pkg.iterdir()) == ["README.txt", "images", "manifest.json"]
    m = json.loads((pkg / "manifest.json").read_text())
    assert m["profile"] == "photocatch" and m["params"]["fmt"] == "png"  # PNG by default
    assert all(f["output"].endswith(".png") for f in m["frames"])
    # the copy in --out is the same package, zipped
    assert (tmp_path / "o" / "manifest.json").read_bytes() == (pkg / "manifest.json").read_bytes()
    assert (tmp_path / "o.zip").exists()
    # a stage unit like colmap/: a manifest, skipped when nothing changed
    man = load_manifest(exported, "export", "photocatch")
    assert man is not None and "60_exports/photocatch/manifest.json" in man.outputs
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0 and "cached" in res.output
    from turntable2mesh.core.status import unit_states

    st = unit_states(exported)[("export", "photocatch")]
    assert ("fullres", ("export", "fullres")) in st.upstream  # stale whenever fullres is
    res = CliRunner().invoke(app, [*args, "--format", "jpeg"])
    assert res.exit_code == 0, res.output
    assert sorted(p.suffix for p in (pkg / "images").iterdir()) == [".jpg"] * len(m["frames"])


def test_package_manifest_is_left_out_of_the_fingerprint(exported):
    """manifest.json holds wall_clock_s: two identical runs give the same data fingerprint."""
    from turntable2mesh.core.stage import data_digest, excluded_file, load_manifest

    assert excluded_file("60_exports/photocatch/manifest.json")
    photocatch.run_project(exported, PNG, workers=0)
    first = data_digest(exported, load_manifest(exported, "export", "photocatch"))
    photocatch.run_project(exported, PNG, force=True, workers=0)
    again = data_digest(exported, load_manifest(exported, "export", "photocatch"))
    assert first == again


def test_cli_refuses_out_inside_the_package_and_needs_fullres(fullres_project, exported):  # noqa: F811
    r = CliRunner().invoke(app, ["export", str(fullres_project.root), "--target", "photocatch",
                                 "--out", str(fullres_project.root / "60_exports" / "photocatch"
                                              / "x")])  # fmt: skip
    assert r.exit_code != 0 and "outside 60_exports/photocatch" in r.output


def test_cli_needs_fullres(tmp_path, isolated_config):
    from turntable2mesh.core.project import Project

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    r = CliRunner().invoke(app, ["export", str(proj.root), "--target", "photocatch"])
    assert r.exit_code != 0


def test_frame_with_a_black_object_pixel_gets_a_higher_floor(exported, tmp_path, monkeypatch):
    real = photocatch.apply_mask

    def rounding(img, keep, floor):  # as if the encoder rounded one object pixel to 0 at floor 3
        out, n = real(img, keep, floor)
        if floor == 3:
            ys, xs = np.nonzero(keep)
            out[ys[0], xs[0]] = 0
        return out, n

    monkeypatch.setattr(photocatch, "apply_mask", rounding)
    out = tmp_path / "f"
    res = photocatch.run(exported, out, PNG, workers=0)
    assert res.summary["decoded_object_black_px"] == 0
    assert res.summary["frames_higher_floor"] == {"IMG_0000": 4, "IMG_0001": 4}
    got = np.asarray(Image.open(out / "images" / "IMG_0000.png").convert("RGB"))
    keep = np.asarray(Image.open(fullres.export_dir(exported) / "masks" / "IMG_0000.jpg.png")) > 127
    assert got[keep].min() >= 4


def test_fullres_with_an_earlier_fingerprint_of_the_same_data_is_current(exported):
    """2026-11-21: exports from before the 2026-11-20 digest change were refused as "out of date"
    though the cache and status call them current (an input stored as an earlier fingerprint of
    the same upstream data)."""
    from turntable2mesh.core.stage import manifest_path

    ing = manifest_path(exported, "ingest", None)
    rec = json.loads(ing.read_text())
    rec["same_data_as"] = [*rec.get("same_data_as", []), "e" * 64]
    ing.write_text(json.dumps(rec))
    fp = manifest_path(exported, fullres.NAME, fullres.PROFILE)
    m = json.loads(fp.read_text())
    m["inputs"]["ingest"] = "e" * 64
    fp.write_text(json.dumps(m))
    assert photocatch.fullres_state(exported)[0] == "nearest"
    m["inputs"]["ingest"] = "f" * 64  # not the same data
    fp.write_text(json.dumps(m))
    with pytest.raises(Exception, match="out of date"):
        photocatch.fullres_state(exported)


def test_pose_frame_left_out_by_name(exported, monkeypatch):
    from test_leftout import fake_audit

    monkeypatch.setattr(photocatch, "fullres_state", lambda project: ("nearest", []))
    # the colmap export left IMG_0001 out (pose disagrees), so the fullres export hasn't got it
    for d in ("images", "masks"):
        for f in (fullres.export_dir(exported) / d).glob("IMG_0001*"):
            f.unlink()
    fake_audit(exported, {"IMG_0001": 0.09})
    pl = photocatch.plan(exported, PNG)
    assert pl["stems"] == ["IMG_0000"] and pl["not_exported"] == []
    assert pl["left_out"] == {"IMG_0001": "pose disagrees with solve"}
