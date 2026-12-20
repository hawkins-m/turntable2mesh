"""RealityScan package (DESIGN.md §4.9, unverified until tested in RealityScan): photos as shot with
EXIF written in without re-encoding, masks named <photo>.jpg.mask.png (white = object), our
solve as a COLMAP text model of the same photos, a README, a manifest left out of the
fingerprint; never a default target. Synthetic project from test_fullres."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_photocatch import EXIF, _regroup
from typer.testing import CliRunner

from turntable2mesh.cli import app
from turntable2mesh.core import targets as T
from turntable2mesh.exporters import fullres, realityscan
from turntable2mesh.stages import ingest


@pytest.fixture
def exported(fullres_project):  # noqa: F811
    ff = ingest.load_frames(fullres_project)
    for f in ff.frames:
        f.exif = ingest.ExifInfo(**EXIF)
    fullres_project.frames_json.write_text(ff.model_dump_json())
    fullres.run(fullres_project, workers=0)
    return fullres_project


def test_mask_name_follows_epics_layer_naming():
    # RealityScan help, Image Layers: "DSC_0001.jpg.mask.png" (the photo's name with its extension)
    assert realityscan.mask_name("DSC_0001.jpg") == "DSC_0001.jpg.mask.png"


def test_with_exif_leaves_the_image_data_alone(tmp_path):
    import io

    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 60, 3), np.uint8)).save(
        buf, "JPEG", quality=90
    )
    src = buf.getvalue()
    ex = Image.Exif()
    ex[0x0110] = "Canon EOS R8"
    out = realityscan.with_exif(src, ex.tobytes())
    assert Image.open(io.BytesIO(out)).getexif()[0x0110] == "Canon EOS R8"
    a = np.asarray(Image.open(io.BytesIO(src)))
    b = np.asarray(Image.open(io.BytesIO(out)))
    assert np.array_equal(a, b)  # same decoded pixels: not re-encoded
    again = realityscan.with_exif(out, ex.tobytes())  # an EXIF already there is replaced
    assert again.count(b"Exif\x00\x00") == 1


def test_package_photos_masks_model_readme(exported):
    res = realityscan.run_project(exported, workers=0)
    out = realityscan.export_dir(exported)
    assert out == exported.root / "60_exports" / "realityscan"
    src = fullres.export_dir(exported)
    names = sorted(p.name for p in (out / "images").iterdir())
    assert names == ["IMG_0000.jpg", "IMG_0000.jpg.mask.png", "IMG_0001.jpg",
                     "IMG_0001.jpg.mask.png"]  # fmt: skip
    for s in ("IMG_0000", "IMG_0001"):
        got = Image.open(out / "images" / f"{s}.jpg")
        assert got.size == Image.open(src / "images" / f"{s}.jpg").size  # original resolution
        assert got.getexif()[0x0110] == "Canon EOS R8"
        assert got.getexif().get_ifd(0x8769)[0xA434] == EXIF["lens"]
        assert np.array_equal(np.asarray(got), np.asarray(Image.open(src / "images" / f"{s}.jpg")))
        m = np.asarray(Image.open(out / "images" / f"{s}.jpg.mask.png"))
        assert m.dtype == np.uint8 and set(np.unique(m)) <= {0, 255}  # white = object, binary
        ref = np.asarray(Image.open(src / "masks" / f"{s}.jpg.png").convert("L")) > 127
        assert np.array_equal(m == 255, ref)
    sp = out / "sparse" / "0"
    for n in ("cameras.txt", "images.txt", "points3D.txt"):
        text = (sp / n).read_text()
        assert text.endswith("\n") and not text.endswith("\n\n")  # no empty line at the end
        assert all(ln == ln.rstrip() for ln in text.splitlines())  # no trailing spaces
    imgs = [ln for ln in (sp / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    assert sorted(ln.split()[9] for ln in imgs[0::2]) == ["IMG_0000.jpg", "IMG_0001.jpg"]
    assert res.summary["camera_model"] == "OPENCV" and res.summary["frames"] == 2
    m = json.loads((out / "manifest.json").read_text())
    assert m["profile"] == "realityscan" and m["verified"] is False
    assert set(m["frames"][0]["sha256"]) == {"image", "mask", "output", "output_mask"}
    readme = (out / "README.txt").read_text()
    assert readme.startswith("RealityScan package (unverified)")
    for words in ("Package A", "Package B", "NVIDIA", "importColmap", "IMG_0000.jpg.mask.png",
                  "Do not run Align Images again"):  # fmt: skip
        assert words in readme or words.replace("IMG_0000", "DSC00250") in readme, words


def test_culled_frame_left_out_of_photos_and_model(exported):
    _regroup(exported, '[[excluded]]\nframes = ["IMG_0001"]\nreason = "cull: soft (0.52)"\n')
    realityscan.run_project(exported, workers=0)
    out = realityscan.export_dir(exported)
    assert sorted(p.name for p in (out / "images").iterdir()) == [
        "IMG_0000.jpg",
        "IMG_0000.jpg.mask.png",
    ]
    imgs = [ln for ln in (out / "sparse/0/images.txt").read_text().splitlines()
            if not ln.startswith("#")]  # fmt: skip
    assert [ln.split()[9] for ln in imgs[0::2]] == ["IMG_0000.jpg"]
    for ln in (out / "sparse/0/points3D.txt").read_text().splitlines():
        if not ln.startswith("#"):
            ids = ln.split()[8::2]
            assert len(ids) >= 2 and set(ids) == {imgs[0].split()[0]}  # tracks follow


def test_stage_unit_cached_and_manifest_left_out_of_the_fingerprint(exported):
    from turntable2mesh.core.stage import data_digest, excluded_file, load_manifest

    assert excluded_file("60_exports/realityscan/manifest.json")
    assert realityscan.run_project(exported, workers=0).status == "done"
    first = data_digest(exported, load_manifest(exported, "export", "realityscan"))
    assert realityscan.run_project(exported, workers=0).status == "cached"
    realityscan.run_project(exported, force=True, workers=0)
    assert data_digest(exported, load_manifest(exported, "export", "realityscan")) == first


def test_target_never_default_and_cli(exported, tmp_path):
    t = T.TARGETS["realityscan"]
    assert t.built and not t.verified and t.needs == ("fullres",)
    assert "realityscan" not in T.DEFAULT_TARGETS
    assert T.resolve({}, ["realityscan"], None, {}).targets == ["realityscan"]
    args = ["export", str(exported.root), "--target", "realityscan", "--workers", "0", "--zip"]
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 0, r.output
    assert "unverified" in r.output and (exported.root / "60_exports" / "realityscan.zip").exists()
    r = CliRunner().invoke(app, ["export", str(exported.root), "--target", "realityscan",
                                 "--format", "png"])  # fmt: skip
    assert r.exit_code != 0 and "photocatch" in r.output
