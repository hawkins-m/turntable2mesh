"""Ingest: pairing, EXIF parsing, fixed RAW decode settings, proxies, frames.json."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fixtures.synth import write_photo_folder
from PIL import Image

from turntable2mesh.core import exif
from turntable2mesh.core.hashing import sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.sources import build_sources
from turntable2mesh.stages import ingest

# --- pairing and EXIF parsing (no binaries) ---------------------------------------------


def test_pairing():
    pairs = ingest.pair_files(["IMG_1.CR3", "IMG_1.JPG", "img_2.jpg", "IMG_3.cr3", "x.TIF"])
    assert pairs == [
        ("IMG_1", "IMG_1.CR3", "IMG_1.JPG"),
        ("IMG_3", "IMG_3.cr3", None),
        ("img_2", None, "img_2.jpg"),
        ("x", None, "x.TIF"),
    ]
    with pytest.raises(ValueError, match="several raw"):
        ingest.pair_files(["A.CR3", "a.cr3"])


def test_parse_time_subsec_and_offset():
    t1, _ = exif.parse_time({"SubSecDateTimeOriginal": "2026:07:18 13:05:43.11-08:00"})
    t2, _ = exif.parse_time({"SubSecDateTimeOriginal": "2026:07:18 13:05:49.61-08:00"})
    assert t2 - t1 == pytest.approx(6.5)
    t3, _ = exif.parse_time({"DateTimeOriginal": "2026:07:18 13:05:43", "SubSecTimeOriginal": "5"})
    t4, _ = exif.parse_time({"DateTimeOriginal": "2026:07:18 13:05:44"})
    assert t4 - t3 == pytest.approx(0.5)
    assert exif.parse_time({}) == (None, "")


R8 = {
    "Make": "Canon",
    "Model": "Canon EOS R8",
    "SerialNumber": "123456",
    "LensModel": "RF24-50mm",
    "FocalLength": 50,
    "FocalPlaneXResolution": 4234.297812,
    "FocalPlaneResolutionUnit": 2,
    "ExifImageWidth": 6000,
    "ExifImageHeight": 4000,
    "ExposureProgram": "Aperture-priority AE",
    "WhiteBalance": "Manual",
    "AutoLightingOptimizer": "Strong",
    "HighlightTonePriority": "Off",
    "PictureStyle": "Auto",
}


def test_focal_prior_and_sensor():
    info = exif.to_info(R8)
    assert info.sensor_long_mm == pytest.approx(36.0, abs=0.01)
    assert info.serial_hash and "123456" not in info.serial_hash
    assert info.camera == "Canon EOS R8"
    assert exif.camera_name({"Make": "SONY", "Model": "ILCE-7RM5"}) == "SONY ILCE-7RM5"
    # 50 mm on 36 mm over 6000 px = 8335 px at full size; a 6022 px decode to 3200 px:
    assert info.focal_px(6022, 3200) == pytest.approx(50 / (36.0 / 6000) * 3200 / 6022, rel=1e-3)
    no_res = {k: v for k, v in R8.items() if not k.startswith("FocalPlane")} | {
        "ScaleFactor35efl": 1.0
    }
    assert exif.to_info(no_res).sensor_long_mm == pytest.approx(36.0, abs=0.05)
    assert exif.to_info({"FocalLength": 50}).focal_px(6000, 3200) is None


def test_processing_warnings():
    w = exif.to_info(R8).warnings()
    assert "exposure program Aperture-priority AE (not Manual)" in w
    assert "Auto Lighting Optimizer Strong" in w
    assert "Picture Style Auto" in w
    assert not any("Highlight" in x for x in w)
    clean = R8 | {
        "ExposureProgram": "Manual",
        "AutoLightingOptimizer": "Off",
        "PictureStyle": "Neutral",
    }
    assert exif.to_info(clean).warnings() == []


# --- fixed RAW decode (rawpy faked in-process) ------------------------------------------


class FakeRaw:
    camera_whitebalance = [2114.0, 1024.0, 1400.0, 1024.0]
    camera_white_level_per_channel = [14008, 14008, 14008, 14008]
    white_level = 16383
    black_level_per_channel = [512, 512, 512, 512]
    raw_image_visible = np.array([[512, 14008], [15000, 7000]], np.uint16)
    calls: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def postprocess(self, **kw):
        FakeRaw.calls.append(kw)
        h, w = (60, 90) if kw.get("half_size") else (120, 180)
        img = np.full((h, w, 3), 20000, np.uint16)
        img[:, : w // 3] = 60000  # bright "backdrop"
        return img


@pytest.fixture
def fake_rawpy(monkeypatch):
    mod = types.SimpleNamespace(
        imread=lambda path: FakeRaw(),
        ColorSpace=types.SimpleNamespace(sRGB="sRGB"),
        __version__="fake",
        libraw_version=(0, 0, 0),
    )
    monkeypatch.setitem(sys.modules, "rawpy", mod)
    FakeRaw.calls = []
    return mod


def test_decode_uses_fixed_scaling(fake_rawpy):
    wb = [2.06, 1.0, 1.37, 1.0]
    ingest.decode_raw("x.CR3", wb)
    kw = FakeRaw.calls[-1]
    assert kw["no_auto_bright"] is True
    assert kw["adjust_maximum_thr"] == 0.0
    assert kw["gamma"] == (1, 1)
    assert kw["output_bps"] == 16
    assert kw["use_camera_wb"] is False and kw["use_auto_wb"] is False
    assert kw["user_wb"] == wb
    assert ingest.as_shot_wb("x.CR3") == pytest.approx([2114 / 1024, 1, 1400 / 1024, 1])


def test_raw_set_uses_one_wb_and_exposure(tmp_path, isolated_config, fake_rawpy, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(4):
        (photos / f"IMG_{i}.CR3").write_bytes(b"raw" + bytes([i]))
        (photos / f"IMG_{i}.JPG").write_bytes(b"jpg" + bytes([i]))
    tags = [R8 | {"SubSecDateTimeOriginal": f"2026:07:18 13:05:{40 + 6 * i}.00"} for i in range(4)]
    monkeypatch.setattr(ingest, "read_tags", lambda paths, bin_: tags)
    copied = []
    monkeypatch.setattr(ingest, "copy_exif", lambda pairs, bin_: copied.extend(pairs))
    monkeypatch.setattr(ingest, "exiftool_version", lambda bin_: "test")
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    res = ingest.run(proj, ingest.IngestParams(long_edge=90, ml_long_edge=45), workers=0)
    full = [c for c in FakeRaw.calls if not c.get("half_size")]
    assert len(full) == 4
    assert all(c["user_wb"] == full[0]["user_wb"] for c in full)  # one WB for the set
    ff = ingest.load_frames(proj)
    assert ff.exposure_scale == pytest.approx(0.95 / (60000 / 65535), rel=0.01)
    assert [f.stem for f in ff.frames] == ["IMG_0", "IMG_1", "IMG_2", "IMG_3"]
    assert all(f.kind == "raw" and f.image == f"{f.stem}.JPG" for f in ff.frames)
    assert ff.frames[0].proxy_size == (90, 60)
    assert ff.frames[0].focal_px == pytest.approx(50 / (36 / 6000) * 90 / 180, rel=1e-3)
    assert len(copied) == 4 and all(str(src).endswith(".CR3") for src, _, _ in copied)
    # saturation is judged against the camera's white level (14008), not 16383
    assert ff.frames[0].sensor_saturated_frac == pytest.approx(0.5)
    assert ff.frames[0].raw_max_frac == pytest.approx((15000 - 512) / (14008 - 512), rel=1e-3)
    assert any("Auto Lighting Optimizer Strong: 4/4" in w for w in res.warnings)


# --- end to end on synthetic camera JPEGs (real ExifTool) --------------------------------


@pytest.mark.exiftool
def test_jpeg_only_set(tmp_path, isolated_config):
    photos = tmp_path / "photos"
    write_photo_folder(photos, heights=(1.2,), n_frames=4, size=(320, 240))
    before = {p.name: sha256_file(p) for p in photos.iterdir()}
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    params = ingest.IngestParams(long_edge=200, ml_long_edge=100)
    res = ingest.run(proj, params, workers=0)
    assert res.status == "done"
    assert {p.name: sha256_file(p) for p in photos.iterdir()} == before
    ff = ingest.load_frames(proj)
    assert len(ff.frames) == 4
    f0 = ff.frames[0]
    assert f0.kind == "image" and any("no RAW" in w for w in f0.warnings)
    proxy = proj.root / f0.proxy
    assert Image.open(proxy).size == (200, 150)
    assert Image.open(proj.root / f0.ml).size == (100, 75)
    tags = exif.read_tags([proxy])[0]
    synth_f = 0.5 * 320 / np.tan(np.radians(15))  # synthetic camera: 30° field of view
    assert tags["FocalLength"] == pytest.approx(synth_f * 36 / 320, abs=0.1)
    assert tags["Orientation"] == 1
    assert tags["ExifImageWidth"] == 200
    assert f0.focal_px == pytest.approx(synth_f * 200 / 320, rel=0.01)
    assert ingest.run(proj, params, workers=0).status == "cached"
    m = json.loads((proj.manifests_dir / "ingest.json").read_text())
    assert "frames.json" in m["outputs"] and "10_proxy/ml/IMG_1000.jpg" in m["outputs"]


def test_tone_curve_shoulder():
    x = np.array([0.0, 0.4, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0])
    y = ingest.tone(x, "shoulder", 0.8)
    assert np.allclose(y[:3], x[:3])  # identity below the knee
    assert np.all(np.diff(y) > 0) and y[-1] < 1.0  # monotonic, never reaches white
    eps = 1e-6  # slope 1 on both sides of the knee
    slope = (ingest.tone(np.array([0.8 + eps]), "shoulder", 0.8)[0] - 0.8) / eps
    assert slope == pytest.approx(1, abs=1e-3)
    assert np.allclose(ingest.tone(x, "flat"), np.clip(x, 0, 1))


def _raw_set(tmp_path, monkeypatch, shutters, params):
    """Four fake RAWs with the given shutter times (ISO 100, f/8); returns (project, result)."""
    photos = tmp_path / "photos"
    photos.mkdir(parents=True)
    for i in range(len(shutters)):
        (photos / f"IMG_{i}.CR3").write_bytes(b"raw" + bytes([i]))
    tags = [R8 | {"SubSecDateTimeOriginal": f"2026:07:18 13:05:{40 + 6 * i}.00",
                  "ExposureTime": t, "ISO": 100, "FNumber": 8.0}
            for i, t in enumerate(shutters)]  # fmt: skip
    monkeypatch.setattr(ingest, "read_tags", lambda paths, bin_: tags)
    monkeypatch.setattr(ingest, "copy_exif", lambda pairs, bin_: None)
    monkeypatch.setattr(ingest, "exiftool_version", lambda bin_: "test")
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    return proj, ingest.run(proj, params, workers=0)


def test_exposure_gains_from_exif():
    def fr(stem, t, iso=100, n=8.0, kind="raw"):
        e = exif.to_info({"ExposureTime": t, "ISO": iso, "FNumber": n})
        return ingest.Frame(stem=stem, kind=kind, exif=e)

    frames = [fr("a", 1 / 15), fr("b", 1 / 15), fr("c", 1 / 15), fr("d", 0.2), fr("e", 1 / 30, 200),
              fr("f", 1 / 15, kind="image"), fr("g", None)]  # fmt: skip
    g = ingest.exposure_gains(frames)
    assert set(g) == {"d"}  # e: half the time at twice the ISO is the same exposure
    assert g["d"] == pytest.approx((1 / 15) / 0.2)  # 1.58 stops darker
    assert ingest.exposure_gains(frames[:3]) == {}  # one exposure: no gains


def test_one_exposure_set_decodes_as_before(tmp_path, isolated_config, fake_rawpy, monkeypatch):
    p = ingest.IngestParams(long_edge=90, ml_long_edge=45)
    a, _ = _raw_set(tmp_path / "a", monkeypatch, [1 / 15] * 4, p)
    b, _ = _raw_set(tmp_path / "b", monkeypatch, [1 / 15] * 4,
                    p.model_copy(update={"exposure_match": "off"}))  # fmt: skip
    for f in ingest.load_frames(a).frames:
        assert (a.root / f.proxy).read_bytes() == (b.root / f.proxy).read_bytes()
    assert "exposure_gains" not in a.frames_json.read_text()  # frames.json as before
    assert a.frames_json.read_text() == b.frames_json.read_text()


def test_brighter_frames_decode_darker_by_their_exposure(tmp_path, isolated_config, fake_rawpy,
                                                         monkeypatch):  # fmt: skip
    p = ingest.IngestParams(long_edge=90, ml_long_edge=45, exposure_match="exif")
    proj, res = _raw_set(tmp_path, monkeypatch, [1 / 15, 1 / 15, 1 / 15, 0.2], p)
    ff = ingest.load_frames(proj)
    assert ff.exposure_gains == {"IMG_3": pytest.approx(1 / 3, rel=1e-4)}
    assert res.summary["exposure_gain_frames"] == 1
    from PIL import Image

    def mean(f):
        return np.asarray(Image.open(proj.root / f.proxy), np.float32).mean()

    # the fake RAW is the same picture each time, so the bright frame's proxy is darker
    assert mean(ff.frames[3]) < mean(ff.frames[0]) * 0.8
    assert (proj.root / ff.frames[0].proxy).read_bytes() == (proj.root / ff.frames[1].proxy
                                                             ).read_bytes()  # fmt: skip


def test_backdrop_mode_gains_only_groups_whose_backdrop_is_brighter(
    tmp_path, isolated_config, fake_rawpy, monkeypatch
):
    """IMG_3 was shot at 1/10 but the light was dimmed to match (backdrop as bright as the common
    1/15 frames): no gain. IMG_4 at 1/5 has a backdrop 3x brighter: gain 1/3. The frames that get
    no gain decode byte for byte as with exposure matching off."""
    bright = {"IMG_4": 0.3}
    monkeypatch.setattr(ingest, "border_stat",
                        lambda path, wb, band: bright.get(Path(path).stem, 0.1))  # fmt: skip
    p = ingest.IngestParams(long_edge=90, ml_long_edge=45)
    assert p.exposure_match == "backdrop"
    shutters = [1 / 15, 1 / 15, 1 / 15, 1 / 10, 0.2]
    a, res = _raw_set(tmp_path / "a", monkeypatch, shutters, p)
    b, _ = _raw_set(tmp_path / "b", monkeypatch, shutters,
                    p.model_copy(update={"exposure_match": "off"}))  # fmt: skip
    ff = ingest.load_frames(a)
    assert ff.exposure_gains == {"IMG_4": pytest.approx(1 / 3, rel=1e-4)}
    groups = {g["first"]: g for g in res.summary["exposure_groups"]}
    assert groups["IMG_3"]["exif_stops"] == pytest.approx(0.58, abs=0.01)
    assert groups["IMG_3"]["backdrop_stops"] == 0 and not groups["IMG_3"]["applied"]
    assert groups["IMG_4"]["backdrop_stops"] == pytest.approx(1.58, abs=0.01)
    assert groups["IMG_4"]["applied"]
    for f in ff.frames[:4]:
        assert (a.root / f.proxy).read_bytes() == (b.root / f.proxy).read_bytes()
    assert (a.root / ff.frames[4].proxy).read_bytes() != (b.root / ff.frames[4].proxy).read_bytes()


def test_border_stat_reads_the_frame_border(fake_rawpy, monkeypatch):
    img = np.full((40, 60, 3), 0.8, np.float32)
    img[4:-4, 4:-4] = 0.1  # object in the middle, backdrop on the border band
    monkeypatch.setattr(ingest, "decode_raw", lambda path, wb, half=False: img)
    assert ingest.border_stat("x", [1, 1, 1, 1], 0.1) == pytest.approx(0.8)


def test_frames_without_a_gain_keep_the_set_scale(
    tmp_path, isolated_config, fake_rawpy, monkeypatch
):
    """The set-wide exposure scale is measured on the frames as shot: gaining the bright frames
    must not move it (RadeonHD3870: it moved 1.36 -> 1.57 and every proxy changed)."""
    hi = {"IMG_0": 0.4, "IMG_1": 0.5, "IMG_2": 0.6, "IMG_3": 0.9, "IMG_4": 0.9}
    monkeypatch.setattr(ingest, "highlight_stat", lambda path, wb, pct: hi[Path(path).stem])
    bright = {s for s, v in hi.items() if v > 0.8}
    monkeypatch.setattr(ingest, "border_stat",
                        lambda path, wb, b: 0.3 if Path(path).stem in bright else 0.1)  # fmt: skip
    p = ingest.IngestParams(long_edge=90, ml_long_edge=45, exposure_sample=5)
    shutters = [1 / 15, 1 / 15, 1 / 15, 0.2, 0.2]
    a, ra = _raw_set(tmp_path / "a", monkeypatch, shutters, p)
    b, rb = _raw_set(tmp_path / "b", monkeypatch, shutters,
                     p.model_copy(update={"exposure_match": "off"}))  # fmt: skip
    assert ra.summary["exposure_gain_frames"] == 2
    assert ra.summary["exposure_scale"] == rb.summary["exposure_scale"]
    ff = ingest.load_frames(a)
    for f in ff.frames[:3]:
        assert (a.root / f.proxy).read_bytes() == (b.root / f.proxy).read_bytes()
        assert (a.root / f.ml).read_bytes() == (b.root / f.ml).read_bytes()


def test_original_set_free_shots_take_the_exif_gain(
    tmp_path, isolated_config, fake_rawpy, monkeypatch
):
    """An image-mode frame of the original set shot at another exposure (a top-down or handheld
    shot: its border is the turntable or the object) takes the EXIF ratio, like an added free
    shot. A video-ring frame at the same exposure keeps its backdrop gain, and every other
    frame decodes byte for byte as before."""
    from turntable2mesh.core import effects

    bright = {"IMG_4": 0.5, "IMG_5": 0.5}
    monkeypatch.setattr(ingest, "border_stat",
                        lambda path, wb, band: bright.get(Path(path).stem, 0.1))  # fmt: skip
    p = ingest.IngestParams(long_edge=90, ml_long_edge=45)
    proj, _ = _raw_set(tmp_path, monkeypatch, [1 / 15] * 4 + [0.2, 0.2], p)
    ff = ingest.load_frames(proj)
    assert ff.exposure_gains == {"IMG_4": pytest.approx(0.2), "IMG_5": pytest.approx(0.2)}
    assert not ff.exif_gain_frames
    before = {f.stem: (proj.root / f.proxy).read_bytes() for f in ff.frames}
    assert not effects._original_free_shots(proj)  # no grouping yet

    proj.grouping_toml.write_text(
        '[[ring]]\nid = "A"\nframes = ["IMG_0-IMG_3", "IMG_5"]\n\n'
        '[[ring]]\nid = "T1"\nmode = "image"\nframes = ["IMG_4"]\n'
    )
    assert ingest.original_exif_stems(proj, ingest.load_sources(proj)) == ["IMG_4"]
    assert effects._original_free_shots(proj)
    assert ingest.cache_spec(proj, p).inputs["exif_gain_original"] == "IMG_4"
    res = ingest.run(proj, p, workers=0)
    assert res.status == "done"
    ff = ingest.load_frames(proj)
    exif = (1 / 15) / 0.2
    assert ff.exposure_gains["IMG_4"] == pytest.approx(exif, rel=1e-5)  # not the border's 0.2
    assert ff.exposure_gains["IMG_5"] == pytest.approx(0.2)  # a video-ring frame: its border
    assert ff.exif_gain_frames == ["IMG_4"]
    grp = {g["first"]: g for g in res.summary["exposure_groups"]}
    assert grp["IMG_4"]["gain_from"] == "exif" and grp["IMG_5"]["applied"]
    for f in ff.frames:
        same = (proj.root / f.proxy).read_bytes() == before[f.stem]
        assert same == (f.stem != "IMG_4"), f.stem
    assert ingest.run(proj, p, workers=0).status == "cached"


def test_free_shot_key_waits_for_a_reingest(tmp_path, isolated_config, fake_rawpy, monkeypatch):
    """A project ingested by version 5 keeps its key (the new input would read as changed inputs
    and re-decode it unasked): the change reads as a version bump, declared may_when."""
    from types import SimpleNamespace

    from turntable2mesh.core import effects

    p = ingest.IngestParams(long_edge=90, ml_long_edge=45)
    proj, _ = _raw_set(tmp_path, monkeypatch, [1 / 15] * 4 + [0.2], p)
    proj.grouping_toml.write_text('[[ring]]\nid = "T1"\nmode = "image"\nframes = ["IMG_4"]\n')
    assert "exif_gain_original" in ingest.cache_spec(proj, p).inputs
    monkeypatch.setattr(ingest, "load_manifest", lambda project, name: SimpleNamespace(
        stage_version=5))  # fmt: skip
    assert "exif_gain_original" not in ingest.cache_spec(proj, p).inputs
    assert "exif_gain_original" in ingest.cache_spec(proj, p, original_rule=True).inputs
    assert effects.declared("ingest", None, 6).kind == "may_when"
    assert effects.bump_effect(proj, "ingest", None, 5, 6)[0] == "may"
