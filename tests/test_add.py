"""Adding photos to a solved project (DESIGN.md §4.1): manifests that extend, added
source folders, the frozen decode, rings taken from another project, and the registration into
a held model (real COLMAP + pycolmap on the synthetic ring)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from turntable2mesh.core.project import Project
from turntable2mesh.core.sources import (
    AddRefused,
    SourceChanged,
    add_folder,
    build_sources,
    has_added_photos,
    load_sources,
    verify_sources,
)
from turntable2mesh.core.stage import (
    CacheSpec,
    StageError,
    UnitOutput,
    extended_from,
    extends_for,
    freshness,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages import ingest

# --- manifests that extend ------------------------------------------------------------------


def _up(proj, files: dict[str, bytes], ext=None):
    for name, data in files.items():
        (proj.root / name).write_bytes(data)
    return run_cached(proj, CacheSpec("up", 1, ingest.IngestParams(), {"n": str(len(files))}, {}),
                      lambda: UnitOutput([proj.root / n for n in files], extends=ext))  # fmt: skip


def _down_spec(proj, local: bool):
    return CacheSpec("down", 1, ingest.IngestParams(),
                     {"up": upstream_digest(proj, "up", local=local)}, {},
                     unit="local" if local else "whole")  # fmt: skip


def test_a_local_consumer_accepts_extended_data_and_a_whole_one_does_not(tmp_path):
    (tmp_path / "ph").mkdir()
    proj = Project.create(tmp_path / "p", tmp_path / "ph")
    _up(proj, {"a.txt": b"a"})
    for local in (True, False):
        spec = _down_spec(proj, local)
        run_cached(proj, spec, lambda: UnitOutput([proj.project_toml]))
    prev = load_manifest(proj, "up")
    _up(proj, {"a.txt": b"a", "b.txt": b"b"}, ext=extends_for(proj, prev))
    m = load_manifest(proj, "up")
    assert prev.data_digest in m.extends
    assert freshness(proj, _down_spec(proj, True)) == "done"
    assert freshness(proj, _down_spec(proj, False)) == "stale"
    # a per-frame stage sees that only an extension happened upstream
    whole = _down_spec(proj, False)
    assert extended_from(proj, whole, load_manifest(proj, "down", "whole"))
    # extends carry forward: a second extension still accepts the first manifest's data
    _up(proj, {"a.txt": b"a", "b.txt": b"b", "c.txt": b"c"},
        ext=extends_for(proj, load_manifest(proj, "up")))  # fmt: skip
    assert freshness(proj, _down_spec(proj, True)) == "done"


def test_a_false_extension_claim_is_refused(tmp_path):
    (tmp_path / "ph").mkdir()
    proj = Project.create(tmp_path / "p", tmp_path / "ph")
    _up(proj, {"a.txt": b"a"})
    prev = load_manifest(proj, "up")
    with pytest.raises(StageError, match="claimed to extend"):
        _up(proj, {"a.txt": b"changed", "b.txt": b"b"}, ext=extends_for(proj, prev))


def test_manifests_without_extends_keep_their_json(tmp_path):
    (tmp_path / "ph").mkdir()
    proj = Project.create(tmp_path / "p", tmp_path / "ph")
    _up(proj, {"a.txt": b"a"})
    assert "extends" not in json.loads((proj.manifests_dir / "up.json").read_text())


# --- added source folders -------------------------------------------------------------------


def _folder(path: Path, names: list[str]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for n in names:
        (path / n).write_bytes(n.encode())
    return path


def test_add_folder_records_hashes_and_keeps_the_original_digest(tmp_path, isolated_config):
    photos = _folder(tmp_path / "photos", ["IMG_1.CR3", "IMG_2.CR3"])
    proj = Project.create(tmp_path / "proj", photos)
    src = build_sources(proj)
    d0, text0 = src.digest, proj.sources_json.read_text()
    assert "added" not in json.loads(text0) and not has_added_photos(proj)
    more = _folder(tmp_path / "day2", ["IMG_7.CR3", "IMG_8.CR3"])
    src2, rec = add_folder(proj, more)
    assert [f.rel for f in rec.files] == ["IMG_7.CR3", "IMG_8.CR3"] and has_added_photos(proj)
    assert src2.digest != d0
    assert src2.path(proj, "IMG_7.CR3") == more / "IMG_7.CR3"
    assert src2.path(proj, "IMG_1.CR3") == photos / "IMG_1.CR3"
    assert [f.rel for f in src2.all_files()] == ["IMG_1.CR3", "IMG_2.CR3", "IMG_7.CR3",
                                                  "IMG_8.CR3"]  # fmt: skip
    assert add_folder(proj, more)[1] == rec  # the same folder again: nothing new
    verify_sources(proj)
    (more / "IMG_8.CR3").write_bytes(b"changed!!")
    with pytest.raises(SourceChanged, match="IMG_8"):
        verify_sources(proj, full=True)


def test_add_folder_refuses_names_the_project_has(tmp_path, isolated_config):
    photos = _folder(tmp_path / "photos", ["IMG_1.CR3"])
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    with pytest.raises(AddRefused, match="(?i)img_1"):
        add_folder(proj, _folder(tmp_path / "day2", ["img_1.jpg", "IMG_9.CR3"]))
    with pytest.raises(AddRefused, match="own photo folder"):
        add_folder(proj, photos)


# --- the frozen decode ----------------------------------------------------------------------


R8 = {"Make": "Canon", "Model": "Canon EOS R8", "SerialNumber": "123456", "LensModel": "RF50",
      "FocalLength": 50, "FocalPlaneXResolution": 4234.297812, "FocalPlaneResolutionUnit": 2,
      "ExifImageWidth": 6000, "ExifImageHeight": 4000, "ISO": 100, "FNumber": 8.0}  # fmt: skip


@pytest.fixture
def raw_project(tmp_path, isolated_config, monkeypatch):
    """Four fake RAWs at 1/15 s; read_tags answers per file from `tags`."""
    import sys
    import types

    from test_ingest import FakeRaw  # the fake rawpy of the ingest tests

    mod = types.SimpleNamespace(imread=lambda path: FakeRaw(),
                                ColorSpace=types.SimpleNamespace(sRGB="sRGB"),
                                __version__="fake", libraw_version=(0, 0, 0))  # fmt: skip
    monkeypatch.setitem(sys.modules, "rawpy", mod)
    tags: dict[str, dict] = {}
    monkeypatch.setattr(ingest, "read_tags",
                        lambda paths, bin_: [tags[Path(p).stem] for p in paths])  # fmt: skip
    monkeypatch.setattr(ingest, "copy_exif", lambda pairs, bin_: None)
    monkeypatch.setattr(ingest, "exiftool_version", lambda bin_: "test")
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(4):
        (photos / f"IMG_{i}.CR3").write_bytes(b"raw" + bytes([i]))
        tags[f"IMG_{i}"] = R8 | {"SubSecDateTimeOriginal": f"2026:07:18 13:05:{40 + i}.00",
                                 "ExposureTime": 1 / 15}  # fmt: skip
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    return proj, tags


P_SMALL = ingest.IngestParams(long_edge=90, ml_long_edge=45, exposure_sample=4)


def test_added_photos_decode_frozen_with_their_own_backdrop_gain(raw_project, tmp_path,
                                                                  monkeypatch):  # fmt: skip
    proj, tags = raw_project
    # day two: brighter backdrop (0.3 against 0.1) at 1/5 s; their highlights would move a
    # set-wide scale computed over every frame
    day2_stems = {"IMG_10", "IMG_11", "IMG_12"}

    def border(path, wb, b):
        return 0.3 if Path(path).stem in day2_stems else 0.1

    monkeypatch.setattr(ingest, "border_stat", border)
    ingest.run(proj, P_SMALL, workers=0)
    ff0 = ingest.load_frames(proj)
    before = {f.stem: ((proj.root / f.proxy).read_bytes(), (proj.root / f.proxy).stat().st_mtime_ns)
              for f in ff0.frames}  # fmt: skip
    day2 = tmp_path / "day2"
    day2.mkdir()
    for i in (10, 11, 12):
        (day2 / f"IMG_{i}.CR3").write_bytes(b"raw" + bytes([i]))
        tags[f"IMG_{i}"] = R8 | {"SubSecDateTimeOriginal": f"2026:07:19 10:00:{i}.00",
                                 "ExposureTime": 0.2}  # fmt: skip
    add_folder(proj, day2)
    monkeypatch.setattr(ingest, "highlight_stat", lambda *a: pytest.fail("set-wide recomputed"))
    res = ingest.run(proj, P_SMALL, workers=0)
    ff = ingest.load_frames(proj)
    assert [f.stem for f in ff.frames] == [f.stem for f in ff0.frames] + ["IMG_10", "IMG_11",
                                                                          "IMG_12"]  # fmt: skip
    for f in ff0.frames:  # earlier rows, proxies (bytes and mtime) and set-wide values kept
        assert ff.frames[[x.stem for x in ff.frames].index(f.stem)] == f
        assert ((proj.root / f.proxy).read_bytes(),
                (proj.root / f.proxy).stat().st_mtime_ns) == before[f.stem]  # fmt: skip
    assert (ff.white_balance, ff.exposure_scale) == (ff0.white_balance, ff0.exposure_scale)
    assert ff.exposure_gains == {s: pytest.approx(1 / 3, rel=1e-4)
                                 for s in ("IMG_10", "IMG_11", "IMG_12")}  # fmt: skip
    assert res.summary["rendered"] == 3 and res.summary["added_frames"] == 3
    grp = [g for g in res.summary["exposure_groups"] if g.get("added")]
    assert grp[0]["applied"] and grp[0]["backdrop_stops"] == pytest.approx(1.58, abs=0.01)
    assert load_manifest(proj, "ingest").extends  # earlier rings' consumers stay up to date
    assert ingest.run(proj, P_SMALL, workers=0).status == "cached"


def test_free_shots_in_image_mode_rings_take_their_gain_from_exif(raw_project, tmp_path,
                                                                  monkeypatch):  # fmt: skip
    """Straight-down shots (the Radeon's DSC01209/01214, 2026-11-25): their border is the
    turntable, not the backdrop, so a frame in an image-mode ring takes the EXIF ratio. Known
    from the add's rings source before its rings are appended; a ring that becomes image-mode
    later re-decodes that frame only."""
    proj, tags = raw_project
    free = {"IMG_20", "IMG_21"}
    monkeypatch.setattr(ingest, "border_stat",
                        lambda path, wb, b: 0.5 if Path(path).stem in free else 0.1)  # fmt: skip
    ingest.run(proj, P_SMALL, workers=0)
    base = {f.stem: (proj.root / f.proxy).read_bytes() for f in ingest.load_frames(proj).frames}
    day2 = tmp_path / "overhead"
    day2.mkdir()
    for i, t in ((20, 1 / 320), (21, 1 / 250)):
        (day2 / f"IMG_{i}.CR3").write_bytes(b"raw" + bytes([i]))
        tags[f"IMG_{i}"] = R8 | {"SubSecDateTimeOriginal": f"2026:07:19 10:00:{i}.00",
                                 "ExposureTime": t, "FNumber": 2.8}  # fmt: skip
    add_folder(proj, day2)
    rings = tmp_path / "rings.toml"
    rings.write_text('[[ring]]\nid = "O1"\nmode = "image"\nframes = ["IMG_20"]\n\n'
                     '[[ring]]\nid = "V"\nframes = ["IMG_21-IMG_21"]\n')  # fmt: skip
    res = ingest.run(proj, P_SMALL, workers=0, pending=rings)
    ff = ingest.load_frames(proj)
    exif = lambda t: (1 / 15 / 8.0**2) / (t / 2.8**2)  # noqa: E731
    assert ff.exif_gain_frames == ["IMG_20"]
    assert ff.exposure_gains["IMG_20"] == pytest.approx(exif(1 / 320), rel=1e-5)  # 1.38
    assert ff.exposure_gains["IMG_21"] == pytest.approx(0.2, rel=1e-4)  # a video ring: border
    grp = {g["first"]: g for g in res.summary["exposure_groups"] if g.get("added")}
    assert grp["IMG_20"]["gain_from"] == "exif" and grp["IMG_20"]["applied"]
    assert "gain_from" not in grp["IMG_21"]
    for f in ingest.load_frames(proj).frames:
        if f.stem in base:
            assert (proj.root / f.proxy).read_bytes() == base[f.stem]
    p20 = proj.root / "10_proxy" / "IMG_20.jpg"
    st20 = (p20.read_bytes(), p20.stat().st_mtime_ns)

    # the rings appended, IMG_21 now a single-photo ring too: it alone decodes again
    proj.grouping_toml.write_text(
        rings.read_text().replace('id = "V"', 'id = "O2"\nmode = "image"')
    )
    assert ingest.run(proj, P_SMALL, workers=0).status == "done"
    ff = ingest.load_frames(proj)
    assert ff.exif_gain_frames == ["IMG_20", "IMG_21"]
    assert ff.exposure_gains["IMG_21"] == pytest.approx(exif(1 / 250), rel=1e-5)  # 1.08
    assert (p20.read_bytes(), p20.stat().st_mtime_ns) == st20
    for f in ff.frames:
        if f.stem in base:
            assert (proj.root / f.proxy).read_bytes() == base[f.stem]
    assert ingest.run(proj, P_SMALL, workers=0).status == "cached"
    assert ingest.exif_gain_stems(proj, load_sources(proj)) == ["IMG_20", "IMG_21"]


def test_added_photos_from_another_lens_are_refused(raw_project, tmp_path):
    proj, tags = raw_project
    ingest.run(proj, P_SMALL, workers=0)
    day2 = tmp_path / "day2"
    day2.mkdir()
    (day2 / "IMG_20.CR3").write_bytes(b"raw20")
    tags["IMG_20"] = R8 | {"LensModel": "RF24-105", "SubSecDateTimeOriginal":
                           "2026:07:19 10:00:00.00", "ExposureTime": 1 / 15}  # fmt: skip
    add_folder(proj, day2)
    with pytest.raises(StageError, match="IMG_20.*lens"):
        ingest.run(proj, P_SMALL, workers=0)


# --- rings taken from another project -------------------------------------------------------


def _frames_project(root: Path, stems: list[str], photos: Path) -> Project:
    proj = Project.create(root, photos)
    ff = ingest.FramesFile(
        white_balance=[1, 1, 1, 1], white_balance_spread=0, exposure_scale=1, exposure_stat=0,
        lens_groups={}, warning_counts={},
        frames=[ingest.Frame(stem=s, kind="image", exif=ingest.ExifInfo(time=float(k)))
                for k, s in enumerate(stems)],
    )  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    return proj


OLD = [f"DSC{k:05d}" for k in range(1, 9)]
NEW = [f"DSC{k:05d}" for k in range(20, 30)]
GROUPING = """# the owner's notes at the top
confirmed = true

# my comment on A
[[ring]]
id = "A_mid"
side = "A"
frames = ["DSC00001-DSC00008"]
# 8 frames
"""
SCRATCH = (
    GROUPING
    + """
# board-level run added (scratch test)
[[ring]]
id = "J_level"
side = "J"
frames = ["DSC00020-DSC00025"]
# 6 frames

[[ring]]
id = "K_level"
side = "K"
turn = "part"
frames = ["DSC00026", "DSC00028-DSC00029"]

[[excluded]]
frames = ["DSC00027"]
reason = "no card in frame"
"""
)


def test_rings_taken_from_another_project_keep_the_file_and_copy_clicks(tmp_path):
    from turntable2mesh.core import prompts as P
    from turntable2mesh.stages import add
    from turntable2mesh.stages.group import load_grouping

    (tmp_path / "ph").mkdir()
    proj = _frames_project(tmp_path / "proj", OLD + NEW, tmp_path / "ph")
    proj.grouping_toml.write_text(GROUPING)
    scratch = _frames_project(tmp_path / "scratch", OLD + NEW, tmp_path / "ph")
    scratch.grouping_toml.write_text(SCRATCH)
    rp = P.RingPrompts(ring="J_level", anchors=[P.FramePrompt(frame=0, stem="DSC00020",
                                                              pos=[(0.5, 0.5)])])  # fmt: skip
    P.save(scratch, rp) if hasattr(P, "save") else None
    if not (scratch.prompts_dir / "J_level.json").exists():
        scratch.prompts_dir.mkdir()
        (scratch.prompts_dir / "J_level.json").write_text(rp.model_dump_json())
    taken = add.take_rings(proj, scratch.root, NEW)
    assert taken["rings"] == ["J_level", "K_level"] and taken["blocks"] == 3
    assert taken["prompts_copied"] == ["J_level.json"]
    text = proj.grouping_toml.read_text()
    assert text.startswith(GROUPING)  # the owner's file above is kept, comments and all
    assert "# board-level run added (scratch test)" in text
    g = load_grouping(proj)
    assert [r.id for r in g.rings] == ["A_mid", "J_level", "K_level"]
    assert g.rings[2].frames == ["DSC00026", "DSC00028", "DSC00029"]
    assert g.excluded == {"DSC00027": "no card in frame"} and not g.unassigned
    assert (proj.prompts_dir / "J_level.json").read_bytes() == (
        scratch.prompts_dir / "J_level.json").read_bytes()  # fmt: skip
    with pytest.raises(add.AddError, match="already"):
        add.take_rings(proj, scratch.root, NEW)


def test_rings_from_a_projects_grouping_file_bring_its_clicks_too(tmp_path):
    """The owner's Radeon add (2026-11-24) passed radeon_level_test/grouping.toml, not the
    folder: the rings came, the clicks didn't. A project's own grouping.toml now brings them;
    a grouping file outside any project brings rings only, and says so."""
    from turntable2mesh.core import prompts as P
    from turntable2mesh.stages import add

    (tmp_path / "ph").mkdir()
    scratch = _frames_project(tmp_path / "scratch", OLD + NEW, tmp_path / "ph")
    scratch.grouping_toml.write_text(SCRATCH)
    scratch.prompts_dir.mkdir()
    rp = P.RingPrompts(ring="J_level", anchors=[P.FramePrompt(frame=0, stem="DSC00020",
                                                              pos=[(0.5, 0.5)])])  # fmt: skip
    (scratch.prompts_dir / "J_level.json").write_text(rp.model_dump_json())
    (scratch.prompts_dir / "J_level.cuts.json").write_text('{"ring": "J_level", "cuts": []}')

    proj = _frames_project(tmp_path / "proj", OLD + NEW, tmp_path / "ph")
    proj.grouping_toml.write_text(GROUPING)
    proj.prompts_dir.mkdir()
    (proj.prompts_dir / "A_mid.json").write_text('{"old": "clicks"}')
    old_a = (proj.prompts_dir / "A_mid.json").read_bytes()
    taken = add.take_rings(proj, scratch.grouping_toml, NEW)  # the file, not the folder
    assert taken["project"] == str(scratch.root)
    assert taken["prompts_copied"] == ["J_level.json", "J_level.cuts.json"]
    assert taken["no_clicks"] == ["K_level"]  # the scratch project has none for it either
    for n in ("J_level.json", "J_level.cuts.json"):
        assert (proj.prompts_dir / n).read_bytes() == (scratch.prompts_dir / n).read_bytes()
    assert (proj.prompts_dir / "A_mid.json").read_bytes() == old_a  # earlier rings untouched

    loose = tmp_path / "proposed.toml"  # outside any project: rings only
    loose.write_text(SCRATCH)
    other = _frames_project(tmp_path / "other", OLD + NEW, tmp_path / "ph")
    other.grouping_toml.write_text(GROUPING)
    taken = add.take_rings(other, loose, NEW)
    assert taken["project"] is None and taken["prompts_copied"] == []
    assert taken["no_clicks"] == ["J_level", "K_level"]


def test_toml_blocks_keep_the_comments_above_each_table():
    from turntable2mesh.stages.add import toml_blocks

    pre, blocks = toml_blocks(SCRATCH)
    assert pre.startswith("# the owner's notes") and "confirmed = true" in pre
    assert blocks[0].startswith("# my comment on A\n[[ring]]") and blocks[0].endswith("# 8 frames")
    assert blocks[1].startswith("# board-level run added")
    assert blocks[3].startswith("[[excluded]]")


# --- registration into a held model (real COLMAP and pycolmap) ------------------------------


N, SIZE = 24, (640, 480)


@pytest.mark.colmap
def test_register_added_ring_holds_the_old_frames(tmp_path, isolated_config):
    from fixtures.synth import render_ring

    from turntable2mesh.colmap import model as M
    from turntable2mesh.core.sources import AddedFolder, SourceFile, Sources
    from turntable2mesh.stages import mask, solve, validate

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames, rings = [], {}
    for r, height in (("A_low", 1.2), ("A_high", 2.4), ("B_mid", 1.8)):
        ring = render_ring(N, height, SIZE, coarse_texture=True)
        start = len(frames)
        for k, fr in enumerate(ring.frames):
            stem = f"IMG_{start + k:04d}"
            px = proj.proxy_dir / f"{stem}.jpg"
            px.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fr.rgb).save(px, quality=95)
            cm = mask.colmap_mask(proj, stem)
            cm.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fr.obj.astype(np.uint8) * 255).save(cm)
            frames.append(ingest.Frame(stem=stem, kind="image",
                                       exif=ingest.ExifInfo(time=len(frames) * 6.0),
                                       proxy=proj.rel(px), proxy_size=SIZE,
                                       focal_px=ring.focal_px, lens_group="g0"))  # fmt: skip
        rings[r] = [f"IMG_{k:04d}" for k in range(start, start + N)]

    def write_frames(n):
        ff = ingest.FramesFile(white_balance=[1, 1, 1, 1], white_balance_spread=0,
                               exposure_scale=1, exposure_stat=0, lens_groups={},
                               warning_counts={}, frames=frames[:n])  # fmt: skip
        proj.frames_json.write_text(ff.model_dump_json())

    def record_mask(r):
        run_cached(proj, CacheSpec("mask", 2, mask.MaskParams(), {}, {}, unit=r),
                   lambda: UnitOutput([mask.colmap_mask(proj, s) for s in rings[r]]),
                   force=True)  # fmt: skip

    def ring_toml(r):
        return f'[[ring]]\nid = "{r}"\nside = "{r[0]}"\nframes = ["{rings[r][0]}-{rings[r][-1]}"]\n'

    write_frames(2 * N)
    run_cached(proj, CacheSpec("ingest", 1, ingest.IngestParams(), {}, {}),
               lambda: UnitOutput([proj.frames_json]))  # fmt: skip
    proj.grouping_toml.write_text("confirmed = true\n" + ring_toml("A_low") + ring_toml("A_high"))
    record_mask("A_low")
    record_mask("A_high")
    proj.meta["params"]["solve"] = {"low_texture": "off", "mapper_threads": 1}
    proj.save_meta()
    first = solve.run(proj)
    assert "ring_inputs" in first.summary
    assert validate.run(proj).summary["gate"]["pass"]
    main = str(validate.run(proj).summary["main_model"])
    mdir = proj.colmap_dir / "sparse" / main
    poses0, cams0 = M.read_poses_bin(mdir), M.read_cameras_bin(mdir)

    # the add: frames.json and the ingest manifest extended, sources.json with an added folder,
    # the new ring appended and masked
    prev = load_manifest(proj, "ingest")
    write_frames(3 * N)
    run_cached(proj, CacheSpec("ingest", 1, ingest.IngestParams(), {"n": "3"}, {}),
               lambda: UnitOutput([proj.frames_json],
                                  extends=extends_for(proj, prev, ("frames.json",))))  # fmt: skip
    proj.sources_json.write_text(Sources(
        folder=str(tmp_path / "photos"), copied=False, removable=False, files=[],
        added=[AddedFolder(folder=str(tmp_path / "day2"), copied=False, removable=False,
                           added="2026-11-24T00:00:00",
                           files=[SourceFile(rel=f"{s}.png", sha256="0" * 64, size=1, mtime_ns=0)
                                  for s in rings["B_mid"]])]).dump())  # fmt: skip
    proj.grouping_toml.write_text(proj.grouping_toml.read_text() + ring_toml("B_mid"))
    record_mask("B_mid")
    res = solve.run(proj)
    reg = res.summary["register"]
    assert reg["new_rings"] == ["B_mid"] and reg["held_rings"] == ["A_low", "A_high"]
    assert reg["registered"] >= N - 2 and reg["held_check"]["ok"]
    assert res.summary["versions"]["pycolmap"] == "4.1.1"
    assert reg["rounds"][0]["ba"]["held_frames"] == len(poses0)
    poses1, cams1 = M.read_poses_bin(mdir), M.read_cameras_bin(mdir)
    assert cams1 == cams0
    assert all(poses1[n] == p for n, p in poses0.items())  # bit for bit
    assert len(poses1) >= len(poses0) + N - 2
    assert validate.run(proj).summary["gate"]["pass"]
    assert solve.run(proj).status == "cached"
    assert not solve.held_manifest_path(proj).exists()

    # the new ring's masks change (a fix on the Fix page): it is removed and registered again,
    # the original rings still held
    cm = mask.colmap_mask(proj, rings["B_mid"][3])
    a = np.asarray(Image.open(cm)).copy()
    assert a[230:250].any()
    a[230:250] = 0  # a band through the object
    Image.fromarray(a).save(cm)
    record_mask("B_mid")
    res2 = solve.run(proj)
    assert res2.summary["register"]["reregistered_rings"] == ["B_mid"]
    assert all(M.read_poses_bin(mdir)[n] == p for n, p in poses0.items())

    # an original ring's masks change: it is removed and registered into the rest (held)
    cm = mask.colmap_mask(proj, rings["A_low"][0])
    a = np.asarray(Image.open(cm)).copy()
    a[230:250] = 0
    Image.fromarray(a).save(cm)
    record_mask("A_low")
    res3 = solve.run(proj)
    assert res3.summary["register"]["reregistered_rings"] == ["A_low"]
    after = M.read_poses_bin(mdir)
    assert all(after[n] == p for n, p in poses0.items() if not n.startswith(
        tuple(rings["A_low"])))  # fmt: skip

    # with --resolve the solve starts from scratch (the explicit way out)
    assert solve.run(proj, resolve=True, force=True).summary.get("register") is None


def test_register_commands_use_options_colmap_has():
    """Every --option of the registration commands is in `colmap <command> -h` (4.1.1)."""
    import re

    from turntable2mesh.colmap import commands as C

    notes = Path(__file__).parent / "fixtures" / "colmap-help"
    for args in (C.image_registrator(Path("db"), Path("m"), Path("o")),
                 C.point_triangulator(Path("db"), Path("i"), Path("m"), Path("o")),
                 C.feature_extractor(Path("db"), Path("i"), Path("m"), Path("l"), "SIMPLE_RADIAL",
                                     "1,2,3,0", existing_camera_id=1)):  # fmt: skip
        text = (notes / f"colmap-{args[0]}-h.txt").read_text()
        known = set(re.findall(r"^\s+(--[\w.]+)", text, re.M))
        used = {a for a in args[1:] if a.startswith("--")}
        assert used <= known, used - known
    fe = C.feature_extractor(Path("d"), Path("i"), Path("m"), Path("l"), "SIMPLE_RADIAL",
                             "1,2,3,0", existing_camera_id=3)  # fmt: skip
    assert fe[fe.index("--ImageReader.existing_camera_id") + 1] == "3"
    assert "--ImageReader.camera_params" not in fe and "--ImageReader.single_camera" not in fe


def test_flag_list_lists_added_frames_that_did_not_register(tmp_path):
    from types import SimpleNamespace

    from turntable2mesh.core.sources import AddedFolder, Sources
    from turntable2mesh.stages import flags

    (tmp_path / "ph").mkdir()
    proj = _frames_project(tmp_path / "proj", OLD + NEW, tmp_path / "ph")
    proj.grouping_toml.write_text(SCRATCH)
    names = [f"{s}.jpg" for s in OLD + NEW if s != "DSC00025"]
    model = SimpleNamespace(images={k: SimpleNamespace(name=n) for k, n in enumerate(names)})
    summary: dict = {}
    assert flags.not_registered(proj, model, summary) == [] and not summary  # no added photos
    proj.sources_json.write_text(Sources(
        folder=str(tmp_path / "ph"), copied=False, removable=False, files=[],
        added=[AddedFolder(folder=str(tmp_path / "d2"), copied=False, removable=False,
                           added="2026-11-24T00:00:00", files=[])]).dump())  # fmt: skip
    rows = flags.not_registered(proj, model, summary)
    assert [(r["ring"], r["stem"]) for r in rows] == [("J_level", "DSC00025")]
    assert summary["not_registered"] == ["DSC00025"]
    assert rows[0]["flag_masks"] is False and flags.classes(rows[0]) == "R"
    assert "not registered" in flags._reason(rows[0])
