"""Full-resolution export (DESIGN.md §4.9): scaled intrinsics, scaled and undistorted 2D points,
full-size images and masks, from a small synthetic project (image-kind frames)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from turntable2mesh.colmap import geometry
from turntable2mesh.colmap.model import quat_to_rot, read_txt
from turntable2mesh.core.project import Project
from turntable2mesh.core.sources import build_sources
from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
from turntable2mesh.exporters import fullres
from turntable2mesh.stages import ingest

PROXY, FULL, ML = (320, 214), (640, 428), (160, 107)
CAM = ("SIMPLE_RADIAL", PROXY[0], PROXY[1], [300.0, 160.0, 107.0, -0.12])
POSES = [((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 4.0)), ((0.995, 0.0, 0.0998, 0.0), (0.3, 0.0, 4.0))]
GUIDED = fullres.FullresParams(mask_upsample="guided")
rng = np.random.default_rng(0)
X = rng.uniform([-0.8, -0.5, -0.5], [0.8, 0.5, 0.5], (12, 3))


def test_full_camera_and_undistortion_agree_with_projection():
    full = fullres.full_camera(CAM, FULL, (2.0, 2.0))
    assert full[0] == "OPENCV" and full[3][:4] == [600.0, 600.0, 320.0, 214.0]
    assert full[3][4:] == [-0.12, 0.0, 0.0, 0.0]
    R, t = quat_to_rot(*POSES[1][0]), np.array(POSES[1][1])
    xd, yd, _ = geometry.project(full, R, t, X)
    xp, yp, _ = geometry.project(fullres.pinhole(full), R, t, X)
    und = fullres.undistort_points(full, np.stack([xd, yd], 1))
    assert np.abs(und - np.stack([xp, yp], 1)).max() < 1e-6
    mx, my = fullres.undistort_maps(full)  # the remap sends pinhole pixels to distorted ones
    i, j = int(yp[0]), int(xp[0])
    # map at pixel centre (j + .5, i + .5) vs the distortion of that exact position
    n = geometry.normalized(fullres.pinhole(full), np.array([[j + 0.5, i + 0.5]]))
    dx, dy = geometry._distort("OPENCV", full[3][4:], n[:, 0], n[:, 1])
    assert mx[i, j] == pytest.approx(600 * dx[0] + 320 - 0.5, abs=1e-3)
    assert my[i, j] == pytest.approx(600 * dy[0] + 214 - 0.5, abs=1e-3)


@pytest.fixture
def project(tmp_path, isolated_config):
    photos = tmp_path / "photos"
    photos.mkdir()
    proj = Project.create(tmp_path / "proj", photos)
    exp = proj.exports_dir / "colmap"
    (exp / "masks").mkdir(parents=True)
    sp = exp / "sparse" / "0"
    sp.mkdir(parents=True)
    frames, img_lines, tracks = [], [], {k: [] for k in range(len(X))}
    for n, (q, t) in enumerate(POSES):
        stem = f"IMG_{n:04d}"
        yy, xx = np.mgrid[0 : FULL[1], 0 : FULL[0]]
        pic = np.stack([xx % 256, yy % 256, (xx + yy) % 256], -1).astype(np.uint8)
        Image.fromarray(pic).save(photos / f"{stem}.png")
        px = proj.proxy_dir / f"{stem}.jpg"
        px.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pic).resize(PROXY).save(px)
        m = np.zeros(PROXY[::-1], np.uint8)
        m[50:150, 100:220] = 255
        Image.fromarray(m).save(exp / "masks" / f"{stem}.jpg.png")
        lo = np.zeros(ML[::-1], np.uint8)  # the ring's final mask at the ML size
        lo[25:75, 50:110] = 255
        fin = proj.masks_dir / "R" / "final"
        fin.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lo).save(fin / f"{stem}.png")
        frames.append(
            ingest.Frame(stem=stem, kind="image", image=f"{stem}.png", exif=ingest.ExifInfo(),
                         proxy=proj.rel(px), ml=proj.rel(px), proxy_size=PROXY,
                         decoded_size=FULL)
        )  # fmt: skip
        x, y, _ = geometry.project(CAM, quat_to_rot(*q), np.array(t), X)
        pts = []
        for k in range(len(X)):
            pts.append(f"{x[k]:.6f} {y[k]:.6f} {k + 1}")
            tracks[k].append(f"{n + 1} {k}")
        img_lines += [f"{n + 1} {' '.join(map(str, q))} {' '.join(map(str, t))} 1 {stem}.jpg",
                      " ".join(pts)]  # fmt: skip
    (sp / "cameras.txt").write_text("1 SIMPLE_RADIAL 320 214 300 160 107 -0.12\n")
    (sp / "images.txt").write_text("\n".join(img_lines) + "\n")
    (sp / "points3D.txt").write_text(
        "\n".join(
            f"{k + 1} {X[k, 0]} {X[k, 1]} {X[k, 2]} 128 128 128 0.5 {' '.join(tracks[k])}"
            for k in range(len(X))
        )
        + "\n"
    )
    ff = ingest.FramesFile(
        white_balance=[1, 1, 1, 1], white_balance_spread=0, exposure_scale=1, exposure_stat=0,
        lens_groups={}, warning_counts={}, frames=frames,
    )  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    proj.grouping_toml.write_text('confirmed = true\n[[ring]]\nid = "R"\nside = "A"\n'
                                  'frames = ["IMG_0000-IMG_0001"]\n')  # fmt: skip
    build_sources(proj)
    run_cached(proj, CacheSpec("ingest", 1, ingest.IngestParams(), {}, {}),
               lambda: UnitOutput([proj.frames_json]))  # fmt: skip
    run_cached(proj, CacheSpec("export", 1, fullres.FullresParams(), {}, {}, unit="colmap"),
               lambda: UnitOutput([exp]))  # fmt: skip
    return proj


def test_fullres_export(project):
    res = fullres.run(project, fullres.FullresParams(mask_upsample="nearest"), workers=0)
    out = fullres.export_dir(project)
    assert res.summary["frames"] == 2 and res.summary["size"] == list(FULL)
    for d in ("images", "undistorted/images"):
        assert Image.open(out / d / "IMG_0001.jpg").size == FULL
    m = np.asarray(Image.open(out / "masks" / "IMG_0001.jpg.png")) > 127
    assert m.shape == FULL[::-1] and m[100:300, 200:440].all() and m.sum() == 200 * 240
    d = read_txt(out / "sparse" / "0")
    u = read_txt(out / "undistorted" / "sparse" / "0")
    assert d.cameras[1][0] == "OPENCV" and u.cameras[1][0] == "PINHOLE"
    src = read_txt(project.exports_dir / "colmap" / "sparse" / "0")
    for iid, im in d.images.items():
        assert np.allclose(im.xy, src.images[iid].xy * 2, atol=1e-3)
        R, t = im.R, im.t
        x, y, _ = geometry.project(u.cameras[1], R, t, X)  # undistorted points = pinhole proj.
        assert np.abs(u.images[iid].xy - np.stack([x, y], 1)).max() < 1e-2
    assert len(d.xyz) == len(X) and (out / "manifest.json").exists()
    um = np.asarray(Image.open(out / "undistorted" / "masks" / "IMG_0001.jpg.png"))
    assert set(np.unique(um)) <= {0, 255}  # nearest neighbour: still binary


def old_export_masks(project, stem: str) -> tuple[np.ndarray, np.ndarray]:
    """The export before guided mask edges, its mask code copied verbatim:
    (masks/, undistorted/masks/) for one frame."""
    import cv2

    cam = tuple(fullres.full_camera(CAM, FULL, (FULL[0] / PROXY[0], FULL[1] / PROXY[1])))
    m = Image.open(project.exports_dir / "colmap/masks" / f"{stem}.jpg.png")
    m = m.convert("L").resize(FULL, Image.NEAREST)
    mx, my = fullres.undistort_maps(cam)
    mu = cv2.remap(np.asarray(m), mx, my, cv2.INTER_NEAREST, borderValue=0)
    return np.asarray(m), mu


def ragged_proxy_masks(project) -> None:
    """Proxy masks with diagonal and one-pixel detail at a non-integer scale to full size (real
    sets: 6022 / 3200), so any change in sampling shows (at exactly 2x, cv2's and PIL's nearest
    pick the same pixels)."""
    w, h = 307, 205
    yy, xx = np.mgrid[0:h, 0:w]
    for n in range(2):
        m = ((xx - 150 - 7 * n) ** 2 / 90**2 + (yy - 102) ** 2 / 60**2 < 1) | ((xx + yy) % 7 == 0)
        m[(xx * 3 + yy * 5 + n) % 11 == 0] = False
        Image.fromarray(m.astype(np.uint8) * 255).save(
            project.exports_dir / "colmap/masks" / f"IMG_{n:04d}.jpg.png"
        )


def test_fullres_default_is_the_old_export_exactly(project):
    """2026-11-15: exports stay on nearest masks. The default writes what the export before
    guided mask edges wrote: same masks pixel for pixel, same files (no alpha/, no
    masks_nearest/)."""
    ragged_proxy_masks(project)
    res = fullres.run(project, workers=0)
    out = fullres.export_dir(project)
    assert res.summary["mask_upsample"] == "nearest"
    for s in ("IMG_0000", "IMG_0001"):
        old, old_u = old_export_masks(project, s)
        assert (np.asarray(Image.open(out / "masks" / f"{s}.jpg.png")) == old).all()
        assert (np.asarray(Image.open(out / "undistorted/masks" / f"{s}.jpg.png")) == old_u).all()
    dirs = sorted(str(d.relative_to(out)) for d in out.rglob("*") if d.is_dir())
    assert dirs == [
        "images", "masks", "sparse", "sparse/0", "undistorted", "undistorted/images",
        "undistorted/masks", "undistorted/sparse", "undistorted/sparse/0",
    ]  # fmt: skip
    man = __import__("json").loads((out / "manifest.json").read_text())
    assert man["masks"]["upsample"] == "nearest" and "radius_px" not in man["masks"]


def test_fullres_mask_upsample_from_params_export(project):
    """[params.export] mask_upsample picks the method; [params.fullres] overrides it."""
    import pydantic

    project.meta["params"] = {"export": {"mask_upsample": "guided"}}
    assert fullres.params_for(project).mask_upsample == "guided"
    project.meta["params"]["fullres"] = {"mask_upsample": "nearest"}
    assert fullres.params_for(project).mask_upsample == "nearest"
    with pytest.raises(pydantic.ValidationError):
        fullres.FullresParams(mask_upsample="bilinear")


def test_fullres_guided_masks_alpha_and_threshold(project):
    """Guided mask edges: binary masks are the soft alpha > 0.5; alpha/ keeps the soft edge; the
    undistorted mask is the remapped alpha thresholded the same way."""
    res = fullres.run(project, GUIDED, workers=0)
    out = fullres.export_dir(project)
    assert res.summary["mask_upsample"] == "guided"
    for sub in ("", "undistorted/"):
        m = np.asarray(Image.open(out / f"{sub}masks" / "IMG_0001.jpg.png"))
        a = np.asarray(Image.open(out / f"{sub}alpha" / "IMG_0001.png"))
        assert set(np.unique(m)) <= {0, 255} and a.shape == m.shape == FULL[::-1]
        assert ((a > 127) == (m > 127)).all()
        assert ((a > 0) & (a < 255)).any()  # a soft edge
    m = np.asarray(Image.open(out / "masks" / "IMG_0001.jpg.png")) > 127
    assert m[110:290, 210:430].all() and not m[:80].any()  # the object, nothing far off
    man = __import__("json").loads((out / "manifest.json").read_text())
    assert man["masks"]["upsample"] == "guided" and man["masks"]["radius_px"] == 16


def test_fullres_guided_keeps_nearest_undistorted_masks(project):
    """A guided export also writes undistorted/masks_nearest/ (splats train on nearest
    masks): identical to the old export's undistorted masks."""
    ragged_proxy_masks(project)
    fullres.run(project, GUIDED, workers=0)
    out = fullres.export_dir(project)
    for s in ("IMG_0000", "IMG_0001"):
        near = np.asarray(Image.open(out / "undistorted/masks_nearest" / f"{s}.jpg.png"))
        guided = np.asarray(Image.open(out / "undistorted/masks" / f"{s}.jpg.png"))
        assert (near == old_export_masks(project, s)[1]).all() and (near != guided).any()


def test_fullres_reapplies_applied_cuts_at_full_size(project):
    """Applied per-frame cuts are cleared again at full size after the filter (it must not
    grow them back); a cut the mask run flagged is not."""
    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.stages import mask

    box = [(300.0, 150.0), (420.0, 150.0), (420.0, 260.0), (300.0, 260.0)]  # full-res px
    lo = np.asarray(Image.open(project.masks_dir / "R" / "final" / "IMG_0001.png")) > 127
    cut = FC.new_cut("R", 1, "IMG_0001", [box], FULL, lo)
    flagged = FC.new_cut("R", 0, "IMG_0000", [box], FULL, lo).model_copy(update={"id": "flag"})
    FC.save(project, FC.RingCuts(ring="R", cuts=[cut, flagged]))
    rep = mask.report_dir(project, "R")
    rep.mkdir(parents=True)
    (rep / "frame_cuts.csv").write_text(
        "frame,stem,cut,removed_px,saved_px,limit_px,status\n"
        f"1,IMG_0001,{cut.id},1,1,1,applied\n0,IMG_0000,flag,9,1,1,flagged\n"
    )
    pm = project.exports_dir / "colmap/masks" / "IMG_0001.jpg.png"
    write_uncut(project, "IMG_0001", np.asarray(Image.open(pm)), pm, [cut.id])
    fullres.run(project, GUIDED, workers=0)
    out = fullres.export_dir(project)
    area = FC.rasterize([box], FULL, FULL[::-1])
    a1 = np.asarray(Image.open(out / "alpha" / "IMG_0001.png"))
    m1 = np.asarray(Image.open(out / "masks" / "IMG_0001.jpg.png"))
    assert (a1[area] == 0).all() and (m1[area] == 0).all()
    assert (m1[110:290, 210:290] == 255).all()  # the rest of the object stays
    m0 = np.asarray(Image.open(out / "masks" / "IMG_0000.jpg.png"))
    assert (m0[160:250, 310:410] == 255).all()  # the flagged cut is not applied
    man = __import__("json").loads((out / "manifest.json").read_text())
    assert man["masks"]["frames_with_cuts"] == ["IMG_0001"]


def write_uncut(project, stem: str, uncut: np.ndarray, colmap_mask, cut_ids) -> None:
    """What the mask stage writes for a frame with applied cuts: its uncut proxy mask and the
    ring's index entry (sha256 of the COLMAP mask written in the same run)."""
    import json

    from turntable2mesh.core.hashing import sha256_file
    from turntable2mesh.stages import mask

    um = mask.uncut_mask(project, stem)
    um.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(uncut).save(um)
    idx = mask.uncut_index(project, "R")
    idx.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(idx.read_text()) if idx.exists() else {}
    d[stem] = {"colmap_mask_sha256": sha256_file(colmap_mask), "cuts": list(cut_ids)}
    idx.write_text(json.dumps(d))


def cut_fixture(project):
    """A slanted cut on IMG_0001 (full-res polygon) applied the way the mask stage does: at
    the ML size, then scaled to the proxy COLMAP mask; the uncut proxy mask kept. A flagged
    cut on IMG_0000 (not applied). Returns (cut, polygon area at full size, uncut proxy)."""
    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.stages import mask

    tri = [(250.0, 90.0), (470.0, 130.0), (300.0, 330.0)]
    lo = np.asarray(Image.open(project.masks_dir / "R" / "final" / "IMG_0001.png")) > 127
    cut = FC.new_cut("R", 1, "IMG_0001", [tri], FULL, lo)
    flagged = FC.new_cut("R", 0, "IMG_0000", [tri], FULL, lo).model_copy(update={"id": "flag"})
    FC.save(project, FC.RingCuts(ring="R", cuts=[cut, flagged]))
    pm_path = project.exports_dir / "colmap/masks" / "IMG_0001.jpg.png"
    uncut = np.asarray(Image.open(pm_path)).copy()
    pm = uncut.copy()
    ml_area = Image.fromarray(FC.rasterize([tri], FULL, ML[::-1]).astype(np.uint8) * 255)
    pm[np.asarray(ml_area.resize(PROXY, Image.NEAREST)) > 0] = 0
    Image.fromarray(pm).save(pm_path)
    write_uncut(project, "IMG_0001", uncut, pm_path, [cut.id])
    rep = mask.report_dir(project, "R")
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "frame_cuts.csv").write_text(
        "frame,stem,cut,removed_px,saved_px,limit_px,status\n"
        f"1,IMG_0001,{cut.id},1,1,1,applied\n0,IMG_0000,flag,9,1,1,flagged\n"
    )
    return cut, FC.rasterize([tri], FULL, FULL[::-1]), uncut


def uncut_export(uncut: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The old export chain applied to the uncut proxy mask: (distorted, undistorted)."""
    import cv2

    cam = tuple(fullres.full_camera(CAM, FULL, (FULL[0] / PROXY[0], FULL[1] / PROXY[1])))
    m = np.asarray(Image.fromarray(uncut).resize(FULL, Image.NEAREST))
    mx, my = fullres.undistort_maps(cam)
    return m, cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderValue=0)


def test_fullres_cut_frames_are_the_uncut_mask_minus_the_polygon(project):
    """Full-resolution cuts, option B: a cut frame's export mask is its uncut mask scaled up
    with the cut polygon cleared at full size: removed = polygon & uncut export, exactly. The
    ML-size cut in the COLMAP mask overshoots the polygon on both sides; neither stair band
    reaches the export. A flagged cut is not applied; a frame without cuts is the old export
    exactly."""
    import cv2

    cut, area, uncut = cut_fixture(project)
    old, _ = old_export_masks(project, "IMG_0001")  # plain nearest of the cut COLMAP mask
    full_u, _ = uncut_export(uncut)
    assert (old[area] > 0).sum() > 20  # the stair band inside the polygon
    assert ((full_u > 0) & (old == 0) & ~area).sum() > 20  # and the overshoot outside it
    fullres.run(project, workers=0)
    out = fullres.export_dir(project)
    m1 = np.asarray(Image.open(out / "masks" / "IMG_0001.jpg.png"))
    assert (m1[area] == 0).all() and (m1[~area] == full_u[~area]).all()
    cam = tuple(fullres.full_camera(CAM, FULL, (FULL[0] / PROXY[0], FULL[1] / PROXY[1])))
    mx, my = fullres.undistort_maps(cam)
    want_u = cv2.remap(np.where(area, 0, full_u).astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                       borderValue=0)  # fmt: skip
    u1 = np.asarray(Image.open(out / "undistorted/masks" / "IMG_0001.jpg.png"))
    assert (u1 == want_u).all()
    old0, old0_u = old_export_masks(project, "IMG_0000")
    assert (np.asarray(Image.open(out / "masks" / "IMG_0000.jpg.png")) == old0).all()
    assert (np.asarray(Image.open(out / "undistorted/masks" / "IMG_0000.jpg.png")) == old0_u).all()
    man = __import__("json").loads((out / "manifest.json").read_text())
    assert man["masks"]["frames_with_cuts"] == ["IMG_0001"]


def test_fullres_refuses_an_uncut_mask_from_another_mask_run(project):
    """The uncut mask must come from the run that wrote the exported COLMAP mask (sha256) with
    the same applied cuts, else the export stops instead of bringing back an old edge."""
    import json

    from turntable2mesh.stages import mask

    cut, _area, _uncut = cut_fixture(project)
    pm_path = project.exports_dir / "colmap/masks" / "IMG_0001.jpg.png"
    pm = np.asarray(Image.open(pm_path)).copy()
    pm[0, 0] = 255 - pm[0, 0]  # a newer mask run
    Image.fromarray(pm).save(pm_path)
    with pytest.raises(RuntimeError, match="another mask run"):
        fullres.run(project, workers=0)
    write_uncut(project, "IMG_0001", _uncut, pm_path, ["some-other-cut"])
    with pytest.raises(RuntimeError, match="other cuts"):
        fullres.run(project, workers=0)
    idx = mask.uncut_index(project, "R")
    idx.write_text(json.dumps({}))
    with pytest.raises(RuntimeError, match="no uncut mask"):
        fullres.run(project, workers=0)


def test_fullres_conservative_between_guided_and_nearest(project):
    """Conservative mode writes the guided outputs; its masks lie between guided and
    nearest | guided."""
    ragged_proxy_masks(project)
    fullres.run(project, GUIDED, workers=0)
    out = fullres.export_dir(project)
    g = {
        s: np.asarray(Image.open(out / "masks" / f"{s}.jpg.png")) > 127
        for s in ("IMG_0000", "IMG_0001")
    }
    res = fullres.run(project, fullres.FullresParams(mask_upsample="conservative"), workers=0)
    assert res.summary["mask_upsample"] == "conservative"
    for s in g:
        c = np.asarray(Image.open(out / "masks" / f"{s}.jpg.png")) > 127
        n = old_export_masks(project, s)[0] > 127
        assert (c | ~g[s]).all() and not (c & ~(n | g[s])).any()
        assert (out / "alpha" / f"{s}.png").exists()
        assert (out / "undistorted/masks_nearest" / f"{s}.jpg.png").exists()
    man = __import__("json").loads((out / "manifest.json").read_text())
    assert man["masks"]["upsample"] == "conservative" and "guard_restored_px" in man["masks"]


def test_fullres_conservative_cut_frames_keep_nothing_inside_the_polygon(project):
    """Conservative mode on option B: it guards against the cut frame's option-B nearest mask
    (uncut mask minus the polygon) and then clears the polygon, so no pixel inside the cut is
    kept, distorted or in masks_nearest; outside it, nothing beyond nearest | guided."""
    cut, area, uncut = cut_fixture(project)
    full_u, _ = uncut_export(uncut)
    fullres.run(project, GUIDED, workers=0)
    out = fullres.export_dir(project)
    g = np.asarray(Image.open(out / "masks" / "IMG_0001.jpg.png")) > 127
    fullres.run(project, fullres.FullresParams(mask_upsample="conservative"), workers=0)
    c = np.asarray(Image.open(out / "masks" / "IMG_0001.jpg.png")) > 127
    a = np.asarray(Image.open(out / "alpha" / "IMG_0001.png"))
    assert not c[area].any() and (a[area] == 0).all()
    import cv2

    cam = tuple(fullres.full_camera(CAM, FULL, (FULL[0] / PROXY[0], FULL[1] / PROXY[1])))
    mx, my = fullres.undistort_maps(cam)
    ua = cv2.remap(area.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
    for sub in ("masks", "masks_nearest", "alpha"):
        f = "IMG_0001.png" if sub == "alpha" else "IMG_0001.jpg.png"
        assert not np.asarray(Image.open(out / "undistorted" / sub / f))[ua].any(), sub
    assert not (c & ~((full_u > 127) & ~area | g)).any()
    man = __import__("json").loads((out / "manifest.json").read_text())
    assert man["masks"]["frames_with_cuts"] == ["IMG_0001"]


# --- exposure gains: the export decodes like the proxies -----------------


def _gained(project, monkeypatch, gains_in_frames: dict[str, float]):
    """Both frames as RAWs of one flat picture (linear 0.4), each in its own ring; IMG_0000 was
    shot brighter and its proxy carries a gain of 0.5, as ingest writes it. `gains_in_frames`:
    what frames.json says (the proxies always have the gain)."""
    gain = {"IMG_0000": 0.5}
    ff = ingest.load_frames(project)
    for f in ff.frames:
        f.kind, f.raw = "raw", f.image
        v = ingest.srgb_encode(ingest.tone(np.array([0.4 * gain.get(f.stem, 1.0)])))[0]
        Image.new("RGB", PROXY, (round(v * 255),) * 3).save(project.root / f.proxy, quality=95)
    ff.exposure_gains = gains_in_frames
    project.frames_json.write_text(ff.model_dump_json())
    project.grouping_toml.write_text(
        'confirmed = true\n[[ring]]\nid = "R1"\nside = "A"\nframes = ["IMG_0000"]\n'
        '[[ring]]\nid = "R2"\nside = "A"\nframes = ["IMG_0001"]\n'
    )
    flat = np.full((FULL[1], FULL[0], 3), 0.4, np.float32)
    monkeypatch.setattr(ingest, "decode_raw", lambda src, wb, **kw: flat.copy())
    return fullres.run(project, fullres.FullresParams(mask_upsample="nearest"), workers=0,
                       force=True)  # fmt: skip


def test_fullres_decodes_each_ring_like_its_proxy(project, monkeypatch):
    """For every ring, with and without a gain, full-size vs proxy brightness on the same object
    pixels is ~1.0 (before version 4 the gained ring came out at ~1.5x here)."""
    res = _gained(project, monkeypatch, {"IMG_0000": 0.5})
    ratios = res.summary["brightness_vs_proxy"]
    assert set(ratios) == {"R1", "R2"}
    assert all(abs(r - 1) < 0.02 for r in ratios.values()), ratios
    assert not [w for w in res.warnings if "fullres R" in w]
    m = json.loads((fullres.export_dir(project) / "manifest.json").read_text())
    assert m["colour"]["exposure_gain_frames"] == 1


def test_fullres_brightness_check_warns_when_the_export_and_proxy_disagree(project, monkeypatch):
    res = _gained(project, monkeypatch, {})  # proxy dimmed, export not: the bug before version 4
    assert res.summary["brightness_vs_proxy"]["R1"] > 1.3
    assert abs(res.summary["brightness_vs_proxy"]["R2"] - 1) < 0.02
    assert [w for w in res.warnings if w.startswith("fullres R1:")]
    assert not [w for w in res.warnings if w.startswith("fullres R2:")]
