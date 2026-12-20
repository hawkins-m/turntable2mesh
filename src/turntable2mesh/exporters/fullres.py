"""`fullres` export (DESIGN.md §4.9): the solved model at the RAWs' full resolution.

Every downstream output (Brush, OpenMVS texturing, the tool packages) needs full-resolution
images; the solve runs on 3200 px proxies (DESIGN.md §4.1). This export re-decodes each registered
frame from its original at full size with the same set-wide colour as the proxies (white
balance, exposure scale, tone curve from ingest), scales the solved intrinsics and the 2D
points to that size, and writes an undistorted PINHOLE copy for tools that ignore distortion.

60_exports/fullres/
  images/<stem>.jpg            full-resolution sRGB JPEG (q95), distorted (as shot)
  masks/<stem>.jpg.png         COLMAP masks (black = ignored)
  sparse/0/                    OPENCV camera (fx, fy, cx, cy scaled; k1 = the solved k)
  undistorted/images/<stem>.jpg, undistorted/masks/<stem>.jpg.png, undistorted/sparse/0/
                               PINHOLE, same size and fx / fy / cx / cy; 2D points undistorted
  manifest.json
  guided only: alpha/<stem>.png, undistorted/alpha/<stem>.png (the soft mask, 8-bit) and
  undistorted/masks_nearest/<stem>.jpg.png (the nearest masks, the Brush stage's default input)

Masks (`[params.export] mask_upsample`):
- "nearest" (default): the export as it was before guided edges were added. The proxy-size
  COLMAP mask scaled with PIL nearest neighbour (pixel-centre sampling), remapped with nearest for
  the undistorted copy. Frames without per-frame cuts are that export pixel for pixel.
  Frames with applied cuts: the mask stage's uncut copy of the frame
  (`mask.uncut_mask`, same chain) is scaled instead and the cut polygons (full-resolution
  pixels) are cleared on it at full size, so the exported cut edge is exactly the user's
  polygon, not the 1600 px raster's stairs on either side. The uncut copy must come from the
  run that wrote the COLMAP mask being exported (sha256 in `mask.uncut_index`), or the export
  stops. SAM 2 correction lassos are prompts, not cuts: they are in both masks already.
- "guided": the ring's final mask at the ML size (1600 px) scaled up with a guided
  filter guided by the frame's own full-resolution image (`qa/upsample.py`; radius 4 ML px,
  eps 1e-4), which puts the edge on the photo's edge instead of nearest neighbour's 4-6 px
  stairs. The soft result is kept as alpha; binary masks are alpha > 0.5. The frame's applied
  per-frame cuts (full-resolution polygons) are then cleared again at full size, so the filter
  can't grow a cut region back. The undistorted alpha is remapped bilinearly and thresholded the
  same way. Not the default: the filter decides by colour, so a bright edge against the light
  grey backdrop (a lit bracket lip, a white chamfer) can read as backdrop and be cut.
- "conservative": guided, but it may remove a pixel the nearest mask kept only if that
  pixel matches the local backdrop colour within the backdrop's own spread near that edge; a
  pixel brighter than the local backdrop is never removed, and nothing is added beyond what
  nearest or guided keep (`qa/upsample.py` backdrop_guard). Same outputs as guided.

Proxy and full size differ by slightly different factors in x and y (e.g. 6022 / 3200 vs
4024 / 2138), so the full-size camera keeps separate fx and fy. Pixel convention is COLMAP's
(the centre of the top-left pixel is (0.5, 0.5)). Weakly registered frames are kept and
listed, as in the `colmap` export.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

from turntable2mesh.colmap import geometry
from turntable2mesh.colmap.model import read_txt
from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    run_cached,
    upstream_digest,
)
from turntable2mesh.qa import upsample as U

log = logging.getLogger(__name__)

NAME = "export"
PROFILE = "fullres"
VERSION = 4  # 2: guided-filter mask upsampling, alpha/; 3: cut frames from the uncut
# mask with the polygons cleared at full size; 4: each frame's exposure gain from
# ingest (frames.json exposure_gains) applied, as in its proxy (missing since ingest 5)


class FullresParams(BaseModel):
    quality: int = 95
    undistort: bool = True
    min_obs: int = 50  # below: listed as weakly registered (kept)
    # nearest: the export before guided edges, exactly (default: guided cuts real bright edges,
    # and a mask that cuts object is worse than one keeping a little backdrop). guided: the
    # guided-filter upsampling, with alpha/ and undistorted/masks_nearest/.
    # conservative: guided, but a pixel nearest kept is removed only if it matches the
    # local backdrop colour (qa/upsample.py backdrop_guard).
    mask_upsample: Literal["nearest", "guided", "conservative"] = "nearest"
    guided_radius_ml: float = 4.0  # ML px (15 px at 6,022 wide)
    guided_eps: float = 1e-4
    mask_threshold: float = 0.5  # binary masks = alpha > this


def export_dir(project: Project) -> Path:
    return project.exports_dir / PROFILE


def colmap_export_dir(project: Project) -> Path:
    return project.exports_dir / "colmap"


# --- cameras ------------------------------------------------------------------------------


def full_camera(cam: tuple, size: tuple[int, int], scale: tuple[float, float]) -> tuple:
    """The solved camera at full size as OPENCV (separate fx / fy; distortion unchanged:
    it acts on normalized coordinates)."""
    model, _w, _h, prm = cam
    fx, fy, cx, cy, k = geometry._split(model, prm)
    sx, sy = scale
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        dist = [0.0, 0.0, 0.0, 0.0]
    elif model == "SIMPLE_RADIAL":
        dist = [k[0], 0.0, 0.0, 0.0]
    elif model == "RADIAL":
        dist = [k[0], k[1], 0.0, 0.0]
    elif model == "OPENCV":
        dist = list(k)
    else:
        raise NotImplementedError(f"camera model {model}")
    return ("OPENCV", size[0], size[1], [fx * sx, fy * sy, cx * sx, cy * sy, *dist])


def pinhole(cam: tuple) -> tuple:
    _model, w, h, prm = cam
    return ("PINHOLE", w, h, prm[:4])


def undistort_maps(cam: tuple) -> tuple[np.ndarray, np.ndarray]:
    """cv2.remap maps: for each pixel of the PINHOLE image (same size, fx, fy, cx, cy), where
    it lies in the distorted image (pixel indices)."""
    model, w, h, prm = cam
    fx, fy, cx, cy, k = geometry._split(model, prm)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    x, y = (u - cx) / fx, (v - cy) / fy
    xd, yd = geometry._distort(model, k, x, y)
    return (fx * xd + cx - 0.5).astype(np.float32), (fy * yd + cy - 0.5).astype(np.float32)


def undistort_points(cam: tuple, xy: np.ndarray) -> np.ndarray:
    _model, _w, _h, prm = cam
    fx, fy, cx, cy = prm[:4]
    n = geometry.normalized(cam, xy)
    return np.stack([n[:, 0] * fx + cx, n[:, 1] * fy + cy], 1)


def _cam_line(cid: int, cam: tuple) -> str:
    model, w, h, prm = cam
    return f"{cid} {model} {w} {h} " + " ".join(f"{p:.10g}" for p in prm)


def write_model(src: Path, out: Path, cams: dict[int, tuple], xy_of: dict[int, np.ndarray]) -> None:
    """A text model like `src` with new cameras and new 2D point coordinates (same order, so
    points3D tracks stay valid). `xy_of`: image id -> (K, 2)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text(
        "# Camera list: CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        + "\n".join(_cam_line(c, cam) for c, cam in sorted(cams.items()))
        + "\n"
    )
    raw = [ln for ln in (src / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME / POINTS2D[] as (X Y POINT3D_ID)"]
    for head, pts in zip(raw[0::2], raw[1::2], strict=False):
        if not head.strip():
            continue
        iid = int(head.split()[0])
        obs = np.array(pts.split(), float).reshape(-1, 3)
        xy = xy_of[iid]
        lines.append(head)
        lines.append(
            " ".join(f"{x:.4f} {y:.4f} {int(p)}" for (x, y), p in zip(xy, obs[:, 2], strict=True))
        )
    (out / "images.txt").write_text("\n".join(lines) + "\n")
    shutil.copy2(src / "points3D.txt", out / "points3D.txt")


# --- masks --------------------------------------------------------------------------------


def applied_cuts(project: Project, ring: str) -> dict[str, list[dict]]:
    """stem -> the ring's per-frame cuts that the last mask run applied (its frame_cuts.csv;
    flagged cuts stay out), as {id, polygons, full_size}."""
    import csv

    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.stages import mask

    rc = FC.load(project, ring)
    log_csv = mask.report_dir(project, ring) / "frame_cuts.csv"
    if rc is None or not rc.cuts or not log_csv.exists():
        return {}
    with open(log_csv, newline="") as fh:
        ok = {r["cut"] for r in csv.DictReader(fh) if r["status"] == "applied"}
    out: dict[str, list[dict]] = {}
    for c in rc.cuts:
        if c.id in ok:
            out.setdefault(c.stem, []).append(
                {"id": c.id, "polygons": c.polygons, "full_size": list(c.full_size)}
            )
    return out


def ml_masks(project: Project) -> tuple[dict[str, Path], dict[str, list[dict]]]:
    """stem -> its ring's final mask at the ML size, and stem -> its applied cuts."""
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    paths: dict[str, Path] = {}
    cuts: dict[str, list[dict]] = {}
    for r in load_grouping(project).rings:
        for stem in r.frames:
            paths[stem] = mask.ring_dir(project, r.id) / "final" / f"{stem}.png"
        cuts |= applied_cuts(project, r.id)
    return paths, cuts


# --- per-frame job (process pool) ---------------------------------------------------------


def render_job(job: dict) -> dict:
    """Decode one original at full size with the set-wide colour; write the distorted and
    (optionally) the undistorted JPEG and masks."""
    import cv2

    from turntable2mesh.stages import ingest

    t0 = time.monotonic()
    if job["kind"] == "raw":
        lin = ingest.decode_raw(job["src"], job["wb"]) * job["scale"]
    else:
        from PIL import ImageOps

        im = ImageOps.exif_transpose(Image.open(job["src"])).convert("RGB")
        lin = ingest.srgb_decode(np.asarray(im, np.float32) / 255.0)
    size = (lin.shape[1], lin.shape[0])
    if size != tuple(job["size"]):
        raise ValueError(f"{job['stem']}: decoded {size}, expected {tuple(job['size'])}")
    srgb = ingest.srgb_encode(ingest.tone(lin, job["curve"], job["knee"])).astype(np.float32)
    del lin
    Image.fromarray((srgb * 255 + 0.5).astype(np.uint8)).save(job["img"], quality=job["quality"])
    t1 = time.monotonic()
    und = job.get("und_img")
    if und:
        mx, my = undistort_maps(tuple(job["cam"]))
        u = cv2.remap(srgb, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        Image.fromarray((np.clip(u, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
            und, quality=job["quality"]
        )
        del u
    if job["method"] == "nearest":  # the export before guided edges, exactly
        m = nearest_mask(job, size)
        Image.fromarray(m).save(job["mask"])
        if und:
            um = cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderValue=0)
            Image.fromarray(um).save(job["und_mask"])
        return {"stem": job["stem"], "s": round(time.monotonic() - t0, 2),
                "mask_s": round(time.monotonic() - t1, 2)}  # fmt: skip
    alpha, restored = full_mask(job, srgb, size)
    thr = job["threshold"]
    a8 = U.to_u8(alpha)  # binary from the saved 8-bit alpha, so the two always agree
    Image.fromarray(U.binary(a8, thr)).save(job["mask"])
    Image.fromarray(a8).save(job["alpha"])
    if und:
        au8 = U.to_u8(cv2.remap(alpha, mx, my, cv2.INTER_LINEAR, borderValue=0))
        if job.get("cuts"):  # the bilinear remap can bleed into a cut's edge row: clear the
            # polygon as the nearest masks carry it (same maps, nearest), so none is kept
            area = clear_cuts(job, np.full(alpha.shape, 255, np.uint8)) == 0
            au8[cv2.remap(area.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0] = 0
        Image.fromarray(U.binary(au8, thr)).save(job["und_mask"])
        Image.fromarray(au8).save(job["und_alpha"])
        near = cv2.remap(nearest_mask(job, size), mx, my, cv2.INTER_NEAREST, borderValue=0)
        Image.fromarray(near).save(job["und_mask_nearest"])
    mask_s = time.monotonic() - t1
    return {"stem": job["stem"], "s": round(time.monotonic() - t0, 2), "mask_s": round(mask_s, 2),
            "restored": restored}  # fmt: skip


def clear_cuts(job: dict, alpha: np.ndarray) -> np.ndarray:
    """Clear the frame's applied per-frame cuts (full-resolution polygons) in place."""
    from turntable2mesh.core import frame_cuts as FC

    h, w = alpha.shape
    for c in job.get("cuts", []):
        alpha[FC.rasterize(c["polygons"], tuple(c["full_size"]), (h, w))] = 0
    return alpha


def nearest_mask(job: dict, size: tuple[int, int]) -> np.ndarray:
    """The nearest export mask (uint8). No cuts: the proxy-size COLMAP mask scaled with PIL
    nearest neighbour (pixel-centre sampling), as before guided edges. Applied cuts: the frame's
    uncut proxy mask scaled the same way, then the cut polygons cleared at full size."""
    if not job.get("cuts"):
        return np.asarray(Image.open(job["mask_proxy"]).convert("L").resize(size, Image.NEAREST))
    m = np.asarray(Image.open(job["mask_uncut"]).convert("L").resize(size, Image.NEAREST))
    return clear_cuts(job, m.copy())


def uncut_masks(project: Project, cuts: dict[str, list[dict]], stems: set[str]) -> dict:
    """stem -> its uncut proxy mask, for the exported frames with applied cuts. Raises unless
    each comes from the mask run that wrote the COLMAP mask being exported (same sha256) with
    the same applied cuts: an uncut mask from an older run would bring back an old edge."""
    from turntable2mesh.core.hashing import sha256_file
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    want = {s for s in cuts if s in stems}
    if not want:
        return {}
    idx: dict[str, dict] = {}
    for r in load_grouping(project).rings:
        f = mask.uncut_index(project, r.id)
        if f.exists():
            idx |= json.loads(f.read_text())
    out = {}
    for s in sorted(want):
        cm = colmap_export_dir(project) / "masks" / f"{s}.jpg.png"
        um = mask.uncut_mask(project, s)
        e = idx.get(s)
        if e is None or not um.exists():
            why = "no uncut mask (masked before uncut copies were kept)"
        elif e["colmap_mask_sha256"] != sha256_file(cm):
            why = "its uncut mask is from another mask run than the exported COLMAP mask"
        elif sorted(e["cuts"]) != sorted(c["id"] for c in cuts[s]):
            why = "its uncut mask was saved with other cuts"
        else:
            out[s] = um
            continue
        raise RuntimeError(f"{s}: per-frame cuts, but {why}: run `turntable2mesh run` first")
    return out


def full_mask(job: dict, srgb: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, int]:
    """The frame's soft guided mask at full size: its ML-size final mask upsampled (guided by
    the frame's own image); "conservative": then the backdrop guard against the nearest mask;
    then its applied per-frame cuts cleared at full size. Returns (alpha, pixels the guard
    kept that guided alone would drop)."""
    lo = np.asarray(Image.open(job["mask_lo"]).convert("L"))
    alpha = U.upsample_mask(lo, srgb, "guided", job["radius_ml"], job["eps"])
    restored = 0
    if job["method"] == "conservative":
        near = nearest_mask(job, size) > 127
        alpha, cnt = U.backdrop_guard(alpha, near, srgb, lo.shape[1], job["threshold"])
        restored = cnt["restored"]
    return clear_cuts(job, alpha), restored


# --- stage --------------------------------------------------------------------------------


# RAM guard: the export renders frames on a process pool, and its
# peak is the parent plus one render per worker. Measured (summary.resources, process tree every
# 0.5 s): one worker 5.3 GiB at 61.0 MP (Asuka 326 frames, Radeon 420, both nearest), the parent
# 0.6 / 1.8 GiB; 8 workers peaked at 38.1 / 40.8 GiB, predicted 43.9 / 44.3.
WORKER_GIB_PER_MP = 0.087
PARENT_GIB_PER_FRAME = 0.0045
PARENT_FLOOR_GIB = 1.0


def worker_peak(mp: float) -> float:
    return WORKER_GIB_PER_MP * mp


def parent_peak(frames: int) -> float:
    return max(PARENT_FLOOR_GIB, PARENT_GIB_PER_FRAME * frames)


def predicted_peak(frames: int, mp: float, workers: int) -> float:
    return parent_peak(frames) + workers * worker_peak(mp)


def fit_workers(want: int, frames: int, mp: float, free: float, growth: float) -> int:
    """The most workers (at most `want`) whose predicted peak x 1.10 plus what the other running
    guarded stages may still grow to fits in `free` (the memguard rule); 0 when not even one."""
    from turntable2mesh.core.memguard import MARGIN

    room = (free - growth) / MARGIN - parent_peak(frames)
    return max(0, min(want, int(room // worker_peak(mp))))


def memguard_free() -> float:
    """Free RAM for the guard (tests patch this)."""
    from turntable2mesh.core.resources import free_ram_gb

    return free_ram_gb()


def guard(project: Project, want: int, frames: int, mp: float, sleep=None):
    """(workers, reservation): as many workers as fit, under a memguard reservation so a stage
    starting beside the export counts it. Not even one worker fits: wait while other guarded
    stages run (re-checking every POLL_OTHERS_S), ResourceBusy when nothing else runs."""
    from turntable2mesh.core import events, memguard, running

    sleep = sleep or time.sleep
    res = memguard.Reservation(NAME + "[fullres]", project.root.name)
    waited = False
    while True:
        others = [o for o in memguard.live() if o["file"] != res.path.name]
        growth = sum(o["growth_gib"] for o in others)
        free = memguard_free()
        n = fit_workers(want, frames, mp, free, growth)
        if n >= 1 and res.try_take(predicted_peak(frames, mp, n), memguard_free).ok:
            if waited:
                events.emit("waiting", NAME, PROFILE, msg="room now", over=True)
                running.note_step(NAME, PROFILE, f"{NAME}[{PROFILE}]")
            also = f", others may still use {growth:.1f}" if growth > 0 else ""
            log.info("fullres: %d of %d workers, predicted peak %.1f GiB (%.1f per worker at "
                     "%.1f MP), %.1f GiB free%s", n, want, predicted_peak(frames, mp, n),
                     worker_peak(mp), mp, free, also)  # fmt: skip
            return n, res
        need = predicted_peak(frames, mp, 1) * memguard.MARGIN + growth
        text = (f"fullres: one worker needs {need:.1f} GiB free (predicted peak "
                f"{predicted_peak(frames, mp, 1):.1f} GiB plus the 10 % margin"
                + (f" and {growth:.1f} the running stages may still use" if growth else "")
                + f"), {free:.1f} GiB free")  # fmt: skip
        if not others:
            raise memguard.ResourceBusy(text + "; close other programs or wait")
        waited = True
        events.emit("waiting", NAME, PROFILE, msg=text)
        running.note_step(NAME, PROFILE, "waiting for RAM")
        log.warning("%s; waiting for them; re-checking in %d s", text, memguard.POLL_OTHERS_S)
        sleep(memguard.POLL_OTHERS_S)


def _body(project: Project, p: FullresParams, workers: int | None) -> UnitOutput:
    from turntable2mesh.colmap import commands as C
    from turntable2mesh.colmap import tool
    from turntable2mesh.core.sources import load_sources
    from turntable2mesh.stages import ingest

    t0 = time.monotonic()
    src_model = colmap_export_dir(project) / "sparse" / "0"
    if not (src_model / "images.txt").exists():
        raise RuntimeError("no colmap export with a text model: run `turntable2mesh run` first")
    model = read_txt(src_model)
    ff = ingest.load_frames(project)
    fi = {f.stem: f for f in ff.frames}
    ip = ingest.params_for(project)
    sources = load_sources(project)
    guided = p.mask_upsample != "nearest"  # guided and conservative: alpha/, masks_nearest/
    lo_paths, cuts = ml_masks(project)  # cuts: every method clears them at full size
    uncut = uncut_masks(project, cuts, {Path(im.name).stem for im in model.images.values()})
    out = export_dir(project)
    if out.exists():
        shutil.rmtree(out)
    dirs = [out / "images", out / "masks"] + ([out / "alpha"] if guided else [])
    if p.undistort:
        sub = ("images", "masks") + (("alpha", "masks_nearest") if guided else ())
        dirs += [out / "undistorted" / d for d in sub]
    for d in dirs:
        d.mkdir(parents=True)
    # one full-size camera per solved camera, from the frames that use it
    full: dict[int, tuple] = {}
    scales: dict[int, tuple[float, float]] = {}
    for im in model.images.values():
        f = fi[Path(im.name).stem]
        if im.camera in full:
            continue
        cam = model.cameras[im.camera]
        size = tuple(f.decoded_size)
        scale = (size[0] / cam[1], size[1] / cam[2])
        full[im.camera] = full_camera(cam, size, scale)
        scales[im.camera] = scale
    jobs = []
    for im in sorted(model.images.values(), key=lambda x: x.name):
        stem = Path(im.name).stem
        f = fi[stem]
        if tuple(f.decoded_size) != (full[im.camera][1], full[im.camera][2]):
            raise RuntimeError(f"{stem}: full size differs from its camera's other frames")
        rel = f.raw if f.kind == "raw" else f.image
        lo = lo_paths.get(stem)
        if guided and (lo is None or not lo.exists()):
            raise RuntimeError(f"{stem}: no final mask at the ML size ({lo}); run the mask stage")
        job: dict[str, Any] = {
            "stem": stem,
            "kind": f.kind,
            "src": str(sources.path(project, rel)),
            "wb": ff.white_balance,
            # the frame's decode gain (shot at a different exposure), exactly as its proxy
            "scale": ff.exposure_scale * ff.exposure_gains[stem]
            if stem in ff.exposure_gains
            else ff.exposure_scale,
            "curve": ip.tone_curve,
            "knee": ip.shoulder_knee,
            "quality": p.quality,
            "size": list(f.decoded_size),
            "img": str(out / "images" / f"{stem}.jpg"),
            "mask_lo": str(lo) if guided else None,
            "mask_proxy": str(colmap_export_dir(project) / "masks" / f"{stem}.jpg.png"),
            "cuts": cuts.get(stem, []),
            "mask_uncut": str(uncut[stem]) if stem in uncut else None,
            "method": p.mask_upsample,
            "radius_ml": p.guided_radius_ml,
            "eps": p.guided_eps,
            "threshold": p.mask_threshold,
            "mask": str(out / "masks" / f"{stem}.jpg.png"),
            "cam": list(full[im.camera]),
        }
        if guided:
            job["alpha"] = str(out / "alpha" / f"{stem}.png")
        if p.undistort:
            u = out / "undistorted"
            job["und_img"] = str(u / "images" / f"{stem}.jpg")
            job["und_mask"] = str(u / "masks" / f"{stem}.jpg.png")
            if guided:
                job["und_alpha"] = str(u / "alpha" / f"{stem}.png")
                job["und_mask_nearest"] = str(u / "masks_nearest" / f"{stem}.jpg.png")
        jobs.append(job)
    want = workers if workers is not None else min(8, ingest.default_workers())
    mp = max(fl[1] * fl[2] for fl in full.values()) / 1e6
    n, res = guard(project, max(1, want), len(jobs), mp)  # workers=0: one render, in process
    n = 0 if want <= 0 else n
    try:
        with ingest._pool(n) as ex:
            times = list(ex.map(render_job, jobs))
    finally:
        res.release()
    # models: 2D points scaled (distorted) and undistorted (PINHOLE)
    xy_full = {iid: im.xy * np.array(scales[im.camera]) for iid, im in model.images.items()}
    write_model(src_model, out / "sparse" / "0", full, xy_full)
    paths = [out / "images", out / "masks"] + ([out / "alpha"] if guided else [])
    paths.append(out / "sparse")
    if p.undistort:
        pin = {c: pinhole(cam) for c, cam in full.items()}
        xy_und = {
            iid: undistort_points(full[model.images[iid].camera], xy) for iid, xy in xy_full.items()
        }
        write_model(src_model, out / "undistorted" / "sparse" / "0", pin, xy_und)
        paths.append(out / "undistorted")
    try:  # binary copies for tools that want them (COLMAP 4 reads both)
        colmap = tool.colmap_binary(project.config)
        for sp in [out / "sparse" / "0"] + (
            [out / "undistorted" / "sparse" / "0"] if p.undistort else []
        ):
            tool.run(
                colmap,
                C.model_converter(sp, sp, "BIN"),
                project.colmap_dir / "logs" / "fullres.log",
            )
    except (tool.ColmapError, OSError) as e:
        log.warning("fullres: no binary model written (%s); text model only", e)
    weak = sorted(Path(im.name).stem for im in model.images.values() if im.n_obs < p.min_obs)
    manifest = {
        "profile": PROFILE,
        "frames": len(jobs),
        "cameras": {
            str(c): {
                "model": cam[0],
                "size": [cam[1], cam[2]],
                "params": cam[3],
                "scale": scales[c],
            }
            for c, cam in full.items()
        },
        "undistorted": p.undistort,
        "masks": masks_manifest(p, jobs, cuts, times),
        "weakly_registered": weak,
        "colour": {
            "white_balance": ff.white_balance,
            "exposure_scale": ff.exposure_scale,
            "exposure_gain_frames": len(set(ff.exposure_gains) & {j["stem"] for j in jobs}),
            "tone_curve": ip.tone_curve,
            "shoulder_knee": ip.shoulder_knee,
        },
        "decode_s_median": float(np.median([t["s"] for t in times])) if times else 0.0,
        "wall_clock_s": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(out / "manifest.json", manifest)
    paths.append(out / "manifest.json")
    summary = {
        "frames": len(jobs),
        "size": list(next(iter(full.values()))[1:3]) if full else None,
        "weakly_registered": len(weak),
        "undistorted": p.undistort,
        "mask_upsample": p.mask_upsample,
        "wall_clock_s": manifest["wall_clock_s"],
    }
    bright = brightness_vs_proxy(project, out / "images", [j["stem"] for j in jobs])
    summary["brightness_vs_proxy"] = bright["rings"]
    return UnitOutput(paths=paths, summary=summary, warnings=bright["warnings"])


BRIGHTNESS_TOL = 0.10  # full-size vs proxy, per ring: a ring off by more is warned about


def brightness_vs_proxy(project: Project, images: Path, stems: list[str],
                        per_ring: int = 6) -> dict:  # fmt: skip
    """Per ring: the full-size image's brightness against its proxy's on the object (the COLMAP
    export mask), median over up to `per_ring` frames. Both come from the same decode, so the
    ratio is ~1.0; a ring off by more than BRIGHTNESS_TOL is a warning (2026-11-22 to -24 the
    export dropped each frame's exposure gain: the Radeon's dimmed rings went out ~3x too
    bright, ~1.6x in these sRGB values)."""
    from turntable2mesh.stages.group import load_grouping
    from turntable2mesh.stages.ingest import load_frames

    fi = {f.stem: f for f in load_frames(project).frames}
    have = set(stems)
    out: dict[str, Any] = {"rings": {}, "warnings": []}
    for r in load_grouping(project).rings:
        fs = [s for s in r.frames if s in have]
        if not fs:
            continue
        ratios = []
        for k in np.unique(np.linspace(0, len(fs) - 1, min(per_ring, len(fs))).round()):
            s = fs[int(k)]
            proxy = Image.open(project.root / fi[s].proxy).convert("RGB")
            m = colmap_export_dir(project) / "masks" / f"{s}.jpg.png"
            obj = (np.asarray(Image.open(m).convert("L")) > 127) if m.exists() else None
            big = Image.open(images / f"{s}.jpg")
            big.draft("RGB", proxy.size)  # JPEG decode at a reduced scale: fast
            big = big.convert("RGB").resize(proxy.size, Image.BILINEAR)
            a, b = np.asarray(big, np.float32).mean(-1), np.asarray(proxy, np.float32).mean(-1)
            if obj is not None and obj.shape == a.shape and obj.sum() > 100:
                a, b = a[obj], b[obj]
            if b.mean() > 1:
                ratios.append(float(a.mean() / b.mean()))
        if not ratios:
            continue
        med = round(float(np.median(ratios)), 3)
        out["rings"][r.id] = med
        if abs(med - 1) > BRIGHTNESS_TOL:
            out["warnings"].append(
                f"fullres {r.id}: the full-size images read {med:.2f}x as bright as the proxies "
                "on the object; the export's decode differs from ingest's (check the exposure "
                "gains in frames.json)"
            )
    for w in out["warnings"]:
        log.warning("%s", w)
    return out


def masks_manifest(p: FullresParams, jobs: list[dict], cuts: dict, times: list[dict]) -> dict:
    m: dict[str, Any] = {
        "upsample": p.mask_upsample,
        "mask_s_median": float(np.median([t["mask_s"] for t in times])) if times else 0.0,
    }
    m["frames_with_cuts"] = sorted(s for s in cuts if s in {j["stem"] for j in jobs})
    if p.mask_upsample == "nearest":
        return m
    w_lo = Image.open(jobs[0]["mask_lo"]).size[0] if jobs else None
    return m | {
        "radius_ml": p.guided_radius_ml,
        "radius_px": U.radius_px(w_lo, jobs[0]["size"][0], p.guided_radius_ml) if jobs else None,
        "eps": p.guided_eps,
        "threshold": p.mask_threshold,
    } | ({"guard_restored_px": int(sum(t.get("restored", 0) for t in times))}
         if p.mask_upsample == "conservative" else {})  # fmt: skip


def params_for(project: Project, **overrides) -> FullresParams:
    """[params.export] (settings shared by the export profiles, e.g. mask_upsample), then
    [params.fullres] (this profile only) on top."""
    return FullresParams(**(project.params(NAME) | project.params(PROFILE) | overrides))


def _uncut_digest(project: Project) -> str | None:
    """The rings' uncut-mask indexes (COLMAP mask sha256 + applied cut ids per frame), or None
    when no frame has cuts (projects without cuts keep their cache key)."""
    from turntable2mesh.core.hashing import digest
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    idx = {}
    for r in load_grouping(project).rings:
        f = mask.uncut_index(project, r.id)
        if f.exists():
            idx[r.id] = json.loads(f.read_text())
    return digest(idx) if idx else None


def cache_spec(project: Project, p: FullresParams) -> CacheSpec:
    inputs = {
        "colmap_export": upstream_digest(project, NAME, "colmap"),
        "ingest": upstream_digest(project, "ingest"),
    }
    uc = _uncut_digest(project)
    if uc is not None:
        inputs["uncut_masks"] = uc
    return CacheSpec(
        stage=NAME,
        unit=PROFILE,
        version=VERSION,
        params=p,
        inputs=inputs,
        tools={},
    )


def run(
    project: Project,
    params: FullresParams | None = None,
    force: bool = False,
    workers: int | None = None,
) -> StageResult:
    p = params or params_for(project)
    return run_cached(
        project, cache_spec(project, p), lambda: _body(project, p, workers), force=force
    )
