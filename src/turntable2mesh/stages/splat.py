"""Splat (DESIGN.md §4.9): Brush splats from the full-resolution export, in two variants.

Variants (the user picks one per project, by eye):
  masks  images/<stem>.png (RGB) + masks/<stem>.png (black = ignored by the loss);
  rgba   images/<stem>.png with the mask as alpha (Brush's alpha loss: the object only).
Both datasets come from the same undistorted full-resolution images (60_exports/fullres),
resized by us to the training size (Lanczos), written lossless, so the only difference between
the variants is how the mask reaches Brush.

The mask (`mask_source`): "nearest" (default) is the export's nearest-upsampled binary mask
(masks/ on a nearest export, the default; masks_nearest/ on a guided one), scaled to the
training size with nearest neighbour. It was picked by eye over both guided variants, and
PSNR agreed: the guided filter decides by colour, so a real bright
highlight on a metal edge against the light grey backdrop was cut away. "guided" is a guided
export's soft alpha, area-averaged to the training size; the rgba variant keeps it soft
as alpha unless `rgba_alpha = "binary"` (default), the masks variant thresholds it at 0.5.

Frames with fewer than `min_obs` observations are left out (their poses are unreliable,
DESIGN.md §4.7); every `eval_split_every`-th frame is held out for scoring (Brush's eval split).

Per variant, in 60_exports/splat-brush/<variant>/: dataset/, splat.ply (the last export),
brush.log, eval/ (Brush's renders of the held-out views), result.json (PSNR inside the mask,
PSNR 15 px inside the mask edge, and opaque pixels outside the mask from the splat's rendered
alpha, dark ones included: `score`), turntable/
(renders between real camera positions around one ring per side, by `splat.render`).
With both variants done, 50_reports/splat/: compare_turntable.jpg (masks | rgba side by side),
compare_heldout.jpg (photo | masks | rgba), summary.json.

Brush runs as a subprocess on one GPU through Vulkan (DRI_PRIME by PCI address).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from turntable2mesh.colmap.model import read_txt
from turntable2mesh.core import memguard
from turntable2mesh.core.config import binary, install_default
from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    run_cached,
    upstream_digest,
)
from turntable2mesh.exporters import fullres
from turntable2mesh.ml.versions import ml_versions

log = logging.getLogger(__name__)

NAME = "splat"
VERSION = 2  # 2: masks from the export's soft alpha
VARIANTS = ("masks", "rgba")


class SplatParams(BaseModel):
    train_long_edge: int = 3200  # as Phase 0 / overnight 2 (Brush --max-resolution)
    total_steps: int = 30000
    eval_split_every: int = 25
    min_obs: int = 50
    turntable_views: int = 8  # per side, between real camera positions
    render_width: int = 1280
    mask_source: Literal["nearest", "guided"] = "nearest"  # picked by eye, PSNR agreed
    rgba_alpha: Literal["binary", "soft"] = "binary"  # guided only: soft alpha or alpha > 0.5
    seed: int = 42  # Brush's --seed (42 is Brush's default)


# RAM guard (core/memguard.py, so the splat can train beside the mesh). The stage's
# peak (process tree; Brush is most of it) follows the views Brush holds in memory: Asuka's two
# variants, 326 views at 3200 px, peaked at 8.74 and 9.33 GiB (Brush 8.5 of it), so 0.0287 GiB
# per view at train_long_edge 3200, scaled by pixels above it (not below: unmeasured). Finished
# splats append their peak to the machine's ram_peaks.jsonl; a higher ratio there raises the rate.
RAM_RATE = 0.0287  # GiB per view at 3200 px
RAM_FALLBACK = 9.4  # views unknown: the highest peak measured
RAM_MIN_VIEWS = 200  # smaller runs don't raise the rate (fixed overhead)


def ram_views(project: Project) -> int | None:
    """Registered views of the full-res export (what Brush trains on), None without it."""
    ims = fullres.export_dir(project) / "undistorted" / "sparse" / "0" / "images.txt"
    if not ims.exists():
        return None
    lines = [ln for ln in ims.read_text().splitlines() if not ln.startswith("#")]
    return len(lines[0::2]) if lines else None  # an image line, then its points line


def _ram_variant(p: SplatParams) -> str:
    return f"{p.train_long_edge} px"


def predicted_peak(project: Project, p: SplatParams) -> tuple[float, str]:
    """(predicted peak GiB, what it was worked out from) for one splat variant."""
    views = ram_views(project)
    if not views:
        return RAM_FALLBACK, "highest measured peak; views unknown"
    rate = RAM_RATE * max(1.0, (p.train_long_edge / 3200) ** 2)
    f = memguard.cache_root() / "ram_peaks.jsonl"
    for ln in f.read_text().splitlines() if f.exists() else []:
        try:
            r = json.loads(ln)
            if r.get("stage") == "splat" and r.get("variant") == _ram_variant(p) \
                    and r["size"] >= RAM_MIN_VIEWS:  # fmt: skip
                rate = max(rate, r["peak_gib"] / r["size"])
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            continue
    return rate * views, f"{views} views at {p.train_long_edge} px"


def record_peak(project: Project, variant: str, p: SplatParams, peak_gib: float) -> None:
    """A finished splat's measured peak (process tree) into the machine's record."""
    from datetime import datetime

    rec = {"stage": "splat", "variant": _ram_variant(p), "unit": "views",
           "size": ram_views(project), "peak_gib": round(peak_gib, 2), "splat": variant,
           "project": project.root.name,
           "finished": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    try:
        memguard.cache_root().mkdir(parents=True, exist_ok=True)
        with open(memguard.cache_root() / "ram_peaks.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError as e:
        log.warning("could not record the RAM peak: %s", e)


def out_dir(project: Project, variant: str) -> Path:
    return project.exports_dir / "splat-brush" / variant


def report_dir(project: Project) -> Path:
    return project.reports_dir / "splat"


def params_for(project: Project, **overrides) -> SplatParams:
    return SplatParams(**(project.params(NAME) | overrides))


def default_variant(project: Project) -> str:
    """The variant(s) `turntable2mesh splat` trains when none is given: `[params.splat] variant` in
    project.toml (the user's pick for that project), else both. Not part of SplatParams, so
    recording a pick doesn't invalidate trained splats."""
    v = str(project.params(NAME).get("variant", "both"))
    if v not in (*VARIANTS, "both"):
        raise ValueError(f"[params.splat] variant must be masks, rgba or both, not {v!r}")
    return v


# --- dataset ------------------------------------------------------------------------------


def dataset_mask(job: dict) -> tuple[Image.Image, Image.Image]:
    """(alpha, binary) at the training size. mask_source "guided": the soft alpha area-averaged
    (box filter) and thresholded at 0.5. "nearest": the nearest-upsampled binary mask, scaled
    with nearest neighbour (alpha = binary)."""
    if job.get("mask_source", "nearest") == "guided":
        alpha = Image.open(job["alpha"]).convert("L").resize(job["size"], Image.BOX)
    else:
        alpha = Image.open(job["mask"]).convert("L").resize(job["size"], Image.NEAREST)
    return alpha, alpha.point(lambda v: 255 if v > 127 else 0)


def mask_paths(src: Path, name: str, stem: str, source: str) -> dict[str, str]:
    """The export files a dataset job reads: "mask" (binary) and, for guided, "alpha".
    Exports from before guided edges have only nearest masks in masks/ (no alpha/)."""
    if source == "guided":
        a = src / "alpha" / f"{stem}.png"
        if not a.exists():
            raise RuntimeError(
                f"mask_source = guided needs {a}: set [params.export] mask_upsample = "
                '"guided" and re-run `turntable2mesh fullres`'
            )
        return {"mask": str(src / "masks" / f"{name}.png"), "alpha": str(a)}
    near = src / "masks_nearest" / f"{name}.png"
    if near.exists():
        return {"mask": str(near)}
    if (src / "alpha").exists():  # a guided export: masks/ are guided, not nearest
        raise RuntimeError(f"no nearest mask {near}: re-run `turntable2mesh fullres`")
    return {"mask": str(src / "masks" / f"{name}.png")}


def _dataset_job(job: dict) -> None:
    img = Image.open(job["src"]).convert("RGB").resize(job["size"], Image.LANCZOS)
    alpha, m = dataset_mask(job)
    if job["variant"] == "rgba":
        img.putalpha(m if job.get("rgba_alpha") == "binary" else alpha)
        img.save(job["img"], compress_level=1)
    else:
        img.save(job["img"], compress_level=1)
        m.save(job["mask_out"])


def write_dataset(project: Project, variant: str, p: SplatParams) -> dict:
    """The Brush dataset for one variant; returns its summary (frames, held out, size)."""
    from turntable2mesh.stages import ingest

    src = fullres.export_dir(project) / "undistorted"
    model = read_txt(src / "sparse" / "0")
    # one PINHOLE camera per camera of the export (renumbered 1, 2, ... in ID order), each
    # scaled to the training size; a frame keeps its own camera (HIS run 3 stage (c): close-ups
    # with a camera of their own). One camera: exactly the dataset before.
    cam_no, cam_lines, sizes = {}, [], {}
    for k, (cid, (_m, w, h, (fx, fy, cx, cy))) in enumerate(sorted(model.cameras.items()), 1):
        s = min(1.0, p.train_long_edge / max(w, h))
        sizes[cid] = (round(w * s), round(h * s))
        sx, sy = sizes[cid][0] / w, sizes[cid][1] / h
        cam_no[cid] = k
        cam_lines.append(f"{k} PINHOLE {sizes[cid][0]} {sizes[cid][1]} {fx * sx:.6f} "
                         f"{fy * sy:.6f} {cx * sx:.6f} {cy * sy:.6f}\n")  # fmt: skip
    size = sizes[min(sizes)]
    ds = out_dir(project, variant) / "dataset"
    if ds.exists():
        shutil.rmtree(ds)
    for d in ("images", "sparse/0") + (("masks",) if variant == "masks" else ()):
        (ds / d).mkdir(parents=True)
    keep = sorted(
        (im for im in model.images.values() if im.n_obs >= p.min_obs), key=lambda x: x.name
    )
    jobs, lines = [], []
    for new_id, im in enumerate(keep, 1):
        stem = Path(im.name).stem
        jobs.append(
            {
                "variant": variant,
                "mask_source": p.mask_source,
                "rgba_alpha": p.rgba_alpha,
                "src": str(src / "images" / im.name),
                **mask_paths(src, im.name, stem, p.mask_source),
                "size": sizes[im.camera],
                "img": str(ds / "images" / f"{stem}.png"),
                "mask_out": str(ds / "masks" / f"{stem}.png"),
            }
        )
        q = _rot_to_quat(im.R)
        lines += [
            f"{new_id} {' '.join(f'{v:.10g}' for v in q)} {' '.join(f'{v:.10g}' for v in im.t)}"
            f" {cam_no[im.camera]} {stem}.png",
            "",
        ]
    with ingest._pool(min(8, ingest.default_workers())) as ex:
        list(ex.map(_dataset_job, jobs))
    (ds / "sparse/0/cameras.txt").write_text("".join(cam_lines))
    (ds / "sparse/0/images.txt").write_text("\n".join(lines) + "\n")
    pts = [
        " ".join(ln.split()[:8])
        for ln in (src / "sparse/0/points3D.txt").read_text().splitlines()
        if ln and ln[0] != "#"
    ]
    (ds / "sparse/0/points3D.txt").write_text("\n".join(pts) + "\n")
    dropped = sorted(Path(im.name).stem for im in model.images.values() if im.n_obs < p.min_obs)
    from turntable2mesh.core import leftout

    # P frames never reach the fullres export (the colmap export leaves them out): named here
    left = leftout.pose_left_out(project)
    return {"frames": len(keep), "size": list(size), "dropped_weak": dropped, "left_out": left}


def _rot_to_quat(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


# --- training -----------------------------------------------------------------------------


def _vram_sampler(gpu: int, stop: threading.Event, peak: dict) -> None:
    from turntable2mesh.gpu.devices import list_gpus

    while not stop.is_set():
        try:
            g = next(x for x in list_gpus() if x.index == gpu)
            peak["mb"] = max(peak.get("mb", 0), g.used_mb)
            peak.setdefault("before_mb", g.used_mb)
        except Exception:  # sampling must never stop a run
            pass
        stop.wait(5)


def train(project: Project, variant: str, p: SplatParams, gpu: int, brush: str) -> dict:
    from turntable2mesh.gpu.devices import vulkan_env

    od = out_dir(project, variant)
    ds = od / "dataset"
    run = od / "run"
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    cmd = [
        brush, str(ds),
        "--total-steps", str(p.total_steps),
        "--max-resolution", str(p.train_long_edge),
        "--eval-split-every", str(p.eval_split_every),
        "--seed", str(p.seed),
        "--eval-every", str(p.total_steps),
        "--eval-save-to-disk",
        "--export-every", str(p.total_steps),
        "--export-path", str(run),
    ]  # fmt: skip
    env = dict(os.environ) | vulkan_env(gpu)
    stop, peak = threading.Event(), {}
    th = threading.Thread(target=_vram_sampler, args=(gpu, stop, peak), daemon=True)
    th.start()
    t0 = time.monotonic()
    with open(od / "brush.log", "w") as fh:
        # cwd: Brush writes its kernel autotune cache to ./target
        r = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=od)
    secs = time.monotonic() - t0
    stop.set()
    th.join(timeout=10)
    if r.returncode != 0:
        raise RuntimeError(f"brush failed (exit {r.returncode}); see {od / 'brush.log'}")
    plys = sorted(run.glob("*.ply"), key=lambda q: q.stat().st_mtime)
    if not plys:
        raise RuntimeError(f"brush wrote no splat; see {od / 'brush.log'}")
    shutil.copy2(plys[-1], od / "splat.ply")
    evals = sorted(run.glob("eval_*"), key=lambda q: int(q.name.split("_")[1]))
    if (od / "eval").exists():
        shutil.rmtree(od / "eval")
    if evals:
        shutil.copytree(evals[-1], od / "eval")
    return {
        "train_s": round(secs, 1),
        "vram_peak_mb": peak.get("mb"),
        "vram_before_mb": peak.get("before_mb"),
        "gpu": gpu,
    }


# --- scoring ------------------------------------------------------------------------------


def _psnr(rend: np.ndarray, gt: np.ndarray, sel: np.ndarray) -> float:
    mse = float(((rend - gt) ** 2)[sel].mean())
    return round(10 * np.log10(1 / max(mse, 1e-12)), 2)


SCORE_VERSION = 2  # 2: floaters from rendered alpha (dark ones count), ghost band


def held_out_alpha(od: Path, stems: list[str], scale: float = 0.5) -> dict[str, np.ndarray]:
    """Rendered opacity of the splat at each held-out pose, at the dataset's size (rendered on
    the CPU at `scale` of it, upsampled bilinearly). Brush's eval renders are RGB over black, so
    a dark Gaussian over the background can't be told from empty space there; its alpha can."""
    from turntable2mesh.splat.render import Renderer, read_ply

    model = read_txt(od / "dataset" / "sparse" / "0")
    by = {Path(im.name).stem: im for im in model.images.values()}
    r = Renderer(read_ply(od / "splat.ply"), "cpu")
    out = {}
    for st in stems:
        im = by[st]
        _m, w, h, (fx, fy, cx, cy) = model.cameras[im.camera]  # the frame's own camera
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        sx, sy = rw / w, rh / h
        _img, a = r.render(im.R, im.t, fx * sx, fy * sy, cx * sx, cy * sy, rw, rh)
        a = Image.fromarray(np.asarray(a, np.float32)).resize((w, h), Image.BILINEAR)
        out[st] = np.asarray(a)
    return out


def score(project: Project, variant: str) -> dict:
    """Held-out views: PSNR inside the mask, 15 px inside its edge, and opacity where the mask
    says background, from the splat's rendered alpha at each pose (`held_out_alpha`):

    - floater_frac: share of the pixels more than 25 px outside the mask with alpha > 0.5;
    - ghost_band_frac: the same for the band 2-25 px outside the mask (ghosts that hug the
      object: dark material in gaps, a second layer at an edge);
    - floater_bright_frac: the score before SCORE_VERSION 2 (Brush's render brighter than 0.15
      beyond 25 px), which is blind to dark floaters over Brush's black background; kept to
      compare with older results.

    Same pixel sets for both variants: the binarised mask (masks/ > 127, or alpha > 0.5)."""
    from scipy import ndimage

    od = out_dir(project, variant)
    ds = od / "dataset"
    views = []
    evals = sorted((od / "eval").glob("*.png"))
    alphas = held_out_alpha(od, [r.stem for r in evals])
    for r in evals:
        src = Image.open(ds / "images" / f"{r.stem}.png")
        if variant == "rgba":
            gt = np.asarray(src.convert("RGB"), np.float32) / 255
            m = np.asarray(src.getchannel("A")) > 127
        else:
            gt = np.asarray(src.convert("RGB"), np.float32) / 255
            m = np.asarray(Image.open(ds / "masks" / f"{r.stem}.png")) > 127
        rend = Image.open(r).convert("RGB")
        if rend.size != src.size:
            rend = rend.resize(src.size, Image.LANCZOS)
        rend = np.asarray(rend, np.float32) / 255
        inner = ndimage.binary_erosion(m, iterations=15)
        near = ndimage.binary_dilation(m, iterations=25)
        far = ~near
        band = near & ~ndimage.binary_dilation(m, iterations=2)
        opaque = alphas[r.stem] > 0.5

        def share(sel: np.ndarray, hit: np.ndarray) -> float:
            return round(float(hit[sel].mean()), 4) if sel.any() else 0.0

        views.append(
            {
                "view": r.stem,
                "psnr_mask": _psnr(rend, gt, m),
                "psnr_inner15": _psnr(rend, gt, inner),
                "floater_frac": share(far, opaque),
                "ghost_band_frac": share(band, opaque),
                "floater_bright_frac": share(far, rend.max(-1) > 0.15),
            }
        )
    out: dict[str, Any] = {"views": len(views), "score_version": SCORE_VERSION, "per_view": views}
    for k in ("psnr_mask", "psnr_inner15"):
        vals = [v[k] for v in views]
        if vals:
            out[k + "_mean"] = round(float(np.mean(vals)), 2)
            out[k + "_min"] = min(vals)
    for k in ("floater_frac", "ghost_band_frac", "floater_bright_frac"):
        vals = [v[k] for v in views]
        if vals:
            out[k + "_mean"] = round(float(np.mean(vals)), 4)
            out[k + "_max"] = max(vals)  # the worst view
    return out


# --- turntable views ----------------------------------------------------------------------


def turntable_cameras(project: Project, p: SplatParams) -> list[dict]:
    """Per side, the mid-level ring (else the first video ring): `turntable_views` cameras
    evenly around it, each halfway between two consecutive real camera positions (so none is
    a training view)."""
    from turntable2mesh.splat.render import slerp_pose
    from turntable2mesh.stages.group import load_grouping

    ds_model = read_txt(fullres.export_dir(project) / "undistorted" / "sparse" / "0")
    by = {Path(im.name).stem: im for im in ds_model.images.values()}
    _m, w, h, (fx, fy, cx, cy) = next(iter(ds_model.cameras.values()))
    s = p.render_width / w
    g = load_grouping(project)
    sides: dict[str, list] = {}
    for r in g.rings:
        if r.mode == "video" and r.solve:
            sides.setdefault(r.side, []).append(r)
    cams = []
    for side, rings in sorted(sides.items()):
        ring = next((r for r in rings if r.level == "mid"), rings[0])
        frames = [st for st in ring.frames if st in by]
        n = len(frames)
        for i in range(p.turntable_views):
            k = round(i * n / p.turntable_views) % n
            a, b = by[frames[k]], by[frames[(k + 1) % n]]
            R, t = slerp_pose(a.R, a.t, b.R, b.t, 0.5)
            cams.append(
                {
                    "side": side, "ring": ring.id, "between": [frames[k], frames[(k + 1) % n]],
                    "R": R, "t": t, "fx": fx * s, "fy": fy * s, "cx": cx * s, "cy": cy * s,
                    "w": round(w * s), "h": round(h * s),
                }
            )  # fmt: skip
    return cams


def render_turntable(project: Project, variant: str, p: SplatParams) -> list[Path]:
    from turntable2mesh.splat.render import Renderer, read_ply

    od = out_dir(project, variant) / "turntable"
    if od.exists():
        shutil.rmtree(od)
    od.mkdir(parents=True)
    r = Renderer(read_ply(out_dir(project, variant) / "splat.ply"), "cpu")
    paths = []
    for k, c in enumerate(turntable_cameras(project, p)):
        img, _a = r.render(c["R"], c["t"], c["fx"], c["fy"], c["cx"], c["cy"], c["w"], c["h"])
        path = od / f"{k:02d}_{c['ring']}_{c['between'][0]}.jpg"
        Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path, quality=92)
        paths.append(path)
    return paths


# --- comparison sheets ---------------------------------------------------------------------


def _label(im: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, min(im.width, 12 + 11 * len(text)), 28), fill=(0, 0, 0))
    d.text((6, 4), text, fill=(255, 220, 80), font_size=18)
    return im


def _view_key(path: Path) -> str:
    """A turntable render's view, independent of its index: `<ring>_<first photo>` (the index
    shifts when rings are added, e.g. photos added to a project after one variant was made)."""
    return path.stem.split("_", 1)[1] if "_" in path.stem else path.stem


def compare(project: Project, p: SplatParams) -> dict:
    """Side-by-side sheets of the two variants and a summary (needs both). Views are paired by
    ring and photo, so a variant made before rings were added (fewer views) is compared on the
    views both have; the others are listed in the summary, never an error."""
    rd = report_dir(project)
    rd.mkdir(parents=True, exist_ok=True)
    tt = {v: {_view_key(f): f for f in sorted((out_dir(project, v) / "turntable").glob("*.jpg"))}
          for v in VARIANTS}  # fmt: skip
    shared = [k for k in tt["rgba"] if k in tt["masks"]]
    only = {v: sorted(set(tt[v]) - set(shared)) for v in VARIANTS}
    if any(only.values()):
        log.warning("splat compare: %d shared turntable views; only in masks: %d, only in rgba: "
                    "%d (a variant made before the rings changed)", len(shared),
                    len(only["masks"]), len(only["rgba"]))  # fmt: skip
    rows = []
    for a, b in ((tt["masks"][k], tt["rgba"][k]) for k in shared):
        ia, ib = Image.open(a), Image.open(b)
        row = Image.new("RGB", (ia.width * 2 + 8, ia.height), (40, 40, 40))
        row.paste(_label(ia, f"masks  {a.stem}"), (0, 0))
        row.paste(_label(ib, f"rgba  {b.stem}"), (ia.width + 8, 0))
        rows.append(row)
    pages = []
    for k in range(0, len(rows), 8):
        chunk = rows[k : k + 8]
        sheet = Image.new("RGB", (chunk[0].width, sum(r.height + 8 for r in chunk)), (20, 20, 20))
        y = 0
        for r in chunk:
            sheet.paste(r, (0, y))
            y += r.height + 8
        path = rd / f"compare_turntable_{k // 8 + 1:02d}.jpg"
        sheet.save(path, quality=88)
        pages.append(path)
    # held-out views: photo | masks | rgba (Brush's own renders)
    ds = out_dir(project, "masks") / "dataset"
    rows = []
    for r in sorted((out_dir(project, "masks") / "eval").glob("*.png")):
        trio = [
            Image.open(ds / "images" / f"{r.stem}.png").convert("RGB"),
            Image.open(r).convert("RGB"),
        ]
        rb = out_dir(project, "rgba") / "eval" / r.name
        trio.append(
            Image.open(rb).convert("RGB") if rb.exists() else Image.new("RGB", trio[0].size)
        )
        for k, im in enumerate(trio):
            im.thumbnail((900, 900))
            trio[k] = _label(im, f"{('photo', 'masks', 'rgba')[k]} {r.stem}")
        row = Image.new("RGB", (sum(i.width for i in trio) + 16, trio[0].height), (40, 40, 40))
        x = 0
        for im in trio:
            row.paste(im, (x, 0))
            x += im.width + 8
        rows.append(row)
    held = []
    for k in range(0, len(rows), 6):
        chunk = rows[k : k + 6]
        sheet = Image.new("RGB", (chunk[0].width, sum(r.height + 8 for r in chunk)), (20, 20, 20))
        y = 0
        for r in chunk:
            sheet.paste(r, (0, y))
            y += r.height + 8
        path = rd / f"compare_heldout_{k // 6 + 1:02d}.jpg"
        sheet.save(path, quality=88)
        held.append(path)
    summary = {}
    for v in VARIANTS:
        f = out_dir(project, v) / "result.json"
        summary[v] = json.loads(f.read_text()) if f.exists() else None
    summary["turntable_views"] = {"shared": len(shared), "only_masks": only["masks"],
                                  "only_rgba": only["rgba"]}  # fmt: skip
    atomic_write_json(rd / "summary.json", summary)
    return {"turntable_sheets": [str(x) for x in pages], "heldout_sheets": [str(x) for x in held],
            "shared_views": len(shared), "only": only}  # fmt: skip


# --- stage --------------------------------------------------------------------------------


def _body(
    project: Project, variant: str, p: SplatParams, gpu: int, brush: str, build: dict
) -> UnitOutput:
    t0 = time.monotonic()
    log.info("splat[%s]: Brush %s (sha256 %s)", variant, build["brush_build"],
             (build["brush_sha256"] or "")[:16])  # fmt: skip
    ds = write_dataset(project, variant, p)
    tr = train(project, variant, p, gpu, brush)
    sc = score(project, variant)
    tt = render_turntable(project, variant, p)
    res = {
        "variant": variant,
        "dataset": ds,
        "training": tr,
        "eval": {k: v for k, v in sc.items() if k != "per_view"},
        "eval_per_view": sc["per_view"],
        "turntable_views": len(tt),
        "brush": Path(brush).name,
        "wall_clock_s": round(time.monotonic() - t0, 1),
    }
    od = out_dir(project, variant)
    atomic_write_json(od / "result.json", res)
    summary = {
        "variant": variant,
        "frames": ds["frames"],
        "train_s": tr["train_s"],
        "vram_peak_mb": tr["vram_peak_mb"],
        **res["eval"],
        # the scorer's torch, and which Brush trained it (the build is in the key unless stock)
        "versions": ml_versions() | build,
    }
    return UnitOutput(
        paths=[
            od / "splat.ply",
            od / "eval",
            od / "turntable",
            od / "result.json",
            od / "brush.log",
        ],
        summary=summary,
    )


def cache_spec(
    project: Project, variant: str, p: SplatParams, tools: dict[str, str] | None = None
) -> CacheSpec:
    return CacheSpec(
        stage=NAME,
        unit=variant,
        version=VERSION,
        params=p,
        inputs={"fullres": upstream_digest(project, fullres.NAME, fullres.PROFILE)},
        tools=tools or {},
    )


# sha256 of the stock Brush release binary every splat before the randbg patch was trained with
# (brush-app-x86_64-unknown-linux-gnu.tar.xz from the v0.3.0 release, upstream commit 3edecbb)
STOCK_BRUSH = {
    "13d28ee06a388bc4e987774e890b594d60a75bba26064e82b4ee338a78f158a4": "stock 0.3.0 release",
}
BRUSH_V030_COMMIT = "3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486"
PATCH_DIR = Path(__file__).resolve().parents[3] / "patches" / "brush"


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_cached(p: Path) -> str:
    """sha256 of a file, cached by (resolved path, size, mtime): status computes the splat key
    often, and the Brush binary is ~190 MB."""
    from turntable2mesh.core.hashing import sha256_file

    st = p.stat()
    k = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if k not in _SHA_CACHE:
        _SHA_CACHE[k] = sha256_file(p)
    return _SHA_CACHE[k]


def configured_brush_key(project: Project) -> dict[str, str] | None:
    """The tools entry for the configured Brush (status uses it); None when no Brush is set or
    found here, so the key can't be checked."""
    try:
        return brush_key(brush_build(brush_binary(project)))
    except (RuntimeError, OSError):
        return None


def brush_build(path: str) -> dict[str, str | None]:
    """Which Brush this is, for summary.versions and the log (no paths: machine-specific).

    - the stock release: known by its sha256 (STOCK_BRUSH);
    - a patched build: `brush_build.json` beside the binary (written by tools/brush_build.sh),
      trusted only when its binary_sha256 is this binary's; the patch is named when its sha256
      is that of a patch in patches/brush/;
    - anything else: "unknown", with the sha256 for the record."""
    p = Path(path) if Path(path).exists() else Path(shutil.which(path) or path)
    sha = _sha256_cached(p)
    out: dict[str, str | None] = {
        "brush_build": "unknown", "brush_sha256": sha, "brush_commit": None,
        "brush_patch": None, "brush_patch_sha256": None, "rustc": None,
    }  # fmt: skip
    if sha in STOCK_BRUSH:
        return out | {"brush_build": STOCK_BRUSH[sha], "brush_commit": BRUSH_V030_COMMIT}
    side = p.parent / "brush_build.json"
    try:
        rec = json.loads(side.read_text()) if side.exists() else {}
    except (OSError, ValueError):
        rec = {}
    if rec.get("binary_sha256") != sha:
        return out
    known = {_sha256_cached(f): f.stem for f in sorted(PATCH_DIR.glob("*.patch"))}
    name = known.get(rec.get("patch_sha256", ""))
    return out | {
        "brush_build": f"patched: {name}" if name else "patched: patch not in this repo",
        "brush_commit": rec.get("commit"),
        "brush_patch": name or rec.get("patch"),
        "brush_patch_sha256": rec.get("patch_sha256"),
        "rustc": rec.get("rustc"),
    }


def brush_key(build: dict) -> dict[str, str]:
    """The cache key's tools entry: none for the stock release (every existing splat was
    trained with it, so their keys stay as they were); the binary's sha256 otherwise, so a
    switch to another build re-runs the splat."""
    if build["brush_build"] in STOCK_BRUSH.values():
        return {}
    return {"brush": (build["brush_sha256"] or "")[:16]}


# where tools/brush_build.sh installs the patched build (BRUSH_PREFIX moves it, as in the script)
DEFAULT_BRUSH_PREFIX = "~/Applications/brush-randbg"


def patched_brush_found() -> tuple[str, dict] | None:
    """A patched Brush build with a valid provenance record (brush_build.json naming this
    binary) at the build script's prefix, or None."""
    p = Path(os.environ.get("BRUSH_PREFIX") or DEFAULT_BRUSH_PREFIX).expanduser() / "app"
    b = p / "brush_app"
    if not b.is_file():
        return None
    try:
        rec = brush_build(str(b))
    except OSError:
        return None
    return (str(b), rec) if rec["brush_build"].startswith("patched") else None


def stock_brush_warning(build: dict) -> str | None:
    """The warning when `build` is the stock release while a patched build is on this machine
    (doctor and the splat log): the rgba variant then trains over black, with dark ghosts."""
    if build["brush_build"] not in STOCK_BRUSH.values():
        return None
    found = patched_brush_found()
    if found is None:
        return None
    path, rec = found
    return (
        f"the configured Brush is the {build['brush_build']}, but a patched build "
        f"({rec['brush_patch']}) is at {path}: "
        f'set [binaries] brush = "{path}" in the user config'
    )


def brush_binary(project: Project, override: str | None = None) -> str:
    path = override or project.config.get("binaries", {}).get("brush") or install_default("brush")
    if not path:
        raise RuntimeError(
            "no Brush binary: set [binaries] brush in the user config or pass --brush"
        )
    path = binary({"binaries": {"brush": path}}, "brush")
    if not Path(path).exists() and not shutil.which(path):
        raise RuntimeError(f"Brush binary not found: {path}")
    return path


def run(
    project: Project,
    variant: str,
    gpu: int,
    brush: str | None = None,
    params: SplatParams | None = None,
    force: bool = False,
) -> StageResult:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    p = params or params_for(project)
    b = brush_binary(project, brush)
    build = brush_build(b)
    if warn := stock_brush_warning(build):
        log.warning("splat[%s]: %s", variant, warn)

    def body() -> UnitOutput:
        res = memguard.Reservation(f"splat[{variant}]", project.root.name)
        memguard.wait_for_room(res, lambda: predicted_peak(project, p),
                               lambda: memguard_free(), NAME, variant)  # fmt: skip
        try:
            return _body(project, variant, p, gpu, b, build)
        finally:
            res.release()

    out = run_cached(project, cache_spec(project, variant, p, brush_key(build)), body, force=force)
    used = (out.summary or {}).get("resources") or {}
    if out.status == "done" and used.get("peak_rss_total_mib"):
        record_peak(project, variant, p, used["peak_rss_total_mib"] / 1024)
    return out


def memguard_free() -> float:
    """Free RAM for the guard (tests patch this)."""
    from turntable2mesh.core.resources import free_ram_gb

    return free_ram_gb()
