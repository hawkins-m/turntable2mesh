"""`photocatch` export package (DESIGN.md §4.9): masked full-resolution photos for Apple Object
Capture (PhotoCatch), which treats pure-black pixels as masked and imports no poses.

60_exports/photocatch/ (the default; `--out DIR` also writes a copy there), or <out>/:
  images/<stem>.png (or .jpg)  the fullres export's photo (as shot, not undistorted) with the
                               background set to pure black (0, 0, 0) and every object pixel
                               raised to at least `black_floor` in each channel, so no part of
                               the object reads as masked; EXIF from the original (camera,
                               lens, focal length, exposure, capture time; no serial numbers)
  README.txt                   what the folder is and how to use it
  manifest.json                frames with sha256 of inputs and outputs, mask mode, flagged
                               frames listed separately, frames left out and why

Frames: every frame of the fullres export still in a ring of the current grouping. Clean plates
and charts (aids) and excluded frames (a culled frame is moved to [[excluded]] by `cull
--apply`) are left out, and listed. Flagged frames (flag list classes A and B) are kept and
listed separately, so the user can drop them in PhotoCatch.

Masks: the fullres export's masks/ (the configured `[params.export] mask_upsample`). The export
must exist with unchanged inputs and files, and its mask mode must be the configured one; an
older stage version with the same inputs is accepted with a warning (its nearest masks are the
same pixels).

Black safety: JPEG compression moves pixel values by a few levels, so the package also decodes
each written file and counts object pixels that came back pure black and background pixels that
did not. JPEG is written at 4:4:4 (no chroma subsampling) so colour doesn't bleed across the
mask edge. `fmt = "png"` (the default) is lossless relative to the fullres JPEG it starts from,
with an exact background; JPEG leaves a faint halo (1-20 levels) within one 8 x 8 block of the
mask edge.

The package's own manifest.json doubles as its cache record: with the same inputs and settings,
and every output file present and unchanged in size, a re-run is skipped. Nothing is written
into the project when the output folder is outside it.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

from turntable2mesh import __version__
from turntable2mesh.core import leftout
from turntable2mesh.core.hashing import atomic_write_json, atomic_write_text, digest, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import NeedsInput, StageResult, load_manifest
from turntable2mesh.exporters import fullres
from turntable2mesh.stages import flags as flags_stage
from turntable2mesh.stages.group import load_grouping
from turntable2mesh.stages.ingest import ExifInfo, load_frames

log = logging.getLogger(__name__)

NAME = "export"
PROFILE = "photocatch"
VERSION = 1


class PhotocatchParams(BaseModel):
    # PNG by default: PhotoCatch accepted the PNG packages with pure black as background
    # (tested on a Mac, 2026-11-20); JPEG stays a setting (a faint halo of 1-20 levels just
    # outside the mask)
    fmt: Literal["jpeg", "png"] = "png"
    quality: int = 95
    black_floor: int = 3  # object pixels: at least this in every channel; background: exactly 0


def params_for(project: Project, **overrides) -> PhotocatchParams:
    """[params.photocatch] on top of the defaults (the shared [params.export] holds fullres
    settings such as mask_upsample, which this package takes from the fullres export)."""
    return PhotocatchParams(**(project.params(PROFILE) | overrides))


def apply_mask(img: np.ndarray, keep: np.ndarray, floor: int) -> tuple[np.ndarray, int]:
    """Background to (0, 0, 0); object pixels raised to `floor` per channel. Returns the image
    and the number of object pixels that had any channel under the floor."""
    low = keep & (img.min(axis=2) < floor)
    out = np.where(keep[..., None], np.maximum(img, floor), 0).astype(np.uint8)
    return out, int(low.sum())


def _rational(x: float, limit: int = 10000):
    from PIL.TiffImagePlugin import IFDRational

    f = Fraction(x).limit_denominator(limit)
    return IFDRational(f.numerator, f.denominator)


def exif_bytes(e: ExifInfo) -> bytes:
    """EXIF for an output file from the original's tags as ingest read them. Camera, lens and
    focal length (and its 35 mm equivalent) are what Object Capture can use; exposure and time
    are kept for the record. Serial numbers are not written."""
    ex = Image.Exif()
    make, _, _ = e.camera.partition(" ")
    if e.camera:
        ex[0x010F] = make  # Make
        ex[0x0110] = e.camera  # Model
    ex[0x0112] = 1  # Orientation: the fullres photos are already upright
    ex[0x0131] = f"turntable2mesh {__version__}"  # Software
    ifd = ex.get_ifd(0x8769)
    if e.lens:
        ifd[0xA434] = e.lens  # LensModel
    if e.focal_mm:
        ifd[0x920A] = _rational(e.focal_mm)  # FocalLength
        if e.sensor_long_mm:
            ifd[0xA405] = int(round(e.focal_mm * 36.0 / e.sensor_long_mm))  # FocalLengthIn35mmFilm
    if e.fnumber:
        ifd[0x829D] = _rational(e.fnumber)
    if e.shutter_s:
        ifd[0x829A] = _rational(e.shutter_s, 100000)
    if e.iso:
        ifd[0x8827] = int(e.iso)
    if e.time_str:
        ifd[0x9003] = e.time_str[:19]  # DateTimeOriginal, "YYYY:MM:DD HH:MM:SS"
    return ex.tobytes()


def _frame(job: dict) -> dict:
    img = np.asarray(Image.open(job["src"]).convert("RGB"))
    keep = np.asarray(Image.open(job["mask"]).convert("L")) > 127
    if keep.shape != img.shape[:2]:
        raise ValueError(f"{job['stem']}: mask {keep.shape[::-1]} vs image {img.shape[1::-1]}")
    dst = Path(job["dst"])
    # JPEG can still round a pixel at the floor down to 0 (R2: 1 pixel in 6 of 213 frames at
    # floor 3, none at 4): re-encode that frame with the floor one level higher, up to 3 times
    for floor in range(job["floor"], job["floor"] + 4):
        out, raised = apply_mask(img, keep, floor)
        im = Image.fromarray(out)
        if job["fmt"] == "png":
            im.save(dst, exif=job["exif"])
        else:
            im.save(dst, quality=job["quality"], subsampling=0, exif=job["exif"])
        back = np.asarray(Image.open(dst).convert("RGB"))
        black = back.max(axis=2) == 0
        if not (black & keep).any():
            break
    return {
        "stem": job["stem"],
        "object_px": int(keep.sum()),
        "floor": floor,
        "raised_px": raised,
        "decoded_object_black_px": int((black & keep).sum()),
        "decoded_background_not_black_px": int((~black & ~keep).sum()),
        "sha256": {
            "image": sha256_file(Path(job["src"])),
            "mask": sha256_file(Path(job["mask"])),
            "output": sha256_file(dst),
        },
    }


def fullres_state(project: Project) -> tuple[str, list[str]]:
    """The fullres export's mask mode, or NeedsInput when it can't be used; plus warnings."""
    from turntable2mesh.core.stage import changed_inputs, outputs_unchanged

    p = fullres.params_for(project)
    spec = fullres.cache_spec(project, p)
    m = load_manifest(project, fullres.NAME, fullres.PROFILE)
    if m is None:
        raise NeedsInput("no fullres export yet: run `turntable2mesh fullres`")
    # changed_inputs, not !=: an input digest from before 2026-11-20 (old formula) or an earlier
    # fingerprint of the same data still means the same input, as for the cache and status
    if changed_inputs(m, spec) or not outputs_unchanged(project, m):
        raise NeedsInput("the fullres export is out of date: re-run `turntable2mesh fullres`")
    made = m.params.get("mask_upsample", "nearest")  # before guided edges every export was nearest
    if made != p.mask_upsample:
        raise NeedsInput(
            f"the fullres masks are '{made}' but mask_upsample is "
            f"'{p.mask_upsample}': re-run `turntable2mesh fullres`"
        )
    warn = []
    if m.key != spec.key:
        warn.append(
            f"fullres export from stage version {m.stage_version} (now {spec.version}); "
            "same inputs and files, same mask mode"
        )
    return made, warn


NO_FLAG_LIST = (
    "  Flag list not made: run `turntable2mesh flags` (`run` makes it before the packages), then\n"
    "  export again (only this README changes).\n"
)


def flagged(project: Project) -> list[dict] | None:
    """The flag list's class A and B frames, or None when there is no flag list (an empty list
    means the flag list exists and has none)."""
    fl = flags_stage.load(project)
    if fl is None:
        return None
    out = []
    for r in fl["frames"]:
        if r.get("flag_masks") or r.get("flag_rgba"):
            cls = "".join(k for k in ("A", "B") if k in r)
            out.append(
                {
                    "stem": r["stem"],
                    "ring": r["ring"],
                    "class": cls,
                    "reason": flags_stage._reason(r),
                }
            )
    return out


README = """Masked photos for PhotoCatch (Apple Object Capture)
{line}

Project: {project}   Frames: {n}   Format: {fmt}   Made by turntable2mesh {version} on {date}

What this is
  The project's full-resolution photos, as shot (not undistorted), with everything outside the
  object mask set to pure black (0, 0, 0). Object Capture treats pure black as masked. Every
  object pixel is at least {floor} in each channel, so dark parts of the object are not read as
  background (a frame whose JPEG still rounded a pixel to black is written with a floor one level
  higher; manifest.json lists those frames). Mask mode: {mode}.

  Each photo keeps its camera, lens and focal-length EXIF. No camera poses are included: Object
  Capture works them out itself.

How to use it
  Copy the images/ folder to the Mac and choose it as the input folder in PhotoCatch.

Frames to look at
{flagged}
Left out
  Clean plates, charts and excluded (culled) frames are not in images/; manifest.json lists them
  with their reasons, and every frame's sha256 (input photo, mask, output).
"""


def flagged_text(fl: list[dict] | None) -> str:
    """The README's "Frames to look at" section: the frames, "none" only when a flag list says
    so, and "flag list not made" when there is none."""
    if fl is None:
        return NO_FLAG_LIST
    if not fl:
        return "  None: the flag list has no class A or B frame here.\n"
    return "  Flagged by the mask checks (kept; consider leaving them out):\n" + "".join(
        f"  {f['stem']} ({f['ring']}, class {f['class']}): {f['reason']}\n" for f in fl
    )


def images_current(out: Path, key_of_flagged, files_ok) -> dict | None:
    """The package's manifest when everything but its flag list is current: its key, recomputed
    with the flag list it recorded, matches, and its files are intact. Then only the README and
    the manifest need rewriting (`key_of_flagged(fl)` is the package key for flag list `fl`)."""
    mf = out / "manifest.json"
    if not mf.exists():
        return None
    try:
        m = json.loads(mf.read_text())
    except ValueError:
        return None
    if m.get("key") != key_of_flagged(m.get("flagged", [])) or not files_ok(out, m):
        return None
    return m


def update_flag_list(out: Path, m: dict, key: str, fl: list[dict] | None, write_readme) -> dict:
    """Rewrite the README and the manifest for a new flag list, the images untouched; re-zip
    when a zip of the package exists (the README is inside it)."""
    m = {**m, "key": key, "flagged": fl, "summary": {**m["summary"], "flagged": len(fl or [])},
         "readme_updated": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    atomic_write_json(out / "manifest.json", m)
    write_readme(m)
    z = out.with_suffix(".zip")
    if z.exists():
        zip_folder(out)
        log.info("re-zipped %s (its README changed)", z)
    return m


def _files_ok(out: Path, m: dict) -> bool:
    return all((out / f["output"]).exists() and (out / f["output"]).stat().st_size == f["size"]
               for f in m.get("frames", []))  # fmt: skip


def _key(project: Project, p: PhotocatchParams, mode: str, stems: list[str], extra: dict) -> str:
    fm = load_manifest(project, fullres.NAME, fullres.PROFILE)
    return digest(
        {
            "version": VERSION,
            "params": p.model_dump(mode="json"),
            "mask_mode": mode,
            "fullres": fm.output_digest if fm else None,
            "frames": stems,
            **extra,
        }
    )


def _cached(out: Path, key: str) -> dict | None:
    mf = out / "manifest.json"
    if not mf.exists():
        return None
    try:
        m = json.loads(mf.read_text())
    except ValueError:
        return None
    if m.get("key") != key:
        return None
    for f in m.get("frames", []):
        o = out / f["output"]
        if not o.exists() or o.stat().st_size != f["size"]:
            return None
    return m


def plan(project: Project, p: PhotocatchParams) -> dict[str, Any]:
    """What a package would hold: frames, frames left out, flagged frames, and its cache key."""
    mode, warnings = fullres_state(project)
    src = fullres.export_dir(project)
    g = load_grouping(project)
    ring_of = {s: r.id for r in g.rings for s in r.frames}
    aids = {s: a.kind for a in g.aids for s in a.frames}
    have = sorted(f.stem for f in (src / "images").glob("*.jpg"))
    stems = [s for s in have if s in ring_of and s not in g.excluded and s not in aids]
    left_out = {
        s: ("aid: " + aids[s])
        if s in aids
        else ("excluded: " + g.excluded[s])
        if s in g.excluded
        else "not in a ring"
        for s in have
        if s not in stems
    }
    in_rings = {s for r in g.rings for s in r.frames}
    # frames the colmap export left out (pose disagrees with the solve): named, with the reason
    left_out |= {s: why for s, why in leftout.pose_left_out(project).items()
                 if s in in_rings and s not in set(have)}  # fmt: skip
    not_exported = sorted(s for s in in_rings if s not in set(have) and s not in left_out)
    every = flagged(project)
    fl = None if every is None else [f for f in every if f["stem"] in set(stems)]

    def key_of(f: list[dict] | None) -> str:
        return _key(project, p, mode, stems, {"flagged": f, "left_out": left_out})

    return {"mode": mode, "warnings": warnings, "src": src, "ring_of": ring_of,
            "stems": stems, "left_out": left_out, "not_exported": not_exported, "fl": fl,
            "key": key_of(fl), "key_of": key_of}  # fmt: skip


def export_dir(project: Project) -> Path:
    """The package's place in the project: 60_exports/photocatch/ (like colmap/)."""
    return project.exports_dir / PROFILE


def run_project(project: Project, params: PhotocatchParams | None = None, force: bool = False,
                workers: int | None = None) -> StageResult:  # fmt: skip
    """The package at 60_exports/photocatch/, as a stage unit (`export[photocatch]`, a manifest
    in manifests/, skipped when its inputs are unchanged). Its manifest.json is a provenance
    report, left out of the data fingerprint (core/stage.py REPORT_FILES)."""
    from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached, upstream_digest

    p = params or params_for(project)
    pl = plan(project, p)
    # "fullres" links the unit to the fullres export in status (stale when it is); "package"
    # covers the rest: frames, flagged and left-out frames, mask mode
    inputs = {"fullres": upstream_digest(project, fullres.NAME, fullres.PROFILE),
              "package": pl["key"]}  # fmt: skip
    spec = CacheSpec(stage=NAME, unit=PROFILE, version=VERSION, params=p, inputs=inputs,
                     tools={})  # fmt: skip

    def body() -> UnitOutput:
        out = export_dir(project)
        res = run(project, out, p, force=force, workers=workers)
        return UnitOutput(paths=[out], summary=res.summary, warnings=res.warnings)

    return run_cached(project, spec, body, force=force)


def copy_to(project: Project, dest: Path) -> Path:
    """A copy of 60_exports/photocatch/ in `dest` (replaced), for the Mac."""
    src = export_dir(project)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return dest


def run(
    project: Project,
    out: Path,
    params: PhotocatchParams | None = None,
    force: bool = False,
    workers: int | None = None,
) -> StageResult:
    p = params or params_for(project)
    pl = plan(project, p)
    mode, warnings, src, ring_of = pl["mode"], pl["warnings"], pl["src"], pl["ring_of"]
    stems, left_out, not_exported, fl, key = (pl["stems"], pl["left_out"], pl["not_exported"],
                                              pl["fl"], pl["key"])  # fmt: skip
    if not force and (m := _cached(out, key)) is not None:
        log.info("export photocatch: up to date, skipped (%s)", out)
        return StageResult(
            stage=NAME,
            unit=PROFILE,
            status="cached",
            key=key,
            output_digest=m["output_digest"],
            warnings=m.get("warnings", []),
            summary=m["summary"],
        )
    if not force and (m := images_current(out, pl["key_of"], _files_ok)) is not None:
        m = update_flag_list(out, m, key, fl, lambda m: _write_readme(project, out, p, m))
        log.info("export photocatch: flag list changed; README and manifest rewritten (%s)", out)
        return StageResult(stage=NAME, unit=PROFILE, status="done", key=key,
                           output_digest=m["output_digest"], warnings=m.get("warnings", []),
                           summary={**m["summary"], "readme_only": True})  # fmt: skip
    if not stems:
        raise NeedsInput("no frames to export")
    t0 = time.monotonic()
    ext = "png" if p.fmt == "png" else "jpg"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    fi = {f.stem: f for f in load_frames(project).frames}
    jobs = [
        {
            "stem": s,
            "src": str(src / "images" / f"{s}.jpg"),
            "mask": str(src / "masks" / f"{s}.jpg.png"),
            "dst": str(out / "images" / f"{s}.{ext}"),
            "fmt": p.fmt,
            "quality": p.quality,
            "floor": p.black_floor,
            "exif": exif_bytes(fi[s].exif),
        }
        for s in stems
    ]
    if workers == 0:
        res = [_frame(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers or 6) as ex:
            res = list(ex.map(_frame, jobs))
    frames = []
    for j, r in zip(jobs, res, strict=True):
        o = Path(j["dst"])
        frames.append(
            {
                "stem": r["stem"],
                "ring": ring_of[r["stem"]],
                "output": o.relative_to(out).as_posix(),
                "size": o.stat().st_size,
                **{k: v for k, v in r.items() if k != "stem"},
            }
        )
    summary = {
        "frames": len(frames),
        "format": p.fmt,
        "mask_mode": mode,
        "flagged": len(fl or []),
        "left_out": len(left_out),
        "raised_px": sum(f["raised_px"] for f in frames),
        "object_px": sum(f["object_px"] for f in frames),
        "frames_raised": sum(1 for f in frames if f["raised_px"]),
        "frames_higher_floor": {
            f["stem"]: f["floor"] for f in frames if f["floor"] > p.black_floor
        },
        "decoded_object_black_px": sum(f["decoded_object_black_px"] for f in frames),
        "decoded_background_not_black_px": sum(
            f["decoded_background_not_black_px"] for f in frames
        ),
        "wall_clock_s": round(time.monotonic() - t0, 1),
    }
    if summary["decoded_object_black_px"]:
        warnings.append(
            f"{summary['decoded_object_black_px']} object pixels decode as pure black "
            "(PhotoCatch would mask them); try --format png"
        )
    output_digest = digest({f["output"]: f["sha256"]["output"] for f in frames})
    manifest: dict[str, Any] = {
        "profile": PROFILE,
        "version": VERSION,
        "key": key,
        "project": project.name,
        "software": f"turntable2mesh {__version__}",
        "exported": datetime.now().isoformat(timespec="seconds"),
        "source": "fullres export: images/ (as shot) and masks/",
        "mask_mode": mode,
        "params": p.model_dump(mode="json"),
        "background": [0, 0, 0],
        "summary": summary,
        "warnings": warnings,
        "output_digest": output_digest,
        "frames": frames,
        "flagged": fl,
        "left_out": left_out,
        "in_rings_not_in_fullres": not_exported,
    }
    atomic_write_json(out / "manifest.json", manifest)
    _write_readme(project, out, p, manifest)
    log.info("export photocatch: %d frames -> %s", len(frames), out)
    return StageResult(
        stage=NAME,
        unit=PROFILE,
        status="done",
        key=key,
        output_digest=output_digest,
        warnings=warnings,
        summary=summary,
        duration_s=round(time.monotonic() - t0, 1),
    )


def _write_readme(project: Project, out: Path, p: PhotocatchParams, m: dict) -> None:
    atomic_write_text(
        out / "README.txt",
        README.format(
            line="=" * 51,
            project=project.name,
            n=len(m["frames"]),
            fmt=m["params"]["fmt"].upper(),
            version=__version__,
            date=m["exported"][:10],
            floor=m["params"]["black_floor"],
            mode=m["mask_mode"],
            flagged=flagged_text(m["flagged"]),
        ),
    )


def zip_folder(out: Path) -> Path:
    """<out>.zip next to the folder, stored (photos don't compress), paths under the folder name."""
    import zipfile

    z = out.with_suffix(".zip")
    tmp = z.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(out.parent).as_posix())
    tmp.replace(z)
    return z
