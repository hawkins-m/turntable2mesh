"""`realityscan` export package (DESIGN.md §4.9): the full-resolution photos with masks named for
RealityScan, plus our camera poses as a COLMAP scene of the same photos. Never a default target.

**Built to Epic's documentation, unverified until someone tests it in RealityScan on Windows**
(meshing there needs an NVIDIA GPU). What it follows, checked 2026-11-21:

- Mask naming, RealityScan help "Image Layers" (rshelp.capturingreality.com/en-US/tools/
  imglayers.htm): an individual file's layer is named from "the original file name (including the
  file format extension)", example "DSC_0001.jpg.mask.png". "Mask Images" (…/tools/mask.htm):
  "Mask images must follow the same naming principles as image layers during import" and "In a
  mask, white areas will be used in processing, while black areas are excluded"; grey values are
  "not recommended", so the masks here are strictly 0 / 255.
- COLMAP import: the alignment-commands page lists `importColmap filePath [params.xml]`, "the
  path to the COLMAP file (any of the three text files)"; the RealityScan 2.1.1 notes say
  loadColmap replaces importColmap and that FULL_OPENCV is now read. Masks: "The mask import with
  COLMAP is not implemented in RS" and "it is possible to import the masks after the COLMAP import
  as an image layer" (Epic staff, Unreal Engine forum thread "Error while opening Colmap Text
  Format", May 2026). Forum users also report trouble with trailing spaces and empty lines at the
  end of the text files, so the files here have neither.

60_exports/realityscan/ (one copy of the photos serves both packages, as a standard COLMAP
project folder):
  images/<stem>.jpg            Package A: the fullres export's photos, original resolution, as
                               shot (distorted: RealityScan calibrates itself), with camera,
                               lens and focal-length EXIF written in without re-encoding
  images/<stem>.jpg.mask.png   the mask, named for RealityScan (white = object, black = ignored)
  sparse/0/cameras.txt, images.txt, points3D.txt
                               Package B: our solve at full resolution (the fullres export's
                               OPENCV camera, k1 only), limited to the photos in images/
  README.txt                   step-by-step import for both, in plain words
  manifest.json                frames with sha256 of inputs and outputs; left out of the data
                               fingerprint like the other exports' manifests
"""

from __future__ import annotations

import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel

from turntable2mesh import __version__
from turntable2mesh.core.hashing import atomic_write_json, atomic_write_text, digest, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import NeedsInput, StageResult, load_manifest
from turntable2mesh.exporters import fullres, photocatch
from turntable2mesh.stages.ingest import load_frames

log = logging.getLogger(__name__)

NAME = "export"
PROFILE = "realityscan"
VERSION = 1
MASK_SUFFIX = ".mask.png"  # after the photo's full file name: DSC_0001.jpg.mask.png


class RealityscanParams(BaseModel):
    """No settings yet: the masks come from the fullres export ([params.export] mask_upsample)."""


def params_for(project: Project, **overrides) -> RealityscanParams:
    return RealityscanParams(**(project.params(PROFILE) | overrides))


def export_dir(project: Project) -> Path:
    return project.exports_dir / PROFILE


def mask_name(photo: str) -> str:
    """RealityScan's name for a photo's mask layer: the photo's full name + ".mask.png"."""
    return photo + MASK_SUFFIX


# --- JPEG with EXIF, not re-encoded -----------------------------------------------------------


def with_exif(jpeg: bytes, exif: bytes) -> bytes:
    """The JPEG with an APP1 EXIF segment after its JFIF header (any EXIF already there goes);
    the image data is untouched."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    if not exif.startswith(b"Exif\x00\x00"):
        exif = b"Exif\x00\x00" + exif
    if len(exif) + 2 > 0xFFFF:
        raise ValueError("EXIF too large for one APP1 segment")
    i, keep = 2, []
    while i + 4 <= len(jpeg) and jpeg[i] == 0xFF and 0xE0 <= jpeg[i + 1] <= 0xEF:
        n = int.from_bytes(jpeg[i + 2 : i + 4], "big")
        seg = jpeg[i : i + 2 + n]
        if not (jpeg[i + 1] == 0xE1 and seg[4:10] == b"Exif\x00\x00"):
            keep.append(seg)
        i += 2 + n
    app1 = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
    head = keep[:1] if keep and keep[0][1] == 0xE0 else []  # JFIF APP0 stays first
    rest = keep[len(head) :]
    return b"\xff\xd8" + b"".join(head) + app1 + b"".join(rest) + jpeg[i:]


def _frame(job: dict) -> dict:
    src, dst = Path(job["src"]), Path(job["dst"])
    data = src.read_bytes()
    dst.write_bytes(with_exif(data, job["exif"]))
    m = np.asarray(Image.open(job["mask"]).convert("L")) > 127
    with Image.open(src) as im:
        if m.shape != (im.height, im.width):
            raise ValueError(f"{job['stem']}: mask {m.shape[::-1]} vs photo {im.size}")
    mdst = Path(job["mask_dst"])
    Image.fromarray((m * 255).astype(np.uint8), "L").save(mdst)
    return {
        "stem": job["stem"],
        "object_px": int(m.sum()),
        "sha256": {
            "image": sha256_file(src),
            "mask": sha256_file(Path(job["mask"])),
            "output": sha256_file(dst),
            "output_mask": sha256_file(mdst),
        },
    }


# --- COLMAP text model, limited to the package's photos ---------------------------------------


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines()


def write_model(src: Path, out: Path, names: set[str]) -> dict[str, int]:
    """cameras / images / points3D .txt from `src` (a COLMAP text model) with only the images
    named in `names`; their tracks and 2D point links follow, points left with fewer than two
    observations go. No trailing spaces, no empty lines at the end of a file."""
    out.mkdir(parents=True, exist_ok=True)
    cams = [ln.rstrip() for ln in _lines(src / "cameras.txt")]
    data = [ln for ln in _lines(src / "images.txt") if not ln.startswith("#")]
    keep_ids, images = set(), []
    for i in range(0, len(data) - 1, 2):
        head, pts = data[i].split(), data[i + 1]
        if head[9] in names:
            keep_ids.add(int(head[0]))
            images.append((head, pts))
    found = {h[9] for h, _ in images}
    if found != names:
        raise NeedsInput("the fullres model lacks photos the package holds: "
                         + ", ".join(sorted(names - found)[:8]))  # fmt: skip
    points, kept_points = [], set()
    for ln in _lines(src / "points3D.txt"):
        if ln.startswith("#") or not ln.strip():
            continue
        a = ln.split()
        tr = [(a[k], a[k + 1]) for k in range(8, len(a), 2) if int(a[k]) in keep_ids]
        if len(tr) >= 2:
            kept_points.add(a[0])
            points.append(" ".join(a[:8] + [x for t in tr for x in t]))
    img_lines = []
    for head, pts in images:
        p = pts.split()
        for k in range(2, len(p), 3):
            if p[k] != "-1" and p[k] not in kept_points:
                p[k] = "-1"
        img_lines += [" ".join(head), " ".join(p)]
    comment = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(images)}",
    ]
    pcomment = ["# 3D point list with one line of data per point:",
                "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
                f"# Number of points: {len(points)}"]  # fmt: skip
    for name, lines in (("cameras.txt", cams), ("images.txt", comment + img_lines),
                        ("points3D.txt", pcomment + points)):  # fmt: skip
        while lines and not lines[-1].strip():
            lines.pop()
        atomic_write_text(out / name, "\n".join(ln.rstrip() for ln in lines) + "\n")
    return {"images": len(images), "points": len(points)}


def camera_model(sparse: Path) -> str:
    for ln in _lines(sparse / "cameras.txt"):
        if ln and not ln.startswith("#"):
            return ln.split()[1]
    return "?"


README = """RealityScan package (unverified)
{line}

Project: {project}   Photos: {n}   Made by turntable2mesh {version} on {date}

Not tested in RealityScan yet. It follows Epic's RealityScan help (mask naming, COLMAP import)
as of 2026-11-21; please report what works and what doesn't. RealityScan runs on Windows, and
making the mesh needs an NVIDIA graphics card.

What is in this folder
  images/      {n} photos at full resolution, as shot (not undistorted), with the camera, lens and
               focal length in their EXIF, so RealityScan can work out the lens itself.
               Next to each photo is its mask: DSC00250.jpg has DSC00250.jpg.mask.png.
               White = the object, black = ignored (turntable and background).
  sparse/0/    Our own camera positions for the same photos, as a COLMAP scene (text files).
               Camera: {model}, {w} x {h}.

Copy the whole folder to the Windows PC first.

Package A: photos and masks (RealityScan finds the camera positions itself)
  This is the way masks load reliably.
  1. Start a new project in RealityScan.
  2. Add the images/ folder (Workflow tab, Folder). The masks attach to their photos by name,
     so you should see {n} photos, not {n2} images.
  3. Check one photo: select it; under Image layers it should list a Mask. To see it, open the
     photo in the 2D view and set the Input Layer to Mask.
  4. Make sure the mask layer is used for alignment, meshing and texturing (the mask layer's
     settings say where it is used).
  5. Align Images, then Calculate Model (mesh), then Texture.

Package B: our camera positions (keeps our tight alignment: {reg} photos, {err} px)
  RealityScan does not load masks through a COLMAP import (Epic staff, May 2026), so the masks
  are added afterwards. Try in this order:
  1. Start a new project. Import the COLMAP scene: choose sparse/0/cameras.txt (any of the three
     text files works). If RealityScan asks for the photos, point it to images/.
     Command line: RealityScan.exe -importColmap "<this folder>\\sparse\\0\\cameras.txt"
     (version 2.1.1 and later call it -loadColmap).
  2. Check: one component with all {n} cameras. Do not run Align Images again: that replaces our
     camera positions with RealityScan's own.
  3. Add the masks: add the *.jpg.mask.png files from images/ as images. Because of their names
     they should attach to their photos as mask layers (check step 3 of Package A).
  4. If they come in as separate photos instead, remove them, start over with Package A's
     step 2 (folder with photos and masks), and then import the COLMAP scene into that project.
  5. Calculate Model (mesh), then Texture.

If the COLMAP import fails, use Package A: the camera positions will be RealityScan's own.

Frames to look at
{flagged}
Left out
  Clean plates, charts and excluded (culled) frames; manifest.json lists them with their reasons,
  and every frame's sha256 (input photo, mask, output).
"""


def plan(project: Project, p: RealityscanParams) -> dict[str, Any]:
    pl = photocatch.plan(project, photocatch.params_for(project))  # same frames as PhotoCatch
    sparse = fullres.export_dir(project) / "sparse" / "0"
    if not (sparse / "images.txt").is_file():
        raise NeedsInput("the fullres export has no text model: re-run `turntable2mesh fullres`")
    fm = load_manifest(project, fullres.NAME, fullres.PROFILE)

    def key_of(fl: list[dict] | None) -> str:
        return digest({"version": VERSION, "params": p.model_dump(mode="json"), "mode": pl["mode"],
                       "fullres": fm.output_digest if fm else None, "frames": pl["stems"],
                       "flagged": fl, "left_out": pl["left_out"]})  # fmt: skip

    return {**pl, "sparse": sparse, "key": key_of(pl["fl"]), "key_of": key_of}


def run_project(project: Project, params: RealityscanParams | None = None, force: bool = False,
                workers: int | None = None) -> StageResult:  # fmt: skip
    """The package at 60_exports/realityscan/ as a stage unit (`export[realityscan]`)."""
    from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached, upstream_digest

    p = params or params_for(project)
    pl = plan(project, p)
    inputs = {"fullres": upstream_digest(project, fullres.NAME, fullres.PROFILE),
              "package": pl["key"]}  # fmt: skip
    spec = CacheSpec(stage=NAME, unit=PROFILE, version=VERSION, params=p, inputs=inputs,
                     tools={})  # fmt: skip

    def body() -> UnitOutput:
        out = export_dir(project)
        res = run(project, out, p, workers=workers, force=force)
        return UnitOutput(paths=[out], summary=res.summary, warnings=res.warnings)

    return run_cached(project, spec, body, force=force)


def _solve_figures(project: Project) -> tuple[str, str]:
    try:
        import json

        g = json.loads((project.reports_dir / "gate.json").read_text())
        reg, err = g.get("registered"), g.get("mean_reproj_px")
        return (str(reg) if reg is not None else "all", f"{float(err):.3f}" if err else "?")
    except (OSError, ValueError, TypeError):
        return ("all", "?")


def _files_ok(out: Path, m: dict) -> bool:
    return all((out / f["output"]).is_file() and (out / f["output"]).stat().st_size == f["size"]
               and (out / f["mask"]).is_file() for f in m.get("frames", []))  # fmt: skip


def run(project: Project, out: Path, params: RealityscanParams | None = None,
        workers: int | None = None, force: bool = True) -> StageResult:  # fmt: skip
    """The package in `out`. With force=False, a package whose flag list alone changed gets a
    new README and manifest, its photos untouched."""
    p = params or params_for(project)
    pl = plan(project, p)
    stems, fl, left_out, src = pl["stems"], pl["fl"], pl["left_out"], pl["src"]
    if not force and (m := photocatch.images_current(out, pl["key_of"], _files_ok)) is not None:
        if m["key"] != pl["key"]:
            m = photocatch.update_flag_list(out, m, pl["key"], fl,
                                            lambda m: _write_readme(project, out, m))  # fmt: skip
            log.info("export realityscan: flag list changed; README and manifest rewritten (%s)",
                     out)  # fmt: skip
        return StageResult(stage=NAME, unit=PROFILE, status="done", key=pl["key"],
                           output_digest=m["output_digest"], warnings=m.get("warnings", []),
                           summary={**m["summary"], "readme_only": True})  # fmt: skip
    if not stems:
        raise NeedsInput("no frames to export")
    t0 = time.monotonic()
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    fi = {f.stem: f for f in load_frames(project).frames}
    jobs = [
        {
            "stem": s,
            "src": str(src / "images" / f"{s}.jpg"),
            "mask": str(src / "masks" / f"{s}.jpg.png"),
            "dst": str(out / "images" / f"{s}.jpg"),
            "mask_dst": str(out / "images" / mask_name(f"{s}.jpg")),
            "exif": photocatch.exif_bytes(fi[s].exif),
        }
        for s in stems
    ]
    if workers == 0:
        res = [_frame(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers or 6) as ex:
            res = list(ex.map(_frame, jobs))
    model = write_model(pl["sparse"], out / "sparse" / "0", {f"{s}.jpg" for s in stems})
    frames = []
    for j, r in zip(jobs, res, strict=True):
        frames.append({"stem": r["stem"], "ring": pl["ring_of"][r["stem"]],
                       "output": Path(j["dst"]).relative_to(out).as_posix(),
                       "mask": Path(j["mask_dst"]).relative_to(out).as_posix(),
                       "size": Path(j["dst"]).stat().st_size,
                       **{k: v for k, v in r.items() if k != "stem"}})  # fmt: skip
    cam = camera_model(out / "sparse" / "0")
    summary = {"frames": len(frames), "mask_mode": pl["mode"], "camera_model": cam,
               "model_images": model["images"], "model_points": model["points"],
               "flagged": len(fl or []), "left_out": len(left_out),
               "wall_clock_s": round(time.monotonic() - t0, 1)}  # fmt: skip
    files = {f["output"]: f["sha256"]["output"] for f in frames}
    files |= {f["mask"]: f["sha256"]["output_mask"] for f in frames}
    files |= {f"sparse/0/{n}": sha256_file(out / "sparse" / "0" / n)
              for n in ("cameras.txt", "images.txt", "points3D.txt")}  # fmt: skip
    output_digest = digest(files)
    warnings = list(pl["warnings"])
    manifest = {
        "profile": PROFILE, "version": VERSION, "key": pl["key"], "project": project.name,
        "software": f"turntable2mesh {__version__}",
        "exported": datetime.now().isoformat(timespec="seconds"),
        "verified": False,
        "note": "built to Epic's RealityScan docs (mask naming <photo>.jpg.mask.png, importColmap "
                "of the text model); unverified until tested in RealityScan on Windows",
        "source": "fullres export: images/ (as shot), masks/, sparse/0/ (text model)",
        "mask_mode": pl["mode"], "params": p.model_dump(mode="json"), "summary": summary,
        "warnings": warnings, "output_digest": output_digest, "files": files, "frames": frames,
        "flagged": fl, "left_out": left_out,
        "in_rings_not_in_fullres": pl["not_exported"],
    }  # fmt: skip
    atomic_write_json(out / "manifest.json", manifest)
    _write_readme(project, out, manifest)
    log.info(
        "export realityscan: %d photos with masks and the COLMAP scene -> %s", len(frames), out
    )
    return StageResult(stage=NAME, unit=PROFILE, status="done", key=pl["key"],
                       output_digest=output_digest, warnings=warnings, summary=summary,
                       duration_s=round(time.monotonic() - t0, 1))  # fmt: skip


def _write_readme(project: Project, out: Path, m: dict) -> None:
    with Image.open(out / m["frames"][0]["output"]) as im:
        w, h = im.size
    reg, err = _solve_figures(project)
    n = len(m["frames"])
    atomic_write_text(out / "README.txt", README.format(
        line="=" * 31, project=project.name, n=n, n2=2 * n, version=__version__,
        date=m["exported"][:10], model=m["summary"]["camera_model"], w=w, h=h, reg=reg, err=err,
        flagged=photocatch.flagged_text(m["flagged"])))  # fmt: skip


zip_folder = photocatch.zip_folder
