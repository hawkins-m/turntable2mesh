"""Frame-0 previews (DESIGN.md §4.4 step 5): each ring's anchor frames in the three-color overlay,
before anything is propagated.

With prompts: SAM 2 image-mode masks for the anchors (GPU worker), combined with the backdrop
mask, clicks and lassos drawn. Without prompts yet: the backdrop layer only, so the user sees
what BiRefNet removed and where to click. Output: 50_reports/previews/<ring>.jpg + sheet.jpg.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    run_cached,
    upstream_digest,
)
from turntable2mesh.gpu.runner import run_gpu_task
from turntable2mesh.ml import registry
from turntable2mesh.qa import cleanup, overlay
from turntable2mesh.stages import backdrop
from turntable2mesh.stages.group import Ring, load_grouping
from turntable2mesh.stages.mask import SAM2, frame_index, prompt_px

log = logging.getLogger(__name__)

NAME = "previews"
VERSION = 1


def out_dir(project: Project) -> Path:
    return project.reports_dir / "previews"


def anchors_for(ring: Ring, rp: P.RingPrompts | None) -> list[P.FramePrompt]:
    if rp is not None and rp.usable:
        return rp.anchors
    return [P.FramePrompt(frame=k) for k in P.default_anchor_frames(len(ring.frames), ring.mode)]


def tile(
    project: Project, ring: Ring, a: P.FramePrompt, fi: dict, obj_path: Path | None, tw: int = 800
) -> Image.Image:
    stem = ring.frames[a.frame]
    rgb = np.asarray(Image.open(project.root / fi[stem].ml).convert("RGB"))
    fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{stem}.png"), np.float32) / 255
    size = (rgb.shape[1], rgb.shape[0])
    px = prompt_px(a, size)
    final = None
    if obj_path is not None and obj_path.exists():
        obj = np.asarray(Image.open(obj_path), np.float32) / 255
        final = cleanup.combine(fg, obj)
    im = overlay.overlay(rgb, fg, final, px["pos"], px["neg"], lasso=px["lasso"], cut=px["cut"])
    im.thumbnail((tw, tw))
    state = (
        "no prompts yet: backdrop layer only"
        if final is None
        else (f"{len(a.pos)}+ {len(a.neg)}- {len(a.lasso)} lasso {len(a.cut)} cut")
    )
    return overlay.label(im, f"{ring.id} frame {a.frame} ({stem}): {state}", size=18)


def run(project: Project, gpu: int | None, force: bool = False) -> StageResult:
    g = load_grouping(project)
    rps = {r.id: P.load(project, r.id) for r in g.rings}
    spec = CacheSpec(
        stage=NAME,
        version=VERSION,
        params=overlay_params(),
        inputs={
            "backdrop": upstream_digest(project, backdrop.NAME),
            "grouping": g.digest,
            "prompts": digest({k: v.digest if v else None for k, v in rps.items()}),
        },
        tools={"sam2": registry.MODELS[SAM2].sha256},
    )

    def body() -> UnitOutput:
        fi = frame_index(project)
        out = out_dir(project)
        (out / "masks").mkdir(parents=True, exist_ok=True)
        items, objs = [], {}
        for r in g.rings:
            rp = rps[r.id]
            for a in anchors_for(r, rp):
                if rp is None or not rp.usable:
                    continue
                stem = r.frames[a.frame]
                img = project.root / fi[stem].ml
                o = out / "masks" / f"{r.id}_{a.frame:03d}.png"
                objs[(r.id, a.frame)] = o
                size = Image.open(img).size
                items.append(
                    {
                        "image": str(img),
                        "fg": str(backdrop.fg_dir(project) / f"{stem}.png"),
                        "prompt": prompt_px(a, size),
                        "out": str(o),
                    }
                )
        if items:
            if gpu is None:
                raise RuntimeError("previews with prompts need a GPU")
            weights = registry.weights_path(project.config, SAM2)
            registry.verify(weights, registry.MODELS[SAM2])
            run_gpu_task("sam2_frames", {"weights": str(weights), "items": items}, gpu=gpu)
        rows, paths = [], []
        for r in g.rings:
            tiles = [
                tile(project, r, a, fi, objs.get((r.id, a.frame)))
                for a in anchors_for(r, rps[r.id])
            ]
            w = sum(t.width for t in tiles)
            h = max(t.height for t in tiles)
            row = Image.new("RGB", (w, h), (20, 20, 20))
            x = 0
            for t in tiles:
                row.paste(t, (x, 0))
                x += t.width
            row.save(out / f"{r.id}.jpg", quality=88)
            paths.append(out / f"{r.id}.jpg")
            rows.append(row)
        overlay.sheet(rows, out / "sheet.jpg", cols=1)
        missing = [r.id for r in g.rings if rps[r.id] is None or not rps[r.id].usable]
        return UnitOutput(
            paths=paths + [out / "sheet.jpg"],
            summary={
                "rings": len(g.rings),
                "with_prompts": len(g.rings) - len(missing),
                "missing_prompts": missing,
            },
        )

    return run_cached(project, spec, body, force=force)


def overlay_params():
    from pydantic import BaseModel

    class PreviewParams(BaseModel):
        tile_width: int = 800

    return PreviewParams()
