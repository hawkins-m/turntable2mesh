"""Backdrop pass (DESIGN.md §4.4 step 1): BiRefNet foreground alpha (object + turntable) for every
ingested frame, on the GPU in a worker process.

Per frame and independent of the grouping, so it can run before the grouping is confirmed and
survives regrouping. Output: 20_masks/fg/<stem>.png (8-bit alpha, at the ML proxy size).
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageError,
    StageResult,
    UnitOutput,
    extended_from,
    extends_for,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.gpu.runner import run_gpu_task
from turntable2mesh.ml import registry
from turntable2mesh.ml.versions import ml_versions
from turntable2mesh.stages.ingest import load_frames

log = logging.getLogger(__name__)

NAME = "backdrop"
VERSION = 1
MODEL = "birefnet-general"
# a mask keeping less than this share of the frame counts as empty: object and turntable
# together fill 10 to 40 % of a turntable photo
EMPTY_SHARE = 0.01


class BackdropParams(BaseModel):
    model: str = MODEL
    size: int = 1024
    # float16: 0.2 s/frame vs 0.8 in float32 on an R9700, masks practically identical
    # (measured: 9 of 1.7 M pixels differ at 0.5); a non-finite output is redone in float32
    dtype: Literal["float32", "bfloat16", "float16"] = "float16"


def fg_dir(project: Project):
    return project.masks_dir / "fg"


def empty_masks(project: Project) -> tuple[int, int]:
    """(empty, total): backdrop masks keeping under EMPTY_SHARE of their frame."""
    import numpy as np
    from PIL import Image

    paths = sorted(fg_dir(project).glob("*.png"))

    def empty(p) -> bool:
        with Image.open(p) as im:
            return bool((np.asarray(im) > 127).mean() < EMPTY_SHARE)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(empty, paths))
    return n, len(paths)


def check_masks(project: Project) -> None:
    """Stop when most backdrop masks are empty: every later step would treat each photo as
    all backdrop. Raises StageError with one short line."""
    n, total = empty_masks(project)
    if total and n * 2 > total:
        log.error("backdrop: %d of %d masks keep under %.0f %% of the frame",
                  n, total, EMPTY_SHARE * 100)  # fmt: skip
        raise StageError(f"Backdrop masks empty on {n} of {total} photos.")
    if n:
        log.warning("backdrop: %d of %d masks empty", n, total)


def params_for(project: Project, **overrides) -> BackdropParams:
    return BackdropParams(**(project.params(NAME) | overrides))


def cache_spec(project: Project, params: BackdropParams) -> CacheSpec:
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        inputs={"ingest": upstream_digest(project, "ingest")},
        tools={"weights": registry.MODELS[params.model].sha256},
    )


def run(
    project: Project, gpu: int, params: BackdropParams | None = None, force: bool = False
) -> StageResult:
    params = params or params_for(project)
    spec = cache_spec(project, params)
    prev = load_manifest(project, NAME)
    # photos added (ingest extended its last run): only the new frames, every earlier mask kept
    ext = extends_for(project, prev) if not force and extended_from(project, spec, prev) else None

    def body() -> UnitOutput:
        weights = registry.weights_path(project.config, params.model)
        registry.verify(weights, registry.MODELS[params.model])
        frames = load_frames(project).frames
        out = fg_dir(project)
        out.mkdir(parents=True, exist_ok=True)
        done = set(ext.prev.outputs) if ext is not None else set()
        items = [[str(project.root / f.ml), str(out / f"{f.stem}.png")] for f in frames
                 if project.rel(out / f"{f.stem}.png") not in done]  # fmt: skip
        keep = {f"{f.stem}.png" for f in frames}
        for p in out.glob("*.png"):
            if p.name not in keep:
                p.unlink()
        if ext is not None:
            log.info("backdrop: %d added frames (%d kept as they are)", len(items), len(done))
        if not items:
            return UnitOutput(paths=[out], extends=ext, summary={"frames": 0, "gpu": gpu})
        res = run_gpu_task(
            "birefnet",
            {"weights": str(weights), "items": items, "dtype": params.dtype, "size": params.size},
            gpu=gpu,
        )
        log.info(
            "backdrop: %d frames on %s, %.2f s/frame, peak %.1f GiB",
            res["frames"],
            res["device"],
            res["s_per_frame_median"],
            res["peak_vram_gib"],
        )
        extra = {"added_frames": len(items)} if ext is not None else {}
        return UnitOutput(
            paths=[out], extends=ext, summary=res | {"gpu": gpu, "versions": ml_versions()} | extra
        )

    res = run_cached(project, spec, body, force=force)
    check_masks(project)
    return res
