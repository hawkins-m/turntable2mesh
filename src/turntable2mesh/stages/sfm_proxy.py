"""SfM-only proxies (DESIGN.md §4.1): the proxies with one fixed, set-wide filter for feature
detection.

The RAW proxies are colour-consistent but flatter than the camera JPEGs (no ALO, no in-camera
sharpening), and on the figure SIFT lost the matches that link its sides (A-B verified pairs
32 on JPEG, 1 on RAW). A fixed unsharp mask plus a mild large-radius unsharp mask (local
contrast) gave them back (A-B 175 with low-texture SIFT; figure passes every gate).

Rules (DESIGN.md §4.1/§4.3): the same parameters on every frame of a set, no content-driven step;
used only for feature extraction and matching. Never exported, never used for masks, colour,
training or texturing; the mapper reads the normal proxies (point colours). The solve manifest
records the parameters (summary) and every file's sha256 (outputs).
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageFilter
from pydantic import BaseModel


class Unsharp(BaseModel):
    radius: float
    percent: int
    threshold: int = 0


class SfmProxyParams(BaseModel):
    """Radii in pixels of the 3200 px proxies; applied in this order."""

    local_contrast: Unsharp = Unsharp(radius=40, percent=25)
    sharpen: Unsharp = Unsharp(radius=1.5, percent=120)
    jpeg_quality: int = 95


def process(im: Image.Image, p: SfmProxyParams) -> Image.Image:
    for u in (p.local_contrast, p.sharpen):
        im = im.filter(ImageFilter.UnsharpMask(u.radius, u.percent, u.threshold))
    return im


def _one(args: tuple[str, str, dict]) -> None:
    src, dst, p = args
    params = SfmProxyParams.model_validate(p)
    process(Image.open(src).convert("RGB"), params).save(dst, quality=params.jpeg_quality)


def make(pairs: list[tuple[Path, Path]], p: SfmProxyParams, workers: int = 16) -> None:
    """Write process(src) to dst for every (src, dst)."""
    jobs = [(str(s), str(d), p.model_dump()) for s, d in pairs]
    if workers <= 1:
        for j in jobs:
            _one(j)
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:  # as ingest
        list(ex.map(_one, jobs, chunksize=4))
