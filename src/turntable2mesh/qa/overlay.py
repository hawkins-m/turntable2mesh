"""Three-color overlay (the UI standard, DESIGN.md §4.4) and contact sheets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def overlay(
    rgb,
    fg,
    final=None,
    pos=(),
    neg=(),
    region=None,
    hits=None,
    lasso=(),
    cut=(),
    pre_pos=(),
    pre_neg=(),
) -> Image.Image:
    """green = kept, red = removed by SAM 2 (inside the backdrop mask), blue = removed by the
    backdrop model, yellow = QA hit, white line = turntable region, orange = lasso (add),
    red line with a black edge = cut (remove-lasso);
    cyan / magenta dots = positive / negative clicks (all in pixels); pre_pos / pre_neg are clicks
    pre-filled from another ring and not yet confirmed: hollow rings with a black centre and a
    white halo, never filled, so they can't pass for the user's own clicks. With final=None
    only the backdrop layer is shown (before any prompts)."""
    from scipy import ndimage

    f = fg > 0.5
    ov = rgb.astype(np.float32).copy()
    if final is not None:
        keep = final > 0.5
        ov[keep] = ov[keep] * 0.5 + np.array([0, 255, 0]) * 0.5
        sam_rm = f & ~keep
        ov[sam_rm] = ov[sam_rm] * 0.4 + np.array([255, 0, 0]) * 0.6
    ov[~f] = ov[~f] * 0.55 + np.array([40, 90, 255]) * 0.45
    if hits is not None:
        ov[hits] = (255, 255, 0)
    if region is not None:
        edge = region & ~ndimage.binary_erosion(region, np.ones((5, 5)))
        ov[edge] = (255, 255, 255)
    im = Image.fromarray(ov.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    r = max(6, rgb.shape[1] // 160)
    for poly in lasso:
        if len(poly) >= 2:
            d.polygon([tuple(p) for p in poly], outline=(255, 160, 0), width=max(2, r // 3))
    for poly in cut:
        if len(poly) >= 2:
            pts = [tuple(p) for p in poly]
            d.polygon(pts, outline=(0, 0, 0), width=max(4, r // 2))
            d.polygon(pts, outline=(255, 40, 40), width=max(2, r // 3))
    for x, y in pos:
        d.ellipse((x - r, y - r, x + r, y + r), fill=(0, 255, 255), outline="black", width=2)
    for x, y in neg:  # remove clicks: larger, with a white bar, so none goes unnoticed
        q = int(r * 1.4)
        d.ellipse((x - q, y - q, x + q, y + q), fill=(255, 0, 255), outline="black", width=3)
        d.line((x - q * 0.6, y, x + q * 0.6, y), fill="white", width=max(2, q // 3))
    for pts, col, q in ((pre_pos, (0, 255, 255), r), (pre_neg, (255, 0, 255), int(r * 1.4))):
        for x, y in pts:
            w = max(3, q // 2)
            d.ellipse((x - q - 2, y - q - 2, x + q + 2, y + q + 2), outline="white", width=w + 4)
            d.ellipse((x - q, y - q, x + q, y + q), outline=col, width=w)
            c = max(2, q // 4)
            d.ellipse((x - c, y - c, x + c, y + c), fill="black")
    return im


def label(im: Image.Image, text: str, color: str = "yellow", size: int = 20) -> Image.Image:
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, min(im.width, int(len(text) * size * 0.55) + 12), size + 8), fill="black")
    d.text((6, 3), text, fill=color, font_size=size)
    return im


def sheet(tiles: list[Image.Image], path: Path, cols: int = 6) -> None:
    if not tiles:
        return
    w = max(t.width for t in tiles)
    h = max(t.height for t in tiles)
    s = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h), (20, 20, 20))
    for k, t in enumerate(tiles):
        s.paste(t, ((k % cols) * w, (k // cols) * h))
    path.parent.mkdir(parents=True, exist_ok=True)
    s.save(path, quality=88)


def sheets(tiles: list[Image.Image], path: Path, cols: int = 2, per_page: int = 40) -> list[Path]:
    """Contact sheets of at most `per_page` tiles: <stem>.jpg, or <stem>_01.jpg, _02.jpg …
    when there are more (a JPEG can't be taller than 65,535 px). Removes old pages first."""
    for old in path.parent.glob(f"{path.stem}*.jpg"):
        if old.stem == path.stem or old.stem[len(path.stem) + 1 :].isdigit():
            old.unlink()
    if not tiles:
        return []
    pages = [tiles[i : i + per_page] for i in range(0, len(tiles), per_page)]
    if len(pages) == 1:
        sheet(pages[0], path, cols)
        return [path]
    out = []
    for k, page in enumerate(pages, 1):
        pk = path.with_name(f"{path.stem}_{k:02d}{path.suffix}")
        sheet(page, pk, cols)
        out.append(pk)
    return out
