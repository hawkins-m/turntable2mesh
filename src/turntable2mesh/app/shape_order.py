"""Shape order for the edit canvas (owner, 2026-11-21): shapes apply in drawing order, and a later
shape wins where it overlaps an earlier one.

The prompt files and the mask stage keep their own rule (every add, then every cut: a cut always
wins, `ml/sam2.py`), and per-frame cuts are a plain union. So the canvas resolves its shapes here
into one result that those rules reproduce exactly, before the preview is drawn and before
anything goes to SAM 2 or is saved:

1. The shapes are filled in drawing order on the **mask's pixel grid** (the ML image's size: the
   grid where the mask stage fills prompt polygons and per-frame cuts), so each pixel takes the
   kind of the last shape that covers it.
2. Each kind's pixels become polygons without holes (a region with a hole is split through the
   hole), traced so that PIL's polygon fill, which `ml/sam2.lasso_mask` and
   `core/frame_cuts.rasterize` use, gives back exactly those pixels, also after the prompt
   file's rounding to fractions of the frame (`NUDGE`).

The kinds' regions never overlap, so "every add, then every cut" gives the drawing-order result:
a pixel whose last shape is an add is in no cut, one whose last shape is a cut is cut.

No Qt here (tested without a display).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Poly = list[tuple[float, float]]
LASSO = ("add", "cut")  # the lasso: the prompt's `lasso` and `cut` lists
FRAME_CUT = ("framecut", "keep")  # the per-frame cut: cut, or keep (take back part of a cut)
# PIL puts a polygon's edge pixel at floor(x): a vertex traced on pixel 17 and stored as a 5-decimal
# fraction of the frame comes back as 16.9997 and moves the edge a pixel. A quarter-pixel nudge
# keeps every stored vertex on its pixel (measured: exact through to_frac / to_px at 50-1700 px)
NUDGE = 0.25


def fill(polys: Sequence[Sequence[tuple[float, float]]], size: tuple[int, int]) -> np.ndarray:
    """The polygons filled on a (w, h) grid, as `ml/sam2.lasso_mask` fills them (a union)."""
    from PIL import Image, ImageDraw

    w, h = size
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        if len(p) >= 3:
            d.polygon([(float(x), float(y)) for x, y in p], fill=255)
    return np.asarray(im) > 127


def label_map(shapes: Sequence[tuple[Sequence[tuple[float, float]], str]], size: tuple[int, int],
              kinds: Sequence[str]) -> np.ndarray:  # fmt: skip
    """Per pixel: 0 = no shape, else 1 + the index in `kinds` of the last shape covering it."""
    w, h = size
    lab = np.zeros((h, w), np.uint8)
    for pts, kind in shapes:
        if len(pts) >= 3:
            lab[fill([pts], size)] = kinds.index(kind) + 1
    return lab


def polygons(mask: np.ndarray) -> list[Poly]:
    """Polygons without holes whose PIL fill is exactly `mask` (a union of them). A region with a
    hole is split along a pixel column through the hole, until no piece has one."""
    import cv2

    out: list[Poly] = []
    todo = [np.ascontiguousarray(mask, np.uint8)]
    while todo:
        m = todo.pop()
        cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        holes = [i for i in range(len(cs)) if hier[0][i][3] != -1]
        if not holes:
            for c in cs:
                p = [(float(x) + NUDGE, float(y) + NUDGE) for x, y in c[:, 0, :]]
                out.append(p if len(p) >= 3 else (p * 3)[:3])  # a dot or a 2-pixel line
            continue
        inside = np.zeros_like(m)
        cv2.drawContours(inside, cs, holes[0], 1, thickness=-1)
        ys, xs = np.nonzero(inside & (m == 0))
        if not len(xs):  # can't happen for a real hole; never loop
            out += [[(float(x) + NUDGE, float(y) + NUDGE) for x, y in c[:, 0, :]] for c in cs]
            continue
        x = int(np.median(xs))
        left, right = m.copy(), m.copy()
        left[:, x:] = 0
        right[:, :x] = 0
        todo += [left, right]
    return out


def resolve(shapes: Sequence[tuple[Sequence[tuple[float, float]], str]], size: tuple[int, int],
            kinds: Sequence[str] = LASSO) -> dict[str, list[Poly]]:  # fmt: skip
    """Shapes (points on the (w, h) grid, kind) in drawing order -> each kind's region as
    polygons on that grid, the regions disjoint; a later shape wins where shapes overlap."""
    lab = label_map(shapes, size, kinds)
    return {k: polygons(lab == i + 1) for i, k in enumerate(kinds)}


def scale(polys: Sequence[Sequence[tuple[float, float]]], src: tuple[int, int],
          dst: tuple[int, int]) -> list[Poly]:  # fmt: skip
    """Points on a `src` (w, h) grid -> a `dst` grid (the same image at another size)."""
    sx, sy = dst[0] / src[0], dst[1] / src[1]
    return [[(float(x) * sx, float(y) * sy) for x, y in p] for p in polys]


def apply_lasso(final: np.ndarray, fg: np.ndarray | None,
                res: dict[str, list[Poly]]) -> np.ndarray:  # fmt: skip
    """What resolved lasso shapes do to the frame's own mask (the mask stage's rule for a
    correction: OR add ∩ backdrop, then minus cut; `picker/correction.preview_final`)."""
    h, w = final.shape
    out = final > 0.5
    if res.get("add"):
        a = fill(res["add"], (w, h))
        out = out | (a & (fg > 0.5)) if fg is not None else out | a
    if res.get("cut"):
        out = out & ~fill(res["cut"], (w, h))
    return out


def apply_frame_cut(final: np.ndarray, res: dict[str, list[Poly]]) -> np.ndarray:
    h, w = final.shape
    out = final > 0.5
    if res.get("framecut"):
        out = out & ~fill(res["framecut"], (w, h))
    return out
