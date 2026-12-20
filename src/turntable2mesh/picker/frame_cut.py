"""Per-frame cut saves (R1 follow-ups): remove pixels from one frame's mask with a lasso, without
SAM 2 re-propagation. Same safety as every picker save (picker/saves.py): a preview in a staging
copy first, a "before" snapshot, undo by hash.

  stage_cut(project, ring, frame, polygons)  -> saves.Preview (nothing in the project written)
  commit_cut(project, preview)               -> the save (snapshot, cuts file, ring outputs)
  turntable2mesh prompt <project> --undo latest   undoes it like any other save

The staging copy gets the ring's stored SAM 2 object masks and the new cuts file; the mask stage
then only re-runs post-processing (`mask.run(..., sam=False)` refuses SAM 2). A preview in which
any frame other than the cut one changes is refused. Cut only: there is no add mode.
"""

from __future__ import annotations

import shutil
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw

from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.core.project import Project
from turntable2mesh.picker import correction as C
from turntable2mesh.picker import saves
from turntable2mesh.qa import overlay
from turntable2mesh.stages import backdrop, mask
from turntable2mesh.stages.group import load_grouping

ACTION = "frame_cut"


def full_size(project: Project, stem: str) -> tuple[int, int]:
    """(width, height) of the frame's full-resolution image: the frame of reference of cuts."""
    w, h = mask.frame_index(project)[stem].decoded_size
    return int(w), int(h)


def to_full(polys, size: tuple[int, int], full: tuple[int, int]) -> list[FC.Poly]:
    """Polygons drawn on an image of `size` -> full-resolution pixels."""
    sx, sy = full[0] / size[0], full[1] / size[1]
    return [[(float(x) * sx, float(y) * sy) for x, y in p] for p in polys]


def _ring(project: Project, ring: str):
    r = next((r for r in load_grouping(project).rings if r.id == ring), None)
    if r is None:
        raise ValueError(f"no ring {ring!r}")
    return r


def preview_frame(
    project: Project, ring: str, frame: int, polys: list[FC.Poly]
) -> tuple[np.ndarray, np.ndarray, int]:
    """(before, after, removed px) on the frame's current final mask (ML size); quick, in memory."""
    r = _ring(project, ring)
    stem = r.frames[frame]
    before = np.asarray(Image.open(mask.ring_dir(project, ring) / "final" / f"{stem}.png")) > 127
    area = FC.rasterize(polys, full_size(project, stem), before.shape)
    after = before & ~area
    return before, after, int((before & area).sum())


def frame_sheet(
    project: Project, stem: str, before: np.ndarray, after: np.ndarray, polys, removed: int, out
) -> None:
    """One frame, before | after (three-colour overlay), cropped around the cut, with the count."""
    fi = mask.frame_index(project)[stem]
    rgb = np.asarray(Image.open(project.root / fi.ml).convert("RGB"))
    fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{stem}.png"), np.float32) / 255
    h, w = before.shape
    full = full_size(project, stem)
    sx, sy = w / full[0], h / full[1]
    xs = [x * sx for p in polys for x, _ in p]
    ys = [y * sy for p in polys for _, y in p]
    pad = 80
    box = (max(int(min(xs)) - pad, 0), max(int(min(ys)) - pad, 0),
           min(int(max(xs)) + pad, w), min(int(max(ys)) + pad, h))  # fmt: skip
    tiles = []
    for name, m in (("before", before), ("after", after)):
        im = overlay.overlay(rgb, fg, m)
        d = ImageDraw.Draw(im)
        for p in polys:
            d.line([(x * sx, y * sy) for x, y in p + p[:1]], fill=(255, 0, 255), width=2)
        im = im.crop(box)
        scale = max(1, 600 // max(im.width, im.height))
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
        tiles.append(overlay.label(im, f"{name}  {stem}"))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 10, max(t.height for t in tiles) + 30))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 30))
        x += t.width + 10
    ImageDraw.Draw(sheet).text((6, 6), f"per-frame cut: {removed} px removed", fill="white")
    sheet.save(out, quality=90)


def stage_cut(
    project: Project, ring: str, frame: int, polys: list[FC.Poly], note: str = ""
) -> saves.Preview:
    """Preview a per-frame cut (polygons in full-resolution pixels) on `frame` of `ring`."""
    r = _ring(project, ring)
    stem = r.frames[frame]
    rp = P.load(project, ring)
    if rp is None:
        raise ValueError(f"{ring} has no prompts")
    before = C.load_finals(project, ring)
    cut = FC.new_cut(ring, frame, stem, polys, full_size(project, stem), before[frame], note)
    if cut.removed_frac == 0:
        raise ValueError("the cut removes nothing from the current mask")
    old = FC.load(project, ring) or FC.RingCuts(ring=ring)
    new = FC.RingCuts(ring=ring, cuts=[*old.cuts, cut])
    tag = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    staging = saves.make_staging(project, ring, rp, tag)
    src = mask.ring_dir(project, ring) / "object"
    dst = mask.ring_dir(staging, ring) / "object"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)  # SAM 2 output: unchanged input of the post-processing
    FC.save(staging, new)
    mask.run(staging, gpu=0, rings=[ring], sam=False)
    after = C.load_finals(staging, ring)
    rows = C.compare(before, after, frame, 0, [], review_px=0)
    stems = C.ring_stems(project, ring)
    for row in rows:
        row["stem"] = stems[row["frame"]]
    pv = saves.Preview(ring, frame, ACTION, rp, staging, rows)
    others = [row for row in rows if row["frame"] != frame and row["changed_px"]]
    if others:
        pv.refused.append(
            "a per-frame cut must change only its own frame; it would also change "
            + ", ".join(f"f{row['frame']} {row['changed_px']} px" for row in others)
        )
    removed = int((before[frame] & ~after[frame]).sum())
    pv.sheet = staging.root / "preview.jpg"
    frame_sheet(project, stem, before[frame], after[frame], polys, removed, pv.sheet)
    pv._tag = tag  # type: ignore[attr-defined]
    pv.cut = cut  # type: ignore[attr-defined]
    pv.removed_px = removed  # type: ignore[attr-defined]
    return pv


def commit_cut(project: Project, pv: saves.Preview) -> C.EditResult:
    """Write an accepted per-frame cut (snapshot first; undo with --undo)."""
    if pv.action != ACTION:
        raise ValueError("not a per-frame cut preview")
    return C.commit_edit(project, pv)


def discard(project: Project, pv: saves.Preview) -> None:
    C.discard_staging(project, pv)
