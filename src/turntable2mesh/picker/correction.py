"""Correction mode logic (owner decision 2026-11-09), independent of any window (unit-tested).

The owner steps to any non-anchor frame of a ring and adds clicks, lassos or cuts there. They
are saved as that frame's "user" correction, and the ring is re-masked through the mask stage
(the propagation window applies, mask VERSION 4). Saving is an owner edit: automatic
corrections within the window of the frame are dropped (`autofix.save_owner_edit`).

Every save is followed by a before / after comparison of the whole ring's final masks:
  - frames within the window of the edited frame are the intended change (shown);
  - frames outside it that changed by more than `review_px` go to review as
    "changed outside window" items (edits.json, merged into `turntable2mesh review`), so nothing
    outside the window changes silently. Such a change has two causes: automatic corrections
    the edit dropped (their own windows reach further), or SAM 2 propagation through other
    corrections' windows.

A frame with a pending autofix candidate must be decided (accept / reject) before it can be
corrected, so a cut and a candidate never fight. The decision goes through `autofix.decide`
and is followed by the same re-mask and comparison.

Anchors and their prompts are never touched here (anchor mode edits them).
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from turntable2mesh.core import cancel
from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project
from turntable2mesh.ml.sam2 import ring_distance
from turntable2mesh.picker import saves
from turntable2mesh.qa import overlay
from turntable2mesh.stages import autofix, backdrop, mask

log = logging.getLogger(__name__)

USER = "user"
OUTSIDE = autofix.OUTSIDE_KIND
CLICKS_KIND = "clicks near turntable"
CANDIDATE_KIND = "possible turntable"
REVIEW_PX = 50  # ML-size px: an outside-window change above this goes to review

Remask = Callable[[Project, str], None]


# --- editing ------------------------------------------------------------------------------


@dataclass
class CorrectionEditor:
    """Edits the user correction of one frame at a time. Coordinates come in as pixels of the
    shown frame and are stored as fractions. Leaving a frame with unsaved edits is refused."""

    ring: str
    n_frames: int
    anchor_frames: list[int]
    corrections: list[P.Correction]
    frame: int = 0
    work: P.Correction | None = None  # working copy of the current frame's user correction
    _undo: list[P.Correction] = field(default_factory=list)

    @classmethod
    def from_prompts(cls, rp: P.RingPrompts, n_frames: int) -> CorrectionEditor:
        ed = cls(rp.ring, n_frames, [a.frame for a in rp.anchors], list(rp.corrections))
        first = next((k for k in range(n_frames) if k not in ed.anchor_frames), 0)
        ed.goto(first)
        return ed

    @property
    def dirty(self) -> bool:
        return bool(self._undo)

    @property
    def is_anchor(self) -> bool:
        return self.frame in self.anchor_frames

    def saved(self, k: int | None = None) -> P.Correction | None:
        """The stored user correction of frame k (default: the current frame)."""
        k = self.frame if k is None else k
        return next((c for c in self.corrections
                     if c.frame == k and c.source == USER and not c.only_frame), None)  # fmt: skip

    def others(self, k: int | None = None) -> list[P.Correction]:
        """The frame's other corrections (automatic, accepted, frame-only): shown, never edited
        here."""
        k = self.frame if k is None else k
        return [c for c in self.corrections if c.frame == k and (c.source != USER or c.only_frame)]

    def goto(self, k: int) -> None:
        if self.dirty:
            raise ValueError(f"frame {self.frame} has unsaved edits: save (s) or undo (u) first")
        self.frame = k % self.n_frames
        s = self.saved()
        self.work = s.model_copy(deep=True) if s else P.Correction(frame=self.frame, source=USER)
        self._undo = []

    def _snapshot(self) -> P.Correction:
        if self.is_anchor:
            raise ValueError(f"frame {self.frame} is an anchor: edit it in anchor mode")
        self._undo.append(self.work.model_copy(deep=True))
        return self.work

    def add_click(self, x: float, y: float, positive: bool, size: tuple[int, int]) -> None:
        w = self._snapshot()
        (w.pos if positive else w.neg).append(P.to_frac([(x, y)], size)[0])

    def add_lasso(
        self, poly: list[tuple[float, float]], size: tuple[int, int], cut: bool = False
    ) -> None:
        if len(poly) < 3:
            return
        w = self._snapshot()
        (w.cut if cut else w.lasso).append(P.to_frac(poly, size))

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.work = self._undo.pop()
        return True

    def to_prompts(self, rp: P.RingPrompts) -> P.RingPrompts:
        """`rp` (the stored prompts) with the current frame's user correction replaced by the
        working copy (removed when it holds nothing). Anchors are copied unchanged."""

        def mine(c: P.Correction) -> bool:  # this frame's ordinary user correction
            return c.frame == self.frame and c.source == USER and not c.only_frame

        keep = [c for c in rp.corrections if not mine(c)]
        w = self.work
        if w is not None and (w.pos or w.neg or w.lasso or w.cut):
            keep.append(w.model_copy(deep=True))
        # model_copy keeps clicks parked on photos that are out of the rings (format 2)
        return rp.model_copy(update={"corrections": keep})

    def committed(self, rp: P.RingPrompts) -> None:
        """After a save or a decision: reload the ring's corrections, clear the undo stack."""
        self.corrections = list(rp.corrections)
        self._undo = []
        self.goto(self.frame)


# --- preview (CPU, no SAM 2) ---------------------------------------------------------------


def preview_final(final: np.ndarray, fg: np.ndarray, work: P.Correction) -> np.ndarray:
    """What the lassos and cuts of `work` do to `final` on its own frame (same rule as a mask
    prompt in `sam2.propagate`: OR lasso ∩ backdrop, then minus cut). Clicks show after save."""
    from turntable2mesh.ml.sam2 import lasso_mask

    h, w = final.shape
    out = final.copy()
    if work.lasso:
        out |= lasso_mask((h, w), _polys_px(work.lasso, (w, h))) & (fg > 0.5)
    if work.cut:
        out &= ~lasso_mask((h, w), _polys_px(work.cut, (w, h)))
    return out


def _polys_px(polys, size: tuple[int, int]) -> list:
    return [P.to_px(p, size) for p in polys]


# --- candidates ----------------------------------------------------------------------------


def pending_items(project: Project, ring: str, frame: int) -> list[dict]:
    return [
        r
        for r in autofix.review_items(project)
        if r["ring"] == ring and r["frame"] == frame and r["status"] == "pending"
    ]


def pending_candidate(project: Project, ring: str, frame: int) -> dict | None:
    """The frame's pending autofix candidate, if any: it must be decided before a correction."""
    return next(
        (r for r in pending_items(project, ring, frame) if r.get("candidate")),
        None,
    )


# --- save / decide, re-mask, compare -------------------------------------------------------


def ring_stems(project: Project, ring: str) -> list[str]:
    return autofix._ring_frames(project)[ring]


def load_finals(project: Project, ring: str) -> list[np.ndarray]:
    d = mask.ring_dir(project, ring) / "final"
    return [np.asarray(Image.open(d / f"{s}.png")) > 127 for s in ring_stems(project, ring)]


def window(project: Project) -> int | None:
    return mask.params_for(project).window_frames


@dataclass
class EditResult:
    ring: str
    frame: int
    action: str  # "save", "accept", "reject"
    dropped: list[int]  # frames of the automatic corrections the edit dropped
    rows: list[dict]  # per frame: frame, stem, in_window, gained_px, lost_px, review, cause
    review: list[int]  # frames outside the window sent to review
    sheet: Path | None = None
    save_id: str = ""

    @property
    def outside_changed(self) -> list[int]:
        return [r["frame"] for r in self.rows if not r["in_window"] and r["changed_px"]]


def compare(
    before: list[np.ndarray],
    after: list[np.ndarray],
    frame: int | list[int],
    win: int | None,
    dropped: list[int],
    review_px: int = REVIEW_PX,
) -> list[dict]:
    """Per-frame change of the final masks after an edit. `frame`: the edited frame, or the
    frames the edit prompts (an accepted candidate's corrections); the window is around them."""
    n = len(before)
    centers = [frame] if isinstance(frame, int) else list(frame)
    rows = []
    for k in range(n):
        b, a = before[k], after[k]
        gained, lost = int((a & ~b).sum()), int((b & ~a).sum())
        inside = win is None or any(ring_distance(k, c, n) <= win for c in centers)
        near_drop = [d for d in dropped if win is None or ring_distance(k, d, n) <= win]
        cause = ""
        if not inside and gained + lost:
            cause = (
                "dropped automatic corrections on " + ", ".join(f"f{d}" for d in near_drop)
                if near_drop
                else "propagation through other corrections"
            )
        rows.append(
            {
                "frame": k,
                "in_window": inside,
                "gained_px": gained,
                "lost_px": lost,
                "changed_px": gained + lost,
                "review": (not inside) and gained + lost > review_px,
                "cause": cause,
            }
        )
    return rows


JITTER_PX = 2  # a change piece lying entirely within this of the old edge counts as edge jitter


def split_change(before: np.ndarray, after: np.ndarray) -> dict:
    """Pixels changed between two masks, split into edge jitter (connected pieces of the change
    that lie entirely within JITTER_PX of the old mask edge) and region change (the rest)."""
    from scipy import ndimage

    ch = before ^ after
    out = {"gained_px": int((after & ~before).sum()), "lost_px": int((before & ~after).sum())}
    if not ch.any():
        return out | {"jitter_px": 0, "region_px": 0}
    edge = before ^ ndimage.binary_erosion(before)
    dist = ndimage.distance_transform_edt(~edge)
    lab, n = ndimage.label(ch)
    far = ndimage.maximum(dist, lab, range(1, n + 1))
    jit = np.isin(lab, [i + 1 for i, v in enumerate(np.atleast_1d(far)) if v <= JITTER_PX])
    return out | {"jitter_px": int(jit.sum()), "region_px": int((ch & ~jit).sum())}


def write_change_maps(
    project: Project,
    ring: str,
    frame: int,
    before: list[np.ndarray],
    after: list[np.ndarray],
    rows: list[dict],
    tag: str,
) -> Path:
    """A refused preview's change maps (50_reports/corrections/refused/<tag>_<ring>_f<frame>/):
    changes.csv (per changed frame: in window or not, gained / lost, edge jitter vs region) and
    one PNG per changed frame (red = lost, cyan = gained, on the old mask in grey). Written so a
    later look can tell edge jitter from real change; nothing in the project's masks changes."""
    import csv

    out = project.reports_dir / "corrections" / "refused" / f"{tag}_{ring}_f{frame:03d}"
    out.mkdir(parents=True, exist_ok=True)
    stems = ring_stems(project, ring)
    recs = []
    for r in rows:
        k = r["frame"]
        if not r["changed_px"]:
            continue
        sp = split_change(before[k], after[k])
        recs.append({"frame": k, "stem": stems[k], "in_window": r["in_window"]} | sp)
        im = np.zeros(before[k].shape + (3,), np.uint8)
        im[before[k]] = (90, 90, 90)
        im[before[k] & ~after[k]] = (255, 40, 40)
        im[after[k] & ~before[k]] = (0, 230, 230)
        Image.fromarray(im).save(out / f"f{k:03d}_{stems[k]}.png")
    with open(out / "changes.csv", "w", newline="") as fh:
        cols = ["frame", "stem", "in_window", "gained_px", "lost_px", "jitter_px", "region_px"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(recs)
    return out


def load_edits(project: Project) -> dict:
    p = autofix.edits_path(project)
    return json.loads(p.read_text()) if p.exists() else {"items": [], "log": []}


def default_remask(gpu: int) -> Remask:
    def run(project: Project, ring: str) -> None:
        mask.run(project, gpu, rings=[ring])

    return run


def _auto_frames(rp: P.RingPrompts | None) -> list[tuple[int, str]]:
    cs = rp.corrections if rp else []
    return sorted((c.frame, c.source) for c in cs if c.source.startswith("auto:"))


def _record(project: Project, res: EditResult, stems: list[str], save_id: str = "") -> None:
    ed = load_edits(project)
    dec = autofix._decisions(project)
    keep = [it for it in ed["items"] if not (it["ring"] == res.ring and it["frame"] in res.review)]
    for k in res.review:
        r = res.rows[k]
        keep.append(
            {
                "ring": res.ring,
                "frame": k,
                "stem": stems[k],
                "kind": OUTSIDE,
                "edit_frame": res.frame,
                "save_id": save_id,
                "changed_px": r["changed_px"],
                "cause": r["cause"],
            }
        )
        dec.pop(f"{res.ring}:{k}:{OUTSIDE}", None)  # changed again: pending again
    if res.action == "save":  # a correction answers the frame's "clicks not placed" items
        for it in autofix.review_items(project):
            if (it["ring"], it["frame"], it["kind"]) == (res.ring, res.frame, CLICKS_KIND):
                if it["status"] == "pending":
                    dec[f"{res.ring}:{res.frame}:{CLICKS_KIND}"] = {
                        "status": "corrected",
                        "date": datetime.now().date().isoformat(),
                    }
    ed["items"] = keep
    ed["log"].append(
        {
            "time": datetime.now().isoformat(timespec="seconds"),
            "ring": res.ring,
            "frame": res.frame,
            "action": res.action,
            "save_id": save_id,
            "dropped_auto": res.dropped,
            "window_changed": {
                r["frame"]: r["changed_px"] for r in res.rows if r["in_window"] and r["changed_px"]
            },
            "outside_changed": {
                r["frame"]: r["changed_px"] for r in res.rows if r["frame"] in res.outside_changed
            },
            "review": res.review,
            "sheet": project.rel(res.sheet) if res.sheet else None,
        }
    )
    atomic_write_json(autofix.edits_path(project), ed)
    atomic_write_json(autofix.decisions_path(project), dec)


def edited_anchor_frames(old: P.RingPrompts, new: P.RingPrompts) -> list[int]:
    """Frames of the anchors an anchor save adds, changes or removes (sorted)."""
    o = {a.frame: a.model_dump() for a in old.anchors}
    n = {a.frame: a.model_dump() for a in new.anchors}
    return sorted(f for f in o.keys() | n.keys() if o.get(f) != n.get(f))


def stage_edit(
    project: Project,
    ring: str,
    frame: int,
    remask: Remask,
    new: P.RingPrompts | None = None,
    decision: bool | None = None,
    review_px: int = REVIEW_PX,
    sheet: bool = True,
    anchors: bool = False,
    only: bool = False,
) -> saves.Preview:
    """Preview a save of `new` (a user correction on `frame`; with `anchors`, an anchor-mode
    save) or a decision on the frame's candidate (`decision` True = accept, False = reject):
    the ring is re-masked in a staging copy and compared with the project's masks. Nothing in
    the project is written; `commit_edit` writes, `Preview.discard` cancels.

    A correction-mode preview in which a frame outside the window of `frame` changes by more
    than `review_px` is refused (CP7c; the Fix page offers "This frame"). Anchor saves have no
    window: an anchor conditions the whole ring.

    With `only` (the Fix page's "This frame": `new` holds the edit as a frame-only correction),
    no automatic correction is dropped and any change to another frame refuses the save: only
    the edited frame may change."""
    if (new is None) == (decision is None):
        raise ValueError("give either new prompts or a decision")
    old = P.load(project, ring)
    item = None
    if new is not None:
        same = [a.model_dump() for a in new.anchors] == [a.model_dump() for a in old.anchors]
        if not anchors and not same:
            raise ValueError("correction mode never changes anchors")
        if not anchors and pending_candidate(project, ring, frame):
            raise ValueError(f"{ring} frame {frame} has a pending candidate: accept or reject it")
        cur = new.model_copy(deep=True)
        if not only:  # a frame-only fix changes no other frame, so it drops nothing
            autofix.owner_edit_prompts(project, cur)
        action = "anchors" if anchors else "save"
    else:
        item = autofix.decision_item(project, ring, frame, decision)
        cur = autofix.accept_prompts(project, ring, item) if decision else old.model_copy(deep=True)
        action = "accept" if decision else "reject"
    gone = set(_auto_frames(old)) - set(_auto_frames(cur))
    dropped = sorted({f for f, _ in gone})
    has_masks = (mask.ring_dir(project, ring) / "final").is_dir()
    stems = ring_stems(project, ring) if has_masks else []
    tag = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    staging = None
    before = load_finals(project, ring) if has_masks else []
    after = before
    if cur.digest != old.digest and has_masks:
        staging = saves.make_staging(project, ring, cur, tag)
        remask(staging, ring)
        after = load_finals(staging, ring)
    win = None if anchors else 0 if only else window(project)
    if only:
        review_px = 0
    centers = [frame]
    if item is not None and decision:  # an accept prompts the candidate's correction frames
        centers += [c["frame"] for c in item.get("corrections", [])]
    rows = compare(before, after, centers, win, dropped, review_px) if has_masks else []
    for r in rows:
        r["stem"] = stems[r["frame"]]
    pv = saves.Preview(ring, None if anchors else frame, action, cur, staging, rows, dropped)
    if anchors and new is not None:
        pv.anchor_frames = edited_anchor_frames(old, new) or [frame]
    pv.decision = decision
    pv.only = only
    pv.review = [r["frame"] for r in rows if r["review"]]
    if pv.review:
        pv.change_maps = write_change_maps(  # type: ignore[attr-defined]
            project, ring, frame, before, after, rows, tag
        )
        pv.refused.append(
            f"frames outside the +/-{win} window of f{', f'.join(map(str, sorted(set(centers))))}"
            f" would change by more than "
            f"{review_px} px: "
            + ", ".join(f"f{r['frame']} {r['changed_px']} px" for r in rows if r["review"])
            + " (nothing was written; change maps in "
            + project.rel(pv.change_maps)  # type: ignore[attr-defined]
            + ")"
        )
    if sheet and rows:
        res = EditResult(ring, frame, action, dropped, rows, pv.review)
        out = staging.root if staging else saves.root(project) / f"staging-{tag}"
        out.mkdir(parents=True, exist_ok=True)
        pv.sheet = write_sheet(project, res, before, after, out / "preview.jpg")
    pv._tag = tag  # type: ignore[attr-defined]
    return pv


def commit_edit(project: Project, pv: saves.Preview) -> EditResult:
    """Write an accepted preview: snapshot first, then prompts and the staged outputs, then the
    review / edits records. Raises ValueError for a refused preview."""
    stems = ring_stems(project, pv.ring) if pv.rows else []
    n_prev = len(load_edits(project)["log"])
    frames = [pv.frame] if pv.frame is not None else pv.anchor_frames or [0]
    shown = frames[0]
    names = "+".join(f"f{f:03d}" for f in frames)
    save_id = f"{pv.ring}_{names}_{n_prev + 1:03d}_{pv.action}"
    sheet_src = pv.sheet
    sheet_dst = None
    if sheet_src is not None and sheet_src.exists():
        sheet_dst = project.reports_dir / "corrections" / f"{save_id}.jpg"
        sheet_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sheet_src, sheet_dst)
    tag_dir = saves.root(project) / f"staging-{getattr(pv, '_tag', '')}"
    with cancel.deferred():  # a SIGTERM (the app's Cancel) waits until the save is complete
        record = saves.commit(project, pv, save_id, stems)
        if tag_dir.exists():
            shutil.rmtree(tag_dir)
        if pv.decision is not None:
            autofix.decide(project, pv.ring, shown, pv.decision, write_prompts=False)
        res = EditResult(pv.ring, shown, pv.action, pv.dropped, pv.rows, [], sheet_dst, save_id)
        _record(project, res, stems, save_id)
        saves.finish(project, record)
    log.info(
        "%s f%d %s (%s): dropped auto %s; window changed %s; outside changed %s",
        pv.ring,
        shown,
        pv.action,
        save_id,
        pv.dropped,
        [r["frame"] for r in pv.rows if r["in_window"] and r["changed_px"]],
        res.outside_changed,
    )
    return res


def discard_staging(project: Project, pv: saves.Preview) -> None:
    """Remove a preview's staging folder (also the one holding its sheet)."""
    pv.discard()
    shutil.rmtree(saves.root(project) / f"staging-{getattr(pv, '_tag', '')}", ignore_errors=True)


def apply_edit(
    project: Project,
    ring: str,
    frame: int,
    remask: Remask,
    new: P.RingPrompts | None = None,
    decision: bool | None = None,
    review_px: int = REVIEW_PX,
    sheet: bool = True,
) -> EditResult:
    """Preview and commit in one step (refused previews raise ValueError, nothing written)."""
    pv = stage_edit(project, ring, frame, remask, new, decision, review_px, sheet)
    if pv.refused:
        discard_staging(project, pv)
        raise ValueError("; ".join(pv.refused))
    return commit_edit(project, pv)


def undo_save(project: Project, save_id: str | None = None) -> dict:
    """Undo a picker save (default: the newest): restore its snapshot, verified by hash, and
    drop the review items it created."""
    with cancel.deferred():
        return _undo_save(project, save_id)


def _undo_save(project: Project, save_id: str | None) -> dict:
    rec = saves.undo(project, save_id)
    ed = load_edits(project)
    ed["items"] = [it for it in ed["items"] if it.get("save_id") != rec["save_id"]]
    ed["log"].append(
        {
            "time": datetime.now().isoformat(timespec="seconds"),
            "ring": rec["ring"],
            "frame": rec["frame"],
            "action": "undo",
            "save_id": rec["save_id"],
        }
    )
    atomic_write_json(autofix.edits_path(project), ed)
    return rec


# --- before / after sheet ------------------------------------------------------------------


def diff_tile(
    project: Project, stem: str, before: np.ndarray, after: np.ndarray, text: str, size: int
) -> Image.Image:
    """The after-mask overlay, with pixels the edit removed in magenta and added in cyan."""
    fi = mask.frame_index(project)
    rgb = np.asarray(Image.open(project.root / fi[stem].ml).convert("RGB"))
    fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{stem}.png"), np.float32) / 255
    im = np.asarray(overlay.overlay(rgb, fg, after)).copy()
    im[before & ~after] = (255, 0, 255)
    im[after & ~before] = (0, 255, 255)
    t = Image.fromarray(im)
    t.thumbnail((size, size))
    return overlay.label(t, text, size=max(12, size // 30))


def write_sheet(
    project: Project,
    res: EditResult,
    before: list[np.ndarray],
    after: list[np.ndarray],
    path: Path | None = None,
) -> Path:
    """Corrected frame before | after (large), then the window neighbours and any frame
    changed outside the window as diff tiles (magenta removed, cyan added)."""
    fi = mask.frame_index(project)
    k = res.frame
    stem = res.rows[k]["stem"]
    rgb = np.asarray(Image.open(project.root / fi[stem].ml).convert("RGB"))
    fg = np.asarray(Image.open(backdrop.fg_dir(project) / f"{stem}.png"), np.float32) / 255
    big = []
    for m, t in ((before[k], "before"), (after[k], "after")):
        im = overlay.overlay(rgb, fg, m)
        im.thumbnail((900, 900))
        big.append(overlay.label(im, f"{res.ring} f{k} {res.action}: {t}"))
    n = len(before)
    win = window(project)
    order = sorted(
        range(n), key=lambda f: (ring_distance(f, k, n) > (win or n), ring_distance(f, k, n))
    )
    tiles = []
    for f in order:
        r = res.rows[f]
        if f == k or not (r["in_window"] or r["changed_px"]):
            continue
        where = "" if r["in_window"] else ("  OUTSIDE -> review" if r["review"] else "  outside")
        tiles.append(
            diff_tile(
                project,
                r["stem"],
                before[f],
                after[f],
                f"f{f} +{r['gained_px']} -{r['lost_px']}{where}",
                450,
            )
        )
    cols = 4
    tw = max([t.width for t in tiles], default=450)
    th = max([t.height for t in tiles], default=0)
    rows_n = -(-len(tiles) // cols)
    w = max(cols * tw, sum(b.width for b in big))
    h = max(b.height for b in big) + rows_n * th
    s = Image.new("RGB", (w, h), (20, 20, 20))
    x = 0
    for b in big:
        s.paste(b, (x, 0))
        x += b.width
    y0 = max(b.height for b in big)
    for i, t in enumerate(tiles):
        s.paste(t, ((i % cols) * tw, y0 + (i // cols) * th))
    if path is None:
        out = project.reports_dir / "corrections"
        out.mkdir(parents=True, exist_ok=True)
        n_prev = len(load_edits(project)["log"])
        path = out / f"{res.ring}_f{k:03d}_{n_prev + 1:03d}_{res.action}.jpg"
    s.save(path, quality=90)
    return path
