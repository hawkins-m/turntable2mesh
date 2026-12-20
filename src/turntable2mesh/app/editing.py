"""Editing in the Fix page canvas (slice S10a): the per-frame cut first.

The canvas draws the shapes (vector paths in full-resolution pixels); this module turns them into
a save through the existing path, so every safety rule of today's pickers stays:

- **The picker lock** (core/picker_lock.py): the first closed shape takes the ring's lock (mode
  frame_cut), as a per-frame cut window would; a picker or job on the ring is refused meanwhile,
  and the canvas refuses to start while one holds the ring. Released when the edit is written or
  dropped, and when the app closes.
- **Preview first** (`frame_cut.stage_cut`): a staging copy under 70_corrections/, nothing in the
  project written; a preview that would change another frame is refused and can't be written.
- **Snapshot before the save** (`frame_cut.commit_cut` -> `correction.commit_edit` ->
  `saves.commit`): undo with `turntable2mesh prompt <project> --undo <save id>`, verified by hash.
- **Cancel** discards the staging copy and keeps the shapes; dropping the shapes releases the
  lock. Neither touches prompts/ or 20_masks/.

**Shape order** (owner, 2026-11-21): shapes apply in drawing order and a later one wins where they
overlap. Every session resolves its shapes (`app/shape_order.py`) on the mask's pixel grid before
anything is previewed, sent to SAM 2 or saved; the stored prompts and cuts hold the resolved
result, which the mask stage's own rules (every add, then every cut) reproduce exactly.

No Qt here: the page runs `preview` and `write` off the GUI thread and shows the results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
Shape = tuple[list[tuple[float, float]], str]  # points in scene pixels, kind (shape_order kinds)


def mask_size(root: Path, ring: str, frame: int) -> tuple[int, int]:
    """(w, h) of the frame's mask grid: the ML image, where the mask stage fills prompt polygons
    (and the final mask's size, where per-frame cuts are filled)."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    proj = Project.open(root)
    r = next(r for r in load_grouping(proj).rings if r.id == ring)
    stem = r.frames[frame]
    fin = mask.ring_dir(proj, ring) / "final" / f"{stem}.png"
    if fin.is_file():
        return mask.ml_size(fin)
    return mask.ml_size(proj.root / mask.frame_index(proj)[stem].ml)


def ring_anchor_frames(root: Path, ring: str) -> list[int]:
    """The ring's anchor frames: from its prompts, or (no prompts yet: a fresh ring) the frames
    the anchor editor starts with (frame 0 and half a turn later; one frame in image mode)."""
    from turntable2mesh.core import prompts as P
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages.group import load_grouping

    proj = Project.open(root)
    rp = P.load(proj, ring)
    if rp is not None:
        return [a.frame for a in rp.anchors]
    r = next(r for r in load_grouping(proj).rings if r.id == ring)
    return P.default_anchor_frames(len(r.frames), r.mode)


@dataclass
class FirstPreview:
    """S on a ring with no prompts yet: nothing to re-mask or compare (the ring has no masks);
    the anchor frames are previewed live, and Y writes the ring's first prompts."""

    ring: str
    prompts: Any
    staging: Any = None
    rows: list = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    first: bool = True


@dataclass
class CutSession:
    root: Path
    ring: str
    frame: int
    lock: Path | None = None
    preview: Any = None  # saves.Preview while one is staged
    saves: list[str] = field(default_factory=list)

    def take_lock(self) -> str | None:
        """Hold the ring's lock as a per-frame cut does; None when held, else why not."""
        from turntable2mesh.core import picker_lock
        from turntable2mesh.core.project import Project

        if self.lock is not None:
            return None
        try:
            self.lock = picker_lock.acquire(Project.open(self.root), "frame_cut", self.ring)
        except picker_lock.PickerBusy as e:
            return str(e)
        return None

    def release(self) -> None:
        from turntable2mesh.core import picker_lock

        if self.lock is not None:
            picker_lock.release(self.lock)
            self.lock = None

    def stem(self) -> str:
        from turntable2mesh.core.project import Project
        from turntable2mesh.stages.group import load_grouping

        r = next(r for r in load_grouping(Project.open(self.root)).rings if r.id == self.ring)
        return r.frames[self.frame]

    def to_full(self, shapes: list[list[tuple[float, float]]],
                scene_size: tuple[int, int]) -> list[list[tuple[float, float]]]:  # fmt: skip
        """Canvas shapes (scene pixels) -> the frame's full-resolution pixels, the frame of
        reference of per-frame cuts (the scene is the proxy's size when there is no fullres
        export)."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import frame_cut as FCut

        full = FCut.full_size(Project.open(self.root), self.stem())
        return FCut.to_full(shapes, scene_size, full)

    def cut_polys(self, shapes: list[Shape], scene_size: tuple[int, int]) -> list:
        """The canvas's cut and keep shapes (scene pixels, drawing order) resolved on the mask's
        grid (a later shape wins) -> the cut as full-resolution polygons. ValueError when the
        keep shapes take back all of it."""
        from turntable2mesh.app import shape_order as S

        msize = mask_size(self.root, self.ring, self.frame)
        order = [(S.scale([pts], scene_size, msize)[0], kind) for pts, kind in shapes]
        cut = S.resolve(order, msize, S.FRAME_CUT)["framecut"]
        if not cut:
            raise ValueError("keep shapes cover every cut")
        return self.to_full(S.scale(cut, msize, scene_size), scene_size)

    def stage(self, polys: list[list[tuple[float, float]]]) -> Any:
        """The preview (worker thread) of resolved cut polygons (full-resolution pixels,
        `cut_polys`). Raises ValueError (e.g. the cut removes nothing)."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import frame_cut as FCut

        if self.lock is None:
            raise ValueError("the ring's lock isn't held")
        pv = FCut.stage_cut(Project.open(self.root), self.ring, self.frame, polys,
                            note="edit canvas")  # fmt: skip
        self.preview = pv
        return pv

    def after_mask(self) -> Path | None:
        """The previewed frame's final mask in the staging copy."""
        if self.preview is None or self.preview.staging is None:
            return None
        from turntable2mesh.stages import mask

        p = mask.ring_dir(self.preview.staging, self.ring) / "final" / f"{self.stem()}.png"
        return p if p.is_file() else None

    def discard(self) -> None:
        """Back to editing: the staging copy goes, the shapes stay."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import frame_cut as FCut

        if self.preview is not None:
            FCut.discard(Project.open(self.root), self.preview)
            self.preview = None

    def write(self) -> str:
        """Write the staged preview (worker thread): snapshot, then the save. Returns the save
        id. Raises ValueError for a refused preview."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import frame_cut as FCut

        pv = self.preview
        if pv is None:
            raise ValueError("nothing previewed")
        if pv.refused:
            raise ValueError("; ".join(pv.refused))
        res = FCut.commit_cut(Project.open(self.root), pv)
        self.preview = None
        self.saves.append(res.save_id)
        log.info("edit canvas: per-frame cut on %s f%d written (%s)", self.ring, self.frame,
                 res.save_id)  # fmt: skip
        return res.save_id

    def close(self) -> None:
        """The page goes away or the edit is dropped: nothing written for unsaved shapes."""
        try:
            self.discard()
        finally:
            self.release()


@dataclass
class LassoSession:
    """Lasso add / cut with SAM 2 re-propagation (correction mode), behind today's correction
    picker's rules: the ring's lock (mode correct) from the first shape; the preview re-masks
    the ring in a staging copy (`correction.stage_edit`) and is refused when a frame outside the
    propagation window would change (CP7c); a write snapshots first (`commit_edit`), undo by hash;
    anchor frames are refused (anchor edits stay in the picker until the anchor tools move in).
    Shapes are (points in scene pixels, cut?) and become fractions of the frame."""

    root: Path
    ring: str
    frame: int
    gpu: int = 0
    remask: Any = None  # correction.Remask; default: SAM 2 on `gpu` (tests pass a fake)
    lock: Path | None = None
    preview: Any = None
    saves: list[str] = field(default_factory=list)
    # correction clicks on this (non-anchor) frame, as the correction picker takes them:
    # ((x, y) as fractions of the frame, positive?), in the order placed
    clicks: list[tuple[tuple[float, float], bool]] = field(default_factory=list)

    def add_click(self, x: float, y: float, positive: bool, size: tuple[int, int]) -> None:
        from turntable2mesh.core import prompts as P

        self.clicks.append((P.to_frac([(x, y)], size)[0], positive))

    def undo_click(self) -> bool:
        if not self.clicks:
            return False
        self.clicks.pop()
        return True

    def markers(self, size: tuple[int, int]) -> list[tuple[float, float, str]]:
        """The frame's saved correction clicks and the new ones, to draw (pos / neg)."""
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project

        w, h = size
        out = []
        rp = P.load(Project.open(self.root), self.ring)
        for c in rp.corrections if rp else []:
            if c.frame == self.frame and c.source == "user":
                out += [(x * w, y * h, "pos") for x, y in c.pos]
                out += [(x * w, y * h, "neg") for x, y in c.neg]
        out += [(x * w, y * h, "pos" if pos else "neg") for (x, y), pos in self.clicks]
        return out

    def take_lock(self) -> str | None:
        from turntable2mesh.core import picker_lock
        from turntable2mesh.core.project import Project

        if self.lock is not None:
            return None
        if self.is_anchor():
            return f"frame {self.frame} is an anchor. Use anchor edits."
        try:
            self.lock = picker_lock.acquire(Project.open(self.root), "correct", self.ring)
        except picker_lock.PickerBusy as e:
            return str(e)
        return None

    def release(self) -> None:
        from turntable2mesh.core import picker_lock

        if self.lock is not None:
            picker_lock.release(self.lock)
            self.lock = None

    def is_anchor(self) -> bool:
        return self.frame in ring_anchor_frames(self.root, self.ring)

    def stem(self) -> str:
        return CutSession(self.root, self.ring, self.frame).stem()

    def new_prompts(self, shapes: list[tuple[list[tuple[float, float]], bool]],
                    scene_size: tuple[int, int]) -> Any:  # fmt: skip
        """The ring's prompts with this frame's user correction plus the shapes, resolved in
        drawing order: the frame's saved lassos first (adds, then cuts: their own rule), then the
        new shapes; a later shape wins where they overlap."""
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        proj = Project.open(self.root)
        rp = P.load(proj, self.ring)
        if rp is None:
            raise ValueError(f"{self.ring} has no anchors. Place them first.")
        ed = C.CorrectionEditor.from_prompts(rp, len(C.ring_stems(proj, self.ring)))
        ed.goto(self.frame)
        w = ed.work
        if shapes:
            msize = mask_size(self.root, self.ring, self.frame)
            w.lasso, w.cut = resolve_lassos(w.lasso, w.cut, shapes, scene_size, msize)
        w.pos = list(w.pos) + [pt for pt, pos in self.clicks if pos]
        w.neg = list(w.neg) + [pt for pt, pos in self.clicks if not pos]
        return ed.to_prompts(rp)

    def only_prompts(self, shapes: list[tuple[list[tuple[float, float]], bool]],
                     scene_size: tuple[int, int]) -> Any:  # fmt: skip
        """The ring's prompts with the shapes and clicks added to this frame's frame-only fix
        ("This frame"), resolved after the fix's saved lassos; the frame's ordinary correction
        stays as it is."""
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project

        rp = P.load(Project.open(self.root), self.ring)
        if rp is None:
            raise ValueError(f"{self.ring} has no anchors. Place them first.")
        mine = [c for c in rp.corrections if c.frame == self.frame and c.source == "user"]
        old = next((c for c in mine if c.only_frame), None)
        if old is not None:
            w = old.model_copy(deep=True)
        else:
            w = P.Correction(frame=self.frame, source="user", only_frame=True)
        if shapes:
            msize = mask_size(self.root, self.ring, self.frame)
            w.lasso, w.cut = resolve_lassos(w.lasso, w.cut, shapes, scene_size, msize)
        w.pos = list(w.pos) + [pt for pt, pos in self.clicks if pos]
        w.neg = list(w.neg) + [pt for pt, pos in self.clicks if not pos]
        keep = [c for c in rp.corrections if c is not old]
        return rp.model_copy(update={"corrections": [*keep, w]})

    def stage(self, shapes: list[tuple[list[tuple[float, float]], bool]],
              scene_size: tuple[int, int], only: bool = False) -> Any:  # fmt: skip
        """The preview (worker thread): the ring re-masked in a staging copy. With `only`, the
        edit is a frame-only fix: it may change this frame and nothing else."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        if self.lock is None:
            raise ValueError("the ring's lock isn't held")
        new = (self.only_prompts if only else self.new_prompts)(shapes, scene_size)
        remask = self.remask or C.default_remask(self.gpu)
        self.preview = C.stage_edit(Project.open(self.root), self.ring, self.frame, remask,
                                    new=new, only=only)  # fmt: skip
        return self.preview

    def after_mask(self) -> Path | None:
        return CutSession.after_mask(self)  # type: ignore[arg-type]

    def discard(self) -> None:
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        if self.preview is not None:
            C.discard_staging(Project.open(self.root), self.preview)
            self.preview = None

    def write(self) -> str:
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        pv = self.preview
        if pv is None:
            raise ValueError("nothing previewed")
        if pv.refused:
            raise ValueError("; ".join(pv.refused))
        res = C.commit_edit(Project.open(self.root), pv)
        self.preview = None
        self.saves.append(res.save_id)
        log.info("edit canvas: lasso on %s f%d written (%s)", self.ring, self.frame, res.save_id)
        return res.save_id

    def close(self) -> None:
        try:
            self.discard()
        finally:
            self.release()


@dataclass
class AnchorSession:
    """Anchor edits in the canvas (S10a): SAM 2 clicks (W), lassos on anchor frames, moving the
    second anchor (Alt+Left/Right), behind the anchor picker's rules (`picker.editor.Editor`):

    - a ring opens with exactly the points it has stored, never pre-filled from another ring
      (fix-page-flow, 2026-12-11: copies that appeared on the first click mixed with the owner's
      points and blocked Save until V); V copies the points of the nearest ring with points
      (`template_rings`) onto an empty anchor, only when asked, and they count as the owner's;
    - a ring with masks is saved only with every anchor placed (both anchors required); a ring
      with no masks yet can be saved one anchor at a time (Process waits for the rest);
    - the first anchor (frame 0) stays where it is; moving the other clears it (its prompts
      belong to a view), and undo brings it back;
    - the ring's lock (mode anchor) from the first edit; a ring's first prompts are written
      straight away (nothing to compare or snapshot); with masks, S re-masks the whole ring in a
      staging copy (`correction.stage_edit(anchors=True)`, no window: an anchor conditions the
      whole ring), Y writes with a snapshot first, undo by hash.
    Coordinates come in as scene pixels with the scene size and are stored as fractions."""

    root: Path
    ring: str
    gpu: int = 0
    remask: Any = None
    lock: Path | None = None
    preview: Any = None
    ed: Any = None
    saves: list[str] = field(default_factory=list)
    copy_from: Any = None  # the nearest ring's prompts V can copy from (RingPrompts), or None
    loaded: Any = None  # the ring's prompts as stored when the session opened (or None)

    def _project(self):
        from turntable2mesh.core.project import Project

        return Project.open(self.root)

    def open(self) -> str | None:
        """Take the ring's lock and load its anchors as stored (an empty ring starts empty);
        None, else why not."""
        from turntable2mesh.core import picker_lock
        from turntable2mesh.core import prompts as P
        from turntable2mesh.picker.editor import Editor, template_rings
        from turntable2mesh.stages.group import load_grouping

        if self.ed is not None:
            return None
        proj = self._project()
        rings = load_grouping(proj).rings
        i = next(k for k, r in enumerate(rings) if r.id == self.ring)
        r = rings[i]
        rp = P.load(proj, self.ring)
        for tid in template_rings(rings, i):
            template = P.load(proj, tid)
            if template is not None and template.anchors:
                self.copy_from = template
                break
        try:
            self.lock = picker_lock.acquire(proj, "anchor", self.ring)
        except picker_lock.PickerBusy as e:
            return str(e)
        self.loaded = rp
        self.ed = Editor.for_ring(self.ring, len(r.frames), r.mode, rp)  # never pre-filled
        log.info("anchor edit on %s opened: %s stored point(s)%s", self.ring,
                 sum(len(a.pos) + len(a.neg) for a in self.ed.anchors),
                 f"; V can copy from {self.copy_from.ring}" if self.copy_from else "")  # fmt: skip
        return None

    def copy_points(self, frame: int) -> int:
        """V: the nearest ring's points onto this anchor when it has none (one undo step);
        returns how many were copied (0: the anchor has points, or there is no ring to copy)."""
        k = self._k(frame)
        a = self.ed.anchors[k]
        if not a.empty or self.copy_from is None:
            return 0
        src = self.copy_from.anchors[min(k, len(self.copy_from.anchors) - 1)]
        self.ed._snapshot(k)
        a = self.ed.anchors[k]
        a.pos, a.neg = list(src.pos), list(src.neg)
        return len(a.pos) + len(a.neg)

    def has_masks(self) -> bool:
        """The ring has masks already (a save re-masks it), as against a ring not masked yet."""
        from turntable2mesh.stages import mask

        final = mask.ring_dir(self._project(), self.ring) / "final"
        return final.is_dir() and any(final.glob("*.png"))

    def anchor_index(self, frame: int) -> int | None:
        return next((k for k, a in enumerate(self.ed.anchors) if a.frame == frame), None)

    def anchor_frames(self) -> list[int]:
        return [a.frame for a in self.ed.anchors]

    def _k(self, frame: int) -> int:
        k = self.anchor_index(frame)
        if k is None:
            raise ValueError(f"Frame {frame} isn't an anchor ({self.anchor_frames()}).")
        return k

    def click(self, frame: int, x: float, y: float, positive: bool,
              size: tuple[int, int]) -> None:  # fmt: skip
        self.ed.add_click(self._k(frame), x, y, positive, size)

    def lasso(self, frame: int, poly: list[tuple[float, float]], size: tuple[int, int],
              cut: bool = False) -> None:  # fmt: skip
        """A lasso on an anchor frame, resolved with the anchor's lassos so far (a later shape
        wins); one undo step, like the picker's."""
        k = self._k(frame)
        if len(poly) < 3:
            return
        a = self.ed.anchors[k]
        before = (list(a.lasso), list(a.cut))
        self.ed.add_lasso(k, poly, size, cut=cut)  # the undo snapshot, then the shape
        a = self.ed.anchors[k]
        a.lasso, a.cut = resolve_lassos(*before, [(poly, cut)], size,
                                        mask_size(self.root, self.ring, frame))  # fmt: skip

    def confirm(self) -> int:
        return self.ed.confirm_prefilled()

    def clear(self, frame: int) -> None:
        """Clear the anchor on `frame` (its clicks and lassos; Delete, like the picker's): it
        then needs a click or lasso again before the ring can be saved. U brings it back."""
        self.ed.clear(self._k(frame))

    def move(self, frame: int, delta: int) -> int:
        """Move the anchor shown on `frame` by `delta` frames; returns its new frame. The first
        anchor doesn't move (ValueError)."""
        k = self._k(frame)
        if k == 0:
            raise ValueError("First anchor stays. Move the other one.")
        self.ed.move_anchor(k, delta)
        return self.ed.anchors[k].frame

    def undo(self) -> int | None:
        return self.ed.undo()

    def markers(self, frame: int, size: tuple[int, int]) -> list[tuple[float, float, str]]:
        """The clicks to draw on `frame`: (x, y, kind), kind = pos / neg (the owner's) or
        pre-pos / pre-neg (pre-filled, unconfirmed: drawn hollow)."""
        k = self.anchor_index(frame)
        if k is None:
            return []
        pp, pn, op, on = self.ed.split_clicks(k)
        w, h = size
        out = []
        for pts, kind in ((pp, "pre-pos"), (pn, "pre-neg"), (op, "pos"), (on, "neg")):
            out += [(fx * w, fy * h, kind) for fx, fy in pts]
        return out

    def save_refusal(self) -> str | None:
        """Why the anchors can't be saved now, or None."""
        if self.ed.unconfirmed:
            return f"{self.ed.unconfirmed} copied points. V confirms."
        empty = [a.frame for a in self.ed.anchors if a.empty]
        if len(empty) == len(self.ed.anchors):
            return f"No points yet. Click the object on frame {empty[0]}."
        if empty and not self.has_masks():
            return None  # a ring not masked yet: saved one anchor at a time
        if empty:
            where = " and ".join(f"frame {f}" for f in empty)
            return f"Other anchor needs points ({where}). N jumps."
        return None

    def stage(self) -> Any:
        """The preview (worker thread). A ring with no prompts yet gets a `FirstPreview` (no
        masks to re-mask; the page shows the anchor frames' live previews) and Y writes its first
        prompts. Raises ValueError when refused."""
        from turntable2mesh.core import prompts as P
        from turntable2mesh.picker import correction as C

        why = self.save_refusal()
        if why:
            raise ValueError(why)
        proj = self._project()
        new = self.ed.to_prompts()
        old = P.load(proj, self.ring)
        if old is None or not self.has_masks():  # no masks to re-mask: the prompts alone
            self.preview = FirstPreview(self.ring, new)
            return self.preview
        edited = C.edited_anchor_frames(old, new) or [new.anchors[0].frame]
        remask = self.remask or C.default_remask(self.gpu)
        self.preview = C.stage_edit(proj, self.ring, edited[0], remask, new=new, anchors=True)
        return self.preview

    def write(self) -> str:
        from turntable2mesh.core import prompts as P
        from turntable2mesh.picker import correction as C

        pv = self.preview
        if pv is None:
            raise ValueError("nothing previewed")
        if pv.refused:
            raise ValueError("; ".join(pv.refused))
        proj = self._project()
        if getattr(pv, "first", False):  # a ring not masked yet: its prompts alone
            now = P.load(proj, self.ring)
            was = self.loaded
            same = (now is None and was is None) or (
                now is not None and was is not None and now.model_dump() == was.model_dump()
            )
            if not same:
                raise ValueError(f"{self.ring} changed meanwhile. Discard, start again.")
            P.save(proj, pv.prompts)
            self.loaded = P.load(proj, self.ring)
            self.preview = None
            self.ed.dirty = False
            log.info("edit canvas: anchors of %s written (no masks yet)", self.ring)
            return "first"
        res = C.commit_edit(proj, pv)
        C.discard_staging(proj, pv)
        self.preview = None
        self.ed.dirty = False
        self.saves.append(res.save_id)
        log.info("edit canvas: anchors of %s written (%s)", self.ring, res.save_id)
        return res.save_id

    def discard(self) -> None:
        from turntable2mesh.picker import correction as C

        if self.preview is not None:
            if not getattr(self.preview, "first", False):
                C.discard_staging(self._project(), self.preview)
            self.preview = None

    def live_prompt(self, frame: int, size: tuple[int, int]) -> dict | None:
        """The anchor on `frame` as a SAM 2 prompt in pixels of `size` (the ML image), or None
        when it has no clicks or lassos yet."""
        from turntable2mesh.stages.mask import prompt_px

        k = self.anchor_index(frame)
        if k is None or self.ed.anchors[k].empty:
            return None
        return prompt_px(self.ed.anchors[k], size)

    def close(self) -> None:
        try:
            self.discard()
        finally:
            if self.lock is not None:
                from turntable2mesh.core import picker_lock

                picker_lock.release(self.lock)
                self.lock = None


@dataclass
class CandidateSession:
    """An autofix suggestion for one frame, decided in the canvas as the correction picker does
    (A / R): the ring's lock (mode correct); the preview re-masks the ring in a staging copy with
    the suggestion used (accept) or turned down (reject) (`correction.stage_edit(decision=…)`);
    a write snapshots first, undo by hash."""

    root: Path
    ring: str
    frame: int
    gpu: int = 0
    remask: Any = None
    lock: Path | None = None
    preview: Any = None
    accept: bool | None = None
    saves: list[str] = field(default_factory=list)

    def candidate(self) -> dict | None:
        """The frame's pending suggestion ({"candidate": mask path, ...}) or None."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        return C.pending_candidate(Project.open(self.root), self.ring, self.frame)

    def candidate_mask(self) -> Path | None:
        c = self.candidate()
        return Path(self.root) / c["candidate"] if c and c.get("candidate") else None

    def take_lock(self) -> str | None:
        from turntable2mesh.core import picker_lock
        from turntable2mesh.core.project import Project

        if self.lock is not None:
            return None
        try:
            self.lock = picker_lock.acquire(Project.open(self.root), "correct", self.ring)
        except picker_lock.PickerBusy as e:
            return str(e)
        return None

    def stem(self) -> str:
        return CutSession(self.root, self.ring, self.frame).stem()

    def stage(self, accept: bool) -> Any:
        """The preview (worker thread) of using the suggestion (accept) or keeping the current
        mask (reject)."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        if self.lock is None:
            raise ValueError("the ring's lock isn't held")
        remask = self.remask or C.default_remask(self.gpu)
        self.accept = accept
        self.preview = C.stage_edit(Project.open(self.root), self.ring, self.frame, remask,
                                    decision=accept)  # fmt: skip
        return self.preview

    def after_mask(self) -> Path | None:
        return CutSession.after_mask(self)  # type: ignore[arg-type]

    def discard(self) -> None:
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        if self.preview is not None:
            C.discard_staging(Project.open(self.root), self.preview)
            self.preview = None

    def write(self) -> str:
        from turntable2mesh.core.project import Project
        from turntable2mesh.picker import correction as C

        pv = self.preview
        if pv is None:
            raise ValueError("nothing previewed")
        if pv.refused:
            raise ValueError("; ".join(pv.refused))
        res = C.commit_edit(Project.open(self.root), pv)
        self.preview = None
        self.saves.append(res.save_id)
        log.info("edit canvas: suggestion on %s f%d %s (%s)", self.ring, self.frame,
                 "used" if self.accept else "turned down", res.save_id)  # fmt: skip
        return res.save_id

    def close(self) -> None:
        try:
            self.discard()
        finally:
            if self.lock is not None:
                from turntable2mesh.core import picker_lock

                picker_lock.release(self.lock)
                self.lock = None


def resolve_lassos(
    lasso: list,
    cut: list,
    shapes: list[tuple[list[tuple[float, float]], bool]],
    scene_size: tuple[int, int],
    msize: tuple[int, int],
) -> tuple[list, list]:
    """A frame prompt's stored lassos and cuts (fractions; their rule: every add, then every cut)
    followed by new shapes (scene pixels, cut?) in drawing order -> the resolved lasso and cut
    lists (fractions of the mask grid), a later shape winning where they overlap."""
    from turntable2mesh.app import shape_order as S
    from turntable2mesh.core import prompts as P

    order = [(P.to_px(p, msize), "add") for p in lasso] + [(P.to_px(p, msize), "cut") for p in cut]
    order += [(S.scale([pts], scene_size, msize)[0], "cut" if c else "add") for pts, c in shapes]
    res = S.resolve(order, msize, S.LASSO)
    return ([P.to_frac(p, msize) for p in res["add"]], [P.to_frac(p, msize) for p in res["cut"]])
