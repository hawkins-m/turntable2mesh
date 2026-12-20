"""Prompt editing logic for the picker, independent of any window (unit-tested)."""

from __future__ import annotations

from dataclasses import dataclass, field

from turntable2mesh.core import prompts as P


def template_rings(rings: list, i: int) -> list[str]:
    """Ring ids whose clicks can pre-fill ring i, best first: earlier rings of the same side
    (nearest first), then the rings it `continues` across a split made by a camera height change
    alone. A flip or a clean plate leaves no `continues`, so those rings start empty."""
    ring = rings[i]
    out = [r.id for r in reversed(rings[:i]) if r.side == ring.side and r.mode == ring.mode]
    by_id = {r.id: r for r in rings}
    seen = {ring.id, *out}
    nxt = by_id.get(ring.continues)
    while nxt is not None and nxt.id not in seen and nxt.mode == ring.mode:
        out.append(nxt.id)
        seen.add(nxt.id)
        nxt = by_id.get(nxt.continues)
    return out


@dataclass
class Editor:
    """Edits the anchors of one ring. Coordinates come in as pixels of the shown frame and are
    stored as fractions. Every edit can be undone.

    Clicks pre-filled from another ring are unconfirmed until the owner confirms them all
    (`confirm_prefilled`, one key in the picker) or replaces them (clearing the anchor, or
    moving it to another frame, removes its pre-filled clicks). `pre` holds, per anchor, how
    many of the first positive and negative clicks are still unconfirmed pre-fills (the
    owner's own clicks are appended after them). A ring with unconfirmed clicks can't save."""

    ring: str
    n_frames: int
    anchors: list[P.FramePrompt]
    corrections: list[P.Correction] = field(default_factory=list)
    prefilled_from: str = ""
    pre: dict[int, tuple[int, int]] = field(default_factory=dict)
    # (anchor, its state before the edit, its unconfirmed pre-fills before, edit replaced them)
    _undo: list[tuple[int, P.FramePrompt, tuple[int, int] | None, bool]] = field(
        default_factory=list
    )
    dirty: bool = False
    detached: list[dict] = field(default_factory=list)  # parked clicks (format 2), kept as they are

    @classmethod
    def for_ring(
        cls,
        ring: str,
        n_frames: int,
        mode: str,
        rp: P.RingPrompts | None,
        template: P.RingPrompts | None = None,
    ) -> Editor:
        if rp is not None:
            return cls(
                ring,
                n_frames,
                [a.model_copy(deep=True) for a in rp.anchors],
                list(rp.corrections),
                detached=list(rp.detached),
            )
        frames = P.default_anchor_frames(n_frames, mode)
        if template is not None and template.anchors:
            # same side, previous ring: reuse its clicks (spike 0.3: reuse holds for some rings
            # and not others, so they are shown for checking, never accepted silently)
            anchors = []
            for k, f in enumerate(frames):
                src = template.anchors[min(k, len(template.anchors) - 1)]
                anchors.append(P.FramePrompt(frame=f, pos=list(src.pos), neg=list(src.neg)))
            pre = {k: (len(a.pos), len(a.neg)) for k, a in enumerate(anchors) if a.pos or a.neg}
            return cls(ring, n_frames, anchors, prefilled_from=template.ring, pre=pre, dirty=True)
        return cls(ring, n_frames, [P.FramePrompt(frame=f) for f in frames])

    def _snapshot(self, k: int, replaces: bool = False) -> None:
        self._undo.append((k, self.anchors[k].model_copy(deep=True), self.pre.get(k), replaces))
        self.dirty = True

    @property
    def unconfirmed(self) -> int:
        """Pre-filled clicks not yet confirmed or replaced, over all anchors."""
        return sum(p + n for p, n in self.pre.values())

    def confirm_prefilled(self) -> int:
        """The owner has checked the pre-filled clicks: all of them now count as theirs.
        Returns how many were confirmed."""
        n = self.unconfirmed
        self.pre.clear()
        # undoing a later click keeps them confirmed; undoing a clear or move made before this
        # brings back clicks the owner never confirmed, so those stay unconfirmed
        self._undo = [(k, a, p if r else None, r) for k, a, p, r in self._undo]
        return n

    def split_clicks(self, k: int) -> tuple[list, list, list, list]:
        """Anchor k's clicks as (pre-filled +, pre-filled -, own +, own -), in fractions."""
        a = self.anchors[k]
        p, n = self.pre.get(k, (0, 0))
        return a.pos[:p], a.neg[:n], a.pos[p:], a.neg[n:]

    def add_click(self, k: int, x: float, y: float, positive: bool, size: tuple[int, int]) -> None:
        self._snapshot(k)
        pt = P.to_frac([(x, y)], size)[0]
        a = self.anchors[k]
        (a.pos if positive else a.neg).append(pt)

    def add_lasso(
        self, k: int, poly: list[tuple[float, float]], size: tuple[int, int], cut: bool = False
    ) -> None:
        """Add a lasso polygon to anchor k: added to the mask, or cut out of it (cut=True)."""
        if len(poly) < 3:
            return
        self._snapshot(k)
        a = self.anchors[k]
        (a.cut if cut else a.lasso).append(P.to_frac(poly, size))

    def clear(self, k: int) -> None:
        self._snapshot(k, replaces=True)
        a = self.anchors[k]
        self.anchors[k] = P.FramePrompt(frame=a.frame)
        self.pre.pop(k, None)  # deleting the pre-filled clicks counts as dealing with them

    def move_anchor(self, k: int, delta: int) -> None:
        """Move an anchor to another frame (its prompts are cleared: they belong to a view)."""
        if k == 0:
            return  # frame 0 stays the first anchor
        self._snapshot(k, replaces=True)
        f = (self.anchors[k].frame + delta) % self.n_frames
        others = {a.frame for i, a in enumerate(self.anchors) if i != k}
        while f in others:
            f = (f + (1 if delta >= 0 else -1)) % self.n_frames
        self.anchors[k] = P.FramePrompt(frame=f)
        self.pre.pop(k, None)

    def undo(self) -> int | None:
        if not self._undo:
            return None
        k, prev, pre, _ = self._undo.pop()
        self.anchors[k] = prev
        if pre:  # undoing a clear or move brings the pre-filled clicks back unconfirmed
            self.pre[k] = pre
        else:
            self.pre.pop(k, None)
        self.dirty = True
        return k

    def to_prompts(self) -> P.RingPrompts:
        return P.RingPrompts(
            ring=self.ring,
            anchors=self.anchors,
            corrections=self.corrections,
            detached=self.detached,
        )
