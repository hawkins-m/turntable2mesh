"""Edits of grouping.toml that keep its comments.

The Groups screen's edits (merge rings, split a ring at a frame, exclude a frame or put it back,
mark or unmark a clean plate) all come here through `turntable2mesh group-edit`, so the CLI, the
app and scripts make the same change. Each edit:

1. rewrites only the lines it has to (a ring's `frames = [...]` and `# N frames` lines, the keys
   it changes, whole blocks it adds or removes), so the user's comments stay where they are;
2. validates the result with the same parser as a hand edit (`group.parse_grouping`);
3. sets `confirmed = false` (the user confirms the new grouping);
4. backs the file up first (`grouping.toml.bak-<time>`, as `group --regroup` does).

Clicks and per-frame cuts are keyed by photo (format 2, `core/prompts.py`), so positions within a
ring follow by themselves. An edit converts any format-1 file first (under the grouping as it
still is), then moves only the entries whose photo now belongs to another ring: a merged-away
ring's anchors become corrections on the same photos of the survivor; a split's second half takes
its clicks to the new ring, which then needs its own anchors. A photo that leaves every ring keeps
its clicks parked in its ring's file; they come back when it is put back. Every click file is
backed up first (`<ring>.json.bak-<time>`). A merge of rings recorded at different heights that
measure alike needs the user's go-ahead (`confirm`).

Merging is for one ring split by a pause at the same camera height: rings at different heights
are refused (the grouping step's camera-position distance and the measured elevations decide).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import atomic_write_text
from turntable2mesh.core.project import Project
from turntable2mesh.stages.group import (
    GroupError,
    Grouping,
    _q,
    _ranges,
    parse_grouping,
)
from turntable2mesh.stages.ingest import Frame, load_frames

log = logging.getLogger(__name__)

HEADER = re.compile(r"^\s*\[\[\s*([A-Za-z_]+)\s*\]\]\s*(#.*)?$")
COUNT = re.compile(r"^# \d+ frames( \([^)]*\))?")
RING_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
INLINE = re.compile(r'^\s*\w+\s*=\s*(?:"[^"]*"|\[[^\]]*\]|[^"#\[]*?)\s*#\s*(.*)$')


class EditError(GroupError):
    """An edit that can't be made (the message says why, in plain words)."""


class NeedsRing(EditError):
    """The frame sits between two rings (or next to none): the caller must name the ring."""

    def __init__(self, msg: str, choices: list[str]) -> None:
        super().__init__(msg)
        self.choices = choices


class ConfirmNeeded(EditError):
    """The edit needs the user's go-ahead; repeat it with confirm=True."""


# --- the file as blocks -----------------------------------------------------------------


@dataclass
class Block:
    """One `[[ring]]` / `[[aid]]` / `[[excluded]]` table with its comments.

    lead: comment lines directly above the header; body: the header up to (not including) the
    first blank line, so a ring's trailing comments are its own (as the Groups screen reads them);
    tail: the blank line and anything loose after it, up to the next block's lead."""

    kind: str
    lead: list[str] = field(default_factory=list)
    body: list[str] = field(default_factory=list)
    tail: list[str] = field(default_factory=list)

    def key_line(self, key: str) -> int | None:
        pat = re.compile(rf"^\s*{re.escape(key)}\s*=")
        return next((k for k, ln in enumerate(self.body) if pat.match(ln)), None)

    def get(self, key: str) -> object:
        k = self.key_line(key)
        if k is None:
            return None
        return tomllib.loads(self.body[k].strip()).get(key)

    def set(self, key: str, value: str) -> None:
        """Set `key = value` (value already TOML), in place or after the last key line."""
        k = self.key_line(key)
        if k is not None:
            self.body[k] = f"{key} = {value}"
            return
        last = max(i for i, ln in enumerate(self.body) if i == 0 or "=" in ln.split("#")[0])
        self.body.insert(last + 1, f"{key} = {value}")

    def drop(self, key: str) -> None:
        k = self.key_line(key)
        if k is not None:
            del self.body[k]

    def comments(self) -> list[str]:
        """Comment lines, plus comments at the end of key lines (`frames = [...]  # blurry`)."""
        out = list(self.lead)
        for ln in self.body:
            if ln.lstrip().startswith("#"):
                out.append(ln)
            elif m := INLINE.match(ln):
                out.append("# " + m.group(1))
        return out

    def lines(self) -> list[str]:
        return self.lead + self.body + self.tail


def split_blocks(text: str) -> tuple[list[str], list[Block]]:
    """(top-level lines, blocks). Joining them gives the text back unchanged."""
    lines = text.splitlines()
    heads = [i for i, ln in enumerate(lines) if HEADER.match(ln)]
    starts = []
    prev = -1
    for h in heads:
        s = h
        while s - 1 > prev and lines[s - 1].lstrip().startswith("#"):
            s -= 1
        starts.append(s)
        prev = h
    top = lines[: starts[0]] if heads else lines
    blocks = []
    for n, h in enumerate(heads):
        end = starts[n + 1] if n + 1 < len(heads) else len(lines)
        region = lines[h:end]
        blank = next((k for k, ln in enumerate(region) if not ln.strip()), len(region))
        blocks.append(
            Block(
                kind=HEADER.match(lines[h]).group(1),
                lead=lines[starts[n] : h],
                body=region[:blank],
                tail=region[blank:],
            )
        )
    return top, blocks


def join_blocks(top: list[str], blocks: list[Block]) -> str:
    out = list(top)
    for b in blocks:
        out += b.lines()
    return "\n".join(out).rstrip("\n") + "\n"


# --- the edit -----------------------------------------------------------------------------


@dataclass
class Edit:
    """A planned edit: the new text, what it does in words, and the clicks it touches."""

    action: str
    text: str
    message: str
    old: Grouping
    new: Grouping
    checks: list[str] = field(default_factory=list)  # questions for the user (plain words)
    moves: list[str] = field(default_factory=list)  # where clicks go (information)
    parked: list[str] = field(default_factory=list)  # clicks kept aside while a photo is out
    renamed: dict[str, str] = field(default_factory=dict)  # ring id -> its new id (rename)

    @property
    def needs_confirm(self) -> bool:
        return bool(self.checks)


class _Doc:
    """The file being edited, with the frame order and the parsed grouping."""

    def __init__(self, text: str, frames: list[Frame]) -> None:
        self.frames = frames
        self.order = {f.stem: k for k, f in enumerate(frames)}
        self.g = parse_grouping(text, frames)
        self.top, self.blocks = split_blocks(text)

    def of(self, kind: str) -> list[Block]:
        return [b for b in self.blocks if b.kind == kind]

    def ring_block(self, rid: str) -> Block:
        for b in self.of("ring"):
            if str(b.get("id")) == rid:
                return b
        raise EditError(f"there is no ring '{rid}'")

    def ring_of(self, stem: str) -> str | None:
        return next((r.id for r in self.g.rings if stem in r.frames), None)

    def check_frame(self, stem: str) -> None:
        if stem not in self.order:
            raise EditError(f"there is no frame '{stem}' in this project")

    def ranges(self, stems: list[str]) -> str:
        idx = sorted(self.order[s] for s in stems)
        return "[" + ", ".join(_q(r) for r in _ranges(idx, self.frames)) + "]"

    def set_frames(self, b: Block, stems: list[str]) -> None:
        b.set("frames", self.ranges(stems))
        if b.kind == "ring":
            for k, ln in enumerate(b.body):
                if COUNT.match(ln):
                    b.body[k] = COUNT.sub(f"# {len(stems)} frames", ln, count=1)
                    break

    def remove(self, b: Block) -> None:
        """Drop a block; loose lines after it (its tail) stay where they were."""
        i = self.blocks.index(b)
        prev = self.blocks[i - 1].tail if i > 0 else self.top
        tail = list(b.tail)
        while tail and not tail[0].strip() and prev and not prev[-1].strip():
            tail.pop(0)  # one blank line between blocks, not two
        prev += tail
        del self.blocks[i]

    def insert_after(self, ref: Block | None, b: Block) -> None:
        """Insert b after ref's body (ref keeps a blank line, b takes ref's tail)."""
        if ref is None:
            if not self.top or self.top[-1].strip():
                self.top.append("")
            self.blocks.insert(0, b)
            return
        b.tail, ref.tail = (ref.tail or [""]), [""]
        self.blocks.insert(self.blocks.index(ref) + 1, b)

    def ring_frames(self, rid: str) -> list[str]:
        return next(r.frames for r in self.g.rings if r.id == rid)

    def neighbour_ring(self, stem: str) -> str:
        """The ring a loose frame belongs with: the ring on both sides of it in capture order,
        or the only ring next to it. Raises if the two sides are different rings."""
        k = self.order[stem]
        before = next((self.ring_of(f.stem) for f in reversed(self.frames[:k])
                       if self.ring_of(f.stem)), None)  # fmt: skip
        after = next((self.ring_of(f.stem) for f in self.frames[k + 1 :]
                      if self.ring_of(f.stem)), None)  # fmt: skip
        if before and after and before != after:
            raise NeedsRing(f"{stem} lies between rings {before} and {after}: say which ring",
                            [before, after])  # fmt: skip
        ring = before or after
        if not ring:
            raise NeedsRing(f"no ring next to {stem}: say which ring", [r.id for r in self.g.rings])
        return ring

    def text(self) -> str:
        top = list(self.top)
        for k, ln in enumerate(top):
            if re.match(r"^\s*confirmed\s*=", ln):
                top[k] = "confirmed = false"
                break
        return join_blocks(top, self.blocks)


def _n(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _strip_hash(ln: str) -> str:
    s = ln.lstrip()
    return s[2:] if s.startswith("# ") else s.lstrip("#")


# --- actions (pure: text in, text out) ---------------------------------------------------


def merge(d: _Doc, a: str, b: str) -> str:
    """Merge rings a and b; the one shot first survives with its id and settings."""
    if a == b:
        raise EditError("pick two different rings to merge")
    ra, rb = d.ring_block(a), d.ring_block(b)
    fa, fb = d.ring_frames(a), d.ring_frames(b)
    if d.order[fb[0]] < d.order[fa[0]]:
        a, b, ra, rb, fa, fb = b, a, rb, ra, fb, fa
    lo, hi = d.order[fa[-1]], d.order[fb[0]]
    between = sorted({d.ring_of(f.stem) for f in d.frames[lo + 1 : hi]} - {None, a, b})
    if between:
        raise EditError(f"rings {a} and {b} aren't next to each other ({', '.join(between)} "
                        "lies between them); only neighbouring rings can be merged")  # fmt: skip
    if ra.get("mode") == "image" or rb.get("mode") == "image":
        raise EditError("single-frame (image mode) rings can't be merged into a turntable ring")
    d.set_frames(ra, fa + fb)
    was = [f"# (was {b}) {_strip_hash(c)}" for c in rb.comments()]
    note = [f"# merged {_today()}: {a} ({fa[0]}-{fa[-1]}) and {b} ({fb[0]}-{fb[-1]}) are one "
            "ring" + (f". Notes that were {b}'s:" if was else "")] + was  # fmt: skip
    if ra.get("turn") is not None or rb.get("turn") is not None:
        ra.drop("turn")  # the merged ring may close its turn: full unless marked again
        note.append(
            '# turn mark dropped by the merge: set turn = "part" if it still doesn\'t '
            "close its turn"
        )
    ra.body += note
    d.remove(rb)
    for blk in d.of("ring"):
        if blk.get("continues") == b:
            blk.drop("continues") if blk is ra else blk.set("continues", _q(a))
    for blk in d.of("aid"):
        if blk.get("ring") == b:
            blk.set("ring", _q(a))
    return f"merge {b} into {a}: {len(fa) + len(fb)} frames ({fa[0]}-{fb[-1]})"


def split(d: _Doc, ring: str, at: str, new_id: str | None = None) -> tuple[str, str]:
    """Split a ring so that a new ring starts at frame `at`. Returns (message, new id)."""
    d.check_frame(at)
    rb = d.ring_block(ring)
    fr = d.ring_frames(ring)
    if at not in fr:
        raise EditError(f"{at} isn't in ring {ring}")
    k = fr.index(at)
    if k == 0:
        raise EditError(f"{at} is the ring's first frame: pick a frame inside the ring")
    ids = {r.id for r in d.g.rings}
    if new_id is None:
        n = 2
        while f"{ring}_{n}" in ids:
            n += 1
        new_id = f"{ring}_{n}"
    if not RING_ID.match(new_id):
        raise EditError(f"ring ids use letters, digits, '_', '-' and '.' only: '{new_id}'")
    if new_id in ids:
        raise EditError(f"there is already a ring '{new_id}'")
    first, second = fr[:k], fr[k:]
    nb = Block(kind="ring", lead=[f"# split from {ring} at {at} on {_today()}"])
    nb.body = [ln for ln in rb.body if not ln.lstrip().startswith("#")]
    nb.drop("continues")
    nb.set("id", _q(new_id))
    nb.body.append(f"# {len(second)} frames")
    d.set_frames(rb, first)
    d.set_frames(nb, second)
    d.insert_after(rb, nb)
    return (f"split {ring} at {at}: {ring} keeps {len(first)} frames, {new_id} has "
            f"{len(second)}"), new_id  # fmt: skip


def _take_out(d: _Doc, stem: str) -> str:
    """Remove a frame from wherever it is (ring, aid, excluded); returns where it was."""
    rid = d.ring_of(stem)
    if rid:
        fr = [s for s in d.ring_frames(rid) if s != stem]
        if not fr:
            raise EditError(f"{stem} is the only frame of {rid}; the ring can't be emptied")
        d.set_frames(d.ring_block(rid), fr)
        return rid
    for blk, aid in zip(d.of("aid"), d.g.aids, strict=True):
        if stem in aid.frames:
            rest = [s for s in aid.frames if s != stem]
            d.set_frames(blk, rest) if rest else d.remove(blk)
            return aid.kind
    for blk in d.of("excluded"):
        stems = parse_grouping_frames(d, blk)
        if stem in stems:
            rest = [s for s in stems if s != stem]
            d.set_frames(blk, rest) if rest else d.remove(blk)
            return "excluded"
    return "unassigned"


def parse_grouping_frames(d: _Doc, blk: Block) -> list[str]:
    """The stems a block's `frames` list names (ranges expanded)."""
    out: list[str] = []
    stems = [f.stem for f in d.frames]
    for it in blk.get("frames") or []:
        a, _, b = it.partition("-") if it.count("-") == 1 and it not in d.order else (it, "", "")
        out += stems[d.order[a] : d.order[b or a] + 1]
    return out


def _last(d: _Doc, kinds: tuple[str, ...]) -> Block | None:
    hits = [b for b in d.blocks if b.kind in kinds]
    return hits[-1] if hits else None


def exclude(d: _Doc, stem: str, reason: str) -> str:
    d.check_frame(stem)
    if stem in d.g.excluded:
        raise EditError(f"{stem} is excluded already ({d.g.excluded[stem]})")
    reason = reason.strip()
    if not reason:
        raise EditError("say why the frame is left out (the reason is shown on the Groups screen)")
    where = _take_out(d, stem)
    body = ["[[excluded]]", f"frames = [{_q(stem)}]", f"reason = {_q(reason)}"]
    nb = Block(kind="excluded", lead=[f"# excluded on {_today()} (was in {where})"], body=body)
    d.insert_after(_last(d, ("excluded", "aid", "ring")), nb)
    return f"exclude {stem} (now in {where}): {reason}"


def include(d: _Doc, stem: str, ring: str | None = None) -> str:
    """Put an excluded (or unassigned) frame back into a ring."""
    d.check_frame(stem)
    if stem not in d.g.excluded and stem not in d.g.unassigned:
        where = d.ring_of(stem) or "a capture aid"
        raise EditError(f"{stem} isn't excluded (it is in {where})")
    why = d.g.excluded.get(stem, "")
    ring = ring or d.neighbour_ring(stem)
    rb = d.ring_block(ring)
    if rb.get("mode") == "image":
        raise EditError(f"{ring} is a single-frame ring; it can't take another frame")
    _take_out(d, stem)
    d.set_frames(rb, d.ring_frames(ring) + [stem])
    rb.body.append(f"# {stem} put back on {_today()}" + (f" (was excluded: {why})" if why else ""))
    return f"put {stem} back into {ring}" + (f" (it was excluded: {why})" if why else "")


def plate(d: _Doc, stem: str, ring: str | None = None) -> str:
    """Mark a frame as the clean plate serving a ring (by default the ring it was in or next to)."""
    d.check_frame(stem)
    if any(stem in a.frames for a in d.g.aids):
        raise EditError(f"{stem} is a capture aid already")
    serves = ring or d.ring_of(stem) or d.neighbour_ring(stem)
    d.ring_block(serves)
    where = _take_out(d, stem)
    nb = Block(kind="aid", lead=[f"# clean plate marked on {_today()} (was in {where})"],
               body=["[[aid]]", 'kind = "clean_plate"', f"frames = [{_q(stem)}]",
                     f"ring = {_q(serves)}"])  # fmt: skip
    ref = _last(d, ("aid",)) or _last(d, ("ring",))
    d.insert_after(ref, nb)
    return f"mark {stem} as a clean plate for {serves} (now in {where})"


def unplate(d: _Doc, stem: str, ring: str | None = None, reason: str | None = None) -> str:
    """Unmark a clean plate: back into a ring (given, or the one next to it), or excluded."""
    d.check_frame(stem)
    if not any(stem in a.frames and a.kind == "clean_plate" for a in d.g.aids):
        raise EditError(f"{stem} isn't marked as a clean plate")
    if reason is not None:
        _take_out(d, stem)
        d.g = parse_grouping(d.text(), d.frames)  # it is unassigned now
        return exclude(d, stem, reason)
    target = ring or d.neighbour_ring(stem)
    rb = d.ring_block(target)
    _take_out(d, stem)
    d.set_frames(rb, d.ring_frames(target) + [stem])
    rb.body.append(f"# {stem} was a clean plate until {_today()}")
    return f"unmark {stem} as a clean plate and put it into {target}"


def rename(d: _Doc, ring: str, new_id: str) -> str:
    """A ring's new id; `continues` and clean plates that name it follow (its click and cut
    files move with it when the edit is applied)."""
    rb = d.ring_block(ring)
    new_id = new_id.strip()
    if not RING_ID.match(new_id):
        raise EditError(f"ring ids use letters, digits, '_', '-' and '.' only: '{new_id}'")
    if new_id == ring:
        raise EditError(f"{ring} already has that name")
    if new_id in {r.id for r in d.g.rings}:
        raise EditError(f"there is already a ring '{new_id}'")
    rb.set("id", _q(new_id))
    rb.body.append(f"# renamed from {ring} on {_today()}")
    for blk in d.of("ring"):
        if blk.get("continues") == ring:
            blk.set("continues", _q(new_id))
    for blk in d.of("aid"):
        if blk.get("ring") == ring:
            blk.set("ring", _q(new_id))
    return f"rename {ring} to {new_id}"


def relabel(d: _Doc, old: str | None = None, new: str | None = None) -> str:
    """Placement letters: with no names, A, B, C… in shooting order without gaps; else every ring
    of placement `old` gets `new`. Ring ids keep their letters (rename them on their own)."""
    rings = sorted(d.g.rings, key=lambda r: d.order[r.frames[0]])
    sides = list(dict.fromkeys(r.side for r in rings if r.side))
    if old is None:
        letters = [chr(ord("A") + k) if k < 26 else f"Z{k - 25}" for k in range(len(sides))]
        mapping = {s: L for s, L in zip(sides, letters, strict=True) if s != L}
        if not mapping:
            raise EditError("the placement letters already run A, B, C… in shooting order")
    else:
        new = (new or "").strip()
        if old not in sides:
            raise EditError(f"no placement '{old}'")
        if not new or not RING_ID.match(new):
            raise EditError(f"placement letters use letters and digits only: '{new}'")
        if new in sides:
            raise EditError(f"placement '{new}' exists already; pick a free letter")
        mapping = {old: new}
    for blk in d.of("ring"):
        s = blk.get("side")
        if s in mapping:
            blk.set("side", _q(mapping[s]))
    return "relabel placements " + ", ".join(f"{a} to {b}" for a, b in mapping.items())


# --- camera heights (merge) ------------------------------------------------------------

SLIGHT_DEG = 3.0  # elevations this close count as "only slightly different" without photos
SAMPLE = 15  # frames per ring for the position check


def _elevations(project: Project) -> dict[str, float]:
    """Measured camera elevation per proposed ring id (50_reports/grouping/details.json)."""
    from turntable2mesh.stages.group import report_dir

    try:
        d = json.loads((report_dir(project) / "details.json").read_text())
    except (OSError, ValueError):
        return {}
    return {r["id"]: r["elevation_deg"] for r in d.get("rings", [])
            if r.get("elevation_deg") is not None}  # fmt: skip


def _position_distance(project: Project, d: _Doc, a: list[str], b: list[str]) -> float | None:
    """The grouping step's camera-position distance between two rings (median backdrop
    signatures of up to SAMPLE frames each), or None when a proxy is missing."""
    import numpy as np

    from turntable2mesh.stages.group import position_distance, position_signature

    ml = {f.stem: f.ml for f in d.frames}

    def med(stems: list[str]) -> np.ndarray | None:
        pick = stems[:: max(1, len(stems) // SAMPLE)][:SAMPLE]
        paths = [project.root / ml[s] for s in pick if ml.get(s)]
        if len(paths) != len(pick) or not all(x.is_file() for x in paths):
            return None
        return np.median(np.stack([position_signature(x) for x in paths]), 0)

    ma, mb = med(a), med(b)
    return None if ma is None or mb is None else float(position_distance(ma, mb))


def height_check(project: Project, d: _Doc, a: str, b: str) -> str | None:
    """Merging is for one ring split by a pause at the same camera height. Different heights
    are refused; heights recorded as different but measuring alike return a question for the
    user (the edit then needs confirming)."""
    from turntable2mesh.stages.group import params_for

    ra = next(r for r in d.g.rings if r.id == a)
    rb = next(r for r in d.g.rings if r.id == b)
    if ra.height == rb.height:
        return None
    el = _elevations(project)
    ea, eb = el.get(a), el.get(b)

    def h(r, e) -> str:
        return f"{r.height or 'no height'}" + (f", camera ~{e:.0f}°" if e is not None else "")

    shot = f"{a} ({h(ra, ea)}) and {b} ({h(rb, eb)})"
    dist = _position_distance(project, d, ra.frames, rb.frames)
    if dist is not None:
        slight = dist < params_for(project).same_position
    else:
        slight = ea is not None and eb is not None and abs(ea - eb) <= SLIGHT_DEG
    if not slight:
        raise EditError(f"{shot} were shot from different camera heights. Merging is for one "
                        "ring split by a pause at the same height.")  # fmt: skip
    return (f"{shot} are recorded at different camera heights, but the photos look like the "
            "same camera position. Merge them only if they are one ring split by a "
            "pause.")  # fmt: skip


# A turned-over object changes colour for good (MSI: red shroud up, then black PCB up); glare or
# a bracket catching the light changes it for a frame or two. So the test is a lasting change:
# the object's mean chroma over TURN_WINDOW frames before a point against the TURN_WINDOW after,
# over the ring's median such change. Read-only calibration (2026-11-26) on 44 confirmed rings of
# six sets: at most 6.2x and 0.036; the two MSI turn-overs 11.3x / 0.056 and 14.4x / 0.146.
# Not seen: a turn-over shot edge-on at board level (both faces show the same edge).
TURN_WINDOW = 6
TURN_RATIO = 8.0
TURN_MIN = 0.04


def _chroma(path: Path):
    """The object's mean chroma (R-G, R-B) in an ML copy: pixels darker than the backdrop."""
    import numpy as np
    from PIL import Image

    from turntable2mesh.stages.group import SIG_SIZE, _bright

    a = np.asarray(Image.open(path).convert("RGB").resize(SIG_SIZE), np.float32) / 255
    m = ~_bright(a.mean(2))
    if not m.any():
        return np.zeros(2, np.float32)
    c = a[m].mean(0)
    return np.array([c[0] - c[1], c[0] - c[2]], np.float32)


def _turn_over(project: Project, d: _Doc, frames: list[str]) -> tuple[str, float, float] | None:
    """Where the merged ring's object changes colour for good, as (first frame after, change,
    typical change), when it passes TURN_RATIO and TURN_MIN; None otherwise, or when the ring is
    too short or an ML copy is missing."""
    import numpy as np

    w = TURN_WINDOW
    ml = {f.stem: f.ml for f in d.frames}
    paths = [project.root / ml[s] if ml.get(s) else None for s in frames]
    if len(frames) < 2 * w + 2 or any(x is None or not x.is_file() for x in paths):
        return None
    c = np.stack([_chroma(x) for x in paths])
    step = np.array([np.abs(c[i - w : i].mean(0) - c[i : i + w].mean(0)).sum()
                     for i in range(w, len(c) - w + 1)])  # fmt: skip
    k = int(np.argmax(step))
    typical = float(np.median(step))
    if step[k] >= TURN_MIN and step[k] >= TURN_RATIO * max(typical, 1e-6):
        return frames[k + w], float(step[k]), typical
    return None


def placement_check(project: Project, d: _Doc, a: str, b: str) -> list[str]:
    """Signs that two rings are different placements (the object put down again or turned
    over between them): different placement letters, a clean plate between them, or the object
    changing across the join far more than from frame to frame. Each is a question for the
    user; merging then needs confirming (MSI, 2026-11-26: two placements merged by accident)."""
    ra = next(r for r in d.g.rings if r.id == a)
    rb = next(r for r in d.g.rings if r.id == b)
    order = {f.stem: k for k, f in enumerate(d.frames)}
    if order[rb.frames[0]] < order[ra.frames[0]]:
        a, b, ra, rb = b, a, rb, ra
    out = []
    if ra.side and rb.side and ra.side != rb.side:
        out.append(f"{a} is placement {ra.side} and {b} placement {rb.side}: the object was put "
                   "down again between them.")  # fmt: skip
    lo, hi = order[ra.frames[-1]], order[rb.frames[0]]
    plates = [s for ai in d.g.aids if ai.kind == "clean_plate" for s in ai.frames
              if lo < order.get(s, -1) < hi]  # fmt: skip
    if plates:
        out.append(f"A clean plate ({', '.join(plates)}) was shot between {a} and {b}: the object "
                   "was lifted off the turntable.")  # fmt: skip
    turn = _turn_over(project, d, ra.frames + rb.frames)
    if turn is not None:
        f1, ch, typ = turn
        where = (f"where {b} starts" if f1 == rb.frames[0]
                 else f"inside {a if f1 in ra.frames else b}")  # fmt: skip
        out.append(f"The object changes colour for good {where}, at {f1} ({ch:.3f} against "
                   f"{typ:.3f} usually): was it turned over? Look at the frames either "
                   "side.")  # fmt: skip
    if out:
        out.append("A merged ring is masked as one turn: SAM 2 would carry one mask across the "
                   "change. Merge only if they are one ring split by a pause.")  # fmt: skip
    return out


# --- clicks ------------------------------------------------------------------------------
# Clicks and cuts are keyed by photo (format 2, core/prompts.py), so their positions within a
# ring follow any change of its frames by themselves. An edit only moves the entries whose photo
# now belongs to another ring (merge, split, a frame put back into a different ring); a photo that
# leaves every ring keeps its clicks parked in its old ring's file until it comes back.


def _what(clicks: bool, cuts: bool) -> str:
    return " and ".join(x for x, on in (("clicks", clicks), ("cuts", cuts)) if on)


def _prompt_entries(rp: P.RingPrompts | None) -> list[tuple[str, P.FramePrompt]]:
    if rp is None:
        return []
    out = [("anchor", a) for a in rp.anchors] + [("correction", c) for c in rp.corrections]
    for d in rp.detached:
        kind = d.get("kind", "correction")
        model = P.FramePrompt if kind == "anchor" else P.Correction
        out.append((kind, model.model_validate({k: v for k, v in d.items() if k != "kind"})))
    return out


def _cut_entries(rc: FC.RingCuts | None) -> list[FC.FrameCut]:
    return [] if rc is None else [*rc.cuts, *rc.detached]


def _survivor(ed: Edit, old_ring) -> str | None:
    """The ring a removed ring went into (a merge): the new ring holding its first photo."""
    return next((r.id for r in ed.new.rings if old_ring.frames[0] in r.frames), None)


def click_notes(project: Project, ed: Edit) -> None:
    """Plain-word notes for the dialog: clicks that go to another ring, rings that then need
    anchors, clicks parked because their photo leaves every ring."""
    ring_of = {s: r.id for r in ed.new.rings for s in r.frames}
    new_ids = {r.id for r in ed.new.rings}
    moved: set[tuple[str, str]] = set()
    for r in ed.old.rings:
        parked: dict[str, set[str]] = {}
        entries = [("clicks", x.stem) for _k, x in _prompt_entries(P.load(project, r.id))]
        entries += [("cuts", c.stem) for c in _cut_entries(FC.load(project, r.id))]
        for what, stem in entries:
            tgt = ring_of.get(stem)
            if tgt is not None and tgt != r.id:
                moved.add((r.id, tgt))
            elif tgt is None and stem in r.frames:
                parked.setdefault(stem, set()).add(what)
        for stem, kinds in sorted(parked.items()):
            ed.parked.append(f"The {_what('clicks' in kinds, 'cuts' in kinds)} you placed on "
                             f"{stem} ({r.id}) aren't used while the photo is out of the rings; "
                             "they come back if you put it back.")  # fmt: skip
    for src, tgt in sorted(moved):
        ed.moves.append(f"The clicks you placed on {src}'s photos carry over to {tgt}.")
        if tgt not in {r.id for r in ed.old.rings} and tgt in new_ids:
            ed.moves.append(f"{tgt} needs its own anchor clicks before masking.")


def _backup(path: Path, stamp: str) -> Path:
    b = path.with_name(f"{path.name}.bak-{stamp}")
    n = 2
    while b.exists():
        b = path.with_name(f"{path.name}.bak-{stamp}-{n}")
        n += 1
    shutil.copy2(path, b)
    return b


def rename_files(project: Project, ed: Edit, stamp: str) -> list[str]:
    """A renamed ring's click and cut files move with it: copied to
    backups, written under the new id with the new ring name inside, the old files removed."""
    done = []
    for old, new in ed.renamed.items():
        rp, rc = P.load(project, old), FC.load(project, old)
        for path, obj, save in ((P.prompts_path(project, old), rp, P.save),
                                (FC.cuts_path(project, old), rc, FC.save)):  # fmt: skip
            if obj is None:
                continue
            _backup(path, stamp)
            save(project, obj.model_copy(update={"ring": new}))
            path.unlink()
            done.append(f"{path.name} moved to {new}")
    return done


def move_clicks(project: Project, ed: Edit, stamp: str) -> list[str]:
    """After the new grouping is written: move entries whose photo is now in another ring into
    that ring's files (another ring's anchor becomes a correction on the same photo). A removed
    ring's files go to their backups once emptied; its parked entries go to the survivor's file."""
    ring_of = {s: r.id for r in ed.new.rings for s in r.frames}
    pos = {r.id: {s: k for k, s in enumerate(r.frames)} for r in ed.new.rings}
    in_p: dict[str, list] = {}
    in_d: dict[str, list] = {}
    in_c: dict[str, list] = {}
    in_cd: dict[str, list] = {}
    done: list[str] = []
    for r in ed.old.rings:
        gone = r.id not in pos
        surv = _survivor(ed, r) if gone else None
        rp = P.load(project, r.id)
        if rp is not None:
            anchors, corrections, detached, changed = [], [], [], False
            for kind, x in _prompt_entries(rp):
                tgt = ring_of.get(x.stem)
                if tgt is not None and tgt != r.id:
                    y = x.model_copy(update={"frame": pos[tgt][x.stem]})
                    if kind == "anchor":
                        note = f"anchor of {r.id} before the {ed.action}"
                        y = P.Correction(**y.model_dump(), source="user", note=note)
                    in_p.setdefault(tgt, []).append(y)
                    changed = True
                elif tgt is None and gone and surv:
                    in_d.setdefault(surv, []).append({"kind": kind,
                                                      **x.model_dump(mode="json")})  # fmt: skip
                    changed = True
                elif tgt is None:
                    detached.append({"kind": kind, **x.model_dump(mode="json")})
                else:
                    (anchors if kind == "anchor" else corrections).append(x)
            path = P.prompts_path(project, r.id)
            if gone:
                _backup(path, stamp)
                path.unlink()
                done.append(f"{r.id}: clicks moved, its file kept as a backup")
            elif changed:
                _backup(path, stamp)
                P.save(project, rp.model_copy(update={"anchors": anchors,
                                                      "corrections": corrections,
                                                      "detached": detached}))  # fmt: skip
                done.append(f"{r.id} clicks")
        rc = FC.load(project, r.id)
        if rc is not None:
            cuts, cdet, changed = [], [], False
            for c in _cut_entries(rc):
                tgt = ring_of.get(c.stem)
                if tgt is not None and tgt != r.id:
                    moved_c = c.model_copy(update={"frame": pos[tgt][c.stem]})
                    in_c.setdefault(tgt, []).append(moved_c)
                    changed = True
                elif tgt is None and gone and surv:
                    in_cd.setdefault(surv, []).append(c)
                    changed = True
                elif tgt is None:
                    cdet.append(c)
                else:
                    cuts.append(c)
            path = FC.cuts_path(project, r.id)
            if gone:
                _backup(path, stamp)
                path.unlink()
                done.append(f"{r.id}: cuts moved, its file kept as a backup")
            elif changed:
                _backup(path, stamp)
                FC.save(project, rc.model_copy(update={"cuts": cuts, "detached": cdet}))
                done.append(f"{r.id} cuts")
    for rid in sorted(set(in_p) | set(in_d)):
        rp = P.load(project, rid)
        if rp is not None:
            _backup(P.prompts_path(project, rid), stamp)
        rp = rp or P.RingPrompts(ring=rid, anchors=[])
        extra, parked = in_p.get(rid, []), in_d.get(rid, [])
        P.save(project, rp.model_copy(update={"corrections": rp.corrections + extra,
                                              "detached": rp.detached + parked}))  # fmt: skip
        done.append(f"{rid} clicks")
    for rid in sorted(set(in_c) | set(in_cd)):
        rc = FC.load(project, rid)
        if rc is not None:
            _backup(FC.cuts_path(project, rid), stamp)
        rc = rc or FC.RingCuts(ring=rid)
        extra_c, parked_c = in_c.get(rid, []), in_cd.get(rid, [])
        FC.save(project, rc.model_copy(update={"cuts": rc.cuts + extra_c,
                                               "detached": rc.detached + parked_c}))  # fmt: skip
        done.append(f"{rid} cuts")
    return done


# --- entry point -------------------------------------------------------------------------

ACTIONS = ("merge", "split", "exclude", "include", "plate", "unplate", "rename", "relabel")


def plan(project: Project, action: str, args: list[str], ring: str | None = None,
         reason: str | None = None, new_id: str | None = None) -> Edit:  # fmt: skip
    """Work out an edit without writing anything (the app shows its message and warnings)."""
    if action not in ACTIONS:
        raise EditError(f"unknown edit '{action}'; edits: {', '.join(ACTIONS)}")
    need = {"merge": (2,), "split": (2,), "rename": (2,), "relabel": (0, 2)}.get(action, (1,))
    if len(args) not in need:
        n = " or ".join(str(x) for x in need)
        raise EditError(f"{action} takes {n} name(s), got {len(args)}")
    frames = load_frames(project).frames
    text = project.grouping_toml.read_text()
    d = _Doc(text, frames)
    old = d.g
    checks: list[str] = []
    if action == "merge":
        msg = merge(d, *args)  # names, neighbours and modes first
        q = height_check(project, d, args[0], args[1])
        checks += [q] if q else []
        checks += placement_check(project, d, args[0], args[1])
    elif action == "split":
        msg, _ = split(d, args[0], args[1], new_id)
    elif action == "exclude":
        msg = exclude(d, args[0], reason or "")
    elif action == "include":
        msg = include(d, args[0], ring)
    elif action == "plate":
        msg = plate(d, args[0], ring)
    elif action == "unplate":
        msg = unplate(d, args[0], ring, reason)
    elif action == "rename":
        msg = rename(d, args[0], args[1])
    else:
        msg = relabel(d, *args) if args else relabel(d)
    out = d.text()
    try:
        new = parse_grouping(out, frames)
    except GroupError as e:  # a bug here, never the user's: say so plainly
        raise EditError(f"the edit made an invalid grouping.toml ({e}); nothing was written") from e
    ed = Edit(action=action, text=out, message=msg, old=old, new=new, checks=checks)
    if action == "rename":
        to = args[1].strip()
        ed.renamed = {args[0]: to}
        for path in (P.prompts_path(project, to), FC.cuts_path(project, to)):
            if path.exists():
                raise EditError(f"{path.name} exists already (clicks from an earlier ring of that "
                                "name); pick another name")  # fmt: skip
        files = (("clicks", P.load(project, args[0])), ("cuts", FC.load(project, args[0])))
        has = [n for n, x in files if x is not None]
        if has:
            ed.moves.append(f"The {' and '.join(has)} you placed on {args[0]} move with it.")
        ed.moves.append(f"{args[0]}'s masks, and everything made from them, are made again under "
                        "the new name.")  # fmt: skip
    elif action == "relabel":
        ed.moves.append("Ring names keep their letters; nothing needs to run again.")
    else:
        click_notes(project, ed)
    return ed


def apply(project: Project, ed: Edit, confirm: bool = False) -> dict:
    """Write a planned edit: convert old click files to photo keys under the grouping as it is,
    back up, write, move clicks whose photo changed ring. A merge of rings recorded at different
    heights that look alike needs confirm."""
    from turntable2mesh.core.click_format import ensure_converted

    if ed.needs_confirm and not confirm:
        raise ConfirmNeeded("this edit needs your go-ahead:\n  " + "\n  ".join(ed.checks)
                            + "\nrepeat it with --confirm to go ahead")  # fmt: skip
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = project.grouping_toml
    if parse_grouping(path.read_text(), load_frames(project).frames) != ed.old:
        raise EditError("grouping.toml changed since this edit was worked out; try again")
    try:
        converted = ensure_converted(project)
    except ValueError as e:
        raise EditError(str(e)) from e
    backup = _backup(path, stamp)
    before = _snapshot(project)
    atomic_write_text(path, ed.text)
    moved = rename_files(project, ed, stamp) + move_clicks(project, ed, stamp)
    _record(project, stamp, ed, before)
    log.info("group-edit %s: %s (backup %s)", ed.action, ed.message, backup.name)
    return {"message": ed.message, "backup": backup.name, "clicks": moved,
            "converted": [r.ring for r in converted]}  # fmt: skip


# --- undo -------------------------------------------------------------------------------
# Every edit leaves a record in 70_backups/group-edit/<time>/: the files it could touch
# (grouping.toml and the click and cut files in prompts/) as they were before, with their hashes
# before and after. Undo puts back the latest edit not yet undone, but only when none of those
# files changed since (a later hand edit or a picker save is never overwritten). Undo again goes
# one edit further back. The .bak files of every edit stay as they are.

UNDO_DIR = Path("70_backups") / "group-edit"


def _sha(path: Path) -> str | None:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _tracked(project: Project) -> list[Path]:
    """grouping.toml and the live click / cut files (not their .bak / format1 copies)."""
    out = [project.grouping_toml]
    d = project.prompts_dir
    if d.is_dir():
        out += sorted(p for p in d.iterdir() if p.is_file() and p.suffix == ".json")
    return out


def _snapshot(project: Project) -> dict[str, tuple[str | None, bytes | None]]:
    return {str(p.relative_to(project.root)): (_sha(p), p.read_bytes() if p.is_file() else None)
            for p in _tracked(project)}  # fmt: skip


def _record(project: Project, stamp: str, ed: Edit, before: dict) -> Path:
    after = {str(p.relative_to(project.root)): _sha(p) for p in _tracked(project)}
    paths = sorted(set(before) | set(after))
    changed = [r for r in paths if (before.get(r, (None, None))[0]) != after.get(r)]
    d = project.root / UNDO_DIR / stamp
    n = 1
    while d.exists():
        n += 1
        d = project.root / UNDO_DIR / f"{stamp}-{n}"
    (d / "before").mkdir(parents=True)
    for r in changed:
        data = before.get(r, (None, None))[1]
        if data is not None:
            (d / "before" / r).parent.mkdir(parents=True, exist_ok=True)
            (d / "before" / r).write_bytes(data)
    rec = {"format": 1, "time": stamp, "action": ed.action, "message": ed.message,
           "files": {r: {"before": before.get(r, (None, None))[0], "after": after.get(r)}
                     for r in changed},
           "undone": None}  # fmt: skip
    (d / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    return d


def _records(project: Project) -> list[Path]:
    root = project.root / UNDO_DIR
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if (p / "record.json").is_file()),
                  key=lambda p: p.name)  # fmt: skip


def last_undoable(project: Project) -> dict | None:
    """The latest edit not undone yet ({"dir", "message", "action", "time", "blocked"}), or None.
    `blocked` lists files changed since that edit (then it can't be undone here)."""
    for d in reversed(_records(project)):
        rec = json.loads((d / "record.json").read_text())
        if rec.get("undone"):
            continue
        blocked = [r for r, h in rec["files"].items() if _sha(project.root / r) != h["after"]]
        return {"dir": d, "message": rec["message"], "action": rec["action"],
                "time": rec["time"], "blocked": blocked}  # fmt: skip
    return None


def undo(project: Project) -> dict:
    """Put back the files of the latest edit not yet undone (see the section comment)."""
    last = last_undoable(project)
    if last is None:
        raise EditError("nothing to undo: no change to the rings made here since the project "
                        "was created (or every one is undone already)")  # fmt: skip
    if last["blocked"]:
        raise EditError("can't undo '" + last["message"] + "': changed since then: "
                        + ", ".join(last["blocked"]) + ". Fix it by hand (the .bak files are "
                        "there) or redo the change")  # fmt: skip
    d: Path = last["dir"]
    rec = json.loads((d / "record.json").read_text())
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    restored = []
    for r, h in rec["files"].items():
        dst = project.root / r
        if h["before"] is None:
            if dst.exists():
                _backup(dst, stamp)
                dst.unlink()
            restored.append(f"{r}: removed (the change had made it)")
        else:
            data = (d / "before" / r).read_bytes()
            dst.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(dst, data.decode("utf-8"))
            restored.append(f"{r}: put back")
    rec["undone"] = stamp
    (d / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    log.info("group-edit undo: %s (%d files)", rec["message"], len(restored))
    return {"message": rec["message"], "files": restored}
