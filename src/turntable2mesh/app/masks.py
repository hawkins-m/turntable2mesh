"""The Masks screen's data (slice S6). No Qt here.

Flagged frames first (the `flags` list: A and B need a human, C is information only), each
with its ring and the reason in the words of `flags`; then every frame of every ring. A
thumbnail is the picker's three-colour overlay (green kept, red removed by SAM 2, blue removed
by the backdrop model: qa/overlay.py, the same function the pickers draw with), made at thumbnail
size from files that already exist (the ML copy, 20_masks/fg/, 20_masks/<ring>/final/). Nothing
here writes anything.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
THUMB = (192, 128)


@dataclass
class FrameRef:
    ring: str
    index: int  # frame number within the ring (0-based, as flags and the pickers count)
    stem: str
    ml: Path | None  # the ML copy (photo)
    fg: Path | None  # backdrop model mask
    final: Path | None  # the ring's final mask

    @property
    def label(self) -> str:
        return f"{self.ring} {self.index} · {self.stem}"


@dataclass
class FlagRow:
    frame: FrameRef
    kind: str  # "needs a human" (A / B) or "noted" (C)
    classes: str  # "A", "B", "C", "A B"
    reason: str  # the flags stage's own words (flags.csv, its page), kept as the tooltip
    zoom: Path | None  # the flags stage's full-resolution zoom, when it made one
    plain: list[tuple[str, str]] = field(default_factory=list)  # (plain words, class letter)


@dataclass
class MasksView:
    state: str  # ok / no grouping / no masks
    flags_state: str = ""  # "" when flags ran; else why there is no list
    flagged: list[FlagRow] = field(default_factory=list)  # A / B first, then C
    frames: list[FrameRef] = field(default_factory=list)
    rings: list[str] = field(default_factory=list)
    masked_rings: list[str] = field(default_factory=list)
    anchors: dict[str, bool] = field(default_factory=dict)  # ring -> usable anchors saved

    def anchored(self) -> int:
        return sum(1 for r in self.rings if self.anchors.get(r))

    def anchor_text(self, ring: str) -> str:
        """A ring's anchor state in the words every ring list uses (Masks, Fix)."""
        return "\N{CHECK MARK} anchors saved" if self.anchors.get(ring) else "needs anchors"

    def summary(self) -> str:
        need = sum(1 for r in self.flagged if r.kind == "needs a human")
        noted = len(self.flagged) - need
        # a stat line, as Blender's: short items, the long words in the tooltips
        parts = [f"{len(self.frames)} frames", f"{len(self.rings)} rings"]
        if self.rings:
            parts.append(f"{self.anchored()}/{len(self.rings)} anchored")
        if len(self.masked_rings) < len(self.rings):
            parts.append(f"{len(self.masked_rings)} masked")
        if self.flags_state:
            parts.append(self.flags_state)
        else:
            parts += [f"{need} need you", f"{noted} noted"]
        return " · ".join(parts)


def load(root: Path) -> MasksView:
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import backdrop, flags, mask
    from turntable2mesh.stages.group import load_grouping
    from turntable2mesh.stages.ingest import load_frames

    proj = Project.open(root)
    try:
        ff = load_frames(proj)
        g = load_grouping(proj, ff)
    except Exception as e:  # noqa: BLE001 - no grouping / frames yet
        return MasksView("no grouping", flags_state=str(e)[:200])
    ml = {f.stem: f.ml for f in ff.frames}
    fgd = backdrop.fg_dir(proj)
    view = MasksView("ok", rings=[r.id for r in g.rings])
    view.anchors = anchor_state(proj, view.rings)
    refs: dict[tuple[str, int], FrameRef] = {}
    for r in g.rings:
        fin_dir = mask.ring_dir(proj, r.id) / "final"
        if fin_dir.is_dir():
            view.masked_rings.append(r.id)
        for i, stem in enumerate(r.frames):
            p_ml = proj.root / ml[stem] if ml.get(stem) else None
            p_fg, p_fin = fgd / f"{stem}.png", fin_dir / f"{stem}.png"
            ref = FrameRef(r.id, i, stem, p_ml if p_ml and p_ml.is_file() else None,
                           p_fg if p_fg.is_file() else None,
                           p_fin if p_fin.is_file() else None)  # fmt: skip
            view.frames.append(ref)
            refs[(r.id, i)] = ref
    if not view.masked_rings:
        view.state = "no masks"
    data = flags.load(proj)
    if data is None:
        view.flags_state = "no flag list yet"  # the flags stage runs after the solve
        return view
    zoom_dir = flags.report_dir(proj) / "zoom"
    rows = []
    for fr in data.get("frames", []):
        ref = refs.get((fr["ring"], fr["frame"]))
        if ref is None:  # the grouping changed since the flags ran
            continue
        classes = " ".join(c for c in ("A", "B", "C", "base") if fr.get(c))
        kind = "needs a human" if fr.get("A") or fr.get("B") else "noted"
        z = zoom_dir / f"{fr['stem']}.jpg"
        rows.append(FlagRow(ref, kind, classes, flags._reason(fr), z if z.is_file() else None,
                            plain_reason(fr)))  # fmt: skip
    rows.sort(key=lambda r: (r.kind != "needs a human", r.classes, r.frame.ring, r.frame.index))
    view.flagged = rows
    return view


def anchor_state(proj, rings: list[str]) -> dict[str, bool]:
    """Ring -> whether it has usable saved anchors (the prompts file; what `P.missing` reads)."""
    from turntable2mesh.core import prompts as P

    try:
        missing = set(P.missing(proj, rings))
    except Exception:  # noqa: BLE001 - a readout, never a blocker
        log.debug("anchor state", exc_info=True)
        return {}
    return {r: r not in missing for r in rings}


def plain_reason(row: dict) -> list[tuple[str, str]]:
    """The flags stage's reasons in plain words, for display in the app only: (sentence, class
    letter). The flags stage's own strings (flags._reason: flags.csv, its page, manifests) stay
    as they are; the app shows them as the tooltip. Same fields, same numbers."""
    out: list[tuple[str, str]] = []
    a = row.get("A")
    if a:
        if "a1" in a:
            out.append((f"the mask's edge runs along the turntable's rim for "
                        f"{a['a1']['run_px']:.0f} px ({a['a1']['run_frac'] * 100:.0f} % of the "
                        "rim), so part of the turntable was probably kept", "A1"))  # fmt: skip
        if "a3" in a:
            out.append((f"this frame keeps {a['a3']['points']} solved 3D points that the other "
                        "frames' masks remove, so it probably kept some turntable or "
                        "background", "A3"))  # fmt: skip
        if "a4" in a:
            out.append((f"this frame keeps {a['a4']['frac'] * 100:.0f} % of the turntable that "
                        "the ring's other frames remove, so it probably kept part of the "
                        "turntable", "A4"))  # fmt: skip
        if a.get("untrusted"):
            out.append(("no clean plate to compare against, so the turntable's outline is "
                        "estimated and this check may be wrong", "A"))  # fmt: skip
    b = row.get("B")
    if b:
        if b.get("source"):
            out.append((f"SAM 2 removed something the backdrop model kept, on {b['run']} frames "
                        "in a row; it left no 3D points, so it may be a thin or dark part of the "
                        "object", "B"))  # fmt: skip
        else:
            out.append((f"{b['points']} 3D points were cut away on {b['run']} frames in a row "
                        "and no other ring sees them, so the model may get a hole there",
                        "B"))  # fmt: skip
    c = row.get("C")
    if c:
        if c.get("source"):
            out.append(("SAM 2 removed something the backdrop model kept, on this frame only; "
                        "for information, nothing to do", "C"))  # fmt: skip
        else:
            out.append((f"{c['hits']} 3D points were cut away on this frame only and other "
                        "frames keep them; for information, nothing to do", "C"))  # fmt: skip
    base = row.get("base")
    if base:
        out.append((f"the round-base rule added {base['added_px']} px along the base's bottom "
                    "edge, far more than on most frames of the ring: the mask had missed the "
                    "base's foot here; worth a look", "base"))  # fmt: skip
    return out


def plain_html(plain: list[tuple[str, str]], dim: str) -> str:
    """One line per reason: the plain words, then the class letter in small type."""
    import html

    return "<br>".join(f"{html.escape(t[0].upper() + t[1:])} <span style='color:{dim}; "
                       f"font-size:small'>{html.escape(k)}</span>" for t, k in plain)  # fmt: skip


def _load_small(path: Path | None, size: tuple[int, int], mode: str):
    from PIL import Image

    if path is None:
        return None
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft(mode, (size[0] * 2, size[1] * 2))  # decode at a fraction of the size: fast
    return im.convert(mode).resize(size, Image.Resampling.BILINEAR)


def render(ref: FrameRef, size: tuple[int, int] = THUMB) -> np.ndarray | None:
    """The three-colour overlay of one frame at thumbnail size (RGB uint8), or None without a
    photo. Without a final mask only the backdrop layer is drawn (as the pickers do before any
    prompts); without the backdrop mask, the photo alone."""
    from turntable2mesh.qa import overlay

    if ref.ml is None:
        return None
    try:
        rgb_im = _load_small(ref.ml, size, "RGB")
        w, h = rgb_im.size
        aspect = h / w
        size = (size[0], max(1, round(size[0] * aspect)))
        rgb = np.asarray(rgb_im.resize(size))
        fg = _load_small(ref.fg, size, "L")
        if fg is None:
            return rgb
        fin = _load_small(ref.final, size, "L")
        out = overlay.overlay(rgb, np.asarray(fg) / 255.0,
                              None if fin is None else np.asarray(fin) / 255.0)  # fmt: skip
        return np.asarray(out)
    except (OSError, ValueError) as e:
        log.debug("thumbnail %s: %s", ref.label, e)
        return None
