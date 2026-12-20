"""The Groups screen (slices S5 and S5b): the project's rings as a grid,
grouped by placement (side), with each ring's first frame, camera height, frame range and notes;
the frames outside rings (excluded with their reasons, clean plates, charts, unassigned).

Edits (S5b, owner 2026-11-21): merge a ring with the next, split a ring at a frame, exclude a
frame or put it back, mark or unmark a clean plate. Each runs `turntable2mesh group-edit` as a
job, which keeps the file's comments, backs it up, validates and re-checks it, exactly like a hand
edit followed by Re-check. Before the job the screen works the edit out read-only
(`group_edit.plan`) to show what will change and where clicks go; a merge of rings recorded at
different heights that look alike says so in plain words and needs "Go ahead".
Re-check and Confirm run `turntable2mesh group` (with `--yes`)."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)
THUMB = QSize(96, 64)


# --- the model (no Qt widgets) ----------------------------------------------------------------


@dataclass
class RingRow:
    side: str
    ring: str
    height: str
    level: str
    frames: int
    first: str
    last: str
    mode: str
    solve: bool
    plates: list[str] = field(default_factory=list)  # clean plates serving the ring
    note: str = ""  # the owner's comments under the ring in grouping.toml, and the hint
    thumb: str = ""  # first frame's ML copy (absolute path) or ""


@dataclass
class OutsideRow:
    """A frame outside every ring, one row each."""

    stem: str
    kind: str  # excluded / clean_plate / chart / unassigned
    what: str  # plain words for the What column
    detail: str  # the reason, or the ring the plate serves


@dataclass
class CullRow:
    """A frame the cull found something on, or one it dropped (one row each)."""

    stem: str
    ring: str
    reason: str  # the cull's words: soft, motion blur, duplicate, cut off, …
    detail: str  # the long form (tooltip)
    state: str  # Dropped / Proposed / Kept / Kept by hand (CULL_STATES)
    dropped: bool  # out of its ring now
    crop: str = ""  # the proposal page's crop of the frame (absolute path) or ""
    kept_why: str = ""  # why the cull kept a frame it found something on


CULL_COLUMNS = ["Drop", "Frame", "Ring", "Reason", "State"]
CULL_STATES = {
    "Dropped": "Left out of its ring",
    "Proposed": "The cull would drop it; still in its ring",
    "Kept": "The cull keeps it (coverage, or information only)",
    "Kept by hand": "Put back after the cull dropped it; cull --apply leaves it",
}
_CULL_REASON = re.compile(r"^cull:\s*(.*?)\s*(?:\((.*)\))?$", re.S)


def load_cull(root: Path, excluded: dict[str, str], ring_of: dict[str, str],
              grouping_text: str) -> list[CullRow]:  # fmt: skip
    """The cull's frames for the Groups screen: every finding of the last proposal (its worst
    one) and every frame a cull drop left out ([[excluded]] reason "cull: ..."); dropped first,
    then proposed, then kept, each in frame order. Empty when the cull never ran and dropped
    nothing."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import cull as C

    proj = Project.open(root)
    found = C.findings(proj)
    kept = C.kept_by_hand(grouping_text)
    crops: dict[str, str] = {}
    cdir = C.report_dir(proj) / "crops"
    if found and cdir.is_dir():
        for f in sorted(cdir.glob("*.jpg")):
            crops.setdefault(f.stem.partition("_")[2], str(f))
    rows: list[CullRow] = []
    for stem, x in found.items():
        dropped = stem in excluded
        state = ("Dropped" if dropped else "Kept by hand" if stem in kept
                 else "Proposed" if x["drop"] else "Kept")  # fmt: skip
        rows.append(CullRow(stem, x.get("ring", "") or ring_of.get(stem, ""), x["reason"],
                            x["detail"], state, dropped, crops.get(stem, ""),
                            x.get("kept_why", "")))  # fmt: skip
    for stem, why in excluded.items():
        m = _CULL_REASON.match(why)
        if stem in found or not why.startswith("cull:") or m is None:
            continue
        rows.append(CullRow(stem, "", m.group(1), m.group(2) or "", "Dropped", True))
    rank = {"Dropped": 0, "Proposed": 1, "Kept by hand": 2, "Kept": 3}
    rows.sort(key=lambda r: (rank[r.state], r.stem))
    return rows


def cull_summary(rows: list[CullRow]) -> str:
    """'2 dropped · 1 proposed · 6 kept' (zero counts left out)."""
    n = Counter("kept" if r.state.startswith("Kept") else r.state.lower() for r in rows)
    return " · ".join(f"{n[k]} {k}" for k in ("dropped", "proposed", "kept") if n[k])


@dataclass
class GroupsView:
    state: str  # confirmed / not confirmed / missing / invalid
    error: str = ""
    rings: list[RingRow] = field(default_factory=list)
    aids: list[tuple[str, str, str]] = field(default_factory=list)  # (kind, frames, serves)
    excluded: dict[str, str] = field(default_factory=dict)
    unassigned: list[str] = field(default_factory=list)
    outside: list[OutsideRow] = field(default_factory=list)
    ring_frames: dict[str, list[str]] = field(default_factory=dict)
    cull: list[CullRow] = field(default_factory=list)

    @property
    def sides(self) -> list[str]:
        return list(dict.fromkeys(r.side for r in self.rings))


def ring_comments(text: str) -> dict[str, str]:
    """{ring id: its notes} from grouping.toml: comment lines inside a [[ring]] block and trailing
    comments on its lines, up to the first blank line (comments after it belong to what follows,
    e.g. a note above the next [[aid]])."""
    out: dict[str, str] = {}
    for block in re.split(r"^\[\[ring\]\]\s*$", text, flags=re.M)[1:]:
        lines = []
        for ln in block.splitlines()[1:]:
            if not ln.strip() or ln.lstrip().startswith("["):
                break
            lines.append(ln)
        rid = next((m.group(1) for ln in lines
                    if (m := re.match(r'^\s*id\s*=\s*"([^"]+)"', ln))), None)  # fmt: skip
        if rid is None:
            continue
        notes = []
        for ln in lines:
            if ln.strip().startswith("#"):
                notes.append(ln.strip().lstrip("#").strip())
            elif "  #" in ln:
                notes.append(ln.split("  #", 1)[1].strip())
        out[rid] = "; ".join(n for n in notes if n)
    return out


def _span(stems: list[str]) -> str:
    return stems[0] if len(stems) == 1 else f"{stems[0]} – {stems[-1]}"


def _undo_info(root: Path) -> dict | None:
    """The edit Undo would put back (group_edit.last_undoable), None when there is none."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import group_edit as GE

    try:
        return GE.last_undoable(Project.open(root))
    except Exception:  # noqa: BLE001 - an unreadable record only hides the button
        log.debug("undo record unreadable", exc_info=True)
        return None


def load(root: Path) -> GroupsView:
    """Everything the screen shows, read from grouping.toml and frames.json (nothing written)."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import group
    from turntable2mesh.stages.ingest import load_frames

    proj = Project.open(root)
    if not proj.grouping_toml.exists():
        return GroupsView("missing")
    try:
        ff = load_frames(proj)
        g = group.load_grouping(proj, ff)
    except Exception as e:  # noqa: BLE001 - GroupError, NeedsInput, unreadable frames.json
        return GroupsView("invalid", error=str(e)[:500])
    ml = {f.stem: f.ml for f in ff.frames}
    notes = ring_comments(proj.grouping_toml.read_text())
    view = GroupsView("confirmed" if g.confirmed else "not confirmed", excluded=dict(g.excluded),
                      unassigned=list(g.unassigned))  # fmt: skip
    for r in g.rings:
        plates = [_span(a.frames) for a in g.plates_for(r)]
        note = notes.get(r.id, "")
        if r.continues:
            note = "; ".join(x for x in (note, f"continues {r.continues}") if x)
        rel = ml.get(r.frames[0], "") if r.frames else ""
        thumb = str(proj.root / rel) if rel and (proj.root / rel).is_file() else ""
        view.rings.append(RingRow(r.side or "–", r.id, r.height, r.level, len(r.frames),
                                  r.frames[0] if r.frames else "",
                                  r.frames[-1] if r.frames else "", r.mode, r.solve, plates,
                                  note, thumb))  # fmt: skip
    order = {f.stem: k for k, f in enumerate(ff.frames)}
    view.ring_frames = {r.id: list(r.frames) for r in g.rings}
    for a in g.aids:
        serves = f"ring {a.ring}" if a.ring else (f"height {a.height}" if a.height else "")
        kind = {"clean_plate": "clean plate", "chart": "colour chart"}.get(a.kind, a.kind)
        view.aids.append((kind, _span(a.frames), serves))
        for s in a.frames:
            view.outside.append(OutsideRow(s, a.kind, kind.capitalize(),
                                           f"for {serves}" if serves else ""))  # fmt: skip
    for s, why in g.excluded.items():
        view.outside.append(OutsideRow(s, "excluded", "Excluded", why))
    for s in g.unassigned:
        view.outside.append(OutsideRow(s, "unassigned", "Not in a ring", "treated as excluded"))
    view.outside.sort(key=lambda o: order.get(o.stem, 0))
    ring_of = {s: r for r, fr in view.ring_frames.items() for s in fr}
    try:
        view.cull = load_cull(root, view.excluded, ring_of, proj.grouping_toml.read_text())
    except Exception as e:  # noqa: BLE001 - an unreadable proposal never breaks the screen
        log.warning("cull proposal unreadable: %s", e)
    return view


def summary(v: GroupsView) -> str:
    if v.state in ("missing", "invalid"):
        return {"missing": "No grouping yet. Run Prepare.",
                "invalid": "Grouping file unreadable. See log."}[v.state]  # fmt: skip
    frames = sum(r.frames for r in v.rings)
    heights = len({r.height for r in v.rings})
    unsolved = sum(1 for r in v.rings if not r.solve)
    parts = [f"{len(v.rings)} rings, {len(v.sides)} placements", f"{heights} heights",
             f"{frames} frames"]  # fmt: skip
    if unsolved:
        parts.append(f"{unsolved} not solved")
    if v.aids:
        kinds = Counter(k for k, _, _ in v.aids)
        parts.append(", ".join(f"{n} {k}{'s' if n > 1 else ''}" for k, n in kinds.items()))
    parts.append(f"{len(v.excluded)} excluded")
    if v.unassigned:
        parts.append(f"{len(v.unassigned)} unassigned")
    return " · ".join(parts)


# --- the screen -------------------------------------------------------------------------------

COLUMNS = ["", "Placement", "Ring", "Height", "Level", "Frames", "First – last", "Mode",
           "Solve", "Clean plates", "Note"]  # fmt: skip


def thumbnail(path: str) -> QPixmap | None:
    if not path:
        return None
    r = QImageReader(path)
    size = r.size()
    if size.isValid():
        r.setScaledSize(size.scaled(THUMB, Qt.AspectRatioMode.KeepAspectRatio))
    img = r.read()
    return None if img.isNull() else QPixmap.fromImage(img)


OUTSIDE_COLUMNS = ["Frame", "What", "Reason"]


class FrameDialog(QDialog):
    """Pick a frame (and, for an exclusion, type the reason); OK stays off until both are set."""

    def __init__(self, parent: QWidget, title: str, label: str, frames: list[tuple[str, str]],
                 reason: bool = False, new_id: str | None = None) -> None:  # fmt: skip
        super().__init__(parent)
        self.setWindowTitle(title)
        form = QFormLayout(self)
        self.frame = QComboBox()
        for text, stem in frames:
            self.frame.addItem(text, stem)
        form.addRow(label, self.frame)
        self.reason = QLineEdit() if reason else None
        if self.reason is not None:
            self.reason.setPlaceholderText("e.g. blurred, hand in frame")
            self.reason.setToolTip(tip("Why", "Shown on the Groups screen"))
            form.addRow("Why", self.reason)
        self.new_id = QLineEdit() if new_id is not None else None
        if self.new_id is not None:
            self.new_id.setPlaceholderText(new_id)
            form.addRow("New name", self.new_id)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        if self.reason is not None:
            self.reason.textChanged.connect(self._ok)
        self._ok()

    def _ok(self) -> None:
        ok = self.frame.count() > 0 and (self.reason is None or bool(self.reason.text().strip()))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    def values(self) -> tuple[str, str, str]:
        reason = self.reason.text().strip() if self.reason is not None else ""
        new_id = self.new_id.text().strip() if self.new_id is not None else ""
        return self.frame.currentData(), reason, new_id


class GroupsScreen(QWidget):
    recheck_requested = Signal(list)  # CLI command for the job runner
    confirm_requested = Signal(list)
    edit_requested = Signal(list)

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.colours = colours
        self.root: Path | None = None
        self.view: GroupsView | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 12)
        title = QLabel("Groups")
        title.setObjectName("title")
        lay.addWidget(title)
        from turntable2mesh.app.steps import LINES
        from turntable2mesh.app.widgets import step_line

        lay.addWidget(step_line(LINES["Groups"]))
        intro = QLabel("Select a ring to edit.")
        intro.setToolTip("Rings by placement (each time the object was put down or the camera "
                         "height changed). Select a ring to merge or split it; frames outside the "
                         "rings are listed below. Every change is checked and the grouping file "
                         "backed up first. Confirm accepts the rings.")  # fmt: skip
        intro.setObjectName("dim")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        row = QHBoxLayout()
        self.state = QLabel("")
        self.state.setObjectName("subtitle")
        self.summary = QLabel("")
        self.summary.setObjectName("dim")
        self.open_btn = QPushButton("Open file")
        self.open_btn.setToolTip(tip("Open grouping file", "grouping.toml in your text editor"))
        self.open_btn.clicked.connect(self.open_file)
        self.recheck_btn = QPushButton("Re-check")
        self.recheck_btn.setToolTip(tip("Re-check", "Read the grouping file again after editing it "
                                        "by hand"))  # fmt: skip
        self.recheck_btn.clicked.connect(self.recheck)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setToolTip(tip("Undo last change", "Rings back to before the last change "
                                     "made here"))  # fmt: skip
        self.undo_btn.clicked.connect(self.undo_last)
        self.undo_info: dict | None = None
        self.confirm_btn = QPushButton("Confirm")
        self.confirm_btn.setObjectName("primary")
        self.confirm_btn.setToolTip(tip("Confirm", "Accept these rings; from here the tool "
                                        "works out the rest"))  # fmt: skip
        self.confirm_btn.clicked.connect(self.confirm)
        row.addWidget(self.state)
        row.addWidget(self.summary, 1)
        for b in (self.undo_btn, self.open_btn, self.recheck_btn, self.confirm_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setIconSize(THUMB)
        self.table.itemSelectionChanged.connect(self.refresh_buttons)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setStretchLastSection(True)
        lay.addWidget(self.table, 3)
        ring_row = QHBoxLayout()
        self.merge_btn = QPushButton("Merge next")
        self.merge_btn.setToolTip(tip("Merge with next ring", "The selected ring and the one shot "
                                      "after it become one"))  # fmt: skip
        self.merge_btn.clicked.connect(self.merge_next)
        self.split_btn = QPushButton("Split…")
        self.split_btn.setToolTip(tip("Split at frame", "A new ring starts at the frame you "
                                      "pick"))  # fmt: skip
        self.split_btn.clicked.connect(self.split_ring)
        self.exclude_btn = QPushButton("Exclude…")
        self.exclude_btn.setToolTip(tip("Exclude a frame", "Leave a frame out of its ring, with "
                                        "the reason"))  # fmt: skip
        self.exclude_btn.clicked.connect(self.exclude_frame)
        self.plate_btn = QPushButton("Clean plate…")
        self.plate_btn.setToolTip(tip("Mark a clean plate", "A frame of the empty turntable: a "
                                      "reference, never masked or solved"))  # fmt: skip
        self.plate_btn.clicked.connect(self.mark_plate)
        self.rename_btn = QPushButton("Rename…")
        self.rename_btn.setToolTip(tip("Rename ring", "Its points and cuts move with it; its masks "
                                       "are made again"))  # fmt: skip
        self.rename_btn.clicked.connect(self.rename_ring)
        self.relabel_btn = QPushButton("Renumber")
        self.relabel_btn.setToolTip(tip("Renumber placements", "Letters A, B, C… in shooting "
                                        "order, no gaps (ring names keep theirs)"))  # fmt: skip
        self.relabel_btn.clicked.connect(self.relabel_placements)
        for b in (self.merge_btn, self.split_btn, self.exclude_btn, self.plate_btn,
                  self.rename_btn, self.relabel_btn):  # fmt: skip
            ring_row.addWidget(b)
        ring_row.addStretch(1)
        lay.addLayout(ring_row)
        out_title = QLabel("Frames outside rings")
        out_title.setObjectName("subtitle")
        lay.addWidget(out_title)
        self.outside = QTableWidget(0, len(OUTSIDE_COLUMNS))
        self.outside.setHorizontalHeaderLabels(OUTSIDE_COLUMNS)
        self.outside.verticalHeader().setVisible(False)
        self.outside.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.outside.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.outside.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.outside.itemSelectionChanged.connect(self.refresh_buttons)
        ohdr = self.outside.horizontalHeader()
        ohdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        ohdr.setStretchLastSection(True)
        self.outside.setMinimumHeight(self.outside.horizontalHeader().sizeHint().height()
                                      + 4 * self.outside.verticalHeader().defaultSectionSize()
                                      + 4)  # four rows  # fmt: skip
        lay.addWidget(self.outside, 1)
        out_row = QHBoxLayout()
        self.putback_btn = QPushButton("Put back")
        self.putback_btn.setToolTip(tip("Put back in a ring", "Into the ring it sits in (asks if "
                                        "it lies between two)"))  # fmt: skip
        self.putback_btn.clicked.connect(self.put_back)
        self.unplate_btn = QPushButton("Unmark plate")
        self.unplate_btn.setToolTip(tip("Unmark clean plate", "Back into a ring, or left "
                                        "out"))  # fmt: skip
        self.unplate_btn.clicked.connect(self.unmark_plate)
        out_row.addWidget(self.putback_btn)
        out_row.addWidget(self.unplate_btn)
        out_row.addStretch(1)
        lay.addLayout(out_row)
        # cull review (owner, 2026-12-11: on Groups, beside the frames left out): what the
        # cull found and dropped, with its reason; the Drop tick drops or keeps a frame
        from turntable2mesh.app.panels import Section

        self.cull = QTableWidget(0, len(CULL_COLUMNS))
        self.cull.setObjectName("cull")
        self.cull.setHorizontalHeaderLabels(CULL_COLUMNS)
        self.cull.verticalHeader().setVisible(False)
        self.cull.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cull.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.cull.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        chdr = self.cull.horizontalHeader()
        chdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        chdr.setStretchLastSection(True)
        row_h = self.cull.verticalHeader().defaultSectionSize()
        head_h = chdr.sizeHint().height()
        self.cull.setMinimumHeight(head_h + 3 * row_h + 4)  # three rows, then it scrolls
        self.cull.setMaximumHeight(head_h + 6 * row_h + 4)
        self.cull.itemChanged.connect(self._cull_ticked)
        self.cull_section = Section("Cull", self.cull, key="groups.cull",
                                    tip=tip("Cull", "Blurred and broken photos the cull found. "
                                            "Tick Drop to leave a frame out of its ring; "
                                            "untick to keep it. Each change is a ring edit, "
                                            "backed up and undoable."))  # fmt: skip
        self.cull_section.setVisible(False)  # shown when the cull found or dropped something
        lay.addWidget(self.cull_section)
        self._cull_filling = False
        self.busy = False
        self.refresh_buttons()

    def set_project(self, root: Path) -> None:
        self.root = root
        self.reload()

    def reload(self) -> None:
        if self.root is None:
            return
        self.view = v = load(self.root)
        self.undo_info = _undo_info(self.root)
        colour = {"confirmed": "ok", "not confirmed": "warn"}.get(v.state, "error")
        self.state.setText(f"Grouping {v.state}")
        self.state.setStyleSheet(f"color: {self.colours[colour]};")
        self.summary.setText(summary(v))
        self.summary.setToolTip(v.error)
        if v.error:
            log.warning("grouping.toml can't be read: %s", v.error)
        self.table.clearSelection()
        self.table.setRowCount(len(v.rings))
        band = [QColor(self.colours["surface"]), QColor(self.colours["bg"])]
        side_index = {s: i for i, s in enumerate(v.sides)}
        for i, r in enumerate(v.rings):
            self.table.setRowHeight(i, THUMB.height() + 8)
            cells = ["", r.side, r.ring, r.height, r.level, str(r.frames), f"{r.first} – {r.last}",
                     r.mode, "yes" if r.solve else "no", ", ".join(r.plates), r.note]  # fmt: skip
            for j, text in enumerate(cells):
                it = QTableWidgetItem(text)
                it.setBackground(band[side_index[r.side] % 2])  # placements in alternating bands
                if j == 0:
                    pm = thumbnail(r.thumb)
                    if pm is not None:
                        it.setIcon(QIcon(pm))
                    it.setToolTip(r.first)
                if j == 5:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if j == 8 and not r.solve:
                    it.setForeground(QColor(self.colours["warn"]))
                if j == 1:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                if j == 10:
                    it.setToolTip(text)
                self.table.setItem(i, j, it)
        self.table.setColumnWidth(0, THUMB.width() + 12)
        self.outside.clearSelection()
        self.outside.setRowCount(len(v.outside))
        for i, o in enumerate(v.outside):
            for j, text in enumerate((o.stem, o.what, o.detail)):
                it = QTableWidgetItem(text)
                if o.kind in ("excluded", "unassigned") and j == 1:
                    it.setForeground(QColor(self.colours["warn"]))
                it.setToolTip(text)
                self.outside.setItem(i, j, it)
        self.fill_cull(v.cull)
        self.refresh_buttons()

    def fill_cull(self, rows: list[CullRow]) -> None:
        """The cull panel: one row per frame; hidden when there is nothing to show."""
        import html

        self._cull_filling = True
        try:
            self.cull.setRowCount(len(rows))
            for i, r in enumerate(rows):
                tick = QTableWidgetItem("")
                tick.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                tick.setCheckState(Qt.CheckState.Checked if r.dropped else Qt.CheckState.Unchecked)
                tick.setData(Qt.ItemDataRole.UserRole, r.stem)
                tick.setToolTip(tip("Drop", "Ticked: left out of its ring. Click to change"))
                self.cull.setItem(i, 0, tick)
                pic = f"<br><img src='{html.escape(r.crop)}' width='360'>" if r.crop else ""
                for j, text in enumerate((r.stem, r.ring, r.reason, r.state), start=1):
                    it = QTableWidgetItem(text)
                    if j == 1:
                        it.setToolTip(f"<b>{html.escape(r.stem)}</b>{pic}")
                    elif j == 3:
                        kept = f" (kept: {r.kept_why})" if r.kept_why else ""
                        it.setToolTip(tip(r.reason, r.detail + kept))
                    elif j == 4:
                        it.setToolTip(CULL_STATES.get(r.state, ""))
                    if j == 4 and r.state in ("Dropped", "Proposed"):
                        it.setForeground(QColor(self.colours["warn"]))
                    self.cull.setItem(i, j, it)
        finally:
            self._cull_filling = False
        self.cull_section.head.setText(f"Cull · {cull_summary(rows)}" if rows else "Cull")
        self.cull_section.setVisible(bool(rows))

    def _cull_ticked(self, it: QTableWidgetItem) -> None:
        """A Drop tick clicked: the tick shows the frame's state until the edit's job ends (the
        screen reloads then), so a cancelled edit leaves it as it was."""
        if self._cull_filling or it.column() != 0 or self.view is None:
            return
        stem = it.data(Qt.ItemDataRole.UserRole)
        row = next((r for r in self.view.cull if r.stem == stem), None)
        if row is None:
            return
        self._cull_filling = True
        it.setCheckState(Qt.CheckState.Checked if row.dropped else Qt.CheckState.Unchecked)
        self._cull_filling = False
        if self.busy or self.view.state not in ("confirmed", "not confirmed"):
            return
        self.cull_change(row)

    def cull_change(self, row: CullRow) -> bool:
        """Drop a kept frame (exclude it, reason "cull: ..."), or keep a dropped one (put it
        back into its ring); asks first, like every ring edit. True when the job was asked for."""
        if row.dropped:
            return self.run_edit("include", [row.stem])
        reason = f"cull: {row.reason}" + (f" ({row.detail})" if row.detail else "")
        return self.run_edit("exclude", [row.stem], reason=reason)

    # --- what is selected ---------------------------------------------------------------

    def selected_ring(self) -> str | None:
        rows = {i.row() for i in self.table.selectedItems()}
        if len(rows) != 1 or self.view is None:
            return None
        return self.view.rings[rows.pop()].ring

    def selected_outside(self) -> OutsideRow | None:
        rows = {i.row() for i in self.outside.selectedItems()}
        if len(rows) != 1 or self.view is None:
            return None
        return self.view.outside[rows.pop()]

    def next_ring(self, ring: str) -> str | None:
        """The ring shot after `ring` (capture order), or None."""
        if self.view is None:
            return None
        rf = self.view.ring_frames
        later = [r for r in rf if r != ring and rf[r] and rf[ring]
                 and rf[r][0] > rf[ring][-1]]  # fmt: skip
        order = {r.ring: k for k, r in enumerate(self.view.rings)}
        return min(later, key=lambda r: (rf[r][0], order[r])) if later else None

    def refresh_buttons(self) -> None:
        has = self.root is not None and self.view is not None and self.view.state != "missing"
        editable = (has and not self.busy and self.view is not None
                    and self.view.state in ("confirmed", "not confirmed"))  # fmt: skip
        self.open_btn.setEnabled(has)
        self.recheck_btn.setEnabled(has and not self.busy)
        self.confirm_btn.setEnabled(has and not self.busy and self.view.state == "not confirmed")
        u = self.undo_info
        self.undo_btn.setEnabled(bool(has and not self.busy and u and not u["blocked"]))
        if u and u["blocked"]:
            blocked = ", ".join(u["blocked"])
            why = f"'{u['message']}', changed since then ({blocked})"
            self.undo_btn.setToolTip(tip("Can't undo: changed since", why))
        elif u:
            self.undo_btn.setToolTip(tip("Undo", u["message"]))
        else:
            self.undo_btn.setToolTip(tip("Nothing to undo"))
        ring = self.selected_ring() if editable else None
        self.merge_btn.setEnabled(bool(ring and self.next_ring(ring)))
        self.split_btn.setEnabled(bool(ring and len(self.view.ring_frames.get(ring, [])) > 1))
        self.exclude_btn.setEnabled(editable)
        self.plate_btn.setEnabled(editable)
        self.rename_btn.setEnabled(bool(ring))
        self.relabel_btn.setEnabled(editable and self.letters_out_of_order())
        out = self.selected_outside() if editable else None
        self.putback_btn.setEnabled(bool(out and out.kind in ("excluded", "unassigned")))
        self.unplate_btn.setEnabled(bool(out and out.kind == "clean_plate"))
        why = "" if editable else ("Job running. Wait." if self.busy else
                                   "Grouping file unreadable.")  # fmt: skip
        edits = (self.merge_btn, self.split_btn, self.exclude_btn, self.plate_btn,
                 self.rename_btn, self.relabel_btn, self.putback_btn, self.unplate_btn)  # fmt: skip
        for b in edits:
            b.setStatusTip(why)

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.cull.setEnabled(not busy)
        self.refresh_buttons()

    # --- edits --------------------------------------------------------------------------

    def ask(self, title: str, text: str, warn: bool = False) -> bool:
        """Yes / no before an edit (tests replace this)."""
        box = QMessageBox(QMessageBox.Icon.Warning if warn else QMessageBox.Icon.Question,
                          title, text, parent=self)  # fmt: skip
        go = box.addButton("Go ahead" if warn else "Change",
                           QMessageBox.ButtonRole.AcceptRole)  # fmt: skip
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel if warn else go)
        box.exec()
        return box.clickedButton() is go

    def tell(self, text: str) -> None:
        """An edit that can't be made (tests replace this)."""
        QMessageBox.information(self, "Can't change rings", text)

    def choose(self, title: str, label: str, items: list[str]) -> str | None:
        """Pick one of a few choices (tests replace this)."""
        item, ok = QInputDialog.getItem(self, title, label, items, 0, False)
        return item if ok else None

    def dialog(self, dlg: FrameDialog) -> tuple[str, str, str] | None:
        """Run a frame dialog (tests replace this)."""
        return dlg.values() if dlg.exec() == QDialog.DialogCode.Accepted else None

    def run_edit(self, action: str, names: list[str], ring: str | None = None,
                 reason: str | None = None, new_id: str | None = None,
                 leave_out: str | None = None) -> bool:  # fmt: skip
        """Work the edit out read-only, say what it will do (and where clicks go), and
        on a yes run `group-edit` as a job. Returns True when the job was asked for."""
        from turntable2mesh.core.project import Project
        from turntable2mesh.stages import group_edit as GE

        if self.root is None:
            return False
        try:
            ed = GE.plan(Project.open(self.root), action, names, ring=ring, reason=reason,
                         new_id=new_id)  # fmt: skip
        except GE.NeedsRing as e:
            extra = [leave_out] if leave_out else []
            pick = self.choose("Which ring?", f"{e}.", e.choices + extra)
            if pick is None:
                return False
            if pick == leave_out:
                return self.run_edit(action, names, reason="no longer a clean plate")
            return self.run_edit(action, names, ring=pick, reason=reason, new_id=new_id)
        except GE.GroupError as e:
            self.tell(str(e))
            return False
        text = ed.message[0].upper() + ed.message[1:] + "."
        text += ("\n\nThe grouping file is backed up first, then checked again; the rings need "
                 "confirming afterwards.")  # fmt: skip
        if ed.moves or ed.parked:
            text += "\n\n" + "\n".join(ed.moves + ed.parked)
        cmd = ["group-edit", str(self.root), action, *names]
        for opt, val in (("--ring", ring), ("--reason", reason), ("--new-id", new_id)):
            if val:
                cmd += [opt, val]
        if ed.needs_confirm:
            text += "\n\n" + "\n\n".join(ed.checks)
            if not self.ask("Please check", text, warn=True):
                return False
            cmd.append("--confirm")
        elif not self.ask("Change rings?", text):
            return False
        self.edit_requested.emit(cmd)
        return True

    def letters_out_of_order(self) -> bool:
        """Placement letters that don't run A, B, C… in shooting order (gaps, or out of order)."""
        if self.view is None:
            return False
        rf = self.view.ring_frames
        rows = sorted((r for r in self.view.rings if rf.get(r.ring)), key=lambda r: rf[r.ring][0])
        sides = list(dict.fromkeys(r.side for r in rows if r.side and r.side != "–"))
        return sides != [chr(ord("A") + k) for k in range(len(sides))]

    def text_input(self, title: str, label: str, value: str) -> str | None:
        """One line of text (tests replace this)."""
        text, ok = QInputDialog.getText(self, title, label, text=value)
        return text.strip() if ok and text.strip() else None

    def rename_ring(self) -> None:
        ring = self.selected_ring()
        if ring:
            new = self.text_input(f"Rename {ring}", "New name", ring)
            if new and new != ring:
                self.run_edit("rename", [ring, new])

    def relabel_placements(self) -> None:
        self.run_edit("relabel", [])

    def undo_last(self) -> bool:
        """Undo the last edit after a yes (the edit's own words); runs `group-edit undo` as a job,
        which also re-checks the rings."""
        u = self.undo_info
        if self.root is None or not u or u["blocked"]:
            return False
        text = (f"Undo the last change: {u['message']}?\n\nThe rings go back to how they were "
                "before it, clicks included. The rings need confirming afterwards.")  # fmt: skip
        if not self.ask("Undo last change?", text):
            return False
        self.edit_requested.emit(["group-edit", str(self.root), "undo"])
        return True

    def merge_next(self) -> None:
        ring = self.selected_ring()
        nxt = self.next_ring(ring) if ring else None
        if ring and nxt:
            self.run_edit("merge", [ring, nxt])

    def split_ring(self) -> None:
        ring = self.selected_ring()
        if not ring or self.view is None:
            return
        frames = self.view.ring_frames[ring][1:]
        dlg = FrameDialog(self, f"Split {ring}", "New ring starts at", [(s, s) for s in frames],
                          new_id=f"{ring}_2")  # fmt: skip
        got = self.dialog(dlg)
        if got:
            self.run_edit("split", [ring, got[0]], new_id=got[2] or None)

    def _ring_frame_items(self) -> list[tuple[str, str]]:
        if self.view is None:
            return []
        return [(f"{s}  ({r})", s) for r, fr in self.view.ring_frames.items() for s in fr]

    def exclude_frame(self) -> None:
        ring = self.selected_ring()
        items = self._ring_frame_items()
        if ring:  # the selected ring's frames first
            items = [i for i in items if i[0].endswith(f"({ring})")] + \
                    [i for i in items if not i[0].endswith(f"({ring})")]  # fmt: skip
        got = self.dialog(FrameDialog(self, "Exclude frame", "Frame", items, reason=True))
        if got:
            self.run_edit("exclude", [got[0]], reason=got[1])

    def mark_plate(self) -> None:
        items = self._ring_frame_items()
        if self.view is not None:
            items = [(f"{o.stem}  ({o.what.lower()})", o.stem) for o in self.view.outside
                     if o.kind in ("excluded", "unassigned")] + items  # fmt: skip
        got = self.dialog(FrameDialog(self, "Clean plate", "Frame", items))
        if got:
            self.run_edit("plate", [got[0]])

    def put_back(self) -> None:
        out = self.selected_outside()
        if out and out.kind in ("excluded", "unassigned"):
            self.run_edit("include", [out.stem])

    def unmark_plate(self) -> None:
        out = self.selected_outside()
        if out and out.kind == "clean_plate":
            self.run_edit("unplate", [out.stem], leave_out="Leave out (excluded)")

    def open_file(self) -> None:
        if self.root is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root / "grouping.toml")))

    def recheck(self) -> None:
        if self.root is not None:
            self.recheck_requested.emit(["group", str(self.root)])

    def confirm(self) -> None:
        if self.root is not None:
            self.confirm_requested.emit(["group", str(self.root), "--yes"])
