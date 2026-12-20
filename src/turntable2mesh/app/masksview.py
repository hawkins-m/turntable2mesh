"""The Masks screen (slice S6): flagged frames first with their ring and reason, then every frame,
filterable by ring, as three-colour overlay thumbnails. The overview: editing happens on the Fix
page ("Edit this frame", or a double-click on any thumbnail, opens it on that frame). Nothing here
writes prompts/ or 20_masks/. Thumbnails load lazily: the visible ones first, in background
threads (app/masks.py renders them from existing files), the rest trickling in after."""

from __future__ import annotations

import html
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app import masks as M

log = logging.getLogger(__name__)
ICON = QSize(*M.THUMB)
KEY = Qt.ItemDataRole.UserRole + 1  # "ring/index" of the frame an item shows
WORKERS = 4
IN_FLIGHT = 8  # thumbnails being made at once; the rest wait their turn
TICK_MS = 40

# Masks is the overview, Fix is the editor (owner 2026-11-20). One primary button here, "Fix this
# frame" (the old tools' More menu went with the old windows, 2026-11-22).
EDIT_TIP = ("<b>Fix frame</b> &nbsp; <code>Enter</code><br>Opens the selected frame on Fix "
            "(or double-click a thumbnail)")  # fmt: skip


def to_qimage(a: np.ndarray) -> QImage:
    a = np.ascontiguousarray(a)
    h, w, _ = a.shape
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ThumbLoader(QObject):
    """Makes overlay thumbnails off the GUI thread, visible ones first."""

    ready = Signal(str, QImage)  # key, image (queued to the GUI thread)
    finished = Signal(float)  # seconds from start to the last thumbnail

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="thumbs")
        self.refs: dict[str, M.FrameRef] = {}
        self.order: list[str] = []
        self.done: dict[str, QImage] = {}
        self.inflight: set[str] = set()
        self.urgent: list[str] = []
        self.generation = 0
        self.t0 = 0.0
        self.first_s: float | None = None
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self.pump)

    def start(self, refs: dict[str, M.FrameRef]) -> None:
        self.generation += 1
        self.refs, self.order = refs, list(refs)
        self.done, self.inflight, self.urgent = {}, set(), []
        self.t0, self.first_s = time.monotonic(), None
        self.timer.start()

    def want(self, keys: list[str]) -> None:
        """These are on screen now: make them next."""
        keys = [k for k in keys if k in self.refs]  # cached ones aren't being made
        self.urgent = [k for k in keys if k not in self.done] + [
            k for k in self.urgent if k not in keys and k not in self.done]  # fmt: skip

    def pump(self) -> None:
        while len(self.inflight) < IN_FLIGHT:
            key = next((k for k in self.urgent if k not in self.done and k not in self.inflight),
                       None) or next((k for k in self.order if k not in self.done
                                      and k not in self.inflight), None)  # fmt: skip
            if key is None:
                break
            self.inflight.add(key)
            gen = self.generation
            fut = self.pool.submit(M.render, self.refs[key])
            fut.add_done_callback(lambda f, k=key, g=gen: self._done(k, g, f))
        if not self.inflight and len(self.done) == len(self.order):
            self.timer.stop()
            self.finished.emit(time.monotonic() - self.t0)

    def _done(self, key: str, gen: int, fut) -> None:  # worker thread
        if gen != self.generation:
            return
        arr = fut.result() if not fut.exception() else None
        img = to_qimage(arr) if arr is not None else QImage()
        self.ready.emit(key, img)  # queued: _store runs in the GUI thread

    def store(self, key: str, img: QImage) -> None:
        self.inflight.discard(key)
        self.done[key] = img
        if self.first_s is None:
            self.first_s = time.monotonic() - self.t0

    def shutdown(self) -> None:
        self.timer.stop()
        self.generation += 1
        self.pool.shutdown(wait=False, cancel_futures=True)


class MasksScreen(QWidget):
    edit_requested = Signal(str, int)  # ring, frame index: open the Fix page there
    thumb_made = Signal(str, QImage)  # key, overlay thumbnail (the Fix page's filmstrip)
    loaded = Signal(object)  # MasksView after each (re)load

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.colours = colours
        self.cache: dict[str, QImage] = {}  # key -> overlay thumbnail, kept across reloads
        self.changed: set[str] = set()  # keys whose masks changed in the last picker job
        self.root: Path | None = None
        self.view: M.MasksView | None = None
        self.load_s: float | None = None
        self.loader = ThumbLoader(self)
        self.loader.ready.connect(self._thumb_ready)
        self.loader.finished.connect(self._all_loaded)
        from turntable2mesh.app.panels import Section, fold_split, keep_sizes

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        acts = QHBoxLayout(header)
        acts.setContentsMargins(8, 3, 8, 3)
        acts.setSpacing(8)
        title = QLabel("Masks")
        title.setObjectName("regiontitle")
        acts.addWidget(title)
        self.summary = QLabel("")
        self.summary.setObjectName("dim")
        acts.addWidget(self.summary)
        legend = QLabel(
            "<span style='color:#3cdc3c'>■</span> kept &nbsp; "
            "<span style='color:#ff4040'>■</span> SAM 2 &nbsp; "
            "<span style='color:#5a82ff'>■</span> backdrop")  # fmt: skip
        legend.setTextFormat(Qt.TextFormat.RichText)
        legend.setToolTip("Green: kept · red: removed by SAM 2 · blue: removed by the backdrop "
                          "model")  # fmt: skip
        acts.addWidget(legend)
        acts.addStretch(1)
        self.selected_label = QLabel("")
        self.selected_label.setObjectName("dim")
        acts.addWidget(self.selected_label)
        self.edit_btn = QPushButton("Fix frame")
        self.edit_btn.setObjectName("primary")
        self.edit_btn.setToolTip(EDIT_TIP)
        self.edit_btn.setEnabled(False)  # until a frame is selected
        self.edit_btn.clicked.connect(self.edit_selected)
        self.action_buttons = [self.edit_btn]
        for b in self.action_buttons:
            acts.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(header)
        from turntable2mesh.app.steps import LINES
        from turntable2mesh.app.widgets import step_line

        line = step_line(LINES["Masks"])
        line.setContentsMargins(8, 4, 8, 0)
        line.setToolTip("Nothing here starts processing")
        lay.addWidget(line)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setObjectName("maskssplit")
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(4, 4, 4, 0)
        self.flagged = QTableWidget(0, 6)
        self.flagged.setHorizontalHeaderLabels(["Overlay", "Zoom", "Ring", "Frame", "Status",
                                                "Reason"])  # fmt: skip
        self.flagged.verticalHeader().setVisible(False)
        self.flagged.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.flagged.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.flagged.setIconSize(ICON)
        hdr = self.flagged.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setStretchLastSection(True)
        self.flagged.verticalScrollBar().valueChanged.connect(self._request_visible)
        self.flagged.itemSelectionChanged.connect(self._flagged_selected)
        self.flagged.itemDoubleClicked.connect(lambda it: self._edit_key(self._row_key(it.row())))
        self.flag_section = Section("Flagged frames", self.flagged, key="masks.flagged", fill=True)
        tl.addWidget(self.flag_section)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(4, 2, 4, 0)
        row = QHBoxLayout()
        self.ring_filter = QComboBox()
        self.ring_filter.setToolTip("<b>Ring</b><br>Shows one ring, or all")
        self.ring_filter.currentIndexChanged.connect(self._filter)
        row.addWidget(QLabel("Ring"))
        row.addWidget(self.ring_filter)
        self.load_label = QLabel("")
        self.load_label.setObjectName("dim")
        row.addWidget(self.load_label, 1)
        self.grid = QListWidget()
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setIconSize(ICON)
        self.grid.setGridSize(QSize(ICON.width() + 16, ICON.height() + 46))
        self.grid.setWordWrap(True)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.grid.verticalScrollBar().valueChanged.connect(self._request_visible)
        self.grid.itemSelectionChanged.connect(self._grid_selected)
        self.grid.itemDoubleClicked.connect(lambda it: self._edit_key(it.data(KEY)))
        allw = QWidget()
        al = QVBoxLayout(allw)
        al.setContentsMargins(0, 0, 0, 0)
        al.addLayout(row)
        al.addWidget(self.grid)
        self.all_section = Section("All frames", allw, key="masks.all", fill=True)
        bl.addWidget(self.all_section)
        split.addWidget(top)
        split.addWidget(bottom)
        split.setSizes([300, 420])
        keep_sizes(split, "masks.split")
        lay.addWidget(split, 1)
        # a folded panel's pane shrinks to its header; the other takes the room (ui2-7)
        fold_split(split, [(top, self.flag_section), (bottom, self.all_section)])
        from PySide6.QtGui import QKeySequence, QShortcut

        for k in ("Return", "Enter"):
            sc = QShortcut(QKeySequence(k), self, self.edit_selected)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.items: dict[str, list] = {}  # key -> widgets (table items / list items) showing it
        self.placeholder = self._placeholder()
        self.selected: str | None = None  # "ring/index"

    # --- selection and "Edit this frame" ----------------------------------------------------

    def _row_key(self, row: int) -> str | None:
        it = self.flagged.item(row, 0)
        return it.data(KEY) if it is not None else None

    def _flagged_selected(self) -> None:
        rows = {i.row() for i in self.flagged.selectedIndexes()}
        if rows:
            self.grid.blockSignals(True)
            self.grid.clearSelection()
            self.grid.blockSignals(False)
            self._select(self._row_key(min(rows)))

    def _grid_selected(self) -> None:
        its = self.grid.selectedItems()
        if its:
            self.flagged.blockSignals(True)
            self.flagged.clearSelection()
            self.flagged.blockSignals(False)
            self._select(its[0].data(KEY))

    def _select(self, key: str | None) -> None:
        self.selected = key
        self.edit_btn.setEnabled(key is not None)
        self.selected_label.setText(key.replace("/", " frame ") if key else "")

    def hints(self) -> list[tuple[str, str, str]]:
        """What the mouse and keys do here (the window's status bar)."""
        return [("L", "", "select frame"), ("L", "double", "open on Fix"),
                ("", "Enter", "Fix frame"), ("W", "", "scroll")]  # fmt: skip

    def edit_selected(self) -> None:
        self._edit_key(self.selected)

    def _edit_key(self, key: str | None) -> None:
        if not key:
            return
        ring, idx = key.rsplit("/", 1)
        self._select(key)
        self.edit_requested.emit(ring, int(idx))

    def _placeholder(self) -> QIcon:
        pm = QPixmap(ICON)
        pm.fill(QColor(self.colours["bg"]))
        return QIcon(pm)

    @staticmethod
    def key(ref: M.FrameRef) -> str:
        return f"{ref.ring}/{ref.index}"

    def reload_ring(self, ring: str, changed_stems: list[str]) -> None:
        """After a picker job on `ring`: reload the model and that ring's thumbnails (the other
        rings' stay), and mark the frames whose masks changed (replacing the ring's old marks)."""
        stems = set(changed_stems)
        for k in [k for k in self.cache if k.startswith(f"{ring}/")]:
            del self.cache[k]
        self.changed = {k for k in self.changed if not k.startswith(f"{ring}/")}
        if self.view is not None:
            self.changed |= {self.key(f) for f in self.view.frames
                             if f.ring == ring and f.stem in stems}  # fmt: skip
        self.reload(keep_cache=True)

    def set_project(self, root: Path) -> None:
        self.root = root
        self.cache, self.changed = {}, set()
        self.reload()

    def reload(self, keep_cache: bool = False) -> None:
        if self.root is None:
            return
        if not keep_cache:
            self.cache = {}
        self.view = v = M.load(self.root)
        self.load_s = None
        self.summary.setText(v.summary())
        self.items = {}
        refs = {self.key(f): f for f in v.frames}
        # flagged table
        self.flagged.setRowCount(len(v.flagged))
        for i, r in enumerate(v.flagged):
            self.flagged.setRowHeight(i, ICON.height() + 8)
            k = self.key(r.frame)
            thumb = QTableWidgetItem("")
            thumb.setIcon(self.placeholder)
            thumb.setData(KEY, k)
            self.items.setdefault(k, []).append(thumb)
            zoom = QTableWidgetItem("")
            if r.zoom is not None:
                pm = QPixmap(str(r.zoom))
                if not pm.isNull():
                    zoom.setIcon(
                        QIcon(
                            pm.scaled(
                                ICON,
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation,
                            )
                        )
                    )
            status = QTableWidgetItem("needs you" if r.kind == "needs a human" else "noted")
            status.setToolTip(f"flag class {r.classes}")
            status.setForeground(QColor(self.colours["warn" if r.kind == "needs a human"
                                                     else "text_dim"]))  # fmt: skip
            reason = QTableWidgetItem("")
            reason.setData(Qt.ItemDataRole.UserRole, "; ".join(t for t, _ in r.plain))
            reason.setToolTip(f"The flags stage's words: {r.reason}")
            cells = [thumb, zoom, QTableWidgetItem(r.frame.ring),
                     QTableWidgetItem(f"{r.frame.index} · {r.frame.stem}"), status,
                     reason]  # fmt: skip
            for j, it in enumerate(cells):
                self.flagged.setItem(i, j, it)
            from turntable2mesh.app.fixpage import short_reason

            full = "; ".join(t for t, _ in r.plain) or r.reason
            text = QLabel(short_reason(full))
            reason.setToolTip((M.plain_html(r.plain, self.colours["text_dim"])
                               + f"<br><small>Flags stage: {html.escape(r.reason)}</small>")
                              if r.plain else r.reason)  # fmt: skip
            text.setTextFormat(Qt.TextFormat.RichText)
            text.setWordWrap(True)
            text.setToolTip(reason.toolTip())
            text.setContentsMargins(6, 2, 6, 2)
            text.setStyleSheet("background: transparent")
            text.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self.flagged.setCellWidget(i, 5, text)
        self.flagged.setColumnWidth(0, ICON.width() + 12)
        self.flagged.setColumnWidth(1, ICON.width() + 12)
        if not v.flagged:
            self.flagged.setRowCount(1)
            self.flagged.removeCellWidget(0, 5)
            msg = v.flags_state or "No frames flagged."
            self.flagged.setItem(0, 5, QTableWidgetItem(msg))
        # all frames, each ring after a header tile with its anchor state
        self.grid.clear()
        self.ring_headers: dict[str, QListWidgetItem] = {}
        for f in v.frames:
            if f.ring not in self.ring_headers:
                h = QListWidgetItem("")
                h.setFlags(Qt.ItemFlag.ItemIsEnabled)  # not selectable: no frame behind it
                h.setData(Qt.ItemDataRole.UserRole, f.ring)
                h.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                font = h.font()
                font.setBold(True)
                h.setFont(font)
                self.grid.addItem(h)
                self.ring_headers[f.ring] = h
            mark = " \N{BLACK CIRCLE}" if self.key(f) in self.changed else ""
            it = QListWidgetItem(self.placeholder, f"{f.ring} {f.index}{mark}\n{f.stem}")
            it.setData(Qt.ItemDataRole.UserRole, f.ring)
            it.setData(KEY, self.key(f))
            it.setToolTip(f.label)
            self.grid.addItem(it)
            self.items.setdefault(self.key(f), []).append(it)
        self._show_anchor_state()
        self.load_label.setText("")
        self._select(None)
        # flagged frames first, then the grid in order
        order = [self.key(r.frame) for r in v.flagged] + [k for k in refs]
        for k in list(self.cache):
            if k in refs:
                self._show_thumb(k, self.cache[k])
        self.loader.start({k: refs[k] for k in dict.fromkeys(order) if k not in self.cache})
        QTimer.singleShot(0, self, self._request_visible)  # cancelled if the screen goes
        self.loaded.emit(v)

    def refresh_anchors(self) -> None:
        """After anchors are saved on the Fix page: each ring's anchor state again, without
        reloading the frames or thumbnails."""
        if self.root is None or self.view is None:
            return
        from turntable2mesh.core.project import Project

        self.view.anchors = M.anchor_state(Project.open(self.root), self.view.rings)
        self._show_anchor_state()

    def _show_anchor_state(self) -> None:
        """The summary line, the ring dropdown and the grid's ring headers."""
        v = self.view
        self.summary.setText(v.summary())
        keep = self.ring_filter.currentData()
        self.ring_filter.blockSignals(True)
        self.ring_filter.clear()
        self.ring_filter.addItem(f"all rings ({v.anchored()} of {len(v.rings)} have anchors)",
                                 None)  # fmt: skip
        for r in v.rings:
            self.ring_filter.addItem(f"{r}  ·  {v.anchor_text(r)}", r)
        i = self.ring_filter.findData(keep) if keep else 0
        self.ring_filter.setCurrentIndex(max(i, 0))
        self.ring_filter.blockSignals(False)
        for r, h in getattr(self, "ring_headers", {}).items():
            h.setText(f"{r}\n{v.anchor_text(r)}")
            h.setForeground(QColor(self.colours["text" if v.anchors.get(r) else "warn"]))

    def frame_items(self) -> list[QListWidgetItem]:
        """The grid's frame tiles in order (the ring header tiles left out)."""
        return [it for it in (self.grid.item(i) for i in range(self.grid.count()))
                if it.data(KEY)]  # fmt: skip

    def show_ring(self, ring: str) -> None:
        i = self.ring_filter.findData(ring)
        if i >= 0:
            self.ring_filter.setCurrentIndex(i)

    def _filter(self) -> None:
        ring = self.ring_filter.currentData()
        for i in range(self.grid.count()):
            it = self.grid.item(i)
            it.setHidden(ring is not None and it.data(Qt.ItemDataRole.UserRole) != ring)
        self._request_visible()

    def _visible_keys(self) -> list[str]:
        keys = []
        vp = self.flagged.viewport().rect()
        for i in range(self.flagged.rowCount()):
            it = self.flagged.item(i, 0)
            if it is not None and it.data(KEY) and self.flagged.visualItemRect(it).intersects(vp):
                keys.append(it.data(KEY))
        vp = self.grid.viewport().rect()
        for i in range(self.grid.count()):
            it = self.grid.item(i)
            if (it.data(KEY) and not it.isHidden()
                    and self.grid.visualItemRect(it).intersects(vp)):  # fmt: skip
                keys.append(it.data(KEY))
        return keys

    def _request_visible(self, *_: object) -> None:
        try:
            self.loader.want(self._visible_keys())
        except RuntimeError:  # the window is being destroyed
            pass

    def _thumb_ready(self, key: str, img: QImage) -> None:
        self.loader.store(key, img)
        if img.isNull():
            return
        self.cache[key] = img
        self._show_thumb(key, img)

    def _show_thumb(self, key: str, img: QImage) -> None:
        from turntable2mesh.app.fixpage import badge_image

        self.thumb_made.emit(key, img)
        if key in self.changed:
            img = badge_image(img, False, True, self.colours)
        icon = QIcon(QPixmap.fromImage(img))
        for w in self.items.get(key, []):
            w.setIcon(icon)

    def _all_loaded(self, seconds: float) -> None:
        self.load_s = seconds
        first = self.loader.first_s or 0.0
        self.load_label.setText(f"{len(self.loader.done)} thumbnails")
        self.load_label.setToolTip(f"Made in {seconds:.1f} s (first after {first * 1000:.0f} "
                                   "ms)")  # fmt: skip
        log.info("masks: %d thumbnails in %.2f s (first after %.0f ms)", len(self.loader.done),
                 seconds, first * 1000)  # fmt: skip

    def shutdown(self) -> None:
        self.loader.shutdown()
