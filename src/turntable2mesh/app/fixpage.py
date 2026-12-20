"""The Fix page (slices S7, S10a): the edit canvas on the frame chosen on Masks, a GIMP /
Photoshop-style tool rail, the overlay with its opacity, a filmstrip of the ring (flagged and
changed frames marked), and the old pickers as a fallback on the rail.

The mask tools (lasso, anchor clicks, per-frame cut) save only through app/editing.py, behind
the pickers' rules (preview in a staging copy, a snapshot before every save, undo by hash). Keys:
L lasso (Shift / Ctrl held makes it a cut), A anchor clicks, Shift+C per-frame cut. Nothing
below the canvas changes height: the hint and the edit status are fixed two-line labels, and the
edit bar is always there."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app import canvas as C
from turntable2mesh.app import masks as M

log = logging.getLogger(__name__)
STRIP_ICON = QSize(120, 80)

# (id, name, key, what it does). Pen and
# lasso are one tool (every lasso is already a pen). The lasso has no separate add / cut modes:
# Shift or Ctrl held while drawing makes a shape a cut.
TOOLS = [
    ("hand", "Hand", "H", "Drag to pan (also middle drag, Space, two fingers)"),
    ("zoom", "Zoom", "Z", "Click in, Ctrl/Alt-click out, drag a box"),
    ("lasso", "Lasso", "L", "Draw to add; Shift or Ctrl cuts. S preview, Y save"),
    ("clicks", "Clicks", "A", "Click keeps, Shift-click removes. Anchors: V copy, Alt+←/→ "
     "move, Delete clear"),
    ("framecut", "Per-frame cut", "Shift+C", "Cut this frame only; Shift or Ctrl keeps. S "
     "preview, Y save"),
]  # fmt: skip
IDLE = "No edits. Pick a tool."
ZOOM_TIP = (
    "<b>Zoom</b><br>Wheel or trackpad pinch: zoom at the cursor<br>"
    "Ctrl+0: fit to window<br>Ctrl+1: 100 %<br>Ctrl++ / Ctrl+−: zoom in / out<br>"
    "Zoom tool (Z): click in, Ctrl/Alt + click out, drag a box<br>"
    "Pan: middle drag, Space + drag, two-finger scroll, or the hand tool (H)<br>"
    "←/→: previous / next frame · PgUp/PgDn: previous / next ring"
)


class RailTips(QObject):
    """Tooltips and hint-line text for every rail button, disabled ones included: Qt sends a
    disabled widget's tooltip event on to its parent, so the rail shows the child's tip."""

    def __init__(self, rail: QWidget, page: FixPage) -> None:
        super().__init__(rail)
        self.rail, self.page = rail, page

    def button_at(self, pos) -> QToolButton | None:
        w = self.rail.childAt(pos)
        while w is not None and not isinstance(w, QToolButton):
            w = w.parentWidget() if w is not self.rail else None
        return w

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802 - Qt API
        t = ev.type()
        if obj is self.rail and t == QEvent.Type.ToolTip:
            b = self.button_at(ev.pos())
            if b is not None and b.toolTip():
                QToolTip.showText(ev.globalPos(), b.toolTip(), b)
                self.page.hover_hint(b)
                return True
        elif obj is self.rail and t == QEvent.Type.Leave:
            self.page.hover_hint(None)
        elif isinstance(obj, QToolButton) and t == QEvent.Type.Enter:
            self.page.hover_hint(obj)
        elif isinstance(obj, QToolButton) and t == QEvent.Type.Leave:
            self.page.hover_hint(None)
        return False


def tool_icon(kind: str, colour: str, size: int = 24) -> QIcon:
    """Line icons drawn in code (no image files in the repo)."""
    pm = QPixmap(size * 2, size * 2)  # drawn at 2x for sharp scaling
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    pen = QPen(QColor(colour), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)  # fmt: skip
    p.setPen(pen)
    s = size
    if kind == "hand":
        for i, (x, top) in enumerate(((8, 6), (11, 4), (14, 5), (17, 7))):
            p.drawLine(QPointF(x, top), QPointF(x, 13))
            del i
        path = QPainterPath(QPointF(6.5, 12))
        path.lineTo(4.5, 10.5)
        path.quadTo(3, 11, 4.5, 14)
        path.lineTo(8, 19.5)
        path.quadTo(9, 21, 11, 21)
        path.lineTo(15, 21)
        path.quadTo(18.5, 21, 18.5, 16)
        path.lineTo(18.5, 9)
        p.drawPath(path)
    elif kind == "zoom":
        p.drawEllipse(QPointF(10, 10), 6, 6)
        p.drawLine(QPointF(14.5, 14.5), QPointF(20, 20))
        p.drawLine(QPointF(7.5, 10), QPointF(12.5, 10))
        p.drawLine(QPointF(10, 7.5), QPointF(10, 12.5))
    elif kind in ("add", "cut", "lasso"):
        path = QPainterPath(QPointF(6, 17))
        path.cubicTo(1, 12, 4, 4, 12, 4)
        path.cubicTo(20, 4, 22, 11, 17, 14)
        path.cubicTo(13, 16.5, 9, 15, 8, 18)
        path.quadTo(7.5, 20.5, 9.5, 21)
        p.drawPath(path)
        if kind == "add":
            p.drawLine(QPointF(9, 9.5), QPointF(15, 9.5))
            p.drawLine(QPointF(12, 6.5), QPointF(12, 12.5))
        elif kind == "cut":
            p.drawLine(QPointF(9, 9.5), QPointF(15, 9.5))
    elif kind == "clicks":
        p.drawEllipse(QPointF(12, 12), 6.5, 6.5)
        p.setBrush(QColor(colour))
        p.drawEllipse(QPointF(12, 12), 2.2, 2.2)
        p.drawLine(QPointF(12, 2), QPointF(12, 5))
        p.drawLine(QPointF(12, 19), QPointF(12, 22))
        p.drawLine(QPointF(2, 12), QPointF(5, 12))
        p.drawLine(QPointF(19, 12), QPointF(22, 12))
    elif kind == "pen":
        pts = [QPointF(4, 18), QPointF(9, 6), QPointF(16, 14), QPointF(20, 5)]
        for a, b in zip(pts, pts[1:], strict=False):
            p.drawLine(a, b)
        for q in pts:
            p.drawRect(QRectF(q.x() - 1.6, q.y() - 1.6, 3.2, 3.2))
    elif kind == "framecut":
        p.drawRect(QRectF(3.5, 5.5, 17, 13))
        dash = QPen(pen)
        dash.setDashPattern([1.5, 1.8])
        p.setPen(dash)
        p.drawLine(QPointF(2, 20.5), QPointF(22, 3.5))
    elif kind in ("oldpicker", "oldcut"):
        p.drawRect(QRectF(3.5, 6.5, 13, 13))
        p.drawLine(QPointF(12, 12), QPointF(20.5, 3.5))
        p.drawLine(QPointF(15, 3.5), QPointF(20.5, 3.5))
        p.drawLine(QPointF(20.5, 3.5), QPointF(20.5, 9))
        if kind == "oldcut":
            dash = QPen(pen)
            dash.setDashPattern([1.2, 1.5])
            p.setPen(dash)
            p.drawLine(QPointF(4.5, 18.5), QPointF(12, 10))
    del s
    p.end()
    return QIcon(pm)


def badge_image(img: QImage, flagged: bool, changed: bool, colours: dict[str, Any]) -> QImage:
    """A thumbnail with its marks: an amber border when flagged, a teal dot when its mask
    changed in the last picker job."""
    if not (flagged or changed) or img.isNull():
        return img
    out = img.convertToFormat(QImage.Format.Format_RGB32)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if flagged:
        p.setPen(QPen(QColor(colours["warn"]), 4))
        p.drawRect(QRectF(2, 2, out.width() - 4, out.height() - 4))
    if changed:
        r = max(6, out.width() // 14)
        p.setPen(QPen(QColor("black"), 1.5))
        p.setBrush(QColor(colours["accent"]))
        p.drawEllipse(QPointF(out.width() - r - 5, r + 5), r, r)
    p.end()
    return out


def rss_mb() -> float:
    """This process's resident memory (Linux)."""
    try:
        with open(f"/proc/{os.getpid()}/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class FullLoader(QObject):
    """Decodes a full-resolution frame into a pyramid off the GUI thread."""

    ready = Signal(int, object, float)  # generation, levels (list[QImage]), seconds
    overlay_ready = Signal(int, object, int)  # generation, full-resolution overlay, mask width

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fullres")
        self.generation = 0

    def load(self, path: Path) -> int:
        self.generation += 1
        gen, t0 = self.generation, time.monotonic()

        def work():
            try:
                levels = C.pyramid(path)
            except (OSError, ValueError) as e:
                log.warning("full-resolution frame %s: %s", path, e)
                levels = []
            if gen == self.generation:
                self.ready.emit(gen, levels, time.monotonic() - t0)

        self.pool.submit(work)
        return gen

    def load_overlay(self, full_mask: Path, fg: Path | None, gen: int) -> None:
        """The full-resolution overlay for generation `gen` (queued after its photo)."""

        def work():
            try:
                fga = C.load_mask(fg)
                img = C.full_overlay_image(full_mask, fga)
                mw = fga.shape[1] if fga is not None else 0
            except (OSError, ValueError) as e:
                log.warning("full-resolution overlay %s: %s", full_mask, e)
                img, mw = None, 0
            if gen == self.generation and img is not None and mw:
                self.overlay_ready.emit(gen, img, mw)

        self.pool.submit(work)

    def shutdown(self) -> None:
        self.generation += 1
        self.pool.shutdown(wait=False, cancel_futures=True)


class Worker(QObject):
    """One background task at a time for the edit session (preview, write)."""

    done = Signal(str, object, object)  # task, result, error message

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edit")
        self.busy = False

    def run(self, task: str, fn) -> None:
        self.busy = True

        def work():
            try:
                res, err = fn(), None
            except Exception as e:  # noqa: BLE001 - shown on the page
                res, err = None, f"{type(e).__name__}: {e}"
            self.done.emit(task, res, err)

        self.pool.submit(work)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=True)


class LiveBridge(QObject):
    """Live SAM 2 results from the preview thread to the GUI thread."""

    ready = Signal(str, int, object, float, str)  # ring, frame, final mask, seconds, error


LEGEND = "Click: keep (green +) · Shift+click: remove (red −)"

# what the mouse and keys do now, per tool (the window's status bar; app/hintbar.py)
TOOL_HINTS: dict[str, list[tuple[str, str, str]]] = {
    "hand": [("L", "drag", "pan"), ("W", "", "zoom"), ("", "Ctrl 0", "fit")],
    "zoom": [("L", "", "zoom in"), ("L", "Ctrl", "zoom out"), ("L", "drag", "zoom to box")],
    "lasso": [("L", "drag", "draw"), ("L", "", "straight edge"), ("", "Shift", "cut"),
              ("M", "drag", "pan"), ("", "Y", "save")],
    "clicks": [("L", "", "keep point"), ("L", "Shift", "remove point"), ("M", "drag", "pan"),
               ("", "Y", "save"), ("", "N", "next")],
    "framecut": [("L", "drag", "cut"), ("", "Shift", "keep"), ("M", "drag", "pan"),
                 ("", "Y", "save")],
    "space": [("L", "drag", "pan")],
}  # fmt: skip
FLAG_KEYS = [("", "Tab", "next flag"), ("", "Shift Tab", "previous flag"),
             ("", "B", "before / after")]  # fmt: skip
NAV_KEYS = [("", "← →", "frame"), ("", "PgUp PgDn", "ring"), ("", "O", "overlay")]


def short_reason(text: str | None) -> str:
    """A flag's reason in two or three words (the full reason is the tooltip)."""
    t = (text or "").lower()
    if "probably kept" in t or "kept background" in t:
        return "kept background?"
    if "cut away on this frame only" in t:
        return "cut on this frame"
    if "jump" in t:
        return "mask jumps"
    if "dip" in t or "shrink" in t:
        return "mask shrinks"
    if "autofix" in t or "suggest" in t:
        return "autofix suggestion"
    words = (text or "").split()
    return " ".join(words[:3]) + ("…" if len(words) > 3 else "")


class RingCounter(QLabel):
    """ "Ring 2 of 5 · 3 left": as wide as its longest text from the start. The text comes when
    the page opens a ring (deferred one event-loop turn after the page shows); sized by its text,
    the label was laid out empty (7 px) and the header moved when the text came, and a check
    made before the next layout pass saw it squashed (test_every_screen_whole_at_size, 40 of 50
    runs under a parallel test suite, 2026-12-15)."""

    WIDEST = ("Ring 88 of 88 · 88 left", "Ring 88 of 88 · all done")

    def _reserve(self, hint: QSize) -> QSize:
        fm = self.fontMetrics()
        m = self.contentsMargins()
        w = max(fm.horizontalAdvance(t) for t in self.WIDEST) + m.left() + m.right() + 2
        return QSize(max(hint.width(), w), hint.height())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return self._reserve(super().sizeHint())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return self._reserve(super().minimumSizeHint())


class FixPage(QWidget):
    saved = Signal(str, list)  # ring, frame stems written by an edit (the Masks screen reloads)
    anchors_saved = Signal(str)  # ring whose anchors were written (first or later: the sidebar)
    hints_changed = Signal()  # the status bar's mouse and key hints changed (hints())
    go_process = Signal()  # Next after the last ring that needs attention
    live_gpu = 0  # the live preview's GPU (owner: GPU 0)

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.colours = colours
        self.root: Path | None = None
        self.view: M.MasksView | None = None
        self.ring: str | None = None
        self.index = 0
        self.frames: list[M.FrameRef] = []
        self.flagged: dict[str, str] = {}  # "ring/index" -> reason (plain words)
        self.changed: set[str] = set()  # "ring/index" whose masks changed in the last picker job
        self.thumbs: dict[str, QImage] = {}
        self.files: C.FrameFiles | None = None
        self.full_s: float | None = None
        self.loader = FullLoader(self)
        self.loader.ready.connect(self._full_ready)
        self.loader.overlay_ready.connect(self._full_overlay_ready)
        self.full_gen = 0
        self.session = None  # editing.CutSession while shapes or a preview are unsaved
        self.worker = Worker(self)
        self.worker.done.connect(self._task_done)
        self.full_overlay: tuple[Any, int] | None = None  # (image, mask width) of this frame
        self.live = None  # anchor_live.LivePreview while an anchor session is open
        self.live_bridge = LiveBridge(self)
        self.live_bridge.ready.connect(self._live_ready)
        self.live_cache: dict[tuple[str, int], Any] = {}  # (ring, frame) -> final mask (live)
        self.live_server_factory = None  # tests: a fake SAM 2 preview server
        self.turntable_cache: dict[str, Any] = {}
        # the live SAM 2 masks of saved anchors (ring, frame): the overlay after a save on a ring
        # with no masks yet, so a saved ring doesn't look blank (owner, 2026-11-22)
        self.saved_masks: dict[tuple[str, int], Any] = {}
        self.anchor_state: dict[str, bool] = {}  # ring -> has usable saved anchors
        self.saved_pending: set[tuple[str, int]] = set()  # saved anchors sent to the live preview

        # Layout 1 (owner, 2026-12-11): Blender's image editor. A header (ring, frame, flag
        # navigation, before / after, zoom), the tool shelf on the left, one canvas, folding
        # property panels on the right, the ring's frame strip along the bottom; the window's
        # status bar says what the mouse and keys do (hints()). Every edit, preview and save
        # still runs through this page's own code below.
        from turntable2mesh.app.panels import Section, keep_sizes, stack
        from turntable2mesh.app.widgets import ElidedLabel, Spinner, tip

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = QFrame()
        self.header.setObjectName("header")
        head = QHBoxLayout(self.header)
        head.setContentsMargins(8, 3, 8, 3)
        head.setSpacing(8)
        title = QLabel("Fix")
        title.setObjectName("regiontitle")
        self.frame_label = QLabel("No frame open")
        self.frame_label.setObjectName("framelabel")
        self.source_label = QLabel("")
        self.source_label.setObjectName("dim")
        self.ring_label = QLabel("")  # the ring's name (the selector shows it; kept for tests)
        self.ring_label.setObjectName("ringname")
        self.ring_label.setVisible(False)
        self.ring_combo = QComboBox()
        self.ring_combo.setObjectName("ringselector")
        self.ring_combo.setToolTip(tip("Ring", "The ring shown, with its anchors' state",
                                       "PgUp / PgDn"))  # fmt: skip
        self.ring_combo.setMinimumContentsLength(18)
        self.ring_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.ring_combo.activated.connect(self._ring_chosen)
        # always shown: "Ring 2 of 5 · 3 left" and a tick per finished ring
        self.ring_progress = RingCounter("")
        self.ring_progress.setObjectName("ringcounter")
        self.ring_progress.setStyleSheet("font-weight: 600;")
        self.ring_progress.setToolTip(tip("Rings", "Which ring this is, and how many still need "
                                          "you", "PgUp / PgDn"))  # fmt: skip
        self.ring_ticks = QLabel("")
        self.ring_ticks.setObjectName("ringticks")
        self.ring_ticks.setTextFormat(Qt.TextFormat.RichText)
        # the marks wrap onto a second line when the window is narrow: one mark per ring set the
        # page's minimum width, so 15 rings held the window over 1280 px (first-run, 2026-12-13)
        self.ring_ticks.setWordWrap(True)
        self.ring_ticks.setMinimumWidth(120)  # about 8 marks a line
        # each mark is a link (ui2-7): a tick goes to that ring, a dot or circle to its
        # first frame that needs attention; the pointer is a hand over them
        self.ring_ticks.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.ring_ticks.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # PgUp / PgDn stay the ring keys
        self.ring_ticks.linkActivated.connect(self.ring_tick_clicked)
        self.ring_ticks.linkHovered.connect(self._ring_tick_hovered)
        self._ring_tick_tips: dict[str, str] = {}
        self.prev_flag_btn = QToolButton()
        self.prev_flag_btn.setArrowType(Qt.ArrowType.LeftArrow)
        self.prev_flag_btn.setToolTip(tip("Previous flag", "The flagged frame before this one",
                                          "Shift Tab"))  # fmt: skip
        self.prev_flag_btn.clicked.connect(lambda: self.next_flag(-1))
        self.flag_label = QLabel("")
        self.flag_label.setObjectName("flaglabel")
        self.flag_label.setToolTip(tip("Flagged frames", "Frames that need a look",
                                       "Tab / Shift Tab"))  # fmt: skip
        self.next_flag_btn = QToolButton()
        self.next_flag_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.next_flag_btn.setToolTip(tip("Next flag", "The next flagged frame", "Tab"))
        self.next_flag_btn.clicked.connect(lambda: self.next_flag(1))
        self.before_btn = QToolButton()
        self.before_btn.setObjectName("beforebtn")
        self.before_btn.setText("Before")
        self.before_btn.setCheckable(True)
        self.before_btn.setToolTip(tip("Before / after", "Shows the mask as it was when this "
                                       "frame was first opened", "B"))  # fmt: skip
        self.before_btn.toggled.connect(self._show_before)
        for b in (self.prev_flag_btn, self.next_flag_btn, self.before_btn):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_label = QLabel("–")
        self.zoom_label.setObjectName("zoomreadout")
        self.zoom_label.setToolTip(ZOOM_TIP)
        self.zoom_label.setMinimumWidth(56)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(title)
        head.addWidget(self.ring_progress)
        head.addWidget(self.ring_combo)
        head.addWidget(self.ring_ticks)
        head.addSpacing(6)
        head.addWidget(self.frame_label)
        head.addSpacing(6)
        head.addWidget(self.prev_flag_btn)
        head.addWidget(self.flag_label)
        head.addWidget(self.next_flag_btn)
        head.addSpacing(6)
        head.addWidget(self.before_btn)
        head.addStretch(1)
        head.addWidget(self.zoom_label)
        lay.addWidget(self.header)

        self.rail = QFrame()
        self.rail.setObjectName("toolrail")
        rl = QVBoxLayout(self.rail)
        rl.setContentsMargins(4, 6, 4, 6)
        rl.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QToolButton] = {}
        for tid, name, key, what in TOOLS:
            b = QToolButton()
            b.setObjectName("tool")
            b.setIcon(tool_icon(tid, colours["text"]))
            b.setIconSize(QSize(22, 22))
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(tip(name, what, key))
            b.setProperty("tool", tid)
            b.setProperty("hint", f"{name} ({key}): {what}")
            self.tool_group.addButton(b)
            self.tool_buttons[tid] = b
            rl.addWidget(b)
            if tid == "zoom":
                sep = QFrame()
                sep.setFrameShape(QFrame.Shape.HLine)
                sep.setObjectName("railsep")
                rl.addWidget(sep)
        rl.addStretch(1)
        self.rail.setFixedWidth(40)
        self.rail_tips = RailTips(self.rail, self)
        self.rail.installEventFilter(self.rail_tips)
        for b in self.tool_buttons.values():
            b.installEventFilter(self.rail_tips)

        self.canvas = C.EditCanvas(colours)
        self.canvas.zoom_changed.connect(self._zoom_text)
        self.canvas.tool_changed.connect(self._tool_from_canvas)
        self.canvas.nav.connect(self.step)
        self.canvas.nav_ring.connect(self.step_ring)
        self.canvas.draw_enabled = {"framecut", "lasso", "clicks"}
        self.canvas.clicked.connect(self._anchor_click)
        self.canvas.shapes_changed.connect(self._shapes_changed)
        self.canvas.page_key.connect(self._page_key)
        self.canvas.installEventFilter(self)  # Tab / Shift+Tab before the view takes them
        self.tool_group.buttonClicked.connect(lambda b: self.choose_tool(b.property("tool")))
        self.tool_buttons["hand"].setChecked(True)
        viewport = QFrame()
        viewport.setObjectName("viewport")
        vl = QVBoxLayout(viewport)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)
        self.legend = QLabel(LEGEND)
        self.legend.setObjectName("legend")
        self.legend.setStyleSheet("font-weight: 600; padding: 2px 8px;")
        self.legend.setVisible(False)
        self.canvas.tool_changed.connect(lambda t: self.legend.setVisible(t == "clicks"))
        vl.addWidget(self.legend)
        vl.addWidget(self.canvas, 1)

        # the Edit panel: what the edit is doing, then the actions (keys in the tooltips)
        self.edit_bar = QWidget()
        self.edit_bar.setObjectName("editbar")
        eb = QVBoxLayout(self.edit_bar)
        eb.setContentsMargins(0, 0, 0, 0)
        eb.setSpacing(4)
        self.busy_glyph = QLabel("")
        self.busy_glyph.setObjectName("spinner")
        self.busy_glyph.setFixedWidth(14)
        self.spinner = Spinner(lambda: self.worker.busy or self._live_busy(), self)
        self.spinner.tick.connect(self.busy_glyph.setText)
        self.spinner.timer.timeout.connect(self._spinner_idle)
        self.edit_status = ElidedLabel(IDLE, lines=3)
        self.edit_status.setObjectName("editstatus")
        srow = QHBoxLayout()
        srow.setSpacing(4)
        srow.addWidget(self.busy_glyph, 0, Qt.AlignmentFlag.AlignTop)
        srow.addWidget(self.edit_status, 1)
        eb.addLayout(srow)
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.setToolTip(tip("Preview", "Works the ring out on a copy; saves "
                                        "nothing", "S"))  # fmt: skip
        self.preview_btn.clicked.connect(lambda: self._page_key("preview"))
        self.write_btn = QPushButton("Save")
        self.write_btn.setObjectName("primary")
        self.write_btn.setToolTip(tip("Save", "Saves this edit; the old masks are kept for "
                                      "undo", "Y"))  # fmt: skip
        self.write_btn.clicked.connect(lambda: self._page_key("accept"))
        # a refused save: the same edit on this frame only (no other frame changes)
        self.only_btn = QPushButton("This frame")
        self.only_btn.setToolTip(tip("This frame", "Saves the edit on this frame only. The "
                                     "ring's other frames keep their masks; neighbours that "
                                     "need the same fix get their own"))  # fmt: skip
        self.only_btn.clicked.connect(lambda: self._page_key("only"))
        self.only_btn.setVisible(False)
        self.back_btn = QPushButton("Back")
        self.back_btn.setToolTip(tip("Back", "Leaves the preview; your edits stay", "Esc"))
        self.back_btn.clicked.connect(lambda: self._page_key("discard"))
        self.drop_btn = QPushButton("Discard")
        self.drop_btn.setToolTip(tip("Discard", "Drops the unsaved edits"))
        self.drop_btn.clicked.connect(self.drop_edit)
        # the newest save of this ring back to how it was (app/undo.py)
        self.undo_btn = QPushButton("Undo save")
        self.undo_btn.clicked.connect(self.undo_last_save)
        self.undo_rec: dict | None = None  # the save the button would undo
        self.clear_anchor_btn = QPushButton("Clear anchor")
        self.clear_anchor_btn.setToolTip(tip("Clear anchor", "Removes this anchor's points and "
                                             "shapes; U brings them back", "Delete"))  # fmt: skip
        self.clear_anchor_btn.clicked.connect(lambda: self._page_key("clear"))
        self.jump_btn = QPushButton("Other anchor")
        self.jump_btn.setToolTip(tip("Other anchor", "The ring's other anchor frame has no "
                                     "points yet", "N"))  # fmt: skip
        self.jump_btn.clicked.connect(self._jump_to_empty_anchor)
        self.jump_btn.setVisible(False)
        self.next_btn = QPushButton("Next")
        self.next_btn.setToolTip(tip("Next", "The next anchor frame", "N"))
        self.next_btn.clicked.connect(self.press_next)
        # what the next press does, in view
        self.next_label = QLabel("")
        self.next_label.setObjectName("dim")
        self._save_after = False  # Save pressed with no preview: preview, then save (one step)
        self.warn_bar = QFrame()
        self.warn_bar.setObjectName("warnbar")
        wb = QHBoxLayout(self.warn_bar)
        wb.setContentsMargins(0, 0, 0, 0)
        self.warn_label = QLabel("")
        self.warn_label.setWordWrap(True)
        self.warn_label.setStyleSheet(f"color: {colours['warn']}; font-weight: 600")
        self.warn_undo = QPushButton("Undo")
        self.warn_undo.setToolTip(tip("Undo", "Takes the last point back", "U"))
        self.warn_undo.clicked.connect(self._warn_undo)
        wb.addWidget(self.warn_label, 1)
        wb.addWidget(self.warn_undo)
        self.warn_bar.setVisible(False)
        eb.addWidget(self.warn_bar)
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, b in enumerate((self.write_btn, self.next_btn, self.preview_btn, self.back_btn,
                               self.drop_btn, self.undo_btn, self.clear_anchor_btn,
                               self.jump_btn, self.only_btn)):  # fmt: skip
            b.setMinimumWidth(0)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            grid.addWidget(b, i // 2, i % 2)
        eb.addLayout(grid)
        eb.addWidget(self.next_label)

        # the Frame panel: where the user is and why this frame is flagged
        info = QWidget()
        il = QVBoxLayout(info)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(2)
        self.info_where = QLabel("")
        self.info_where.setStyleSheet("font-weight: 600;")
        self.info_reason = QLabel("")
        self.info_reason.setObjectName("flagreason")
        self.info_reason.setWordWrap(True)
        for w in (self.info_where, self.info_reason, self.source_label):
            il.addWidget(w)

        # the Overlay panel
        ovw = QWidget()
        ol = QVBoxLayout(ovw)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(3)
        orow = QHBoxLayout()
        self.overlay_box = QCheckBox("Overlay")
        self.overlay_box.setChecked(True)
        self.overlay_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.overlay_box.setToolTip(tip("Overlay", "The mask's colours over the photo", "O"))
        self.overlay_box.toggled.connect(self.canvas.show_overlay)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(100)
        self.opacity.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.opacity.setToolTip(tip("Opacity", "How strong the overlay is"))
        self.opacity.valueChanged.connect(lambda v: self.canvas.set_overlay_opacity(v / 100))
        self.opacity_label = QLabel("100 %")
        self.opacity_label.setObjectName("dim")
        self.opacity_label.setMinimumWidth(40)
        self.opacity.valueChanged.connect(lambda v: self.opacity_label.setText(f"{v} %"))
        orow.addWidget(self.overlay_box)
        orow.addWidget(self.opacity, 1)
        orow.addWidget(self.opacity_label)
        ol.addLayout(orow)
        key = QLabel(f"<span style='color:{colours['ok']}'>■</span> kept &nbsp; "
                     f"<span style='color:{colours['error']}'>■</span> SAM 2 &nbsp; "
                     "<span style='color:#7aa7f0'>■</span> backdrop")  # fmt: skip
        key.setObjectName("dim")
        key.setToolTip("Green: kept · red: removed by SAM 2 · blue: removed by the backdrop "
                       "model")  # fmt: skip
        ol.addWidget(key)
        self.nav_label = QLabel("")  # the keys are in the status bar now (kept for tests)
        self.nav_label.setVisible(False)

        self.review_box = self._review_panel()
        self.review_none = QLabel("None on this frame")
        self.review_none.setObjectName("dim")
        sug = QWidget()
        sl = QVBoxLayout(sug)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(self.review_none)
        sl.addWidget(self.review_box)

        props = QWidget()
        props.setObjectName("props")
        pl = QVBoxLayout(props)
        pl.setContentsMargins(4, 4, 4, 4)
        pl.setSpacing(2)
        self.sections = {
            "frame": Section("Frame", info, key="fix.frame"),
            "edit": Section("Edit", self.edit_bar, key="fix.edit"),
            "suggestion": Section("Autofix suggestion", sug, key="fix.suggestion"),
            "overlay": Section("Overlay", ovw, key="fix.overlay"),
        }
        for s in self.sections.values():
            pl.addWidget(s)
        stack(pl, list(self.sections.values()))  # folded panels close up (ui2-7)
        side = QScrollArea()
        side.setObjectName("propsscroll")
        side.setWidgetResizable(True)
        side.setFrameShape(QFrame.Shape.NoFrame)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.setWidget(props)
        side.setMinimumWidth(240)
        side.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # PgUp / PgDn stay the ring keys
        props.installEventFilter(self)  # ... also on their way up from a panel's button
        self.props_scroll = props

        self.mid = QSplitter(Qt.Orientation.Horizontal)
        self.mid.setObjectName("fixmid")
        self.mid.addWidget(viewport)
        self.mid.addWidget(side)
        self.mid.setStretchFactor(0, 1)
        self.mid.setCollapsible(0, False)
        self.mid.setSizes([1000, 290])
        keep_sizes(self.mid, "fix.mid")
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.rail)
        body.addWidget(self.mid, 1)
        top = QWidget()
        top.setLayout(body)

        self.strip = QListWidget()
        self.strip.setObjectName("filmstrip")
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setIconSize(STRIP_ICON)
        self.strip.setGridSize(QSize(STRIP_ICON.width() + 8, STRIP_ICON.height() + 22))
        self.strip.setMinimumHeight(STRIP_ICON.height() + 40)
        self.strip.setMaximumHeight(STRIP_ICON.height() + 64)
        self.strip.setMovement(QListView.Movement.Static)
        self.strip.setUniformItemSizes(True)
        self.strip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.strip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.strip.currentRowChanged.connect(self._strip_row)
        self.outer = QSplitter(Qt.Orientation.Vertical)
        self.outer.setObjectName("fixouter")
        self.outer.addWidget(top)
        self.outer.addWidget(self.strip)
        self.outer.setStretchFactor(0, 1)
        self.outer.setCollapsible(0, False)
        self.outer.setCollapsible(1, False)
        keep_sizes(self.outer, "fix.outer")
        lay.addWidget(self.outer, 1)

        # the old hint line: its text now goes to the status bar's hints (kept, not shown)
        self.hint = ElidedLabel(self.canvas.hint(), lines=2)
        self.hint.setObjectName("hint")
        self.hint.setVisible(False)
        self.hovering: QToolButton | None = None
        self.canvas.hint_changed.connect(self._tool_hint)
        self.canvas.tool_changed.connect(lambda *_: self.hints_changed.emit())
        self.canvas.hint_changed.connect(lambda *_: self.hints_changed.emit())
        self.before: dict[tuple[str, int], Any] = {}  # (ring, frame) -> overlay when first opened
        self.flag_need: set[str] = set()  # "ring/index" of flags that need a human

    # --- opening frames ------------------------------------------------------------------------

    def set_project(self, root: Path, view: M.MasksView | None = None) -> None:
        self.root = root
        self.view = view
        self.ring = None
        self.saved_masks.clear()
        self.anchor_state = {}
        self.ring_combo.clear()
        self.ring_label.setText("")
        self.ring_progress.setText("")
        self.strip.clear()
        self.before.clear()
        self.before_btn.setChecked(False)
        self.frame_label.setText("No frame open")
        self.source_label.setText("")
        self.info_where.setText("")
        self.info_reason.setText("")
        self._flag_readout()

    def set_view(self, view: M.MasksView) -> None:
        """The Masks screen's data (frames, flags) after a (re)load."""
        self.view = view
        self.flagged = {f"{r.frame.ring}/{r.frame.index}": "; ".join(t for t, _ in r.plain)
                        or r.reason for r in view.flagged}  # fmt: skip
        self.flag_need = {f"{r.frame.ring}/{r.frame.index}" for r in view.flagged
                          if r.kind == "needs a human"}  # fmt: skip
        self._flag_readout()
        self._refresh_rings()
        if self.ring is not None:
            self.open_frame(self.ring, self.index, keep_zoom=True)
        elif self.isVisible():
            self.open_default()

    def open_default(self) -> str | None:
        """No ring open (the page opened from the step list): the first ring that needs the
        user, on its first such frame; the first ring when none does."""
        if self.ring is not None or self.view is None or not self.view.rings:
            return None
        if not self.anchor_state:
            self._load_anchor_state()
        need = self.ring_attention()
        rings = list(self.view.rings)
        for r in rings:
            if r in need:
                return self.open_frame(r, need[r][0])
        return self.open_frame(rings[0], 0)

    def showEvent(self, e) -> None:  # noqa: N802 - Qt's name
        super().showEvent(e)
        # deferred: a jump to one frame (Masks, Process) opens it right after the page shows
        QTimer.singleShot(0, self.open_default)

    def ring_change_refusal(self, ring: str, index: int) -> str | None:
        """Why the page can't show `ring` frame `index` now (unsaved edits elsewhere), or None.
        An anchor session with nothing changed (opened, nothing clicked) doesn't hold the page:
        it is closed quietly when the ring changes."""
        from turntable2mesh.app.editing import AnchorSession

        s = self.session
        if isinstance(s, AnchorSession) and ring != s.ring:
            if s.preview is None and not s.ed.dirty and not self.worker.busy:
                return None
            return f"{s.ring} has unsaved anchors. Save or discard first."
        if (s is not None and not isinstance(s, AnchorSession)
                and (ring, index) != (s.ring, s.frame)):  # fmt: skip
            return f"Frame {s.frame} has unsaved edits. Save or discard first."
        return None

    def open_frame(self, ring: str, index: int, keep_zoom: bool = False) -> str | None:
        """Show `ring` frame `index`; returns why not (the message is shown here too), else
        None."""
        if self.root is None or self.view is None:
            return "no project open"
        from turntable2mesh.app.editing import AnchorSession

        why = self.ring_change_refusal(ring, index)
        if why:
            self._edit_message(why, bad=True)
            self._refresh_rings()  # the selector goes back to the ring shown
            return why
        if isinstance(self.session, AnchorSession) and ring != self.session.ring:
            self.session.close()  # opened, nothing changed: released quietly
            self.session = None
            self._live_stop()
            self.canvas.set_markers([])
        frames = [f for f in self.view.frames if f.ring == ring]
        if not frames:
            return f"{ring} has no frames"
        index = max(0, min(index, len(frames) - 1))
        if ring != self.ring or len(frames) != self.strip.count():
            self.frames = frames
            self.ring = ring
            self._fill_strip()
        self.ring, self.index = ring, index
        ref = frames[index]
        self.files = files = C.frame_files(self.root, ring, ref.stem)
        proxy = QImage(str(files.proxy)) if files.proxy else QImage()
        ov = C.overlay_image(C.load_mask(files.fg), C.load_mask(files.final))
        self.before.setdefault((ring, index), ov)  # "before": as first opened (B)
        self.full_overlay = None
        mask_wh = None
        if files.final is not None:
            from PIL import Image

            with Image.open(files.final) as im:
                mask_wh = im.size
        self.canvas.set_frame(files.size, proxy, ov, mask_wh)
        self.canvas.set_before(self.before.get((ring, index)))
        if files.full is not None:
            self.full_s = None
            self.full_gen = self.loader.load(files.full)
            if files.full_mask is not None:
                self.loader.load_overlay(files.full_mask, files.fg, self.full_gen)
            w, h = files.size
            self.source_label.setText(f"{w} × {h} · loading…")
            self.source_label.setToolTip("Full-size photo")
        else:
            self.source_label.setText(f"{proxy.width()} × {proxy.height()} · proxy")
            self.source_label.setToolTip("No full-size export yet: the proxy is shown")
        flag = self.flagged.get(f"{ring}/{index}")
        mark = " \N{BLACK CIRCLE}" if f"{ring}/{index}" in self.changed else ""
        warn = self.colours["warn"]
        self.frame_label.setText(f"frame {index} · {ref.stem}{mark}"
                                 + (f" &nbsp;<span style='color:{warn}'>\N{BLACK FLAG} "
                                    f"{short_reason(flag)}</span>" if flag else ""))  # fmt: skip
        self.frame_label.setToolTip(flag or "")
        self.info_where.setText(f"{ring} · frame {index + 1} of {len(frames)}")
        self.info_where.setToolTip(f"{ref.stem} · frame number {index} in the ring")
        why = f"<span style='color:{warn}'>\N{BLACK FLAG} {short_reason(flag)}</span>"
        self.info_reason.setText(why if flag else "Not flagged")
        self.info_reason.setToolTip(flag or "")
        self._flag_readout()
        self.strip.blockSignals(True)
        self.strip.setCurrentRow(index)
        self.strip.blockSignals(False)
        self.strip.scrollToItem(self.strip.item(index))
        self._anchor_overlay()
        self._live_update()
        self._refresh_review()
        self._refresh_rings()
        self._edit_buttons()
        self.canvas.setFocus()
        return None

    def step(self, d: int) -> None:
        if self.ring is not None:
            self.open_frame(self.ring, self.index + d, keep_zoom=True)

    def step_ring(self, d: int) -> None:
        """PgUp / PgDn: the previous / next ring, at the same frame number where it has one."""
        if self.view is None or self.ring is None or self.ring not in self.view.rings:
            return
        rings = self.view.rings
        i = rings.index(self.ring) + d
        if 0 <= i < len(rings):
            self.open_frame(rings[i], self._ring_entry(rings[i]), keep_zoom=True)
        else:
            self._edit_message(f"{self.ring} is the {'last' if d > 0 else 'first'} ring."
                               + self._next_needed_note())  # fmt: skip

    # --- the ring selector (owner, 2026-11-22) -------------------------------------------------

    def _ring_chosen(self, row: int) -> None:
        ring = self.ring_combo.itemData(row)
        if ring and ring != self.ring:
            self.open_frame(ring, self._ring_entry(ring), keep_zoom=True)
        else:
            self._refresh_rings()
        self.canvas.setFocus()

    def _ring_entry(self, ring: str) -> int:
        """The frame a ring opens on from PgUp/PgDn or the selector: a ring still needing
        anchors opens on its first anchor frame (a click elsewhere would be a correction, not an
        anchor); one with anchors at the same frame number as now."""
        if self.anchor_state.get(ring) or self.root is None:
            return self.index
        from turntable2mesh.app.editing import ring_anchor_frames

        try:
            return ring_anchor_frames(self.root, ring)[0]
        except Exception:  # noqa: BLE001 - fall back to the same frame number
            log.debug("anchor frames of %s", ring, exc_info=True)
            return self.index

    def _load_anchor_state(self) -> None:
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project

        if self.root is None or self.view is None:
            self.anchor_state = {}
            return
        try:
            missing = set(P.missing(Project.open(self.root), list(self.view.rings)))
        except Exception:  # noqa: BLE001 - the selector is a readout, never a blocker
            log.debug("anchor state", exc_info=True)
            missing = set()
        self.anchor_state = {r: r not in missing for r in self.view.rings}

    def _refresh_rings(self, reload: bool = True) -> None:
        """The selector (each ring with its anchors' state), the ring name and the progress."""
        if self.view is None:
            return
        if reload or not self.anchor_state:
            self._load_anchor_state()
        rings = list(self.view.rings)
        self.ring_combo.blockSignals(True)
        self.ring_combo.clear()
        for r in rings:
            mark = "\N{CHECK MARK} anchors saved" if self.anchor_state.get(r) else "needs anchors"
            self.ring_combo.addItem(f"{r}  ·  {mark}", r)
        if self.ring in rings:
            self.ring_combo.setCurrentIndex(rings.index(self.ring))
        self.ring_combo.blockSignals(False)
        self.ring_label.setText(self.ring or "")
        self._ring_counter()
        self._update_next()

    # --- moving between rings ---------------------------------------------------------------

    def ring_attention(self) -> dict[str, list[int]]:
        """Rings that still need the user -> the frames to go to: a ring without anchors, its
        anchor frames; a ring with flagged frames not fixed yet (app/checkflow), those frames."""
        out: dict[str, list[int]] = {}
        if self.view is None:
            return out
        for r in self.view.rings:
            if not self.anchor_state.get(r):
                out[r] = sorted(self._anchor_frames_of(r)) or [0]
        if self.root is not None and self.view.flagged:
            from turntable2mesh.app import checkflow as CF

            try:
                ph = CF.phase(self.root, self.view)
            except Exception:  # noqa: BLE001 - a readout never blocks the page
                log.debug("flag phase", exc_info=True)
                ph = None
            for ring, i in ph.unfixed if ph is not None else []:
                out.setdefault(ring, []).append(i)
        return out

    def next_action(self) -> tuple[str, str | None, int | None]:
        """What Next does now: ("frame", ring, i) the next anchor frame of this ring;
        ("ring", ring, i) the first frame of the next ring that needs attention; ("process",
        None, None) when no ring does."""
        if self.view is None or self.ring is None:
            return ("frame", None, None)
        later = [f for f in self._anchor_frames() if f > self.index]
        if later:
            return ("frame", self.ring, later[0])
        rings = list(self.view.rings)
        need = self.ring_attention()
        here = rings.index(self.ring) if self.ring in rings else -1
        order = rings[here + 1 :] + rings[: max(here, 0)]  # the rings after, then from the start
        for r in order:
            if r in need:
                return ("ring", r, need[r][0])
        return ("process", None, None)

    def press_next(self) -> str | None:
        """The Next button (and N): the next anchor frame, the next ring, or Process."""
        kind, ring, i = self.next_action()
        if kind == "process":
            why = self.ring_change_refusal("", -1) if self.session is not None else None
            if why:
                self._edit_message(why, bad=True)
                return why
            self.go_process.emit()
            return None
        if ring is None or i is None:
            return "no frame open"
        return self.open_frame(ring, i, keep_zoom=True)

    def _ring_counter(self) -> None:
        """ "Ring 2 of 5 · 3 left" and a tick (finished), dot (here) or circle per ring."""
        rings = list(self.view.rings) if self.view is not None else []
        if not rings or self.ring not in rings:
            self.ring_progress.setText("")
            self.ring_ticks.setText("")
            return
        need = self.ring_attention()
        left = len(need)
        self.ring_progress.setText(f"Ring {rings.index(self.ring) + 1} of {len(rings)} · "
                                   + (f"{left} left" if left else "all done"))  # fmt: skip
        ok, warn, dim = (self.colours.get(k, "") for k in ("ok", "warn", "text_dim"))
        glyphs, tips = [], []
        self._ring_tick_tips = {}
        for r in rings:
            if r == self.ring:
                g, c, t = "\N{BLACK CIRCLE}", warn if r in need else ok, "here"
            elif r in need:
                g, c, t = "\N{WHITE CIRCLE}", dim, "to do"
            else:
                g, c, t = "\N{CHECK MARK}", ok, "finished"
            glyphs.append(f'<a href="{r}" style="color:{c}; text-decoration:none">{g}</a>')
            tips.append(f"{r}: {t}")
            go = "first frame to fix" if r in need else "open ring"
            self._ring_tick_tips[r] = f"<b>{r}: {t}</b><br>Click: {go}"
        self.ring_ticks.setText(" ".join(glyphs))
        self.ring_ticks.setToolTip("<br>".join(tips) + "<br><small>Click a mark: go there<br>"
                                   "PgUp / PgDn: previous / next ring</small>")  # fmt: skip

    def ring_tick_clicked(self, ring: str) -> str | None:
        """A mark in the ring row: a ring that needs attention opens on its first such frame;
        a finished one opens as the ring selector opens it."""
        need = self.ring_attention()
        if ring in need:
            return self.open_frame(ring, need[ring][0], keep_zoom=True)
        if self.view is None or ring not in self.view.rings:
            return "no such ring"
        if ring == self.ring:
            return None
        return self.open_frame(ring, self._ring_entry(ring), keep_zoom=True)

    def _ring_tick_hovered(self, ring: str) -> None:
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QToolTip

        if ring and ring in self._ring_tick_tips:
            QToolTip.showText(QCursor.pos(), self._ring_tick_tips[ring], self.ring_ticks)

    def _update_next(self) -> None:
        """The Next button's words and the line under it say what the next press does."""
        from turntable2mesh.app.widgets import tip

        kind, ring, i = self.next_action()
        if kind == "frame":
            self.next_btn.setText("Next")
            self.next_btn.setToolTip(tip("Next", "The next anchor frame of this ring", "N"))
            self.next_label.setText(f"Next: frame {i}" if i is not None else "")
        elif kind == "ring":
            self.next_btn.setText("Next ring")
            self.next_btn.setToolTip(tip("Next ring", f"The first frame of {ring}, the next "
                                         "ring that needs you", "N · PgDn: next ring"))  # fmt: skip
            self.next_label.setText(f"Next: {ring}, frame {i}")
        else:
            self.next_btn.setText("Process")
            self.next_btn.setToolTip(tip("Process", "Every ring is done: the Process screen",
                                         "N"))  # fmt: skip
            self.next_label.setText("Next: Process")

    def _next_needed_note(self) -> str:
        if self.view is None:
            return ""
        need = [r for r in self.view.rings if not self.anchor_state.get(r) and r != self.ring]
        return f" Still to anchor: {', '.join(need)}." if need else ""

    def _ring_saved_message(self, extra: str = "") -> str:
        """After anchors are saved: what's done and where PgDn goes (owner, 2026-11-22)."""
        self._refresh_rings()
        rings = list(self.view.rings) if self.view is not None else []
        done = sum(1 for r in rings if self.anchor_state.get(r))
        text = f"{self.ring} saved. {done}/{len(rings)} rings anchored."
        i = rings.index(self.ring) if self.ring in rings else -1
        if 0 <= i < len(rings) - 1:
            text += f" PgDn: {rings[i + 1]}."
        elif done < len(rings):
            text += self._next_needed_note()
        else:
            text += " All anchored. Process next."
        return text + (f" {extra}" if extra else "")

    def _saved_anchor_view(self) -> None:
        """No edit open: the ring's saved anchor points and shapes on an anchor frame, drawn from
        its prompts file (read only: nothing is locked or edited), and the overlay from the saved
        anchor's live mask while the ring has no masks yet."""
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project

        size = self.canvas.size_wh
        if self.root is None or self.ring is None or size is None:
            self.canvas.set_markers([])
            return
        try:
            rp = P.load(Project.open(self.root), self.ring)
        except Exception:  # noqa: BLE001 - an unreadable file: shown as no saved points
            log.debug("saved anchors", exc_info=True)
            rp = None
        a = next((a for a in rp.anchors if a.frame == self.index), None) if rp else None
        if a is None:
            self.canvas.set_markers([])
            return
        w, h = size
        markers = ([(x * w, y * h, "pos") for x, y in a.pos]
                   + [(x * w, y * h, "neg") for x, y in a.neg])  # fmt: skip
        polys = ([(P.to_px(pl, size), "add") for pl in a.lasso]
                 + [(P.to_px(pl, size), "cut") for pl in a.cut])  # fmt: skip
        self.canvas.set_markers(markers, polys)
        if self.files is None or self.files.final is not None or a.empty:
            return  # with masks, the overlay is the ring's saved mask (open_frame drew it)
        mask = self.saved_masks.get((self.ring, self.index))
        if mask is not None:
            self.canvas.set_full_overlay(None, 0)  # the live mask is at ML resolution
            self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg), mask))
            return
        # no masks yet and none kept (the app restarted, or an edit was discarded): SAM 2's
        # live preview works the saved anchor out once; _live_ready draws it
        from turntable2mesh.app import anchor_live as AL
        from turntable2mesh.stages.mask import prompt_px

        self._live_start(quiet=True)
        if self.live is None:
            return
        try:
            ml, fg, ml_size = AL.frame_inputs(self.root, self.files.stem)
        except Exception:  # noqa: BLE001 - the overlay is a help, never a blocker
            log.debug("saved anchor overlay", exc_info=True)
            return
        self.saved_pending.add((self.ring, self.index))
        self.live.submit(self.ring, self.index, ml, fg, prompt_px(a, ml_size))
        self.spinner.start()

    def _keep_saved_masks(self) -> None:
        """Before the live preview goes with a saved session: its masks of the anchor frames."""
        s = self.session
        if s is None or self.ring is None:
            return
        for f in s.anchor_frames():
            m = self.live_cache.get((self.ring, f))
            if m is not None:
                self.saved_masks[(self.ring, f)] = m
            else:
                self.saved_masks.pop((self.ring, f), None)

    def _tool_hint(self, text: str) -> None:
        if self.hovering is None:
            self.hint.setText(text)

    def hover_hint(self, b: QToolButton | None) -> None:
        """While the pointer is on a rail button, the hint line says what it is (disabled ones
        too); otherwise the current tool's controls."""
        self.hovering = b
        self.hint.setText(b.property("hint") if b is not None else self.canvas.hint())

    def _strip_row(self, row: int) -> None:
        if self.ring is not None and row >= 0 and row != self.index:
            self.open_frame(self.ring, row, keep_zoom=True)

    def _full_overlay_ready(self, gen: int, img, mask_w: int) -> None:
        if gen != self.full_gen or self.files is None:
            return
        self.full_overlay = (img, mask_w)  # kept: shown again when the edits are discarded
        if (self.session is None or self.session.preview is None) and not self.canvas.shapes:
            self.canvas.set_full_overlay(img, mask_w)

    def _full_ready(self, gen: int, levels: list, seconds: float) -> None:
        if gen != self.full_gen or self.files is None:
            return
        self.canvas.set_full(levels)
        self.full_s = seconds
        if levels:
            w, h = self.files.size
            self.source_label.setText(f"{w} × {h} · {w * h / 1e6:.1f} MP")
            self.source_label.setToolTip(f"Full-size photo, {len(levels)} levels, decoded in "
                                         f"{seconds:.1f} s")  # fmt: skip

    # --- filmstrip -------------------------------------------------------------------------------

    def _fill_strip(self) -> None:
        # signals off while refilling: clearing and adding rows moves the current row, which
        # would re-enter open_frame while the strip is half full (switching rings crashed the
        # app with endless recursion, 2026-11-22)
        self.strip.blockSignals(True)
        try:
            self._fill_strip_items()
        finally:
            self.strip.blockSignals(False)

    def _fill_strip_items(self) -> None:
        self.strip.clear()
        ph = QPixmap(STRIP_ICON)
        ph.fill(QColor(self.colours["surface"]))
        for f in self.frames:
            k = f"{f.ring}/{f.index}"
            it = QListWidgetItem(QIcon(ph), str(f.index))
            it.setToolTip(f"{f.label}" + (f"\nflagged: {self.flagged[k]}" if k in self.flagged
                                          else ""))  # fmt: skip
            it.setData(Qt.ItemDataRole.UserRole, k)
            self.strip.addItem(it)
            if k in self.thumbs:
                self._set_thumb(it, k)

    def set_thumb(self, key: str, img: QImage) -> None:
        """A thumbnail made by the Masks screen."""
        self.thumbs[key] = img
        if self.ring is not None and key.startswith(f"{self.ring}/"):
            row = int(key.rsplit("/", 1)[1])
            if 0 <= row < self.strip.count():
                self._set_thumb(self.strip.item(row), key)

    def _set_thumb(self, it: QListWidgetItem, key: str) -> None:
        img = self.thumbs.get(key)
        if img is None or img.isNull():
            return
        img = badge_image(img, key in self.flagged, key in self.changed, self.colours)
        it.setIcon(QIcon(QPixmap.fromImage(img)))
        it.setText(key.rsplit("/", 1)[1] + (" \N{BLACK CIRCLE}" if key in self.changed else ""))

    def mark_changed(self, ring: str, keys: set[str]) -> None:
        """Frames of `ring` whose masks changed in the last picker job (replaces the ring's
        previous marks)."""
        self.changed = {k for k in self.changed if not k.startswith(f"{ring}/")} | keys
        for k in [k for k in self.thumbs if k.startswith(f"{ring}/")]:
            self.thumbs.pop(k)  # the Masks screen re-renders them

    # --- readouts ---------------------------------------------------------------------------

    def _zoom_text(self, s: float) -> None:
        self.zoom_label.setText(f"{s * 100:.0f} %" if s >= 0.1 else f"{s * 100:.1f} %")

    def choose_tool(self, name: str) -> None:
        """A rail button or key."""
        self.canvas.set_tool(name)

    def _tool_from_canvas(self, name: str) -> None:
        b = self.tool_buttons.get(name)
        if b is not None:
            b.setChecked(True)
        if name == "clicks" and self.root is not None and self.ring is not None:
            self._live_start()  # SAM 2 loads (a few seconds) before the first click needs it

    # --- editing (S10a: the per-frame cut) ------------------------------------------------------

    def _edit_message(self, text: str, bad: bool = False, detail: str = "") -> None:
        """The status line; `detail` (the long text) goes to its tooltip instead."""
        self.edit_status.setText(text)
        if detail:
            self.edit_status.setToolTip(detail)
        self.edit_status.setStyleSheet(f"color: {self.colours['warn']}" if bad else "")
        self._edit_buttons()

    def _busy(self, task: str, fn, text: str) -> None:
        """Run a preview or save off the GUI thread, with the spinner going until it ends."""
        self._edit_message(text)
        self.worker.run(task, fn)
        self.spinner.start()

    def _spinner_idle(self) -> None:
        if not self.spinner.running():
            self.busy_glyph.setText("")

    def _edit_buttons(self) -> None:
        from turntable2mesh.app.editing import LassoSession

        s = self.session
        busy = self.worker.busy
        has_shapes = bool(self.canvas.shapes) or bool(getattr(s, "clicks", None))
        if getattr(s, "ed", None) is not None:  # an anchor edit: its points live in the session
            has_shapes = has_shapes or any(not a.empty for a in s.ed.anchors)
        self.preview_btn.setEnabled(not busy and has_shapes and s is not None and s.preview is None)
        self.clear_anchor_btn.setEnabled(not busy and self.root is not None
                                         and self._on_anchor_frame()
                                         and getattr(s, "preview", None) is None)  # fmt: skip
        self.write_btn.setEnabled(not busy and s is not None and (
            (s.preview is not None and not s.preview.refused)
            or (s.preview is None and has_shapes)))  # fmt: skip
        self.next_btn.setVisible(self._on_anchor_frame() if self.root is not None else False)
        self.next_btn.setEnabled(not busy and getattr(s, "preview", None) is None)
        self.back_btn.setEnabled(not busy and s is not None and s.preview is not None)
        pv = getattr(s, "preview", None)
        refused = pv is not None and bool(pv.refused) and not getattr(pv, "only", False)
        self.only_btn.setVisible(isinstance(s, LassoSession) and refused)
        self.only_btn.setEnabled(not busy)
        self.drop_btn.setEnabled(not busy and (has_shapes or s is not None))
        self._undo_button(busy or has_shapes or s is not None)
        empty = self._empty_anchor()
        self.jump_btn.setVisible(empty is not None)
        if empty is not None:
            first = empty == min(s.anchor_frames())
            self.jump_btn.setText(f"Go to the {'first' if first else 'second'} anchor (N)")
            self.jump_btn.setEnabled(not busy)

    def _undo_button(self, editing: bool) -> None:
        """Undo last save: on while the ring shown has a save to undo and nothing is being
        edited (an unsaved edit holds the ring)."""
        from turntable2mesh.app import undo as U

        rec = U.last_save(self.root, self.ring) if self.root is not None else None
        self.undo_rec = rec
        self.undo_btn.setEnabled(rec is not None and not editing)
        if rec is None:
            self.undo_btn.setToolTip("Nothing saved on this ring to undo")
        elif editing:
            self.undo_btn.setToolTip("Save or discard the edit first")
        else:
            self.undo_btn.setToolTip(f"Put back the masks from before {U.describe(rec)}")

    def confirm_undo(self, text: str) -> bool:
        """Ask before undoing (tests replace this)."""
        from PySide6.QtWidgets import QMessageBox

        r = QMessageBox.question(self, "Undo last save", text,
                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                 QMessageBox.StandardButton.No)  # fmt: skip
        return r == QMessageBox.StandardButton.Yes

    def undo_last_save(self) -> str | None:
        """Undo the ring's newest save (the CLI's `prompt --undo`, beside the window); the ring's
        masks and the Masks screen reload when it is done."""
        from turntable2mesh.app import undo as U

        self._undo_button(self.worker.busy or self.session is not None)
        rec = self.undo_rec
        if rec is None or not self.undo_btn.isEnabled():
            return "nothing to undo"
        what = U.describe(rec)
        ask = (f"Undo {what} on {rec['ring']}? The masks go back to how they were before it "
               "was saved.")  # fmt: skip
        if not self.confirm_undo(ask):
            return "not now"
        root, save_id = self.root, rec["save_id"]
        self._undo_pending = (rec["ring"], what)
        self._busy("undo", lambda: U.run_undo(root, save_id), "Undoing…")
        return None

    def _undo_done(self, res) -> None:
        from turntable2mesh.app import undo as U

        ring, what = getattr(self, "_undo_pending", (self.ring, "the save"))
        ok, msg = res if isinstance(res, tuple) else (False, str(res))
        if not ok:
            self._edit_message(U.refusal_words(msg), bad=True)
            return
        frames = [f for f in (self.view.frames if self.view else []) if f.ring == ring]
        self.before = {k: v for k, v in self.before.items() if k[0] != ring}  # as now again
        self.saved_masks = {k: v for k, v in self.saved_masks.items() if k[0] != ring}
        self.live_cache = {k: v for k, v in self.live_cache.items() if k[0] != ring}
        self.mark_changed(ring, {f"{ring}/{f.index}" for f in frames})
        self.saved.emit(ring, [f.stem for f in frames])  # the Masks screen reloads the ring
        self.anchors_saved.emit(ring)  # the sidebar (an undone first save leaves no anchors)
        if self.ring is not None:
            self.open_frame(self.ring, self.index, keep_zoom=True)
        self._edit_message(f"Undone: {what}.")

    def _empty_anchor(self) -> int | None:
        """In an anchor edit: an anchor frame other than this one with no points yet (the
        ring can't be saved until it has some), else None."""
        from turntable2mesh.app.editing import AnchorSession

        s = self.session
        if not isinstance(s, AnchorSession) or s.preview is not None or s.ed is None:
            return None
        return next((a.frame for a in s.ed.anchors if a.empty and a.frame != self.index), None)

    def _jump_to_empty_anchor(self) -> None:
        f = self._empty_anchor()
        if f is not None and not self.worker.busy:
            self.open_frame(self.ring, f, keep_zoom=True)
            self._anchor_status(f"Frame {f}: place points")

    def _shapes_changed(self, n: int) -> None:
        from turntable2mesh.app.editing import AnchorSession, CutSession, LassoSession
        from turntable2mesh.app.shape_order import FRAME_CUT

        if n > 0:
            self._editing()

        kinds = list(self.canvas.shape_kinds)
        if n > 0 and kinds[-1] in ("add", "cut") and self._on_anchor_frame():
            self._anchor_lasso()  # a lasso on an anchor frame is an anchor edit
            return
        if isinstance(self.session, AnchorSession):
            return  # anchor edits live in the session, not in the canvas's shapes
        lasso = bool(kinds) and kinds[0] not in FRAME_CUT
        if kinds and len({k in FRAME_CUT for k in kinds}) > 1:
            self.canvas.undo_shape()  # one kind of edit at a time
            self._edit_message(("Lasso" if lasso else "Cut") + " open. Save or discard first.",
                               bad=True)  # fmt: skip
            return
        self._live_overlay()
        if n > 0 and self.session is None and self.root is not None and self.ring is not None:
            s = (LassoSession(self.root, self.ring, self.index) if lasso
                 else CutSession(self.root, self.ring, self.index))  # fmt: skip
            why = s.take_lock()
            if why:
                self.canvas.clear_shapes()
                self._edit_message(f"Can't edit: {why}", bad=True)
                return
            self.session = s
        if (n == 0 and self.session is not None and self.session.preview is None
                and not getattr(self.session, "clicks", None)):  # fmt: skip
            self.session.close()
            self.session = None
        if self.session is not None:
            what = (
                f"{kinds.count('add')} add, {kinds.count('cut')} cut shapes"
                if isinstance(self.session, LassoSession)
                else f"{kinds.count('framecut')} cut, {kinds.count('keep')} keep shapes"
            )
            self._edit_message(f"{what}, not saved. S preview · U undo")
        elif n == 0:
            self._edit_message(IDLE)

    def _live_overlay(self) -> None:
        """While shapes are open, the overlay shows this frame's mask with them applied as they
        will be saved (resolved, a later shape winning); without shapes, the saved mask."""
        from turntable2mesh.app import shape_order as S

        if self.files is None or (self.session is not None and self.session.preview is not None):
            return
        if not self.canvas.shapes:
            self._show_current_overlay()
            return
        final, fg = C.load_mask(self.files.final), C.load_mask(self.files.fg)
        if final is None:
            return
        h, w = final.shape
        size = self.canvas.size_wh
        res = {k: S.scale(v, size, (w, h)) for k, v in self.canvas.resolved().items()}
        after = (S.apply_frame_cut(final, res) if "framecut" in res
                 else S.apply_lasso(final, fg, res))  # fmt: skip
        self.canvas.set_full_overlay(None, 0)  # at mask resolution, like a preview
        self.canvas.set_overlay(C.overlay_image(fg, after))

    def _page_key(self, what: str) -> None:
        from turntable2mesh.app.editing import AnchorSession, LassoSession

        s = self.session
        if what == "anchor-jump" or (what == "clear"
                                     and (s is None or isinstance(s, AnchorSession))):  # fmt: skip
            self._anchor_key(what)
            return
        if (
            isinstance(s, AnchorSession)
            or (what.startswith("anchor-") and s is None)
            or (what == "confirm" and s is None and self._on_anchor_frame())
        ):
            self._anchor_key(what)
            return
        if s is None or self.worker.busy:
            return
        if what == "undo" and isinstance(s, LassoSession) and s.preview is None:
            if s.undo_click():
                self._correction_status("Point removed")
            return
        clicks = isinstance(s, LassoSession) and bool(s.clicks)
        if what == "accept" and s.preview is None and (self.canvas.shapes or clicks):
            self._save_after = True  # Save with no preview: preview first, then save
            what = "preview"
        if what == "preview" and s.preview is None and (self.canvas.shapes or clicks):
            if isinstance(s, LassoSession):
                shapes, size = self.canvas.lasso_shapes(), self.canvas.size_wh
                self._busy("preview", lambda: s.stage(shapes, size), "Previewing…")
            else:
                try:
                    polys = s.cut_polys(self.canvas.shape_list(), self.canvas.size_wh)
                except ValueError as e:
                    self._edit_message(f"Nothing to preview: {e}.", bad=True)
                    return
                self._busy("preview", lambda: s.stage(polys), "Previewing cut…")
        elif what == "accept" and s.preview is not None and not s.preview.refused:
            self._busy("write", s.write, "Saving…")
        elif (what == "only" and isinstance(s, LassoSession) and s.preview is not None
              and s.preview.refused and not getattr(s.preview, "only", False)):  # fmt: skip
            shapes, size = self.canvas.lasso_shapes(), self.canvas.size_wh
            s.discard()
            self._busy("preview", lambda: s.stage(shapes, size, only=True),
                       "Previewing this frame…")  # fmt: skip
        elif what == "discard" and s.preview is not None:
            s.discard()
            self._shapes_changed(len(self.canvas.shapes))
        elif what == "discard":
            self.drop_edit()
        self._edit_buttons()

    def _saved_message(self, save_id: str) -> None:
        log.info("edit saved as %s; undo with: turntable2mesh prompt <project> --undo %s",
                 save_id, save_id)  # fmt: skip
        self._edit_message("Saved. Undo save reverts it.")

    def _task_done(self, task: str, res, err) -> None:
        from turntable2mesh.app.editing import AnchorSession

        self.worker.busy = False
        s = self.session
        chain = self._save_after and task == "preview"
        self._save_after = False
        if err:
            self._edit_message(f"{task.capitalize()} failed: {err}", bad=True)
            return
        if task == "undo":
            self._undo_done(res)
            self._edit_buttons()
            return
        if isinstance(s, AnchorSession):
            self._anchor_done(task, res)
            self._edit_buttons()
            if chain:
                self._chain_save()
            return
        if task == "preview" and s is not None:
            pv = res
            after = s.after_mask()
            if after is not None and self.files is not None:
                self.canvas.set_full_overlay(None, 0)  # the preview is at mask resolution
                self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg),
                                                        C.load_mask(after)))  # fmt: skip
            if pv.refused:
                self._refused_message(s, pv)
            elif getattr(pv, "only", False):
                row = next((r for r in pv.rows if r["frame"] == self.index), None)
                own = row["changed_px"] if row else 0
                self._edit_message(f"This frame: {own} px. Y save")
            elif getattr(s, "accept", None) is not None:
                row = next((r for r in pv.rows if r["frame"] == self.index), None)
                own = row["changed_px"] if row else 0
                what = "Suggestion" if s.accept else "Current mask"
                self._edit_message(f"{what}: {own} px change. Y save · Esc back")
            elif not hasattr(pv, "removed_px"):
                row = next((r for r in pv.rows if r["frame"] == self.index), None)
                moved = sum(r["changed_px"] for r in pv.rows if r["frame"] != self.index)
                own = row["changed_px"] if row else 0
                self._edit_message(f"Preview: {own} px here, {moved} around. Y save · Esc "
                                   "back")  # fmt: skip
            else:
                self._edit_message(f"Preview: {pv.removed_px} px cut. Y save · Esc back")
        elif task == "write" and s is not None:
            stem = s.stem()
            self.canvas.clear_shapes()
            s.close()
            self.session = None
            self.mark_changed(self.ring, {f"{self.ring}/{self.index}"})
            self._saved_message(res)
            self.saved.emit(self.ring, [stem])
            self.open_frame(self.ring, self.index, keep_zoom=True)
        self._edit_buttons()
        if chain:
            self._chain_save()

    def _refused_message(self, s, pv) -> None:  # noqa: ANN001
        """A refused preview: a short line (wording rule), the full reason in its tooltip and
        the log. A lasso edit offers "This frame"."""
        from turntable2mesh.app.editing import LassoSession

        detail = "Can't save: " + "; ".join(pv.refused) + ". Esc back."
        log.info("preview refused: %s", detail)
        if getattr(pv, "only", False):
            text = "Can't save: other frames would change."
        elif isinstance(s, LassoSession):
            text = "Far frames would change. Try This frame."
        else:
            text = "Can't save: far frames would change."
        self._edit_message(text, bad=True, detail=detail)

    def _chain_save(self) -> None:
        """Save pressed with no preview: the preview just finished, so save it now unless it
        was refused (the refusal stays on screen)."""
        s = self.session
        if s is not None and s.preview is not None and not s.preview.refused:
            self._page_key("accept")

    def _show_current_overlay(self) -> None:
        """The saved mask again (after a preview or the edits went), at full resolution too."""
        if self.files is not None:
            self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg),
                                                    C.load_mask(self.files.final)))  # fmt: skip
            if self.full_overlay is not None:
                self.canvas.set_full_overlay(*self.full_overlay)

    def drop_edit(self) -> None:
        """Forget the unsaved shapes and any preview; release the ring. Nothing is written."""
        if self.worker.busy:
            return
        if self.session is not None:
            self.session.close()
            self.session = None
        self.live_cache.clear()  # the discarded points' masks
        self.saved_pending.clear()
        self.warn_bar.setVisible(False)
        self.canvas.clear_shapes()
        self._show_current_overlay()
        self._anchor_overlay()  # the saved anchor points and overlay (if any) again
        if not self.saved_pending:
            self._live_stop()  # SAM 2 isn't needed for a saved overlay: its GPU memory goes
        self._edit_message(IDLE)

    # --- anchors (S10a: SAM 2 clicks, anchor lassos, moving the second anchor) ------------------

    def _anchor_frames(self) -> list[int]:
        from turntable2mesh.app.editing import AnchorSession

        if isinstance(self.session, AnchorSession):
            return self.session.anchor_frames()
        if self.root is None or self.ring is None:
            return []
        from turntable2mesh.app.editing import ring_anchor_frames

        return ring_anchor_frames(self.root, self.ring)

    def _anchor_frames_of(self, ring: str) -> list[int]:
        from turntable2mesh.app.editing import ring_anchor_frames

        try:
            return ring_anchor_frames(self.root, ring) if self.root is not None else []
        except Exception:  # noqa: BLE001 - no frames: the caller falls back to frame 0
            log.debug("anchor frames of %s", ring, exc_info=True)
            return []

    def _on_anchor_frame(self) -> bool:
        return self.index in self._anchor_frames()

    def _anchor_session(self):
        """The ring's anchor session, opened on first use; None (with a message) when another
        edit is open or the ring is held elsewhere."""
        from turntable2mesh.app.editing import AnchorSession

        if isinstance(self.session, AnchorSession):
            return self.session
        if self.session is not None or self.canvas.shapes:
            self._edit_message("Edit open. Save or discard first.", bad=True)
            return None
        s = AnchorSession(self.root, self.ring)
        why = s.open()
        if why:
            self._edit_message(f"Can't edit anchors: {why}", bad=True)
            return None
        self.session = s
        self._live_start()
        return s

    def _anchor_status(self, note: str = "") -> None:
        s = self.session
        frames = ", ".join(map(str, s.anchor_frames()))
        why = s.save_refusal()
        state = f"Not ready: {why}" if why else "S preview"
        self._edit_message(
            (note + " · " if note else "") + f"Anchors {frames} not saved. {state} · U undo",
            bad=bool(why) and not note,  # orange only when S was refused, not after each click
        )

    def _anchor_overlay(self) -> None:
        from turntable2mesh.app.editing import AnchorSession, LassoSession
        from turntable2mesh.core import prompts as P

        s = self.session
        if isinstance(s, LassoSession) and self.canvas.size_wh is not None:
            self.canvas.set_markers(s.markers(self.canvas.size_wh))
            return
        if s is None:
            self._saved_anchor_view()
            return
        if not isinstance(s, AnchorSession) or self.canvas.size_wh is None:
            self.canvas.set_markers([])
            return
        size = self.canvas.size_wh
        k = s.anchor_index(self.index)
        polys = []
        if k is not None:
            a = s.ed.anchors[k]
            polys = ([(P.to_px(pl, size), "add") for pl in a.lasso]
                     + [(P.to_px(pl, size), "cut") for pl in a.cut])  # fmt: skip
        self.canvas.set_markers(s.markers(self.index, size), polys)

    def _anchor_click(self, x: float, y: float, positive: bool) -> None:
        if self.worker.busy or self.root is None or self.ring is None:
            return
        self._editing()
        if not self._on_anchor_frame():
            self._correction_click(x, y, positive)
            return
        s = self._anchor_session()
        if s is None or s.preview is not None:
            return
        s.click(self.index, x, y, positive, self.canvas.size_wh)
        self._anchor_overlay()
        self._anchor_status(f"{'Keep' if positive else 'Remove'} point added")
        self._check_keep_point(x, y, positive)
        self._live_update()

    def _anchor_lasso(self) -> None:
        shapes = self.canvas.lasso_shapes()
        self.canvas.blockSignals(True)
        self.canvas.undo_shape()  # the shape moves into the session (drawn from there)
        self.canvas.blockSignals(False)
        s = self._anchor_session()
        if s is None or s.preview is not None or not shapes:
            return
        pts, cut = shapes[-1]
        s.lasso(self.index, pts, self.canvas.size_wh, cut=cut)
        self._anchor_overlay()
        self._anchor_status(f"Anchor lasso ({'cut' if cut else 'add'}) added")
        self._live_update()

    def _anchor_key(self, what: str) -> None:
        if self.worker.busy:
            return
        if what == "anchor-jump":
            frames = self._anchor_frames()
            later = [f for f in frames if f > self.index]
            if later:
                self.open_frame(self.ring, later[0], keep_zoom=True)
                return
            rings = self.view.rings if self.view is not None else []
            if self.ring in rings and rings.index(self.ring) + 1 < len(rings):
                nxt = rings[rings.index(self.ring) + 1]
                why = self.open_frame(nxt, min(self._anchor_frames_of(nxt) or [0]),
                                      keep_zoom=True)  # fmt: skip
                if why:
                    self._edit_message(str(why), bad=True)
            elif frames:
                self.open_frame(self.ring, frames[0], keep_zoom=True)
            return
        if what.startswith("anchor-"):
            if not self._on_anchor_frame():
                return
            s = self._anchor_session()
            if s is None or s.preview is not None:
                return
            try:
                new = s.move(self.index, -1 if what == "anchor-prev" else 1)
            except ValueError as e:
                self._edit_message(str(e), bad=True)
                return
            self.open_frame(self.ring, new, keep_zoom=True)
            self._anchor_status(f"Second anchor now frame {new}. Place points")
            return
        if what == "clear":
            if not self._on_anchor_frame():
                self._edit_message("Go to an anchor frame first.", bad=True)
                return
            s = self._anchor_session()
            if s is None or s.preview is not None:
                return
            s.clear(self.index)
            self._anchor_overlay()
            self._live_update()
            self._anchor_status("Anchor cleared. U restores")
            self._edit_buttons()
            return
        if what == "confirm" and self.session is None:
            if self._anchor_session() is None:
                return
        s = self.session
        if what == "confirm" and s.preview is None:
            n = s.confirm()  # (older sessions only: nothing is pre-filled now)
            if not n:
                n = s.copy_points(self.index)
                self._anchor_overlay()
                self._live_update()
                src = s.copy_from.ring if s.copy_from is not None else ""
                self._anchor_status(f"{n} points copied from {src}" if n else
                                    "Anchor has points. Nothing copied" if src else
                                    "No ring to copy from")  # fmt: skip
            else:
                self._anchor_overlay()
                self._anchor_status(f"{n} points confirmed")
        elif what == "undo" and s.preview is None:
            k = s.undo()
            self.warn_bar.setVisible(False)
            self._anchor_overlay()
            self._anchor_status("Undone" if k is not None else "Nothing to undo")
            self._live_update()
        elif what == "preview" and s.preview is None:
            why = s.save_refusal()
            if why:
                self._anchor_status()
                return
            self._busy("preview", s.stage, "Previewing ring…")
        elif what == "accept" and s.preview is None:
            why = s.save_refusal()
            if why:
                self._anchor_status()
                return
            self._save_after = True
            self._busy("preview", s.stage, "Saving…")
        elif what == "accept" and s.preview is not None and not s.preview.refused:
            self._busy("write", s.write, "Saving…")
        elif what == "discard" and s.preview is not None:
            s.discard()
            self._show_current_overlay()
            self._anchor_status("Back to drawing")
        elif what == "discard":
            self.drop_edit()
        self._edit_buttons()

    def _anchor_done(self, task: str, res) -> None:
        s = self.session
        if task == "preview" and getattr(res, "first", False):  # a ring with no prompts yet
            others = [f for f in s.anchor_frames() if f != self.index]
            self._edit_message(
                "Anchor preview."
                + (f" N: frame {', '.join(map(str, others))}." if others else "")
                + " Y save · Esc back"
            )  # fmt: skip
            self._live_update()
        elif task == "write" and res == "first":
            # the saved points and the live overlay stay on screen, drawn from the prompts file:
            # no session, so nothing a later redraw or click could count as an unsaved edit
            self._keep_saved_masks()
            s.close()
            self._live_stop()
            self.session = None
            self.open_frame(self.ring, self.index, keep_zoom=True)
            self.anchors_saved.emit(self.ring)
            self._edit_message(self._ring_saved_message())
        elif task == "preview":
            pv = res
            stem = self.frames[self.index].stem if self.frames else None
            if pv.staging is not None and stem and self.files is not None:
                from turntable2mesh.stages import mask

                after = mask.ring_dir(pv.staging, self.ring) / "final" / f"{stem}.png"
                if after.is_file():
                    self.canvas.set_full_overlay(None, 0)  # the preview is at mask resolution
                self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg),
                                                            C.load_mask(after)))  # fmt: skip
            changed = sum(1 for r in pv.rows if r["changed_px"])
            if pv.refused:
                self._edit_message("Can't save: " + "; ".join(pv.refused) + ". Esc back.",
                                   bad=True)  # fmt: skip
            else:
                self._edit_message(f"Preview: {changed} frames change. Y save · Esc back")
        elif task == "write":
            self._keep_saved_masks()
            s.close()
            self._live_stop()
            self.session = None
            self.mark_changed(self.ring, {f"{self.ring}/{i}" for i in range(len(self.frames))})
            self.saved.emit(self.ring, [f.stem for f in self.frames])
            self.open_frame(self.ring, self.index, keep_zoom=True)
            self.anchors_saved.emit(self.ring)
            log.info("edit saved as %s; undo with: turntable2mesh prompt <project> --undo %s",
                     res, res)  # fmt: skip
            self._edit_message(self._ring_saved_message("Undo save reverts it."))

    # --- the live preview on anchor frames (owner, 2026-11-22) ---------------------------------

    def _live_busy(self) -> bool:
        return self.live is not None and self.live.busy

    def _live_start(self, quiet: bool = False) -> None:
        """Start SAM 2's live preview (GPU 0); `quiet`: for drawing saved anchors, where a
        missing model only means no overlay (logged, not shown as an error)."""
        from turntable2mesh.app import anchor_live as AL

        if self.live is not None:
            return
        if self.live_server_factory is None and os.environ.get("T2M_NO_LIVE_PREVIEW"):
            return  # the test suite: no real SAM 2 server
        try:
            weights = None if self.live_server_factory else AL.sam2_weights(self.root)
        except Exception as e:  # noqa: BLE001 - no weights: editing works, no live preview
            if quiet:
                log.info("no live preview for the saved anchors: %s", e)
            else:
                self._edit_message(f"No live preview: {e}", bad=True)
            return
        self.live = AL.LivePreview(self.live_bridge.ready.emit, self.live_gpu,
                                   self.live_server_factory, weights)  # fmt: skip
        self.live.start()  # the SAM 2 server loads while the first points go down

    def _live_stop(self) -> None:
        if self.live is not None:
            self.live.stop()
            self.live = None
        self.live_cache.clear()
        self.saved_pending.clear()

    def _live_update(self) -> None:
        """On an anchor frame with the anchor session open: SAM 2 on this frame from its
        current points and lassos (the overlay redraws when it ends); no points: the backdrop
        layer alone."""
        from turntable2mesh.app import anchor_live as AL
        from turntable2mesh.app.editing import AnchorSession

        s = self.session
        if (not isinstance(s, AnchorSession) or self.live is None or self.files is None
                or not self._on_anchor_frame()):  # fmt: skip
            return
        if s.preview is not None and not getattr(s.preview, "first", False):
            return  # a whole-ring preview is shown
        ml, fg, size = AL.frame_inputs(self.root, self.files.stem)
        prompt = s.live_prompt(self.index, size)
        if prompt is None:
            self.live_cache.pop((self.ring, self.index), None)
            self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg), None))
            return
        self.live.submit(self.ring, self.index, ml, fg, prompt)
        self.spinner.start()

    def _live_ready(self, ring: str, frame: int, final, seconds: float, err: str) -> None:
        from turntable2mesh.app.editing import AnchorSession

        if err:
            log.warning("live preview: %s", err)
            if frame < 0:
                self.live = None
            self._edit_message("Live preview failed. See log.", bad=True)
            return
        self.live_cache[(ring, frame)] = final
        if (ring, frame) in self.saved_pending and not isinstance(self.session, AnchorSession):
            self.saved_pending.discard((ring, frame))  # a saved anchor's mask, worked out again
            self.saved_masks[(ring, frame)] = final
            if (self.session is None and ring == self.ring and frame == self.index
                    and self.files is not None and self.files.final is None):  # fmt: skip
                self.canvas.set_full_overlay(None, 0)
                self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg), final))
            return
        if (not isinstance(self.session, AnchorSession) or ring != self.ring
                or frame != self.index or self.files is None):  # fmt: skip
            return
        self.canvas.set_full_overlay(None, 0)  # the live mask is at ML resolution
        self.canvas.set_overlay(C.overlay_image(C.load_mask(self.files.fg), final))
        log.debug("live preview %s f%d in %.2f s", ring, frame, seconds)

    def _turntable(self):
        from turntable2mesh.app import anchor_live as AL

        if self.ring not in self.turntable_cache:
            try:
                self.turntable_cache[self.ring] = AL.turntable_region(self.root, self.ring)
            except Exception:  # noqa: BLE001 - the check is a help, never a blocker
                log.debug("turntable region", exc_info=True)
                self.turntable_cache[self.ring] = None
        return self.turntable_cache[self.ring]

    def _check_keep_point(self, x: float, y: float, positive: bool) -> None:
        from turntable2mesh.app import anchor_live as AL

        self.warn_bar.setVisible(False)
        if not positive or self.files is None or self.canvas.size_wh is None:
            return
        why = AL.keep_point_warning(x, y, self.canvas.size_wh, C.load_mask(self.files.fg),
                                    self._turntable())  # fmt: skip
        if why:
            self.warn_label.setText(why)
            self.warn_bar.setVisible(True)

    def _warn_undo(self) -> None:
        self.warn_bar.setVisible(False)
        self._page_key("undo")

    # --- correction clicks on non-anchor frames ------------------------------------------------

    def _correction_click(self, x: float, y: float, positive: bool) -> None:
        """A SAM 2 click on a frame that isn't an anchor: a correction, as in the correction
        picker (the frame's user correction gains the point; S previews the ring)."""
        from turntable2mesh.app.editing import LassoSession

        s = self.session
        if s is not None and not isinstance(s, LassoSession):
            self._edit_message("Cut open. Save or discard first.", bad=True)
            return
        if s is None:
            s = LassoSession(self.root, self.ring, self.index)
            why = s.take_lock()
            if why:
                self._edit_message(f"Can't edit: {why}", bad=True)
                return
            self.session = s
        if s.preview is not None:
            return
        s.add_click(x, y, positive, self.canvas.size_wh)
        self._check_keep_point(x, y, positive)
        self._correction_status(f"{'Keep' if positive else 'Remove'} point added")

    def _correction_status(self, note: str = "") -> None:
        s = self.session
        self.canvas.set_markers(s.markers(self.canvas.size_wh))
        n_pos = sum(1 for _, p in s.clicks if p)
        n_neg = len(s.clicks) - n_pos
        shapes = len(self.canvas.shapes)
        self._edit_message(
            (note + " · " if note else "")
            + f"{n_pos} keep, {n_neg} remove points"
            + (f", {shapes} shapes" if shapes else "")
            + ", not saved. S preview · U undo"
        )
        self._edit_buttons()

    # --- autofix suggestions (review decisions) ------------------------------------------------

    def _review_panel(self) -> QFrame:
        from turntable2mesh.app.widgets import tip

        box = QFrame()
        box.setObjectName("reviewbox")
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 4, 0, 4)
        self.review_text = QLabel("")
        self.review_text.setWordWrap(True)
        v.addWidget(self.review_text)
        row = QHBoxLayout()
        self.review_now = QLabel("")
        self.review_cand = QLabel("")
        for lab, cap in ((self.review_now, "Now"), (self.review_cand, "Suggestion")):
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell = QVBoxLayout()
            name = QLabel(cap)
            name.setObjectName("dim")
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell.addWidget(name)
            cell.addWidget(lab)
            row.addLayout(cell)
        v.addLayout(row)
        col = QHBoxLayout()
        self.use_btn = QPushButton("Use suggestion")
        self.use_btn.setObjectName("primary")
        self.use_btn.setToolTip(tip("Use suggestion", "Previews the ring with autofix's mask "
                                    "on this frame, then saves"))  # fmt: skip
        self.use_btn.clicked.connect(lambda: self._decide(True))
        self.keep_btn = QPushButton("Keep current")
        self.keep_btn.setToolTip(tip("Keep current", "Turns the suggestion down; the mask "
                                     "stays"))  # fmt: skip
        self.keep_btn.clicked.connect(lambda: self._decide(False))
        for btn in (self.use_btn, self.keep_btn):
            btn.setMinimumWidth(0)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            col.addWidget(btn)
        v.addLayout(col)
        box.setVisible(False)
        return box

    def _composite(self, mask: Path | None, width: int = 120) -> QPixmap:
        """The proxy photo with a mask's three-colour overlay, scaled for the side by side."""
        files = self.files
        base = QImage(str(files.proxy)) if files and files.proxy else QImage()
        if base.isNull():
            return QPixmap()
        ov = C.overlay_image(C.load_mask(files.fg), C.load_mask(mask)) if mask else None
        img = base.convertToFormat(QImage.Format.Format_RGB32)
        if ov is not None:
            p = QPainter(img)
            p.setOpacity(0.55)
            p.drawImage(img.rect(), ov)
            p.end()
        smooth = Qt.TransformationMode.SmoothTransformation
        return QPixmap.fromImage(img).scaledToWidth(width, smooth)

    def _refresh_review(self) -> None:
        """Show the side by side when this frame has a pending autofix suggestion."""
        from turntable2mesh.app.editing import CandidateSession

        self.review_box.setVisible(False)
        self.review_none.setVisible(True)
        if self.root is None or self.ring is None or self.files is None:
            return
        cs = CandidateSession(self.root, self.ring, self.index)
        try:
            cand = cs.candidate_mask()
        except Exception as e:  # noqa: BLE001 - no autofix report yet, unreadable report
            log.debug("no suggestion: %s", e)
            cand = None
        if cand is None or not cand.is_file():
            return
        now, sug = C.load_mask(self.files.final), C.load_mask(cand)
        diff = ""
        if now is not None and sug is not None and now.shape == sug.shape:
            gain = int(((sug > 0.5) & ~(now > 0.5)).sum())
            loss = int(((now > 0.5) & ~(sug > 0.5)).sum())
            diff = f"<br>+{gain:,} px, −{loss:,} px"
        self.review_text.setText("<b>Autofix suggests another mask</b>" + diff)
        self.review_text.setToolTip("Choose one. The ring is worked out again on a copy first, "
                                    "so you see the result before anything is saved.")  # fmt: skip
        self.review_now.setPixmap(self._composite(self.files.final))
        self.review_cand.setPixmap(self._composite(cand))
        busy = self.worker.busy or self.session is not None
        self.use_btn.setEnabled(not busy)
        self.keep_btn.setEnabled(not busy)
        self.review_box.setVisible(True)
        self.review_none.setVisible(False)

    def _decide(self, accept: bool) -> None:
        from turntable2mesh.app.editing import CandidateSession

        if self.worker.busy or self.root is None or self.ring is None:
            return
        if self.session is not None:
            self._edit_message("Edit open. Save or discard first.", bad=True)
            return
        s = CandidateSession(self.root, self.ring, self.index)
        why = s.take_lock()
        if why:
            self._edit_message(f"Can't decide now: {why}", bad=True)
            return
        self.session = s
        self.use_btn.setEnabled(False)
        self.keep_btn.setEnabled(False)
        what = "suggestion" if accept else "current mask"
        self._busy("preview", lambda: s.stage(accept), f"Previewing {what}…")

    # --- flagged frames (Tab / Shift+Tab) and before / after (B) --------------------------------

    def flag_order(self) -> list[tuple[str, int]]:
        """The frames Tab walks: flags that need a human (all flags when none do), in ring order
        then frame order."""
        keys = self.flag_need or set(self.flagged)
        rings = list(self.view.rings) if self.view is not None else []
        out = [(k.rsplit("/", 1)[0], int(k.rsplit("/", 1)[1])) for k in keys]
        return sorted(out, key=lambda k: (rings.index(k[0]) if k[0] in rings else len(rings),
                                          k[1]))  # fmt: skip

    def _flag_readout(self) -> None:
        order = self.flag_order()
        here = (self.ring, self.index)
        if not order:
            self.flag_label.setText("No flags")
        elif here in order:
            self.flag_label.setText(f"Flag {order.index(here) + 1} of {len(order)}")
        else:
            self.flag_label.setText(f"{len(order)} flagged")
        for b in (self.prev_flag_btn, self.next_flag_btn):
            b.setEnabled(bool(order))

    def next_flag(self, d: int = 1) -> str | None:
        """Tab (d=1) / Shift+Tab (d=-1): the next / previous flagged frame, wrapping round.
        Returns why not (unsaved edits elsewhere: said on the page), else None."""
        order = self.flag_order()
        if not order or self.view is None or self.worker.busy:
            return "no flagged frames" if not order else "busy"
        rings = list(self.view.rings)
        here = (rings.index(self.ring) if self.ring in rings else -1, self.index)
        pos = [(rings.index(r) if r in rings else len(rings), i) for r, i in order]
        if d > 0:
            nxt = next((k for k, p in zip(order, pos, strict=True) if p > here), order[0])
        else:
            nxt = next((k for k, p in zip(reversed(order), reversed(pos), strict=True)
                        if p < here), order[-1])  # fmt: skip
        return self.open_frame(nxt[0], nxt[1], keep_zoom=True)

    def _show_before(self, on: bool) -> None:
        self.canvas.show_before(on)
        self.before_btn.setText("Before" if not on else "Before \N{BULLET}")
        self.hints_changed.emit()

    def toggle_before(self) -> None:
        self.before_btn.toggle()

    def _editing(self) -> None:
        """An edit started: the canvas shows the current mask again (edits go there)."""
        if self.before_btn.isChecked():
            self.before_btn.setChecked(False)

    def hints(self) -> list[tuple[str, str, str]]:
        """What the mouse and keys do now (the window's status bar)."""
        tool = "space" if self.canvas.space else self.canvas.tool
        return TOOL_HINTS.get(tool, TOOL_HINTS["hand"]) + FLAG_KEYS + NAV_KEYS

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802 - Qt API
        if (obj is getattr(self, "props_scroll", None) and ev.type() == QEvent.Type.KeyPress
                and ev.key() in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown)):  # fmt: skip
            self.step_ring(-1 if ev.key() == Qt.Key.Key_PageUp else 1)
            self.canvas.setFocus()
            return True
        if obj is self.canvas and ev.type() == QEvent.Type.KeyPress:
            if ev.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab) and not (
                ev.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                  | Qt.KeyboardModifier.AltModifier)):  # fmt: skip
                back = ev.key() == Qt.Key.Key_Backtab or bool(
                    ev.modifiers() & Qt.KeyboardModifier.ShiftModifier
                )
                self.next_flag(-1 if back else 1)
                return True
        return super().eventFilter(obj, ev)

    def focusNextPrevChild(self, next_: bool) -> bool:  # noqa: N802 - Qt API
        """Tab anywhere on the page walks the flagged frames, not the focus."""
        if self.root is None or self.view is None:
            return super().focusNextPrevChild(next_)
        self.next_flag(1 if next_ else -1)
        self.canvas.setFocus()
        return True

    def keyPressEvent(self, e) -> None:  # noqa: N802 - Qt API
        if e.key() == Qt.Key.Key_B and not e.modifiers():
            self.toggle_before()
            e.accept()
            return
        if e.key() == Qt.Key.Key_C and e.modifiers() == Qt.KeyboardModifier.ShiftModifier:
            if not self.canvas.open_pts:  # Shift held for a lasso cut: C mustn't switch tools
                self.canvas.set_tool("framecut")
            e.accept()
            return
        keys = {
            Qt.Key.Key_L: "lasso",
            Qt.Key.Key_A: "clicks",
        }
        if e.key() in keys and not e.modifiers():
            self.choose_tool(keys[e.key()])
            e.accept()
            return
        if e.key() == Qt.Key.Key_N and not e.modifiers():
            self.press_next()
            e.accept()
            return
        if e.key() == Qt.Key.Key_O and not e.modifiers():
            self.overlay_box.toggle()
            e.accept()
            return
        if e.key() in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            # the canvas has its own; this catches them when a button (Save) kept the focus
            self.step_ring(-1 if e.key() == Qt.Key.Key_PageUp else 1)
            self.canvas.setFocus()
            e.accept()
            return
        super().keyPressEvent(e)

    def shutdown(self) -> None:
        self._live_stop()
        self.loader.shutdown()
        self.worker.shutdown()
        if self.session is not None:  # unsaved shapes: nothing written; the ring is released
            self.session.close()
            self.session = None
