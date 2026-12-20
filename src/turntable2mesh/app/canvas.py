"""The edit canvas (slice S7, read-only; the mask tools move into it in S10a).

A QGraphicsView over one frame, in full-resolution pixel coordinates:

- **Image pyramid.** The frame is held at full size and at halves down to ~512 px
  (`PyramidItem`); each paint draws only the exposed part from the level nearest the zoom (never
  more than 2x larger), so a 61 MP frame zooms and pans as fast as a small one. Above 100 % the
  full-size level is drawn without smoothing: crisp pixels. The proxy shows at once; the
  full-resolution file (the fullres export) replaces it when decoded in the background.
- **Zoom** at the cursor in small continuous steps: the mouse wheel (2^(1/5) ≈ 1.15 per notch;
  high-resolution wheels in fractions), a trackpad pinch (native zoom gesture, or Ctrl + scroll),
  keys. From fit-to-window (or 100 % when the frame is smaller than the window) up to 1600 %.
- **Pan:** middle-button drag, Space + left drag (a temporary hand), the hand tool, trackpad
  two-finger scroll.
- **Zoom tool:** click zooms in at the point; Ctrl (GIMP) or Alt (Photoshop) held, or a right
  click, zooms out, and the magnifier cursor shows a minus while the key is held; a drag zooms to
  the dragged box. A hint line (`hint()`) says the current tool's controls in plain words.
- **Overlay:** the pickers' three colours (green kept, red removed by SAM 2, blue removed by the
  backdrop model) as a separate layer at mask resolution, with a toggle and an opacity.

Nothing here writes anything.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QImage,
    QInputDevice,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QRubberBand,
    QStyleOptionGraphicsItem,
)

log = logging.getLogger(__name__)

NOTCH = 2 ** (1 / 5)  # zoom per mouse-wheel notch (120 units)
STEP = 2 ** (1 / 2)  # zoom per key press / zoom-tool click
MAX_SCALE = 16.0  # 1600 %
DRAG_PX = 4  # a press that moves less than this is a click (zoom tool)
LEVEL_MIN = 512  # the pyramid stops below this many pixels on the long side
BIG = 1_000_000.0  # scene rect half-size: the view can always be centred anywhere
# the pickers' blend weights (qa/overlay.py)
OVERLAY_RGBA = {"kept": (0, 255, 0, 128), "sam2": (255, 0, 0, 153), "backdrop": (40, 90, 255, 115)}


# --- images (no widgets; safe in worker threads) -----------------------------------------------


def to_qimage(im) -> QImage:
    """A PIL image as an opaque QImage in the raster engine's native format."""
    rgba = im.convert("RGBA")
    w, h = rgba.size
    data = rgba.tobytes("raw", "BGRA")
    q = QImage(data, w, h, 4 * w, QImage.Format.Format_ARGB32_Premultiplied)
    return q.copy()  # own the pixels (data is freed on return)


def pyramid(path: Path, stop: int = LEVEL_MIN) -> list[QImage]:
    """Full size, then halves (PIL reduce: box filter) down to `stop` px on the long side."""
    from PIL import Image

    im = Image.open(path)
    im.load()
    im = im.convert("RGB")
    levels = [to_qimage(im)]
    while max(im.size) > stop:
        im = im.reduce(2)
        levels.append(to_qimage(im))
    return levels


def overlay_image(fg: np.ndarray | None, final: np.ndarray | None) -> QImage | None:
    """The three-colour layer (RGBA) at mask resolution: fg = backdrop model mask, final = the
    ring's final mask (both 0-1 floats or bools); None without a backdrop mask."""
    if fg is None:
        return None
    f = fg > 0.5
    h, w = f.shape
    out = np.zeros((h, w, 4), np.uint8)
    out[~f] = OVERLAY_RGBA["backdrop"]
    if final is not None:
        keep = final > 0.5
        out[keep] = OVERLAY_RGBA["kept"]
        out[f & ~keep] = OVERLAY_RGBA["sam2"]
    out = np.ascontiguousarray(out)
    return QImage(out.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def full_overlay_image(full_mask: Path, fg: np.ndarray | None) -> QImage | None:
    """The three-colour layer at full resolution (S10a), as an 8-bit indexed image (61 MB at
    61 MP): kept = the fullres export's final mask (the pixels the mesh and splat use); removed
    pixels split into SAM 2 (red) and backdrop (blue) by the backdrop mask, enlarged nearest-
    neighbour (it has no full-resolution copy)."""
    import cv2

    m = cv2.imread(str(full_mask), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    h, w = m.shape
    idx = np.zeros((h, w), np.uint8)  # 0 backdrop
    if fg is not None:
        f = cv2.resize((fg > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        idx[f > 0] = 1  # removed by SAM 2
    idx[m > 127] = 2  # kept
    img = QImage(np.ascontiguousarray(idx).data, w, h, w, QImage.Format.Format_Indexed8).copy()
    img.setColorTable([QColor(*OVERLAY_RGBA[k]).rgba() for k in ("backdrop", "sam2", "kept")])
    return img


@dataclass
class FrameFiles:
    stem: str
    full: Path | None  # full-resolution image (the fullres export), if there is one
    proxy: Path | None  # the proxy / ML copy
    fg: Path | None
    final: Path | None
    full_size: tuple[int, int] | None = None  # (w, h) of the full-resolution image
    full_mask: Path | None = None  # the fullres export's final mask (what mesh and splat use)

    @property
    def size(self) -> tuple[int, int]:
        """Scene size: the full-resolution image's when known, else the proxy's."""
        from PIL import Image

        if self.full_size:
            return self.full_size
        with Image.open(self.proxy) as im:
            return im.size


def frame_files(root: Path, ring: str, stem: str) -> FrameFiles:
    """The files the canvas shows for one frame (all read-only)."""
    from PIL import Image

    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import backdrop, mask

    proj = Project.open(root)
    fi = mask.frame_index(proj)
    f = fi.get(stem)
    proxy = None
    if f is not None:
        for rel in (getattr(f, "proxy", None), f.ml):
            if rel and (proj.root / rel).is_file():
                proxy = proj.root / rel
                break
    full = proj.root / "60_exports" / "fullres" / "images" / f"{stem}.jpg"
    full = full if full.is_file() else None
    size = None
    if full is not None:
        with Image.open(full) as im:
            size = im.size
    fg = backdrop.fg_dir(proj) / f"{stem}.png"
    fin = mask.ring_dir(proj, ring) / "final" / f"{stem}.png"
    fm = proj.root / "60_exports" / "fullres" / "masks" / f"{stem}.jpg.png"
    return FrameFiles(stem, full, proxy, fg if fg.is_file() else None,
                      fin if fin.is_file() else None, size,
                      fm if full is not None and fm.is_file() else None)  # fmt: skip


def load_mask(path: Path | None) -> np.ndarray | None:
    from PIL import Image

    if path is None:
        return None
    return np.asarray(Image.open(path).convert("L"), np.float32) / 255.0


# --- cursors and hints --------------------------------------------------------------------------


def alt_held(e) -> bool:
    return bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)


def magnifier_cursor(sign: str) -> QCursor:
    """A magnifier with a plus (zoom in) or a minus (zoom out), white on a black outline."""
    pm = QPixmap(32, 32)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for colour, width in (("black", 4.0), ("white", 2.0)):
        p.setPen(QPen(QColor(colour), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawEllipse(QPointF(12, 12), 8, 8)
        p.drawLine(QPointF(18, 18), QPointF(28, 28))
        p.drawLine(QPointF(8, 12), QPointF(16, 12))
        if sign == "+":
            p.drawLine(QPointF(12, 8), QPointF(12, 16))
    p.end()
    return QCursor(pm, 12, 12)


def click_cursor(sign: str) -> QCursor:
    """The clicks tool's cursor: a crosshair with a large + (keep, green) or - (remove, red),
    each on a dark outline so it shows on any background."""
    pm = QPixmap(40, 40)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for colour, width in (("black", 4.0), ("white", 1.6)):
        p.setPen(QPen(QColor(colour), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b in (((4, 12), (9, 12)), ((15, 12), (20, 12)), ((12, 4), (12, 9)),
                     ((12, 15), (12, 20))):  # fmt: skip
            p.drawLine(QPointF(*a), QPointF(*b))
    tint = "#2fd16b" if sign == "+" else "#ff3b3b"
    for colour, width in (("black", 7.0), (tint, 3.5)):
        p.setPen(QPen(QColor(colour), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(22, 30), QPointF(36, 30))
        if sign == "+":
            p.drawLine(QPointF(29, 23), QPointF(29, 37))
    p.end()
    return QCursor(pm, 12, 12)


MARKER_R = 11.0  # click markers' radius, screen pixels


HINTS = {
    "hand": "Drag: pan · Wheel: zoom · Ctrl+0: fit · Ctrl+1: 100 % · ←/→: frame · "
            "PgUp/PgDn: ring",
    "zoom": "Click: zoom in · Ctrl/Alt+click: zoom out · Drag: zoom to box · Wheel: zoom · "
            "Space: pan",
    "zoom-out": "Click: zoom out (Ctrl/Alt held) · release Ctrl/Alt: zoom in · Drag: zoom to box "
                "· Wheel: zoom · Space: pan",
    "space": "Space held: drag to pan · release Space to go back to the {tool} tool",
    "lasso": "Lasso adds: drag for freehand, click for straight edges · hold Shift or Ctrl while "
             "drawing to cut · close: first point, double-click or Enter · the later shape wins "
             "where shapes overlap · U: undo a shape · S: preview",
    "lasso-mod": "Shift/Ctrl held: this shape cuts (red) · close: first point, double-click or "
                 "Enter · U: undo a shape · S: preview",
    "framecut": "Per-frame cut, this frame only: drag for freehand, click for straight edges · "
                "hold Shift or Ctrl while drawing to keep (take back part of the cut) · "
                "U: undo a shape · S: preview",
    "framecut-mod": "Shift/Ctrl held: this shape keeps (takes back part of the cut) · close: "
                    "first point, double-click or Enter · U: undo a shape · S: preview",
    "clicks": "Clicks: click = keep (green +) · Shift or Ctrl + click = remove (red -) · on an "
              "anchor the overlay updates after each click; N: the other anchor, V confirms "
              "copied points, Alt+←/→ moves the second, Delete clears it · elsewhere: a "
              "correction · U: undo · S: preview",
    "clicks-mod": "Shift/Ctrl held: a click marks what to remove · release for object points",
}  # fmt: skip
# the pickers' colours; keep = the per-frame cut's take-back shapes
SHAPE_COLOURS = {"framecut": "#ff2828", "add": "#ffa000", "cut": "#ff2828", "keep": "#2fd16b"}
MOD_KINDS = {"lasso": ("add", "cut"), "framecut": ("framecut", "keep")}  # (plain, Shift/Ctrl held)
CLOSE_PX = 9  # a click this near the first point closes the shape (screen pixels)
DRAW_TOOLS = ("framecut", "lasso")  # tools that draw shapes (S10a)


# --- the view ----------------------------------------------------------------------------------


class PyramidItem(QGraphicsItem):
    """An image drawn from the pyramid level nearest the current zoom, exposed part only."""

    def __init__(self, levels: list[QImage], scene_size: tuple[int, int],
                 smooth_below: float = 1.0) -> None:  # fmt: skip
        super().__init__()
        self.levels = levels
        self.smooth_below = smooth_below  # smoothing only while the level is shrunk
        self.w, self.h = scene_size
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption, True)

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt API
        return QRectF(0, 0, self.w, self.h)

    def level_for(self, lod: float) -> int:
        """The smallest level still at least as large as the screen needs (lod = screen px per
        scene px)."""
        k = 0
        while k + 1 < len(self.levels) and self.levels[k + 1].width() >= self.w * lod:
            k += 1
        return k

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None) -> None:
        lod = QStyleOptionGraphicsItem.levelOfDetailFromTransform(painter.worldTransform())
        img = self.levels[self.level_for(lod)]
        r = option.exposedRect.intersected(self.boundingRect())
        if r.isEmpty():
            return
        fx, fy = img.width() / self.w, img.height() / self.h
        src = QRectF(r.x() * fx, r.y() * fy, r.width() * fx, r.height() * fy)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, lod < self.smooth_below)
        painter.drawImage(r, img, src)


class EditCanvas(QGraphicsView):
    """Zoom, pan, the overlay and the drawing tools for one frame. Tools: "hand", "zoom", and
    those the page switches on: "lasso", "clicks" (anchor clicks), "framecut"."""

    zoom_changed = Signal(float)  # scale (1.0 = 100 %)
    tool_changed = Signal(str)
    nav = Signal(int)  # -1 previous frame, +1 next
    nav_ring = Signal(int)  # -1 previous ring, +1 next
    hint_changed = Signal(str)  # the current tool's controls in plain words
    shapes_changed = Signal(int)  # closed shapes now (drawn, undone, dropped)
    page_key = Signal(str)  # "preview", "accept", "discard": for the page (no open shape)
    clicked = Signal(float, float, bool)  # SAM 2 click (W): scene x, y; True = object (+)

    def __init__(self, colours: dict | None = None) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.scene().setSceneRect(-BIG, -BIG, 2 * BIG, 2 * BIG)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState, True)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setBackgroundBrush(QColor((colours or {}).get("bg", "#1d1d1d")))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.grabGesture(Qt.GestureType.PinchGesture)
        self.size_wh: tuple[int, int] | None = None
        self.image_item: PyramidItem | None = None
        self.proxy_item: QGraphicsPixmapItem | None = None
        self.overlay_item: PyramidItem | None = None
        self.scale_ = 1.0
        self.center = QPointF(0, 0)
        self.fitted = True  # keep fitting on resize until the user zooms
        self.tool = "hand"
        self.space = False
        self.zoom_out_mod = False  # Ctrl (GIMP) or Alt (Photoshop) held: the zoom tool zooms out
        self.drag_from: QPointF | None = None
        self.box_from: QPoint | None = None  # zoom tool: press point of a click or box drag
        self.band = QRubberBand(QRubberBand.Shape.Rectangle, self.viewport())
        # drawing (S10a): shapes are vector paths in full-resolution scene pixels, crisp at any zoom
        self.draw_enabled: set[str] = set()  # drawing tools switched on by the page
        self.open_pts: list[QPointF] = []  # the shape being drawn
        self.open_item: QGraphicsPathItem | None = None
        self.shapes: list[list[QPointF]] = []  # closed shapes, not yet saved
        self.shape_kinds: list[str] = []  # per shape: "add" / "cut" (lasso), "framecut" / "keep"
        self.stroke_mod = False  # Shift or Ctrl held at any time while drawing the open shape
        self.mod_held = False  # Shift or Ctrl held now (the hint line and the click kind)
        self.mask_wh: tuple[int, int] | None = None  # the mask's grid: shapes resolve on it
        self.shape_items: list[QGraphicsPathItem] = []  # the resolved shapes, drawn
        self.press_at: QPointF | None = None  # viewport position of a drawing press
        self.freehand = False
        self._cursors = {"+": magnifier_cursor("+"), "-": magnifier_cursor("-")}
        self._click_cursors = {"+": click_cursor("+"), "-": click_cursor("-")}
        self.overlay_on = True
        self.overlay_opacity = 1.0
        # before / after (B on the Fix page): the mask as it was when the frame was first
        # opened, shown in place of the current overlay; edits always go to the current one
        self.before_item: PyramidItem | None = None
        self.before_on = False

    # --- content -----------------------------------------------------------------------------

    def set_frame(self, size: tuple[int, int], proxy: QImage | None, overlay: QImage | None,
                  mask_wh: tuple[int, int] | None = None) -> None:  # fmt: skip
        """A new frame: scene in full-resolution pixels `size`; the proxy scaled to cover it until
        set_full() brings the pyramid. Keeps the zoom when the size is the same (moving through
        a ring), else fits. `mask_wh`: the mask's grid, where shapes are resolved (default: the
        overlay's size)."""
        same = self.size_wh == tuple(size)
        has_ov = overlay is not None and not overlay.isNull()
        self.mask_wh = mask_wh or ((overlay.width(), overlay.height()) if has_ov else None)
        self.scene().clear()
        self.image_item = self.proxy_item = self.overlay_item = self.full_overlay_item = None
        self.before_item = None
        self.open_pts, self.open_item, self.shapes, self.shape_items = [], None, [], []
        self.shape_kinds, self.stroke_mod = [], False
        self.marker_items = []  # the scene was cleared
        self.size_wh = tuple(size)
        w, _ = size
        if proxy is not None and not proxy.isNull():
            self.proxy_item = QGraphicsPixmapItem(QPixmap.fromImage(proxy))
            self.proxy_item.setScale(w / proxy.width())
            self.proxy_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            self.scene().addItem(self.proxy_item)
        self.set_overlay(overlay)
        if not same or self.fitted:
            self.fit()
        else:
            self._apply()

    def set_full(self, levels: list[QImage]) -> None:
        """The full-resolution pyramid replaces the proxy (same scene coordinates)."""
        if not levels or self.size_wh is None:
            return
        self.image_item = PyramidItem(levels, self.size_wh)
        self.image_item.setZValue(1)
        self.scene().addItem(self.image_item)
        if self.proxy_item is not None:
            self.scene().removeItem(self.proxy_item)
            self.proxy_item = None
        self.viewport().update()

    def set_overlay(self, img: QImage | None) -> None:
        if self.overlay_item is not None:
            self.scene().removeItem(self.overlay_item)
            self.overlay_item = None
        if img is None or img.isNull() or self.size_wh is None:
            return
        # mask resolution, drawn like the image: only the exposed part, crisp when enlarged
        img = img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
        self.overlay_item = PyramidItem([img], self.size_wh, smooth_below=img.width()
                                        / self.size_wh[0])  # fmt: skip
        self.overlay_item.setZValue(2)
        self.scene().addItem(self.overlay_item)
        self._overlay_state()

    def set_full_overlay(self, img: QImage | None, mask_w: int) -> None:
        """The full-resolution overlay (S10a): shown instead of the mask-resolution one once a
        mask pixel spans more than one screen pixel (`mask_w`: the mask's width)."""
        if self.full_overlay_item is not None:
            self.scene().removeItem(self.full_overlay_item)
            self.full_overlay_item = None
        if img is None or img.isNull() or self.size_wh is None:
            self._overlay_state()
            return
        self.full_overlay_item = PyramidItem([img], self.size_wh, smooth_below=0.0)
        self.full_overlay_item.setZValue(2)
        self.scene().addItem(self.full_overlay_item)
        self.mask_scale = mask_w / self.size_wh[0]  # screen px per scene px where they swap
        self._overlay_state()

    def set_before(self, img: QImage | None) -> None:
        """The "before" overlay of this frame (mask resolution); shown while show_before(True)."""
        if self.before_item is not None:
            self.scene().removeItem(self.before_item)
            self.before_item = None
        if img is not None and not img.isNull() and self.size_wh is not None:
            img = img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
            self.before_item = PyramidItem([img], self.size_wh, smooth_below=img.width()
                                           / self.size_wh[0])  # fmt: skip
            self.before_item.setZValue(2)
            self.scene().addItem(self.before_item)
        self._overlay_state()

    def show_before(self, on: bool) -> None:
        self.before_on = on
        self._overlay_state()

    def full_overlay_shown(self) -> bool:
        return self.full_overlay_item is not None and self.full_overlay_item.isVisible()

    def show_overlay(self, on: bool) -> None:
        self.overlay_on = on
        self._overlay_state()

    def set_overlay_opacity(self, a: float) -> None:
        self.overlay_opacity = max(0.0, min(1.0, a))
        self._overlay_state()

    def _overlay_state(self) -> None:
        full = (self.full_overlay_item is not None
                and self.scale_ > getattr(self, "mask_scale", float("inf")))  # fmt: skip
        before = self.before_on and self.before_item is not None
        if self.overlay_item is not None:
            self.overlay_item.setVisible(self.overlay_on and not full and not before)
            self.overlay_item.setOpacity(self.overlay_opacity)
        if self.full_overlay_item is not None:
            self.full_overlay_item.setVisible(self.overlay_on and full and not before)
            self.full_overlay_item.setOpacity(self.overlay_opacity)
        if self.before_item is not None:
            self.before_item.setVisible(self.overlay_on and before)
            self.before_item.setOpacity(self.overlay_opacity)

    # --- zoom and pan ------------------------------------------------------------------------

    def fit_scale(self) -> float:
        if not self.size_wh:
            return 1.0
        vw, vh = max(1, self.viewport().width()), max(1, self.viewport().height())
        return min(vw / self.size_wh[0], vh / self.size_wh[1])

    def min_scale(self) -> float:
        return min(self.fit_scale(), 1.0)

    def _apply(self) -> None:
        self._overlay_state()  # the full-resolution overlay above the mask's resolution
        self.setTransform(QTransform.fromScale(self.scale_, self.scale_))
        self.centerOn(self.center)
        self.zoom_changed.emit(self.scale_)

    def _clamp_center(self) -> None:
        if not self.size_wh:
            return
        w, h = self.size_wh
        self.center = QPointF(min(max(self.center.x(), 0.0), float(w)),
                              min(max(self.center.y(), 0.0), float(h)))  # fmt: skip

    def fit(self) -> None:
        if not self.size_wh:
            return
        self.scale_ = self.fit_scale()
        self.center = QPointF(self.size_wh[0] / 2, self.size_wh[1] / 2)
        self.fitted = True
        self._apply()

    def actual_size(self, at: QPointF | None = None) -> None:
        """100 %: one image pixel per screen pixel, keeping the point under `at` (the cursor)
        or the centre."""
        self.set_scale(1.0, at)

    def set_scale(self, s: float, at: QPointF | None = None) -> None:
        if not self.size_wh:
            return
        s = min(max(s, self.min_scale()), MAX_SCALE)
        if at is None:
            at = QPointF(self.viewport().width() / 2, self.viewport().height() / 2)
        p = self.mapToScene(at.toPoint())
        pt = QPointF(p.x(), p.y())
        # the scene point under `at` stays under it
        self.center = pt + (self.center - pt) * (self.scale_ / s)
        self.scale_ = s
        self.fitted = math.isclose(s, self.fit_scale(), rel_tol=1e-3)
        self._clamp_center()
        self._apply()

    def zoom_to_view_rect(self, r: QRect) -> None:
        """Fit the scene under a viewport rectangle (a zoom-tool box) to the view."""
        if not self.size_wh or r.width() < 1 or r.height() < 1:
            return
        a, b = self.mapToScene(r.topLeft()), self.mapToScene(r.bottomRight())
        w, h = abs(b.x() - a.x()), abs(b.y() - a.y())
        vw, vh = max(1, self.viewport().width()), max(1, self.viewport().height())
        s = min(max(min(vw / max(w, 1e-6), vh / max(h, 1e-6)), self.min_scale()), MAX_SCALE)
        self.center = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        self.scale_ = s
        self.fitted = False
        self._clamp_center()
        self._apply()

    def zoom_by(self, factor: float, at: QPointF | None = None) -> None:
        self.set_scale(self.scale_ * factor, at)

    def pan_by(self, dx: float, dy: float) -> None:
        """Move the image by (dx, dy) screen pixels."""
        self.center = self.center - QPointF(dx, dy) / self.scale_
        self._clamp_center()
        self.fitted = False
        self.centerOn(self.center)

    def resizeEvent(self, e) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(e)
        if self.fitted:
            self.fit()
        else:
            self.scale_ = max(self.scale_, self.min_scale())
            self._apply()

    # --- input -------------------------------------------------------------------------------

    def wheelEvent(self, e) -> None:  # noqa: N802 - Qt API
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        dev = e.device()
        touchpad = dev is not None and dev.type() == QInputDevice.DeviceType.TouchPad
        phased = e.phase() != Qt.ScrollPhase.NoScrollPhase
        pd = e.pixelDelta()
        if (touchpad or (phased and not pd.isNull())) and not ctrl:
            d = pd if not pd.isNull() else e.angleDelta() / 4
            self.pan_by(d.x(), d.y())  # two-finger scroll pans
        else:
            steps = e.angleDelta().y() / 120.0
            if not steps and not pd.isNull():  # a pinch sent as ctrl + pixel scroll
                steps = pd.y() / 60.0
            if steps:
                self.zoom_by(NOTCH**steps, e.position())
        e.accept()

    def event(self, e) -> bool:
        from PySide6.QtCore import QEvent

        if e.type() == QEvent.Type.NativeGesture:  # trackpad pinch (Wayland, macOS)
            if e.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                pos = self.viewport().mapFromGlobal(e.globalPosition().toPoint())
                self.zoom_by(1.0 + e.value(), QPointF(pos))
                return True
        return super().event(e)

    # --- drawing (S10a) -----------------------------------------------------------------------

    def drawing_tool(self) -> bool:
        return self.tool in self.draw_enabled and self.tool in DRAW_TOOLS and not self.space

    def draw_kind(self) -> str:
        """What the open shape is: the tool's plain kind (lasso: add; per-frame cut: cut), or
        its other kind (cut; keep) when Shift or Ctrl was held at any time while drawing it."""
        plain, mod = MOD_KINDS.get(self.tool, (self.tool, self.tool))
        return mod if self.stroke_mod else plain

    @staticmethod
    def is_mod(mods) -> bool:
        """Shift or Ctrl: the lasso's cut, the per-frame cut's keep, a remove click."""
        return bool(mods & (Qt.KeyboardModifier.ShiftModifier
                            | Qt.KeyboardModifier.ControlModifier))  # fmt: skip

    def _note_mods(self, mods) -> None:
        """Shift / Ctrl seen while a shape is open makes it the other kind (the outline turns
        red, or green for keep, at once)."""
        if self.open_pts and self.is_mod(mods) and not self.stroke_mod:
            self.stroke_mod = True
            if self.open_item is not None:
                self.open_item.setPen(self._pen(2.0))
            self.hint_changed.emit(self.hint())

    def _pen(self, width: float = 2.0, colour: str | None = None) -> QPen:
        pen = QPen(QColor(colour or SHAPE_COLOURS.get(self.draw_kind(), "#ff2828")), width)
        pen.setCosmetic(True)  # screen pixels wide at any zoom
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        return pen

    def _path(self, pts: list[QPointF], closed: bool) -> QPainterPath:
        path = QPainterPath()
        if pts:
            path.moveTo(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            if closed:
                path.closeSubpath()
        return path

    def _redraw_open(self) -> None:
        if self.open_item is None:
            self.open_item = QGraphicsPathItem()
            self.open_item.setPen(self._pen(2.0))
            self.open_item.setZValue(5)
            self.scene().addItem(self.open_item)
        self.open_item.setPath(self._path(self.open_pts, False))

    def _near_first(self, view_pos: QPointF) -> bool:
        if len(self.open_pts) < 3:
            return False
        first = self.mapFromScene(self.open_pts[0])
        return (QPointF(first) - view_pos).manhattanLength() <= CLOSE_PX

    def _scene_pt(self, view_pos: QPointF) -> QPointF:
        q = self.mapToScene(view_pos.toPoint())
        w, h = self.size_wh or (0, 0)
        return QPointF(min(max(q.x(), 0.0), float(w)), min(max(q.y(), 0.0), float(h)))

    def close_shape(self) -> bool:
        """Close the open shape (3 points or more); False when there is none to close."""
        if len(self.open_pts) < 3:
            return False
        pts = list(self.open_pts)
        kind = self.draw_kind()
        if self.open_item is not None:
            self.scene().removeItem(self.open_item)
        self.open_pts, self.open_item, self.stroke_mod = [], None, False
        self.shapes.append(pts)
        self.shape_kinds.append(kind)
        self._redraw_shapes()
        self.hint_changed.emit(self.hint())
        self.shapes_changed.emit(len(self.shapes))
        return True

    def drop_open(self) -> bool:
        if not self.open_pts:
            return False
        if self.open_item is not None:
            self.scene().removeItem(self.open_item)
        self.open_pts, self.open_item, self.stroke_mod = [], None, False
        return True

    def shape_list(self) -> list[tuple[list[tuple[float, float]], str]]:
        """The closed shapes in drawing order: (scene pixels, kind)."""
        return [([(q.x(), q.y()) for q in pts], k)
                for pts, k in zip(self.shapes, self.shape_kinds, strict=True)]  # fmt: skip

    def resolved(self) -> dict[str, list[list[tuple[float, float]]]]:
        """The closed shapes resolved in drawing order (a later shape wins) on the mask's grid,
        as polygons in scene pixels: what a preview or a save will use."""
        from turntable2mesh.app import shape_order as S

        if not self.shapes or self.size_wh is None:
            return {}
        kinds = S.FRAME_CUT if self.shape_kinds[0] in S.FRAME_CUT else S.LASSO
        grid = self.mask_wh or self.size_wh
        order = [
            (S.scale([pts], self.size_wh, grid)[0], k) for pts, k in self.shape_list() if k in kinds
        ]  # one family: a stray shape of the other is refused by the page
        res = S.resolve(order, grid, kinds)
        return {k: S.scale(v, grid, self.size_wh) for k, v in res.items()}

    def _redraw_shapes(self) -> None:
        """The resolved shapes, not the drawn ones stacked: where a later shape covers an
        earlier one, only the later one shows."""
        for it in self.shape_items:
            self.scene().removeItem(it)
        self.shape_items = []
        for kind, polys in self.resolved().items():
            for pts in polys:
                item = QGraphicsPathItem(self._path([QPointF(x, y) for x, y in pts], True))
                item.setPen(self._pen(2.0, SHAPE_COLOURS.get(kind)))
                fill = QColor(SHAPE_COLOURS.get(kind, "#ff2828"))
                fill.setAlpha(50)
                item.setBrush(fill)
                item.setZValue(4)
                item.setData(0, kind)
                self.scene().addItem(item)
                self.shape_items.append(item)

    def undo_shape(self) -> bool:
        """The open shape's last point first; else the last closed shape."""
        if self.open_pts:
            self.open_pts.pop()
            if self.open_pts:
                self._redraw_open()
            else:
                self.drop_open()
            return True
        if self.shapes:
            self.shapes.pop()
            self.shape_kinds.pop()
            self._redraw_shapes()
            self.shapes_changed.emit(len(self.shapes))
            return True
        return False

    def set_markers(
        self,
        markers: list[tuple[float, float, str]],
        polys: list[tuple[list[tuple[float, float]], str]] | None = None,
    ) -> None:
        """Clicks (x, y, kind: pos / neg / pre-pos / pre-neg; pre- are hollow, unconfirmed) and
        saved-in-session lasso shapes (points, "add" / "cut") drawn over the frame."""
        from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem

        for it in getattr(self, "marker_items", []):
            self.scene().removeItem(it)
        self.marker_items = []
        for pts, kind in polys or []:
            item = QGraphicsPathItem(self._path([QPointF(x, y) for x, y in pts], True))
            item.setPen(self._pen(2.0, SHAPE_COLOURS[kind]))
            fill = QColor(SHAPE_COLOURS[kind])
            fill.setAlpha(40)
            item.setBrush(fill)
            item.setZValue(6)
            self.scene().addItem(item)
            self.marker_items.append(item)
        for x, y, kind in markers:
            # keep: green with "+", remove: red with "-", both on a dark outline (any
            # background); pre-filled (unconfirmed): hollow, the sign in the colour
            keep = kind.endswith("pos")
            colour = QColor("#2fd16b" if keep else "#ff3b3b")
            hollow = kind.startswith("pre")
            r = MARKER_R
            it = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
            it.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)  # screen size
            pen = QPen(QColor("#101010"), 2.5)
            pen.setCosmetic(True)
            it.setPen(pen)
            it.setBrush(QColor(0, 0, 0, 110) if hollow else colour)
            if hollow:
                ring = QGraphicsEllipseItem(-r + 2.5, -r + 2.5, 2 * r - 5, 2 * r - 5, it)
                rp = QPen(colour, 3)
                rp.setCosmetic(True)
                ring.setPen(rp)
            sign = QPainterPath()
            d = r * 0.55
            sign.moveTo(-d, 0)
            sign.lineTo(d, 0)
            if keep:
                sign.moveTo(0, -d)
                sign.lineTo(0, d)
            for c, w in ((QColor("#101010"), 4.5), (colour if hollow else QColor("white"), 2.5)):
                g = QGraphicsPathItem(sign, it)
                sp = QPen(c, w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                sp.setCosmetic(True)
                g.setPen(sp)
            it.setPos(x, y)
            it.setZValue(7)
            it.setData(0, kind)
            self.scene().addItem(it)
            self.marker_items.append(it)

    def clear_shapes(self) -> None:
        self.drop_open()
        for it in self.shape_items:
            self.scene().removeItem(it)
        self.shapes, self.shape_items, self.shape_kinds = [], [], []
        self.shapes_changed.emit(0)

    def lasso_shapes(self) -> list[tuple[list[tuple[float, float]], bool]]:
        """The lasso shapes in drawing order as (scene pixels, cut?), not yet resolved (the
        session resolves them with the frame's saved lassos)."""
        return [(pts, k == "cut") for pts, k in self.shape_list() if k in ("add", "cut")]

    def panning_tool(self) -> bool:
        return self.space or self.tool == "hand"

    @staticmethod
    def _out_mods(mods) -> bool:
        return bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier))

    def mousePressEvent(self, e) -> None:  # noqa: N802 - Qt API
        b = e.button()
        if b == Qt.MouseButton.MiddleButton or (b == Qt.MouseButton.LeftButton
                                                and self.panning_tool()):  # fmt: skip
            self.drag_from = e.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            e.accept()
            return
        if self.tool == "zoom" and b == Qt.MouseButton.LeftButton:
            self.box_from = e.position().toPoint()  # a click or a box: decided on release
            e.accept()
            return
        if self.tool == "zoom" and b == Qt.MouseButton.RightButton:
            self.zoom_by(1 / STEP, e.position())
            e.accept()
            return
        if self.tool == "clicks" and not self.space and b == Qt.MouseButton.LeftButton:
            q = self._scene_pt(e.position())
            self.clicked.emit(q.x(), q.y(), not self.is_mod(e.modifiers()))  # Shift/Ctrl: remove
            e.accept()
            return
        if self.drawing_tool() and b == Qt.MouseButton.LeftButton:
            if self._near_first(e.position()):
                self._note_mods(e.modifiers())
                self.close_shape()
            else:
                self.press_at, self.freehand = e.position(), False
                self.open_pts.append(self._scene_pt(e.position()))  # a vertex, shown at once
                self._note_mods(e.modifiers())
                self._redraw_open()
            e.accept()
            return
        e.accept()  # nothing else acts on a press; the right button never edits (CP7c)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802 - Qt API
        if self.drag_from is not None:
            d = e.position() - self.drag_from
            self.drag_from = e.position()
            self.pan_by(d.x(), d.y())
        elif self.box_from is not None:
            p = e.position().toPoint()
            if (p - self.box_from).manhattanLength() >= DRAG_PX:
                self.band.setGeometry(QRect(self.box_from, p).normalized())
                self.band.show()
        elif self.press_at is not None and self.open_pts:
            self._note_mods(e.modifiers())
            if self.freehand or (e.position() - self.press_at).manhattanLength() >= DRAG_PX:
                self.freehand = True  # a drag: freehand points, about one every 1.5 screen px
                last = self.mapFromScene(self.open_pts[-1])
                if (QPointF(last) - e.position()).manhattanLength() >= 1.5:
                    self.open_pts.append(self._scene_pt(e.position()))
                    self._redraw_open()
        e.accept()

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802 - Qt API
        if self.press_at is not None:
            self.press_at, self.freehand = None, False
            e.accept()
            return
        if self.drag_from is not None:
            self.drag_from = None
            self._cursor()
        elif self.box_from is not None:
            p = e.position().toPoint()
            start, self.box_from = self.box_from, None
            if self.band.isVisible():
                self.band.hide()
                self.zoom_to_view_rect(QRect(start, p).normalized())
            else:
                out = self._out_mods(e.modifiers()) or self.zoom_out_mod
                self.zoom_by(1 / STEP if out else STEP, QPointF(start))
        e.accept()

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802 - Qt API
        if self.drawing_tool() and e.button() == Qt.MouseButton.LeftButton:
            if self.open_pts:  # the press before this added a vertex at the same place
                if len(self.open_pts) > 3:
                    self.open_pts.pop()
                self.close_shape()
        e.accept()

    def keyPressEvent(self, e) -> None:  # noqa: N802 - Qt API
        k, mods = e.key(), e.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        if k in (Qt.Key.Key_Shift, Qt.Key.Key_Control):
            self.mod_held = True
            self._note_mods(mods | (Qt.KeyboardModifier.ShiftModifier if k == Qt.Key.Key_Shift
                                    else Qt.KeyboardModifier.ControlModifier))  # fmt: skip
        if k in (Qt.Key.Key_Control, Qt.Key.Key_Alt):
            self.zoom_out_mod = True
            self._cursor()
        elif k == Qt.Key.Key_Shift:
            self._cursor()
        elif k == Qt.Key.Key_Space and not e.isAutoRepeat():
            self.space = True
            self._cursor()
        elif ctrl and k == Qt.Key.Key_0:
            self.fit()
        elif ctrl and k == Qt.Key.Key_1:
            self.actual_size(self._cursor_pos())
        elif ctrl and k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(STEP, self._cursor_pos())
        elif ctrl and k == Qt.Key.Key_Minus:
            self.zoom_by(1 / STEP, self._cursor_pos())
        elif not ctrl and k == Qt.Key.Key_H:
            self.set_tool("hand")
        elif not ctrl and k == Qt.Key.Key_Z:
            self.set_tool("zoom")
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right) and alt_held(e):
            self.page_key.emit("anchor-prev" if k == Qt.Key.Key_Left else "anchor-next")
        elif not ctrl and k == Qt.Key.Key_V:
            self.page_key.emit("confirm")
        elif k == Qt.Key.Key_Delete and not self.open_pts:
            self.page_key.emit("clear")  # clear the anchor on this frame (the page decides)
        elif k == Qt.Key.Key_Left:
            self.nav.emit(-1)
        elif k == Qt.Key.Key_Right:
            self.nav.emit(1)
        elif k == Qt.Key.Key_PageUp:
            self.nav_ring.emit(-1)
        elif k == Qt.Key.Key_PageDown:
            self.nav_ring.emit(1)
        elif self.drawing_tool() and k in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.open_pts:
            self.close_shape()
        elif self.drawing_tool() and k == Qt.Key.Key_Backspace and self.open_pts:
            self.undo_shape()
        elif k == Qt.Key.Key_Escape and self.open_pts:
            self.drop_open()
        elif not ctrl and k == Qt.Key.Key_U or ctrl and k == Qt.Key.Key_Z:
            if not self.undo_shape():
                self.page_key.emit("undo")  # nothing in the canvas: the page's edit (anchors)
        elif not ctrl and k == Qt.Key.Key_S:
            self.page_key.emit("preview")
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Y):
            self.page_key.emit("accept")
        elif k == Qt.Key.Key_Escape:
            self.page_key.emit("discard")
        else:
            super().keyPressEvent(e)
            return
        e.accept()

    def keyReleaseEvent(self, e) -> None:  # noqa: N802 - Qt API
        if e.key() in (Qt.Key.Key_Shift, Qt.Key.Key_Control):
            self.mod_held = self.is_mod(e.modifiers() & ~(
                Qt.KeyboardModifier.ShiftModifier if e.key() == Qt.Key.Key_Shift
                else Qt.KeyboardModifier.ControlModifier))  # fmt: skip
        if e.key() in (Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Shift):
            if e.key() != Qt.Key.Key_Shift:
                self.zoom_out_mod = False
            self._cursor()
            e.accept()
            return
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self.space = False
            self._cursor()
            e.accept()
            return
        super().keyReleaseEvent(e)

    def focusOutEvent(self, e) -> None:  # noqa: N802 - Qt API
        self.space = self.zoom_out_mod = self.mod_held = False  # never sticks
        self._cursor()
        super().focusOutEvent(e)

    def _cursor_pos(self) -> QPointF | None:
        p = self.viewport().mapFromGlobal(QCursor.pos())
        return QPointF(p) if self.viewport().rect().contains(p) else None

    def set_tool(self, name: str) -> None:
        if name not in ("hand", "zoom") and name not in self.draw_enabled:
            return  # a mask tool not moved into the canvas yet
        if name != self.tool:
            self.drop_open()
        self.tool = name
        self._cursor()
        self.tool_changed.emit(name)

    def hint(self) -> str:
        if self.space:
            return HINTS["space"].format(tool=self.tool)
        if self.tool == "zoom":
            return HINTS["zoom-out" if self.zoom_out_mod else "zoom"]
        if (self.mod_held or self.stroke_mod) and f"{self.tool}-mod" in HINTS:
            return HINTS[f"{self.tool}-mod"]
        return HINTS.get(self.tool, "")

    def keyboard_shortcut_tool(self, name: str) -> None:
        """A tool key from the page (e.g. Shift+C): only tools the page has switched on."""
        self.set_tool(name)

    def _cursor(self) -> None:
        """The cursor and the hint line follow the tool and the keys held."""
        self.hint_changed.emit(self.hint())
        if self.drag_from is not None:
            return
        if self.panning_tool():
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        elif self.tool == "zoom":
            self.viewport().setCursor(self._cursors["-" if self.zoom_out_mod else "+"])
        elif self.tool == "clicks":
            self.viewport().setCursor(self._click_cursors["-" if self.mod_held else "+"])
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def cursor_sign(self) -> str:
        """ "+" or "-" while the zoom tool's magnifier shows (for tests and the hint)."""
        return "-" if self.zoom_out_mod else "+"
