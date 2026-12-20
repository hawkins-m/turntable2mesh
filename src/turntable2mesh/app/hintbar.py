"""The status bar's left part, as in Blender: what the mouse buttons and keys do right now, as a
small mouse with the button lit and key caps ("Tab next flag"). Each screen gives its own list
(a `hints()` method and a `hints_changed` signal); items that don't fit the width are dropped
from the end, never squashed."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

# (mouse part: "L" left, "M" middle, "R" right, "W" wheel, "" none; key caps; what it does)
Hint = tuple[str, str, str]


def mouse_icon(part: str, c: dict[str, Any], h: int = 14) -> QPixmap:
    """A small mouse with one part lit: L, M (wheel pressed), R, or W (the wheel turning)."""
    w = int(h * 0.72)
    pm = QPixmap(w, h)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    dim, lit = QColor(c["text_dim"]), QColor(c["accent_text"])
    body = QRectF(0.5, 0.5, w - 1, h - 1)
    path = QPainterPath()
    path.addRoundedRect(body, w * 0.45, w * 0.45)
    p.setPen(QPen(dim, 1))
    p.drawPath(path)
    top = QRectF(body.left(), body.top(), body.width(), body.height() * 0.45)
    p.save()
    p.setClipPath(path)
    if part in ("L", "R"):
        x = top.left() if part == "L" else top.center().x()
        p.fillRect(QRectF(x, top.top(), top.width() / 2, top.height()), lit)
    p.restore()
    p.drawLine(QPointF(body.left(), top.bottom()), QPointF(body.right(), top.bottom()))
    p.drawLine(QPointF(body.center().x(), body.top()), QPointF(body.center().x(), top.bottom()))
    wheel = QRectF(body.center().x() - 1.5, top.top() + 2, 3, top.height() - 4)
    p.setBrush(lit if part in ("M", "W") else dim)
    p.drawRoundedRect(wheel, 1.5, 1.5)
    p.end()
    return pm


class HintBar(QWidget):
    """Mouse and key hints, left to right; what doesn't fit is hidden from the end."""

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.setObjectName("hintbar")
        self.c = colours
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(4, 0, 4, 0)
        self.row.setSpacing(10)
        self.row.addStretch(1)
        self.items: list[QWidget] = []
        self.hints: list[Hint] = []
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def _pair(self, part: str, key: str, what: str) -> QWidget:
        w = QWidget()
        w.setObjectName("hintpair")
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(3)
        if part:
            ic = QLabel()
            ic.setPixmap(mouse_icon(part, self.c))
            h.addWidget(ic)
        if key:
            k = QLabel(key)
            k.setObjectName("keycap")
            h.addWidget(k)
        t = QLabel(what)
        t.setObjectName("hinttext")
        h.addWidget(t)
        return w

    def set_hints(self, hints: list[Hint]) -> None:
        if hints == self.hints:
            return
        self.hints = list(hints)
        for w in self.items:
            w.hide()  # gone at once, not drawn under the new ones
            w.deleteLater()
        self.items = []
        for i, (part, key, what) in enumerate(self.hints):
            w = self._pair(part, key, what)
            self.row.insertWidget(i, w)
            self.items.append(w)
        self._fit()

    def texts(self) -> list[str]:
        """The hints shown now, as "key what" (tests)."""
        return [" ".join(x for x in (k, t) if x) for (_, k, t), w in zip(self.hints, self.items,
                                                                       strict=False)
                if not w.isHidden()]  # fmt: skip

    def _fit(self) -> None:
        room = self.width() - 8
        used = 0
        for w in self.items:
            need = w.sizeHint().width() + (self.row.spacing() if used else 0)
            fits = used + need <= room
            w.setVisible(fits)
            if fits:
                used += need
            else:
                room = -1  # once one is dropped, the rest go too (keeps the order honest)

    def resizeEvent(self, e) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(e)
        self._fit()
