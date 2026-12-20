"""Blender-style building blocks shared by the screens: a folding panel (a header strip with an
arrow that folds its body, remembered between sessions) and a small store for such choices
(panel open or folded, region sizes), kept in the user state folder, never in a project."""

from __future__ import annotations

import json
import logging
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QSizePolicy,
    QSpacerItem,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.core.desktop import state_home

log = logging.getLogger(__name__)


def _path():
    return state_home() / "ui.json"


def load_state() -> dict[str, Any]:
    try:
        d = json.loads(_path().read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        log.info("window layout file unreadable (%s): defaults used", e)
        return {}
    return d if isinstance(d, dict) else {}


def remember(key: str, value: Any) -> None:
    """Store one choice (written at once, atomically)."""
    d = load_state()
    d[key] = value
    p = _path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(p)
    except OSError as e:
        log.info("window layout not kept (%s)", e)


def recall(key: str, default: Any = None) -> Any:
    return load_state().get(key, default)


class Section(QWidget):
    """A folding panel: a darker header with ▾ / ▸ and its title; a click folds the body. With
    a `key`, whether it is open is remembered. `fill`: its body (a table, a grid) takes the
    column's spare height while open (stack(), fold_split()); folded, a panel is its header."""

    changed = Signal()  # folded, opened, shown or hidden

    def __init__(self, title: str, body: QWidget | None = None, open_: bool = True,
                 key: str | None = None, tip: str = "", fill: bool = False) -> None:  # fmt: skip
        super().__init__()
        self.fill = fill
        self.key = f"panel.{key}" if key else None
        if self.key is not None:
            open_ = bool(recall(self.key, open_))
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 3)
        v.setSpacing(0)
        self.head = QToolButton()
        self.head.setObjectName("panelhead")
        self.head.setCheckable(True)
        self.head.setChecked(open_)
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.head.setText(title)
        self.head.setToolTip(tip or f"<b>{title}</b><br>Click: fold or open")
        self.head.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.head.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.head.toggled.connect(self._toggle)
        v.addWidget(self.head)
        self.frame = QFrame()
        self.frame.setObjectName("panelbody")
        self.body = QVBoxLayout(self.frame)
        self.body.setContentsMargins(8, 4, 8, 4)
        self.body.setSpacing(3)
        if body is not None:
            self.body.addWidget(body)
        if not fill:  # when the column gives it spare height, the body stays at the top
            self.body.addStretch(1)
        v.addWidget(self.frame)
        self._show(open_)

    def _show(self, on: bool) -> None:
        self.head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.frame.setVisible(on)
        # folded: never taller than the header, so no blank band is left where the body was
        grow = QSizePolicy.Policy.Expanding if self.fill else QSizePolicy.Policy.Preferred
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           grow if on else QSizePolicy.Policy.Maximum)  # fmt: skip

    def _toggle(self, on: bool) -> None:
        self._show(on)
        if self.key is not None:
            remember(self.key, on)
        self.changed.emit()

    def setVisible(self, visible: bool) -> None:  # noqa: N802 - Qt's name
        super().setVisible(visible)
        self.changed.emit()

    def is_open(self) -> bool:
        return self.head.isChecked()

    def set_open(self, on: bool) -> None:
        self.head.setChecked(on)

    def add(self, w: QWidget | None = None, layout=None) -> None:
        at = self.body.count() - (0 if self.fill else 1)  # before the stretch
        if w is not None:
            self.body.insertWidget(at, w)
            at += 1
        if layout is not None:
            self.body.insertLayout(at, layout)

    def header_height(self) -> int:
        m = self.layout().contentsMargins()
        return self.head.sizeHint().height() + m.top() + m.bottom()


def stack(layout: QVBoxLayout, sections: list[Section]) -> None:
    """Folding panels down a column (ui2-7, owner 2026-12-12: a folded panel left its whole area
    blank). The open panels take the spare height: those with `fill`, else the last open one;
    folded panels are their header. All folded: the headers sit together at the top. Call after
    the panels are added; it adds the column's end."""
    spacer = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
    layout.addItem(spacer)

    def update() -> None:
        shown = [s for s in sections if not s.isHidden()]
        open_ = [s for s in shown if s.is_open()]
        grow = [s for s in open_ if s.fill] or open_[-1:]
        for s in sections:
            layout.setStretchFactor(s, 1 if s in grow else 0)
        pol = QSizePolicy.Policy.Minimum if grow else QSizePolicy.Policy.Expanding
        spacer.changeSize(0, 0, QSizePolicy.Policy.Minimum, pol)
        layout.invalidate()

    for s in sections:
        s.changed.connect(update)
    update()


def fold_split(split: QSplitter, panes: list[tuple[QWidget, Section]]) -> None:
    """Folding panels, one per pane of a vertical splitter: a folded panel's pane shrinks to its
    header and the open panes share the rest (in the sizes they had); all folded, the headers
    sit together at the top."""
    open_sizes: dict[int, int] = {}

    def extra(pane: QWidget) -> int:
        m = pane.layout().contentsMargins() if pane.layout() else None
        return (m.top() + m.bottom()) if m else 0

    # all folded: the splitter is only its headers, and a spacer under it takes the room
    # (call it once the splitter is in its parent's layout)
    outer = split.parentWidget().layout() if split.parentWidget() else None
    below = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
    split_stretch = 0
    if outer is not None and outer.indexOf(split) >= 0:
        split_stretch = outer.stretch(outer.indexOf(split))
        outer.insertItem(outer.indexOf(split) + 1, below)
    else:
        outer = None

    def note_sizes(*_a) -> None:
        for i, (_p, sec) in enumerate(panes):
            if sec.is_open() and split.sizes()[i] > 0:
                open_sizes[i] = split.sizes()[i]

    def update() -> None:
        sizes = split.sizes()
        total = sum(sizes)
        folded: dict[int, int] = {}
        for i, (pane, sec) in enumerate(panes):
            if sec.is_open():
                pane.setMaximumHeight(16777215)  # QWIDGETSIZE_MAX
            else:
                folded[i] = sec.header_height() + extra(pane)
                pane.setMaximumHeight(folded[i])
        open_i = [i for i in range(len(panes)) if i not in folded]
        if open_i:
            split.setMaximumHeight(16777215)
        else:
            split.setMaximumHeight(sum(folded.values()) + split.handleWidth() * (len(panes) - 1))
        pol = QSizePolicy.Policy.Minimum if open_i else QSizePolicy.Policy.Expanding
        below.changeSize(0, 0, QSizePolicy.Policy.Minimum, pol)
        if outer is not None:
            i = outer.indexOf(split)
            outer.setStretch(i, split_stretch if open_i else 0)
            outer.setStretch(i + 1, 0 if open_i else 1)
            outer.invalidate()
        if total <= 0:
            return
        rest = max(total - sum(folded.values()), 0)
        want = [max(open_sizes.get(i, sizes[i]), 1) for i in open_i]
        new = [folded.get(i, 0) for i in range(len(panes))]
        for i, w_ in zip(open_i, want, strict=True):
            new[i] = int(rest * w_ / sum(want))
        split.setSizes(new)

    note_sizes()
    split.splitterMoved.connect(note_sizes)
    for _pane, sec in panes:
        sec.changed.connect(lambda: QTimer.singleShot(0, update))
    QTimer.singleShot(0, update)


def keep_sizes(split: QSplitter, key: str) -> None:
    """A resizable region split: its sizes come back next time (Blender keeps region sizes)."""
    sizes = recall(f"split.{key}")
    if (
        isinstance(sizes, list)
        and len(sizes) == split.count()
        and all(isinstance(s, int) for s in sizes)
    ):
        split.setSizes(sizes)
    split.splitterMoved.connect(lambda *_: remember(f"split.{key}", split.sizes()))
