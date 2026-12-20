"""Small widgets shared by the screens (owner, 2026-11-21): a status line of fixed height, the
retro "still running" indicator, and the step line at the top of each screen."""

from __future__ import annotations

import time

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QTextLayout
from PySide6.QtWidgets import QLabel, QSizePolicy

SPIN = "|/-\\"  # deliberately retro (owner): a spinning bar glyph
SPIN_MS = 120
ELLIPSIS = "\N{HORIZONTAL ELLIPSIS}"


def wrap_lines(text: str, font, width: int, lines: int) -> tuple[list[str], bool]:
    """`text` word-wrapped to `width` px in `font`, at most `lines` lines; the last line ends in
    "…" when the text doesn't fit. Returns (lines, elided?)."""
    from PySide6.QtGui import QFontMetrics

    fm = QFontMetrics(font)
    out: list[str] = []
    for para in text.split("\n"):
        lay = QTextLayout(para, font)
        lay.beginLayout()
        while True:
            ln = lay.createLine()
            if not ln.isValid():
                break
            ln.setLineWidth(max(1, width))
            out.append(para[ln.textStart() : ln.textStart() + ln.textLength()].rstrip())
        lay.endLayout()
    if len(out) <= lines:
        return out, False
    rest = " ".join(out[lines - 1 :])
    last = fm.elidedText(rest, Qt.TextElideMode.ElideRight, max(1, width))
    if not last.endswith(ELLIPSIS):  # the rest fits (line breaks were cut): mark the cut anyway
        room = max(1, width - fm.horizontalAdvance(" " + ELLIPSIS))
        last = fm.elidedText(rest, Qt.TextElideMode.ElideRight, room).rstrip(ELLIPSIS)
        last += " " + ELLIPSIS
    return out[: lines - 1] + [last], True


class ElidedLabel(QLabel):
    """A plain-text line of fixed height (`lines` lines): longer text ends in "…" and the full
    text is the tooltip, so nothing around it moves when the text changes (the Fix page's hint
    and edit status, owner 2026-11-21)."""

    def __init__(self, text: str = "", lines: int = 2) -> None:
        super().__init__()
        self.lines = lines
        self.full = ""
        self.elided = False
        self.setWordWrap(False)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(40)
        self._fix_height()
        self.setText(text)

    def _fix_height(self) -> None:
        self.ensurePolished()
        super().setText("\n".join(["Xg"] * self.lines))
        self.setFixedHeight(super().sizeHint().height())

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self.full = text or ""
        self.setToolTip(self.full)
        self._layout()

    def text(self) -> str:
        return self.full

    def shown(self) -> str:
        """The text as drawn (for tests)."""
        return super().text()

    def _layout(self) -> None:
        w = self.contentsRect().width()
        lines, self.elided = wrap_lines(self.full, self.font(), w, self.lines)
        super().setText("\n".join(lines))

    def resizeEvent(self, e) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(e)
        self._layout()

    def changeEvent(self, e) -> None:  # noqa: N802 - Qt API
        from PySide6.QtCore import QEvent

        super().changeEvent(e)
        if e.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fix_height()
            self._layout()


class Spinner(QObject):
    """A spinning |/-\\ glyph driven by its own UI timer, so it keeps moving while the work is
    alive even when no progress arrives. `alive` is asked on every tick (a PID check, a busy
    flag); the first False stops it."""

    tick = Signal(str)  # the glyph to show now

    def __init__(self, alive, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.alive = alive
        self.i = 0
        self.t0 = time.monotonic()
        self.timer = QTimer(self)
        self.timer.setInterval(SPIN_MS)
        self.timer.timeout.connect(self._tick)

    def start(self, t0: float | None = None) -> None:
        self.t0 = time.monotonic() if t0 is None else t0
        if not self.timer.isActive():
            self.timer.start()
        self._tick()

    def stop(self) -> None:
        self.timer.stop()

    def running(self) -> bool:
        return self.timer.isActive()

    def glyph(self) -> str:
        return SPIN[self.i % len(SPIN)]

    def _tick(self) -> None:
        if not self.alive():
            self.stop()
            return
        self.i += 1
        self.tick.emit(self.glyph())


def step_line(text: str) -> QLabel:
    """The plain line at the top of a screen: where the owner is and what comes next."""
    lab = QLabel(text)
    lab.setObjectName("stepline")
    lab.setWordWrap(True)
    return lab


def tip(name: str, what: str = "", key: str = "") -> str:
    """A tooltip in one form everywhere: the name in bold with its key, then one short line on
    what it does (Blender's tooltips)."""
    import html

    head = f"<b>{html.escape(name)}</b>"
    if key:
        head += f" &nbsp; <code>{html.escape(key)}</code>"
    return head + (f"<br>{html.escape(what)}" if what else "")


def duration(seconds: float | None) -> str:
    """A duration as the window says it (owner: time reads "min"): '42 s', '2 min 24 s',
    '1 h 11 min'; '' for None or a negative value. (The terminal keeps core/durations.)"""
    if seconds is None or seconds != seconds or seconds < 0:  # None, NaN, negative
        return ""
    s = round(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s"
    h, m = divmod(round(s / 60), 60)
    return f"{h} h {m} min"
