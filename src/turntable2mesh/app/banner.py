"""The outcome banner above the job line (ui-batch-1, stage 5): when a job ends badly, what
happened in plain words, a button to the fix and one to the log. The words come from
app/outcome.py; the window decides what the fix button does."""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout

from turntable2mesh.app import outcome as O
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)

COLOUR = {O.FAILED: "error", O.DIED: "error", O.GATE: "error", O.NEEDS_INPUT: "warn",
          O.OUT_OF_TIME: "warn"}  # fmt: skip


class OutcomeBanner(QFrame):
    fix_requested = Signal(object)  # the Banner

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.colours = colours
        self.banner: O.Banner | None = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 8, 8)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.title = QLabel("")
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        col.addWidget(self.title)
        col.addWidget(self.text)
        lay.addLayout(col, 1)
        self.fix_btn = QPushButton("")
        self.fix_btn.clicked.connect(lambda: self.fix_requested.emit(self.banner))
        self.log_btn = QPushButton("Log")
        self.log_btn.setToolTip(tip("Open log", "The job's full output, in a text editor"))
        self.log_btn.clicked.connect(self.open_log)
        self.close_btn = QToolButton()
        self.close_btn.setText("\N{MULTIPLICATION SIGN}")
        self.close_btn.setToolTip(tip("Hide"))
        self.close_btn.clicked.connect(self.clear)
        for w in (self.fix_btn, self.log_btn):
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.hide()

    def show_banner(self, b: O.Banner | None) -> None:
        self.banner = b
        if b is None:
            self.hide()
            return
        colour = self.colours[COLOUR.get(b.kind, "warn")]
        self.title.setText(b.title)
        self.title.setStyleSheet(f"color: {colour}; font-weight: 600;")
        self.text.setText(b.text)
        # the full explanation, one hover away (and in the log)
        self.setToolTip(b.detail)
        self.title.setToolTip(b.detail)
        self.text.setToolTip(b.detail)
        self.fix_btn.setText(b.fix_label)
        self.fix_btn.setVisible(bool(b.fix_label))
        self.log_btn.setVisible(bool(b.log))
        self.show()
        log.info("job outcome: %s: %s %s", b.title, b.text, b.detail)

    def clear(self) -> None:
        self.show_banner(None)

    def open_log(self) -> None:
        if self.banner is not None and self.banner.log:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.banner.log))
