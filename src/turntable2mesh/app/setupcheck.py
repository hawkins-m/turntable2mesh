"""Check setup (ui-batch-1, stage 6): the Import screen's banner when something this tool needs is
missing, and the Check setup window: every check of `turntable2mesh doctor` in plain words, with
how to get what's missing, Fetch models, and the install guide. Logic without Qt lives in
app/firstrun.py; the checks run in a child process (app/doctor_probe.py)."""

from __future__ import annotations

import html
import logging
import sys
from typing import Any

from PySide6.QtCore import QProcess, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app import firstrun as F
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)

CHECKING = "Checking… (about a minute)"
GLYPH = {F.OK: "\N{CHECK MARK}", F.WARN: "\N{WARNING SIGN}", F.MISSING: "\N{BALLOT X}"}
COLOUR = {F.OK: "ok", F.WARN: "warn", F.MISSING: "error"}


class SetupBanner(QFrame):
    """One line on the Import screen while something required is missing, with Check setup."""

    check_requested = Signal()

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.colours = colours
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.text.setStyleSheet(f"color: {colours['warn']};")
        self.button = QPushButton("Check setup")  # not primary: one per screen (owner)
        self.button.clicked.connect(self.check_requested.emit)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.button)
        self.missing: list[F.Item] = []
        self.hide()

    def refresh(self, cfg: dict | None = None) -> list[F.Item]:
        try:
            self.missing = F.quick_missing(cfg)
        except Exception as e:  # noqa: BLE001 - a banner never breaks the window
            log.debug("quick setup check: %s", e)
            self.missing = []
        self.text.setText(F.banner_text(self.missing) if self.missing else "")
        self.setToolTip(F.banner_tip(self.missing) if self.missing else "")
        self.setVisible(bool(self.missing))
        return self.missing


class ItemRow(QWidget):
    def __init__(self, item: F.Item, colours: dict[str, Any]) -> None:
        super().__init__()
        self.item = item
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        mark = QLabel(GLYPH[item.state])
        mark.setFixedWidth(20)
        mark.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        mark.setStyleSheet(f"color: {colours[COLOUR[item.state]]}; font-weight: 600;")
        lay.addWidget(mark)
        col = QVBoxLayout()
        col.setSpacing(1)
        what = f" <span style='color:{colours['text_dim']}'>{html.escape(item.what_for)}</span>"
        self.title = QLabel(f"<b>{html.escape(item.name)}</b>" + (what if item.what_for else ""))
        self.title.setTextFormat(Qt.TextFormat.RichText)
        col.addWidget(self.title)
        if item.detail:
            d = QLabel(item.detail)
            d.setObjectName("dim")
            d.setWordWrap(True)
            d.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            col.addWidget(d)
        self.how = QLabel(item.how)
        self.how.setWordWrap(True)
        self.how.setStyleSheet(f"color: {colours[COLOUR[item.state]]};")
        self.how.setVisible(bool(item.how))
        self.how.setToolTip(item.more)
        col.addWidget(self.how)
        lay.addLayout(col, 1)


class SetupCheckDialog(QDialog):
    """Every check in plain words. Opens with the quick check, then runs the full one."""

    # what runs for the full check and for Fetch models (tests put fakes here)
    PROBE_CMD = [sys.executable, "-m", "turntable2mesh.app.doctor_probe"]
    FETCH_CMD = [sys.executable, "-m", "turntable2mesh.cli", "models", "fetch"]

    def __init__(self, colours: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Check setup")
        self.resize(820, 620)
        self.colours = colours
        self.probe_cmd = list(self.PROBE_CMD)
        self.fetch_cmd = list(self.FETCH_CMD)
        lay = QVBoxLayout(self)
        intro = QLabel("What's missing, how to fix")
        intro.setToolTip("What this tool needs on this computer, and how to get anything that is "
                         "missing.")  # fmt: skip
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.status = QLabel("")
        self.status.setObjectName("dim")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        lay.addWidget(self.scroll, 1)
        self.output = QPlainTextEdit()
        self.output.setObjectName("log")
        self.output.setReadOnly(True)
        self.output.setMaximumHeight(130)
        self.output.hide()
        lay.addWidget(self.output)
        row = QHBoxLayout()
        self.again_btn = QPushButton("Check again")
        self.again_btn.clicked.connect(self.start_full)
        self.fetch_btn = QPushButton("Fetch models")
        self.fetch_btn.setObjectName("primary")
        self.fetch_btn.setToolTip(tip("Fetch models", "Download the masking models and check "
                                      "them (about 1.3 GB)"))  # fmt: skip
        self.fetch_btn.clicked.connect(self.fetch_models)
        self.fetch_btn.hide()
        self.guide_btn = QPushButton("Install guide")
        self.guide_btn.setToolTip(tip("Install guide", "Open the install guide"))
        self.guide_btn.clicked.connect(self.open_guide)
        self.guide_btn.setEnabled(F.install_guide() is not None)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (self.again_btn, self.fetch_btn, self.guide_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        self.items: list[F.Item] = []
        self.rows: list[ItemRow] = []
        self.proc: QProcess | None = None
        self.mode = ""  # "check" / "fetch" while a child process runs
        self.full_done = False

    # --- showing -------------------------------------------------------------------------------

    def show_items(self, items: list[F.Item], full: bool) -> None:
        self.items = items
        body = QWidget()
        v = QVBoxLayout(body)
        v.setContentsMargins(4, 4, 4, 4)
        self.rows = [ItemRow(i, self.colours) for i in items]
        for r in self.rows:
            v.addWidget(r)
        if not items:
            v.addWidget(QLabel("Nothing missing."))
        v.addStretch(1)
        self.scroll.setWidget(body)
        self.fetch_btn.setVisible(any(i.action == F.FETCH for i in items))
        missing = [i for i in items if i.state == F.MISSING]
        self.status.setToolTip("")
        if not full:
            self.status.setText(CHECKING)
        elif missing:
            self.status.setText(f"{len(missing)} missing (✗). Install, then check again.")
        else:
            warns = sum(1 for i in items if i.state == F.WARN)
            self.status.setText("All installed." + (
                f" {warns} note{'s' if warns != 1 else ''} (⚠), nothing stops."
                if warns else ""))  # fmt: skip

    def show_result(self, result: dict) -> None:
        """The full check's result ({"checks": [...]} or {"error": ...})."""
        self.full_done = True
        if "error" in result:
            log.warning("the setup check didn't finish: %s", result["error"])
            self.status.setText("Check failed. See log.")
            self.status.setToolTip(str(result["error"]))
            return
        self.show_items(F.plain_checks(result.get("checks", [])), full=True)

    # --- running the full check and Fetch models -------------------------------------------------

    def open_check(self) -> None:
        """Show the quick result at once, then run the full check."""
        self.show_items(F.quick_missing(), full=False)
        self.start_full()

    def _start(self, mode: str, cmd: list[str]) -> bool:
        from turntable2mesh.app.jobpanel import _package_first_on_path

        if self.proc is not None:
            return False
        _package_first_on_path()
        self.mode = mode
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self._out = ""
        self.again_btn.setEnabled(False)
        self.fetch_btn.setEnabled(False)
        self.proc.start(cmd[0], cmd[1:])
        return True

    def start_full(self) -> None:
        if self._start("check", self.probe_cmd):
            self.status.setText(CHECKING)
            self.status.setToolTip("")

    def fetch_models(self) -> None:
        if self._start("fetch", self.fetch_cmd):
            self.output.clear()
            self.output.show()
            self.status.setText("Downloading models (1.3 GB)…")
            self.status.setToolTip("")

    def _read(self) -> None:
        if self.proc is None:
            return
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        self._out += text
        if self.mode == "fetch":
            self.output.appendPlainText(text.rstrip("\n"))

    def _finished(self, code: int, _status=None) -> None:
        self._read()
        mode, out = self.mode, self._out
        self.proc.deleteLater()
        self.proc, self.mode = None, ""
        self.again_btn.setEnabled(True)
        self.fetch_btn.setEnabled(True)
        if mode == "check":
            from turntable2mesh.app.doctor_probe import parse

            self.show_result(parse(out))
        elif mode == "fetch":
            if code == 0:
                self.status.setText("Models ready. Checking again…")
            else:
                last = next((ln for ln in reversed(out.splitlines()) if ln.strip()), "")
                log.warning("the model download didn't finish: %s", last or "no message")
                self.status.setText("Download failed. See output below.")
                self.status.setToolTip(last or "no message")
                return
            self.start_full()

    def open_guide(self) -> None:
        p = F.install_guide()
        if p is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def done(self, r: int) -> None:  # noqa: D401 - Qt API
        if self.proc is not None:  # closing stops a check; a download is let finish elsewhere
            if self.mode == "check":
                self.proc.kill()
                self.proc.waitForFinished(2000)
        super().done(r)
