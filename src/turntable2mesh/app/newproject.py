"""The Import screen's "New project from a photo folder" panel (slice S3): choose the photos,
see what they are and what the EXIF warns about, choose the project folder, then Prepare (the
CLI's `prepare` as a job: ingest, backdrop, aids, grouping, frame-0 previews; it stops for the
grouping and the anchor clicks). Logic without Qt lives in app/importer.py."""

from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app import importer as I
from turntable2mesh.app.lengths import SIZE_HINT, SIZE_TIP, LengthInput
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)


# no project folder typed and none to suggest (stage 6): "Choose where projects go…" asks once
NO_PROJECTS_FOLDER = "Choose projects folder. Asked once."
NO_PROJECTS_FOLDER_TIP = ("Choose where new projects go (the button below): asked once, then "
                          "remembered. Or type a project folder above.")  # fmt: skip


class NewProjectPanel(QFrame):
    """Shown on the Import screen once a photo folder is chosen."""

    prepare_requested = Signal(Path, list)  # project root, CLI command
    closed = Signal()  # hidden (Close, or the project was prepared)

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.colours = colours
        self.scan: I.FolderScan | None = None
        self.plan: I.Plan | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        head = QLabel("New project")
        head.setObjectName("subtitle")
        lay.addWidget(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.folder = QLabel("")
        self.folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.change_btn = QPushButton("Change…")
        self.change_btn.clicked.connect(self.choose_folder)
        self.root = QLineEdit()
        self.root.setPlaceholderText("project folder")
        self.root.editingFinished.connect(self.replan)
        self.root.textEdited.connect(self._root_typed)  # typing only, not setText
        self.root_edited = False  # the owner chose the project folder: keep it
        self.browse_btn = QPushButton("Browse…")
        self.browse_btn.clicked.connect(self.choose_root)
        # asked once (stage 6): where every new project goes, remembered by the app
        self.where_btn = QPushButton("Projects folder…")
        self.where_btn.setToolTip(tip(
            "Projects folder", "Where new projects go. Asked once, then remembered (each project "
            "gets its own folder inside it)."))  # fmt: skip
        self.where_btn.clicked.connect(self.choose_projects_folder)
        self.where_btn.hide()
        self.diameter = LengthInput(["Diameter"], ["e.g. 19"])
        self.diameter.setToolTip(tip("Turntable diameter", "Optional scale reference; can be set "
                                     "later in Setup"))  # fmt: skip
        self.diameter.changed.connect(self.refresh)
        self.dims = LengthInput(["Length", "Width", "Height"], ordered=True)
        self.dims.setToolTip(tip("Object size", "Optional size check: the outer size of the "
                                 "smallest box the object fits in"))  # fmt: skip
        self.dims.changed.connect(self.refresh)
        dims_box = QWidget()
        dims_box.setObjectName("sizes")
        dl = QVBoxLayout(dims_box)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(2)
        dl.addWidget(self.dims)
        hint = QLabel(SIZE_HINT)
        hint.setToolTip(tip("Object size", SIZE_TIP))
        hint.setObjectName("dim")
        dl.addWidget(hint)
        self.copy = QCheckBox("Copy originals")
        rows = [("Photos", self.folder, self.change_btn), ("Project folder", self.root,
                self.browse_btn), ("Turntable diameter", self.diameter, None),
                ("Object size", dims_box, None)]  # fmt: skip
        for r, (name, w, btn) in enumerate(rows):
            lab = QLabel(name)
            lab.setObjectName("dim")
            grid.addWidget(lab, r, 0)
            grid.addWidget(w, r, 1)
            if btn is not None:
                grid.addWidget(btn, r, 2)
        grid.addWidget(self.copy, len(rows), 1, 1, 2)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.summary)
        self.warnings = QLabel("")
        self.warnings.setObjectName("problem")
        self.warnings.setWordWrap(True)
        self.warnings.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.warnings)
        self.notes = QLabel("")
        self.notes.setObjectName("dim")
        self.notes.setWordWrap(True)
        lay.addWidget(self.notes)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        btns = QHBoxLayout()
        self.prepare_btn = QPushButton("Prepare")
        self.prepare_btn.setObjectName("primary")
        self.prepare_btn.setToolTip(tip(
            "Prepare", "Read the photos and group the rings (ingest, backdrop, aids, grouping, "
            "frame-0 previews); stops for the grouping and the anchor points"))  # fmt: skip
        self.prepare_btn.clicked.connect(self.prepare)
        self.cancel_btn = QPushButton("Close")
        self.cancel_btn.clicked.connect(self.hide)
        btns.addWidget(self.prepare_btn)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.where_btn)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.busy = False  # a job is running: Prepare waits
        self.pending_dims: list[str] = []  # written with `set` once Prepare has made the project
        self.hide()

    def _root_typed(self, _text: str) -> None:
        self.root_edited = True

    # --- choosing -----------------------------------------------------------------------------

    def choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Photo folder (read only)")
        if d:
            self.load(Path(d))

    def choose_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Project folder")
        if d:
            self.root.setText(d)
            self.root_edited = True
            self.replan()

    def _no_projects_folder(self) -> bool:
        """No project folder typed and none to suggest (importer.plan's "no projects_root")."""
        return bool(self.plan is not None and self.plan.root is None
                    and self.plan.error == I.NO_ROOT)  # fmt: skip

    def choose_projects_folder(self, folder: Path | None = None) -> None:
        """Ask where new projects go (once: remembered in the app's settings) and suggest the
        project folder inside it."""
        from turntable2mesh.app import firstrun as F

        if folder is None:
            d = QFileDialog.getExistingDirectory(self, "Where do projects go?")
            if not d:
                return
            folder = Path(d)
        F.remember_projects_folder(folder)
        log.info("new projects go in %s (remembered)", folder)
        if not self.root_edited:
            self.root.setText("")
        self.replan()

    def _plan(self, folder: Path, root: Path | None) -> I.Plan:
        from turntable2mesh.app import firstrun as F

        return I.plan(folder, root, F.config_with_projects_folder())

    def load(self, folder: Path, root: Path | None = None) -> I.FolderScan:
        """Scan `folder` (EXIF of a sample) and suggest the project folder."""
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.scan = I.scan(folder)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.folder.setText(str(self.scan.folder))
        typed = self.root.text().strip() if self.root_edited else ""
        if root is not None:  # given by the caller: treated like a typed one
            typed, self.root_edited = str(root), True
        # the suggestion follows the photo folder unless the owner chose the project folder
        self.plan = self._plan(self.scan.folder, Path(typed) if typed else None)
        self.root.setText(str(self.plan.root) if self.plan.root else "")
        self._set_copy()
        self._show_scan()
        self.refresh()
        self.show()
        log.info("photo folder %s: %d photos, %d warning(s)", self.scan.folder, self.scan.files,
                 len(self.scan.warnings))  # fmt: skip
        return self.scan

    def replan(self) -> None:
        if self.scan is None:
            return
        text = self.root.text().strip()
        self.plan = self._plan(self.scan.folder, Path(text) if text else None)
        if not text and self.plan.root is not None:  # the remembered projects folder's suggestion
            self.root.setText(str(self.plan.root))
        self._set_copy()
        self.refresh()

    def _set_copy(self) -> None:
        """Ticked only for removable media; an existing project shows what it recorded (and
        can't change it here)."""
        p = self.plan
        if p is not None and p.recorded_copy is not None:
            self.copy.setChecked(p.recorded_copy)
            self.copy.setEnabled(False)
            self.copy.setToolTip(tip("Copy originals", "Set when the project was made "
                                     "(into 00_source/)"))  # fmt: skip
        else:
            self.copy.setChecked(bool(p and p.removable))
            self.copy.setEnabled(True)
            self.copy.setToolTip(tip("Copy originals", "Into the project (00_source/). Ticked for "
                                     "removable media"))  # fmt: skip

    # --- showing ------------------------------------------------------------------------------

    def _show_scan(self) -> None:
        s = self.scan
        if s is None or not s.ok:
            self.summary.setText("")
            self.warnings.setText(html.escape(s.error) if s else "")
            self.notes.setText("")
            return
        kinds = ", ".join(f"{n} {k}" for k, n in sorted(s.kinds.items()))
        parts = [f"<b>{s.files} photos</b> ({kinds})"]
        self.summary.setToolTip(f"EXIF of {s.sampled} frames spread over the folder"
                                if s.sampled else "")  # fmt: skip
        if s.sampled:

            def top(d: dict) -> str:
                return ", ".join(html.escape(k) for k, _ in sorted(d.items(), key=lambda x: -x[1]))

            parts.append(f"{top(s.cameras)} · {top(s.lenses)} · {top(s.focals)}")
        self.summary.setText("<br>".join(parts))
        if s.warnings:
            items = "".join(f"<li>{html.escape(w)}</li>" for w in s.warnings)
            self.warnings.setText(f"EXIF warnings:<ul style='margin:2px 0 0 -20px'>{items}</ul>")
        else:
            self.warnings.setText("")
        self.notes.setText("\n".join(s.notes))

    def refresh(self) -> None:
        msg, colour, ok = "", "text_dim", False
        bad_d = self.diameter.values()[1] or self.dims.values()[1]
        if self.scan is None or not self.scan.ok:
            msg, colour = "Choose a photo folder.", "warn"
        elif self._no_projects_folder():
            msg, colour = NO_PROJECTS_FOLDER, "warn"
        elif self.plan is None or self.plan.error:
            msg, colour = (self.plan.error if self.plan else I.NO_ROOT), "error"
        elif bad_d:
            msg, colour = bad_d, "error"
        else:
            ok = True
            if self.plan.existing:
                msg = "Project exists. Prepare continues."
            else:
                msg = f"Prepare makes {self.plan.root.name}."
            if self.plan.removable:
                msg += " Removable media. Copy suggested."
        self.message.setText(msg)
        self.message.setToolTip(
            NO_PROJECTS_FOLDER_TIP if msg == NO_PROJECTS_FOLDER
            else f"Prepare creates {self.plan.root} and reads the photos (never changes them)."
            if ok and self.plan is not None and not self.plan.existing else "")  # fmt: skip
        self.message.setStyleSheet(f"color: {self.colours[colour]};")
        self.where_btn.setVisible(self._no_projects_folder())
        self.prepare_btn.setEnabled(ok and not self.busy)

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.refresh()

    def command(self) -> list[str] | None:
        if not self.prepare_btn.isEnabled() or self.plan is None:
            return None
        dia = self.diameter.values()[0]
        return I.prepare_command(self.plan, self.copy.isChecked(), dia[0] if dia else "")

    def prepare(self) -> None:
        cmd = self.command()
        if cmd is not None and self.plan is not None and self.plan.root is not None:
            self.pending_dims = self.dims.values()[0]
            self.prepare_requested.emit(self.plan.root, cmd)

    def hideEvent(self, e) -> None:  # noqa: N802 - Qt API
        super().hideEvent(e)
        self.closed.emit()
