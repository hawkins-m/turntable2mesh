"""The Setup screen (slice S4): camera, lens and focal length from EXIF with
overrides, the turntable diameter and the object's length, width and height. Everything is
written through `turntable2mesh set` (the app's only interface to project settings). Only a
focal-length override changes the solve; the screen says so, and Process warns before it runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app.lengths import SIZE_HINT, SIZE_TIP, LengthInput, cli_set
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)
CAMERA = ("camera.model", "camera.lens", "camera.focal_mm")


def focal_text(text: str) -> tuple[str | None, str]:
    """("70", "") from the focal field; (None, "") when empty; (None, why) when not 0-2000 mm."""
    t = text.strip().replace(",", ".")
    if not t:
        return None, ""
    try:
        v = float(t)
    except ValueError:
        return None, "Focal length: not a number"
    if not 0 < v <= 2000:
        return None, "Focal length: over 0, max 2000 mm"
    return f"{v:g}", ""


def _mm(texts: list[str]) -> list[float]:
    """Lengths compared by value: "11.2 cm" shown as "112 mm" is not a change."""
    from turntable2mesh.core.units import parse_length

    out = []
    for t in texts:
        try:
            out.append(round(parse_length(t), 3))
        except ValueError:
            out.append(float("nan"))
    return out


class SetupScreen(QWidget):
    saved = Signal()  # settings were written: overview and Process refresh

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.colours = colours
        self.root: Path | None = None
        self.stored: dict[str, list[str]] = {"turntable.diameter": [], "object.dimensions": [],
                                             **{k: [] for k in CAMERA}}  # fmt: skip
        self.exif: dict[str, Any] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 12)
        title = QLabel("Setup")
        title.setObjectName("title")
        lay.addWidget(title)
        from turntable2mesh.app.steps import LINES
        from turntable2mesh.app.widgets import step_line

        lay.addWidget(step_line(LINES["Setup"]))
        cam_head = QLabel("Camera")
        cam_head.setObjectName("subtitle")
        lay.addSpacing(10)
        lay.addWidget(cam_head)
        self.exif_label = QLabel("")
        self.exif_label.setObjectName("dim")
        lay.addWidget(self.exif_label)
        cgrid = QGridLayout()
        cgrid.setHorizontalSpacing(10)
        self.model = QLineEdit()
        self.lens = QLineEdit()
        self.focal = QLineEdit()
        self.focal.setMaximumWidth(110)
        focal_row = QWidget()
        fl = QHBoxLayout(focal_row)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.addWidget(self.focal)
        fl.addWidget(QLabel("mm"))
        fl.addStretch(1)
        for r, (name, w) in enumerate((("Camera", self.model), ("Lens", self.lens),
                                       ("Focal length", focal_row))):  # fmt: skip
            lab = QLabel(name)
            lab.setObjectName("dim")
            cgrid.addWidget(lab, r, 0)
            cgrid.addWidget(w, r, 1)
        cgrid.setColumnStretch(1, 1)
        lay.addLayout(cgrid)
        cam_note = QLabel("Empty = EXIF. Focal length matters.")
        cam_note.setToolTip(tip("Camera", "Empty fields use the camera's own values (EXIF). Only "
                                "the focal length matters for the result: changing it means the "
                                "camera positions and everything after them are worked out again. "
                                "Camera model and lens are labels."))  # fmt: skip
        cam_note.setObjectName("dim")
        cam_note.setWordWrap(True)
        lay.addWidget(cam_note)
        for w in (self.model, self.lens, self.focal):
            w.textChanged.connect(self.refresh)
        size_head = QLabel("Sizes")
        size_head.setObjectName("subtitle")
        lay.addSpacing(10)
        lay.addWidget(size_head)
        intro = QLabel("Optional. Turntable sets the scale.")
        intro.setToolTip(tip("Sizes", "For the scale: the turntable diameter is the reference; "
                             "the object's size is a check on it. All optional."))  # fmt: skip
        intro.setObjectName("dim")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        self.diameter = LengthInput(["Diameter"], ["e.g. 19"])
        self.dims = LengthInput(["Length", "Width", "Height"], ordered=True)
        hint = QLabel(SIZE_HINT)
        hint.setToolTip(tip("Object size", SIZE_TIP))
        hint.setObjectName("dim")
        for r, (name, w) in enumerate((("Turntable diameter", self.diameter),
                                       ("Object size", self.dims), ("", hint))):  # fmt: skip
            lab = QLabel(name)
            lab.setObjectName("dim")
            grid.addWidget(lab, r, 0)
            grid.addWidget(w, r, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        row = QHBoxLayout()
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(self.save)
        row.addWidget(self.save_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        self.stale_note = QLabel("")
        self.stale_note.setObjectName("problem")
        self.stale_note.setWordWrap(True)
        lay.addWidget(self.stale_note)
        lay.addStretch(1)
        self.diameter.changed.connect(self.refresh)
        self.dims.changed.connect(self.refresh)
        self.refresh()

    def set_project(self, root: Path) -> None:
        """Fill the fields from project.toml (read only; writes go through `set`)."""
        from turntable2mesh.core import settings as S
        from turntable2mesh.core.project import Project

        self.root = root
        proj = Project.open(root)
        meta = proj.meta
        dia = meta.get("turntable", {}).get("diameter")
        dims = meta.get("object", {}).get("dimensions") or []
        dims = dims if isinstance(dims, list) else [dims]
        self.stored = {"turntable.diameter": [str(dia)] if dia else [],
                       "object.dimensions": [str(d) for d in dims]}  # fmt: skip
        cam = meta.get("camera", {})
        for k in CAMERA:
            v = cam.get(k.split(".", 1)[1])
            self.stored[k] = [] if v is None else [f"{v:g}" if isinstance(v, float) else str(v)]
        self.diameter.set_values(self.stored["turntable.diameter"])
        self.dims.set_values(self.stored["object.dimensions"])
        self.exif = dict(cam.get("exif") or {})
        has_frames = proj.frames_json.exists()
        if not self.exif and has_frames:
            try:
                self.exif = S.exif_originals(proj)
            except (OSError, ValueError) as e:
                log.debug("EXIF originals: %s", e)
        for w, k in ((self.model, "model"), (self.lens, "lens"), (self.focal, "focal_mm")):
            v = self.exif.get(k)
            w.setPlaceholderText(f"EXIF: {v:g}" if isinstance(v, float) else f"EXIF: {v}" if v
                                 else "Not in EXIF")  # fmt: skip
            w.setText(self.stored[f"camera.{k}"][0] if self.stored[f"camera.{k}"] else "")
            w.setEnabled(has_frames)
        if has_frames:
            bits = [str(self.exif.get("model") or "camera unknown"),
                    str(self.exif.get("lens") or "lens unknown"),
                    f"{self.exif['focal_mm']:g} mm" if self.exif.get("focal_mm")
                    else "focal length unknown"]  # fmt: skip
            self.exif_label.setText("EXIF: " + " · ".join(bits))
            self.exif_label.setToolTip("")
        else:
            self.exif_label.setText("No EXIF yet. Run Prepare.")
            self.exif_label.setToolTip(tip("No EXIF yet", "The camera fields open once Prepare "
                                           "has read the photos."))  # fmt: skip
        self.message.setText("")
        self.stale_note.setText("")
        self.refresh()

    def wanted(self) -> tuple[dict[str, list[str]], str]:
        dia, e1 = self.diameter.values()
        dims, e2 = self.dims.values()
        focal, e3 = focal_text(self.focal.text())
        want = {"turntable.diameter": dia, "object.dimensions": dims,
                "camera.model": [self.model.text().strip()] if self.model.text().strip() else [],
                "camera.lens": [self.lens.text().strip()] if self.lens.text().strip() else [],
                "camera.focal_mm": [focal] if focal else []}  # fmt: skip
        return want, e1 or e2 or e3

    def _same(self, key: str, a: list[str], b: list[str]) -> bool:
        if key in CAMERA:
            if key == "camera.focal_mm" and a and b:
                return float(a[0]) == float(b[0])
            return a == b
        return _mm(a) == _mm(b)

    def refresh(self) -> None:
        want, why = self.wanted()
        changed = self.root is not None and any(
            not self._same(k, want[k], self.stored[k]) for k in want
        )
        self.save_btn.setEnabled(changed and not why)
        if why:
            self.message.setText(why)
            self.message.setStyleSheet(f"color: {self.colours['error']};")
        elif self.message.styleSheet().endswith(f"{self.colours['error']};"):
            self.message.setText("")

    def save(self) -> list[str]:
        """Write each changed setting with `set` (an emptied one with --unset)."""
        want, why = self.wanted()
        if self.root is None or why:
            return []
        done, problems = [], []
        focal_changed = False
        for key, vals in want.items():
            if self._same(key, vals, self.stored[key]):
                continue
            ok, msg = cli_set(self.root, key, vals or None)
            (done if ok else problems).append(msg)
            focal_changed |= ok and key == "camera.focal_mm"
        self.set_project(self.root)
        if focal_changed:
            self.stale_note.setText("Focal length changed. Solve re-runs.")
            self.stale_note.setToolTip(tip("Focal length changed", "The solve and every stage "
                                           "after it are now stale; Process will re-run "
                                           "them."))  # fmt: skip
        text = "Not saved. See log." if problems else ("Saved." if done else "")
        self.message.setText(text)
        self.message.setToolTip("\n".join(problems or done))
        colour = "error" if problems else "ok"
        self.message.setStyleSheet(f"color: {self.colours[colour]};")
        if done:
            self.saved.emit()
        return done
