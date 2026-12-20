"""Length fields with a unit dropdown (owner, 2026-11-20): the turntable diameter (one number)
and the object's length, width and height (three numbers, one shared unit, any subset). Values
are stored as written with their unit ("19 cm", "7.5 in") through `turntable2mesh set`."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QWidget

from turntable2mesh.app import importer as I
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)

# Object size (owner, 2026-11-20): with one value the scale check can only compare it with the
# box's longest axis, so one value is the Length; two are read as the two longest sides.
SIZE_HINT = "Length = longest side."
SIZE_TIP = "Length is the longest side. One value? Use Length. Measure between clear end points."


class LengthInput(QWidget):
    """Number field(s) plus one unit dropdown (in, cm, mm, m; cm by default)."""

    changed = Signal()

    def __init__(self, names: list[str], placeholders: list[str] | None = None,
                 ordered: bool = False) -> None:  # fmt: skip
        """ordered: the fields after the first stay disabled (and don't count) until the first
        has a value (object size: Length first)."""
        super().__init__()
        self.ordered = ordered
        self.setObjectName("lengths")
        self.names = names
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.fields: list[QLineEdit] = []
        for i, name in enumerate(names):
            if len(names) > 1:
                lab = QLabel(name)
                lab.setObjectName("dim")
                lay.addWidget(lab)
            f = QLineEdit()
            f.setObjectName(f"length_{name.lower()}")
            f.setMaximumWidth(110)
            f.setPlaceholderText((placeholders or [""] * len(names))[i] or "optional")
            f.textChanged.connect(self.changed)
            lay.addWidget(f)
            self.fields.append(f)
        self.unit = QComboBox()
        self.unit.addItems(list(I.UNITS))
        self.unit.setCurrentText(I.DEFAULT_UNIT)
        self.unit.currentTextChanged.connect(self.changed)
        lay.addWidget(self.unit)
        lay.addStretch(1)
        if ordered:
            self.fields[0].textChanged.connect(self._gate)
            self._gate()

    def _gate(self, *_: object) -> None:
        on = bool(self.fields[0].text().strip())
        for f in self.fields[1:]:
            f.setEnabled(on)
            f.setToolTip("" if on else tip(f"Fill {self.names[0]} first", "It is the longest side"))

    def values(self) -> tuple[list[str], str]:
        """(the filled lengths with the unit, in field order; the first problem or "")."""
        out, why = [], ""
        for name, f in zip(self.names, self.fields, strict=True):
            if not f.isEnabled():
                continue
            text, err = I.length_text(f.text(), self.unit.currentText(), name.lower())
            if err and not why:
                why = err
            if text:
                out.append(text)
        return out, why

    def set_values(self, texts: list[str]) -> None:
        """Fill from stored lengths (the unit of the first one is used for the dropdown;
        lengths in another unit are converted to it)."""
        from turntable2mesh.core.units import MM_PER, parse_length

        texts = [t for t in texts if t][: len(self.fields)]
        unit = I.split_length(texts[0])[1] if texts else I.DEFAULT_UNIT
        self.unit.setCurrentText(unit if unit in I.UNITS else I.DEFAULT_UNIT)
        for f, t in zip(self.fields, texts + [""] * len(self.fields), strict=False):
            if not t:
                f.setText("")
                continue
            num, u = I.split_length(t)
            if u != self.unit.currentText() and num:
                mm = parse_length(t)
                num = f"{mm / MM_PER[self.unit.currentText()]:g}"
            f.setText(num)


def cli_set(root: Path, key: str, values: list[str] | None) -> tuple[bool, str]:
    """`turntable2mesh set <root> <key> <values…>` (None: --unset), as a short subprocess:
    the app changes project settings only through the CLI. (ok, message)."""
    import turntable2mesh

    parent = str(Path(turntable2mesh.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": parent + os.pathsep + os.environ.get("PYTHONPATH", "")}
    env.pop("TURNTABLE2MESH_EVENTS", None)
    argv = [sys.executable, "-m", "turntable2mesh.cli", "set", str(root), key]
    argv += ["--unset"] if values is None else list(values)
    r = subprocess.run([*argv, "--json"], capture_output=True, text=True, env=env, timeout=120)
    if r.returncode != 0:
        msg = (r.stderr.strip().splitlines() or ["Not saved. See log."])[-1]
        log.warning("set %s: %s", key, msg)
        return False, msg
    try:
        written = json.loads(r.stdout)
    except ValueError:
        written = {}
    log.info("set %s = %s", key, written.get(key))
    return True, f"{key} = {written.get(key)!r}" if values is not None else f"{key} removed"
