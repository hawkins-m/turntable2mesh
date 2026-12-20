"""The Process screen (targets and presets, docs/DESIGN.md §6): the outputs
as tick boxes, each with its settings; a preset picker that fills them in; every setting with the
layer it came from (default, preset, this project, changed here); the units skipped because only
the code changed, with ticks to run them anyway; and one large "Start processing" button that runs
exactly what is ticked: `run <project> --targets ... [--preset ...] [--set target.key=value ...]`.

When something blocks a run (no project, a job running, the rings not confirmed, anchor clicks
missing, a setting that isn't valid) the button is off and the line under it says what, with a
button to the screen that fixes it. The same checks as `run` (cli.py), so the app never starts a
run the CLI would refuse at once.

A small "Run one step" section keeps the single-step jobs (a stage on its own)."""

from __future__ import annotations

import logging
import typing
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app.panels import Section, keep_sizes, stack
from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)

NO_PRESET = "No preset"
LAYER_TEXT = {"default": "default", "preset": "preset", "project": "this project",
              "command line": "changed here"}  # fmt: skip


def words(key: str) -> str:
    """A setting's name in words: max_resolution -> Max resolution; px stays px."""
    s = key.replace("_", " ")
    return s[:1].upper() + s[1:]


# the window's ticks with no preset (owner, 2026-12-11): the finished asset with COLMAP
APP_DEFAULT_TARGETS = ("colmap", "finish")
# outputs that show a few settings in view and a few more under Advanced, by name; every other
# setting keeps its default (the terminal's `--set` reaches them all)
SHOWN = {"finish": (("watertight", "Watertight"), ("texture_level", "Texture level"))}
ADVANCED = {"finish": (("normal_map", "Normal map"), ("target_faces", "Face count"),
                       ("sharpness_weight", "Sharpening"), ("texture_frames", "Frames"),
                       ("ram_target_gib", "Memory target (GiB)"))}  # fmt: skip
AUTO = {"texture_level": -1, "ram_target_gib": 0.0}  # the value that reads "Auto"
SETTING_TIPS = {
    "watertight": "Closes every hole with a smooth patch",
    "texture_level": "Auto: the finest the memory allows; 0: full-size photos, 1: half size, …",
    "normal_map": "Bakes the detail of the full mesh into a normal map",
    "target_faces": "Faces in the light mesh",
    "sharpness_weight": "TextureMesh sharpens the colour map; off: sharpness weight 0",
    "texture_frames": "All frames, or only those in a list file: one name a line, # lines "
    "say how they were chosen (finish --frames)",
    "ram_target_gib": "Plans the texture run to stay under this; Auto: a share of the RAM",
}
# settings whose control goes back to "not set here" when it shows the value it started from,
# so an undone change adds no --set (the Sharpening tick, the Frames choice)
UNSET_WHEN_BACK = ("sharpness_weight", "texture_frames")
ALL_FRAMES, PICK_FILE = "All", "List file…"


def sharpening_on(value: Any) -> bool:
    """The Sharpening tick: on for TextureMesh's own weight (-1) or any weight above 0; off is
    weight 0 (finish --sharpness 0)."""
    return float(value) != 0


def pick_frames_file(parent: QWidget, start: str) -> str | None:
    """The frame list file chosen in a file dialog, or None (cancelled). Tests replace it."""
    from PySide6.QtWidgets import QFileDialog

    f, _ = QFileDialog.getOpenFileName(parent, "Frame list", start,
                                       "Frame lists (*.txt);;All files (*)")  # fmt: skip
    return f or None


def scene_names(root: Path) -> list[str] | None:
    """The image names of the mesh's scene (the frames finish textures from), or None before
    there is a mesh. Reads a large file: never on a click (ProcessScreen reads it in a thread)."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.stages import mesh as M

    proj = Project.open(root)
    ims = M.out_dir(proj, M.params_for(proj).mask_mode) / "colmap" / "sparse" / "images.txt"
    if not ims.is_file():
        return None
    out, header = [], True
    with open(ims) as fh:
        for ln in fh:
            if ln.startswith("#"):
                continue
            if header:  # an image line, then its points line (finish._scene_rows)
                parts = ln.split()
                if len(parts) >= 10:
                    out.append(parts[9])
                    header = False
            else:
                header = True
    return out


class FramesEditor(QWidget):
    """Frames: "All" (every frame of the mesh's scene) or a list file, with its count beside
    it ("140 of 583"). The list is read on choosing (a small text file); the scene's frames
    come from set_scene, read in the background."""

    changed = Signal()

    def __init__(self, start_dir: str = "") -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.combo = QComboBox()
        self.combo.setFixedWidth(140)  # the shortened name is sized to it
        self.combo.addItem(ALL_FRAMES, "")
        self.combo.addItem(PICK_FILE, None)
        self.combo.activated.connect(self._chosen)
        lay.addWidget(self.combo)
        self.count = QLabel("")
        self.count.setObjectName("dim")
        lay.addWidget(self.count)
        lay.addStretch(1)
        self.start_dir = start_dir
        self.scene: list[str] | None = None
        self._last = 0

    def value(self) -> str:
        return self.combo.currentData() or ""

    def short(self, name: str) -> str:
        """The file name as the box shows it: shortened in the middle to fit (the full path is
        its tooltip)."""
        from PySide6.QtCore import QRect
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

        opt = QStyleOptionComboBox()
        self.combo.initStyleOption(opt)
        opt.rect = QRect(0, 0, self.combo.maximumWidth(), self.combo.sizeHint().height())
        field = self.combo.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField,
            self.combo,
        )  # fmt: skip
        room = field.width() - 8  # the text's own margins
        return self.combo.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, room)

    def set_value(self, path: str) -> None:
        """Show `path` (a list file) or "" (All); no change signal."""
        self.combo.blockSignals(True)
        try:
            if not path:
                self.combo.setCurrentIndex(0)
            else:
                i = self.combo.findData(path)
                if i < 0:
                    while self.combo.count() > 2:  # one list file at a time
                        self.combo.removeItem(1)
                    self.combo.insertItem(1, self.short(Path(path).name), path)
                    self.combo.setItemData(1, path, Qt.ItemDataRole.ToolTipRole)
                    i = 1
                self.combo.setCurrentIndex(i)
            self._last = self.combo.currentIndex()
        finally:
            self.combo.blockSignals(False)
        self.show_count()

    def _chosen(self, i: int) -> None:
        if self.combo.itemData(i) is None:  # "List file…"
            f = pick_frames_file(self, self.start_dir)
            if not f:
                self.combo.setCurrentIndex(self._last)
                return
            self.set_value(str(Path(f).resolve()))
        else:
            self._last = i
            self.show_count()
        self.changed.emit()

    def set_scene(self, names: list[str] | None) -> None:
        self.scene = names
        self.show_count()

    def show_count(self) -> None:
        """'140 of 583' (the scene known), '140 frames' (no mesh yet), or what is wrong; the
        list's full path as the box's tooltip."""
        path = self.value()
        self.combo.setToolTip(path)
        problem, text, why = False, "", ""
        if not path:
            n = len(self.scene) if self.scene is not None else None
            text = f"{n} of {n}" if n is not None else ""
        else:
            from turntable2mesh.stages.finish import read_frames

            try:
                names, how = read_frames(Path(path))
            except (OSError, UnicodeDecodeError):
                names, how, problem, text = [], "", True, "List file unreadable"
            if not problem:
                why = how
                if not names:
                    problem, text = True, "No frames in list"
                elif self.scene is None:
                    text = f"{len(names)} frames"
                else:
                    have = set(self.scene) | {Path(s).stem for s in self.scene}
                    out = [n for n in names if n not in have]
                    if out:
                        problem, text = True, f"{len(out)} not in the mesh"
                        why = "Not among the mesh's frames: " + ", ".join(out[:10])
                    else:
                        text = f"{len(names)} of {len(self.scene)}"
        self.count.setText(text)
        self.count.setToolTip(why)
        want = "problem" if problem else "dim"
        if self.count.objectName() != want:
            self.count.setObjectName(want)
            self.count.style().unpolish(self.count)
            self.count.style().polish(self.count)


def blocker(root: Path | None, busy: bool) -> tuple[str, str | None, str | None] | None:
    """(what blocks a run, the screen that fixes it, the ring to open there) or None. The checks
    `run` makes before it starts (cli.py): the rings confirmed, every ring with anchor clicks."""
    if root is None:
        return ("No project open. Open one on Import.", "Import", None)
    if busy:
        return ("A job is running. Wait, or cancel it.", None, None)
    try:
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project
        from turntable2mesh.stages.group import load_grouping

        proj = Project.open(root)
        g = load_grouping(proj)
    except Exception as e:  # noqa: BLE001 - no grouping yet, or an unreadable one
        log.debug("process pre-check: %s", e)
        return ("Photos not grouped yet. Start on Import.", "Import", None)
    if not g.confirmed:
        return ("Rings not confirmed. Confirm them on Groups.", "Groups", None)
    missing = P.missing(proj, [r.id for r in g.rings])
    if missing:
        n = len(missing)
        return (f"{n} ring{'s' if n > 1 else ''} need anchors. Click them on Fix.", "Fix",
                missing[0])  # fmt: skip
    return None


def _editor(ann: Any, value: Any) -> tuple[QWidget, Any]:
    """An editor for one setting and a function that reads it back."""
    origin = typing.get_origin(ann)
    if ann is bool:
        w = QCheckBox()
        w.setChecked(bool(value))
        return w, w.isChecked
    if origin is typing.Literal:
        w = QComboBox()
        opts = [str(o) for o in typing.get_args(ann)]
        w.addItems(opts)
        w.setCurrentText(str(value))
        return w, w.currentText
    if ann is int:
        w = QSpinBox()
        w.setRange(-1, 2_000_000_000)
        w.setValue(int(value))
        return w, w.value
    if ann is float:
        w = QDoubleSpinBox()
        w.setDecimals(3)
        w.setRange(-1e9, 1e9)
        w.setValue(float(value))
        return w, w.value
    w = QLineEdit(str(value))
    return w, w.text


def project_values(root: Path) -> dict[str, str]:
    """The Project panel's values, read in a child process (app/panel_read.py). Blocks."""
    from turntable2mesh.app import panel_read

    return panel_read.read(root)


# The Outputs list's spacing (ui2-7 F; sheet ui2-7-fixes_outputs-spacing_SHEET):
# "A" as on main (a framed card per output), "B" rows parted by a line, "C" every other row
# shaded.
OUTPUT_SPACING = "B"
SPACINGS: dict[str, dict[str, Any]] = {
    "A": {"card": True, "line": False, "shade": False, "margins": (10, 6, 10, 6), "between": 6},
    "B": {"card": False, "line": True, "shade": False, "margins": (4, 6, 4, 7), "between": 0},
    "C": {"card": False, "line": False, "shade": True, "margins": (6, 7, 6, 7), "between": 0},
}


class TargetBox(QFrame):
    """One output: its tick box and, under a Settings toggle, every setting with its layer."""

    changed = Signal()

    def __init__(self, name: str) -> None:
        from turntable2mesh.core import targets as T

        super().__init__()
        self.name = name
        self.target = T.TARGETS[name]
        self.setObjectName("target")
        sp = SPACINGS[OUTPUT_SPACING]
        if sp["card"]:
            self.setFrameShape(QFrame.Shape.StyledPanel)
        if sp["line"]:  # a line under each output parts it from the next
            self.setStyleSheet("QFrame#target { border-bottom: 1px solid palette(mid); }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(*sp["margins"])
        lay.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(6)
        name_, _, folder = self.target.title.partition(" (")
        self.check = QCheckBox(name_)
        self.check.setEnabled(self.target.built)
        self.check.toggled.connect(self._toggled)
        self.check.setToolTip(tip(name_, f"Makes {folder.rstrip(')')}" if folder else ""))
        row.addWidget(self.check)
        where = QLabel(folder.rstrip(")") if folder else "")
        where.setObjectName("dim")
        row.addWidget(where)
        self.unverified: QLabel | None = None
        if not self.target.verified:
            note = QLabel("unverified")
            note.setObjectName("problem")
            note.setToolTip("Built to the tool's documentation; not tested with the tool")
            row.addWidget(note)
            self.unverified = note
        row.addStretch(1)
        lay.addLayout(row)
        self.model = T.settings_model(name) if self.target.built else None
        self.form = QWidget()
        self.grid = QGridLayout(self.form)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(2)
        self.adv_grid: QGridLayout | None = None
        if name in SHOWN:  # a few settings in view, a few more under Advanced
            self.form.setContentsMargins(18, 0, 0, 0)
            self.form.setEnabled(False)
            lay.addWidget(self.form)
            adv = QWidget()
            self.adv_grid = QGridLayout(adv)
            self.adv_grid.setContentsMargins(0, 0, 0, 0)
            self.adv_grid.setHorizontalSpacing(10)
            self.adv_grid.setVerticalSpacing(2)
            self.section = Section("Advanced", adv, open_=False, key=f"process.{name}.advanced")
        else:
            self.section = Section(f"{name_} settings", self.form, open_=False)
        self.section.setVisible(self.model is not None)
        self.section.setContentsMargins(18, 0, 0, 0)
        # the settings fold open from their header (the old "Settings" button)
        self.toggle = self.section.head
        self.toggle.setEnabled(False)
        lay.addWidget(self.section)
        self.editors: dict[str, tuple[QWidget, Any]] = {}
        self.layers: dict[str, QLabel] = {}
        self.shown: dict[str, Any] = {}  # the resolved value each editor shows
        self.edited: dict[str, Any] = {}  # values changed here (passed as --set)
        self.base: dict[str, tuple[Any, str]] = {}  # (value, layer) before any change here
        self.frames: FramesEditor | None = None
        self.start_dir: Path | None = None  # where the frame list dialog opens
        self._filling = False

    def _toggled(self, on: bool) -> None:
        self.toggle.setEnabled(on and self.model is not None)
        if self.name in SHOWN:
            self.form.setEnabled(on)
        elif not on:
            self.toggle.setChecked(False)
        self.changed.emit()

    def _fields(self) -> list[tuple[str, Any, str, QGridLayout]]:
        """(key, field, label, grid) for each setting shown."""
        fields = self.model.model_fields
        if self.name in SHOWN:
            return [(k, fields[k], lab, self.grid) for k, lab in SHOWN[self.name]] + [
                (k, fields[k], lab, self.adv_grid) for k, lab in ADVANCED[self.name]
            ]
        return [(k, f, words(k), self.grid) for k, f in fields.items()]

    def fill(self, settings: dict[str, dict[str, Any]]) -> None:
        """Show resolved settings ({key: {"value", "from"}}); edits made here are kept."""
        if self.model is None:
            return
        self._filling = True
        try:
            if not self.editors:  # two columns of (name, value, from), as dense as Blender's
                fields = self._fields()
                half = (len(fields) + 1) // 2 if self.name not in SHOWN else len(fields)
                for i, (key, f, label, grid) in enumerate(fields):
                    r, c = (i, 0) if i < half else (i - half, 3)
                    if self.name in SHOWN:  # one column; Advanced numbers its own rows
                        r = i if grid is self.grid else i - len(SHOWN[self.name])
                    val = settings.get(key, {}).get("value", f.default)
                    if key == "sharpness_weight":
                        w = QCheckBox()
                        w.setChecked(sharpening_on(val))
                        read = self._sharpness_reader(w)
                    elif key == "texture_frames":
                        w = FramesEditor(str(self.start_dir or ""))
                        w.set_value(str(val or ""))
                        self.frames = w
                        read = w.value
                    else:
                        w, read = _editor(f.annotation, val)
                    if self.name in SHOWN and not isinstance(w, FramesEditor):
                        w.setMaximumWidth(140)
                    if key in AUTO and isinstance(w, (QSpinBox, QDoubleSpinBox)):
                        w.setMinimum(AUTO[key])
                        w.setSpecialValueText("Auto")
                        if isinstance(w, QDoubleSpinBox):
                            w.setDecimals(1)
                            w.setMaximum(4096)
                        w.setValue(val)
                    default = "Auto" if key in AUTO and f.default == AUTO[key] else f.default
                    w.setToolTip(tip(label, SETTING_TIPS.get(key, f"Default {default}")))
                    self.editors[key] = (w, read)
                    self._connect(key, w)
                    name = QLabel(label)
                    name.setToolTip(w.toolTip())
                    grid.addWidget(name, r, c)
                    grid.addWidget(w, r, c + 1)
                    lab = QLabel("")
                    lab.setObjectName("dim")
                    lab.setToolTip("Where the value comes from")
                    self.layers[key] = lab
                    grid.addWidget(lab, r, c + 2)
                for g in (self.grid, self.adv_grid):
                    if g is not None:
                        g.setColumnStretch(1, 1)
                        g.setColumnStretch(4, 1)
            for key, (w, _read) in self.editors.items():
                s = settings.get(key)
                if s is None:
                    continue
                if key not in self.edited:
                    self._set(w, s["value"])
                    self.base[key] = (s["value"], s["from"])
                self.shown[key] = s["value"]
                self.layers[key].setText(LAYER_TEXT.get(s["from"], s["from"]))
        finally:
            self._filling = False

    def _sharpness_reader(self, w: QCheckBox):
        """The Sharpening tick's value: off is weight 0; on is the weight it started from, or
        TextureMesh's own (-1) when that was 0."""

        def read() -> Any:
            if not w.isChecked():
                return 0
            start = self.base.get("sharpness_weight", (-1, ""))[0]
            return start if sharpening_on(start) else -1

        return read

    def _connect(self, key: str, w: QWidget) -> None:
        sig = (w.changed if isinstance(w, FramesEditor) else w.toggled
               if isinstance(w, QCheckBox) else w.currentTextChanged
               if isinstance(w, QComboBox) else w.valueChanged
               if isinstance(w, (QSpinBox, QDoubleSpinBox)) else w.editingFinished)  # fmt: skip
        sig.connect(lambda *_: self._edit(key))

    def _edit(self, key: str) -> None:
        if self._filling:
            return
        v = self.editors[key][1]()
        start = self.base.get(key)
        if key in UNSET_WHEN_BACK and start is not None and v == start[0]:
            self.edited.pop(key, None)  # back where it started: nothing set here
            self.layers[key].setText(LAYER_TEXT.get(start[1], start[1]))
        else:
            self.edited[key] = v
            self.layers[key].setText(LAYER_TEXT["command line"])
        self.changed.emit()

    def frames_problem(self) -> str:
        """What is wrong with the chosen frame list ('' when nothing is)."""
        f = self.frames
        if f is None or not f.value() or f.count.objectName() != "problem":
            return ""
        return f.count.text()

    @staticmethod
    def _set(w: QWidget, v: Any) -> None:
        if isinstance(w, FramesEditor):
            w.set_value(str(v or ""))
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, QComboBox):
            w.setCurrentText(str(v))
        elif isinstance(w, QSpinBox):
            w.setValue(int(v))
        elif isinstance(w, QDoubleSpinBox):
            w.setValue(float(v))
        else:
            w.setText(str(v))

    def reset_edits(self) -> None:
        self.edited.clear()


class ProcessScreen(QWidget):
    """Start processing: the ticked outputs with their settings, as one `run` job."""

    go_to = Signal(str)  # a screen name (steps.NAMES)
    fix_anchors = Signal(str, int)  # ring, frame: the Fix page on the ring's first frame
    show_results = Signal()  # the Results window (app/results.py, a draft)
    ticks_changed = Signal()  # the ticked outputs (or their settings) changed
    _panel_read = Signal(object)  # (root, values): the Project panel's background read ended
    _scene_read = Signal(object)  # (root, names or None): the mesh's frames, read in a thread

    # the single steps (Run one step), in pipeline order (core/pipeline.py STEPS)
    COMMANDS = [("ingest", ["ingest"]), ("backdrop", ["backdrop"]), ("aids", ["aids"]),
                ("group", ["group"]), ("previews", ["previews"]), ("cull", ["cull"]),
                ("masks", ["mask"]), ("solve", ["solve"]), ("validate", ["validate"]),
                ("audit", ["audit"]), ("autofix", ["autofix"]), ("flags", ["flags"]),
                ("COLMAP export", ["export"]), ("fullres export", ["fullres"]),
                ("PhotoCatch export", ["export", "--target", "photocatch"]),
                ("RealityScan export", ["export", "--target", "realityscan"]),
                ("splat", ["splat"]), ("mesh", ["mesh"])]  # fmt: skip
    STEP_KEYS = {"COLMAP export": "export_colmap", "fullres export": "fullres",
                 "PhotoCatch export": "photocatch", "RealityScan export": "realityscan",
                 "masks": "mask"}  # fmt: skip

    def __init__(self, runner) -> None:
        from turntable2mesh.core import targets as T

        super().__init__()
        self.runner = runner
        self.root: Path | None = None
        self.scene: list[str] | None = None  # the mesh's frames (reload_scene)
        self.resolved = None
        self.block: tuple[str, str | None, str | None] | None = None
        self._panel_reading = self._panel_again = False
        self._panel_read.connect(self._panel_done)
        self._scene_read.connect(self._scene_done)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        # the header (as the study's mock-up): preset, GPU, then Results and Start at the end
        header = QFrame()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(8, 3, 8, 3)
        hl.setSpacing(6)
        title = QLabel("Process")
        title.setObjectName("regiontitle")
        hl.addWidget(title)
        hl.addSpacing(6)
        hl.addWidget(QLabel("Preset"))
        self.preset = QComboBox()
        self.preset.setToolTip(tip("Preset", "Your own outputs and settings, from presets/ in "
                                   "your settings folder"))  # fmt: skip
        self.preset.currentIndexChanged.connect(self._preset_chosen)
        hl.addWidget(self.preset)
        hl.addSpacing(6)
        hl.addWidget(QLabel("GPU"))
        self.gpu = QComboBox()
        self.gpu.addItems(["GPU 0", "GPU 1"])  # default GPU 0 (project rule: GPU 1 has limits)
        self.gpu.setToolTip(tip("GPU", "For masks and splats; GPU 0 is the default"))
        hl.addWidget(self.gpu)
        hl.addStretch(1)
        self.results_btn = QPushButton("Results")
        self.results_btn.setToolTip(tip("Results", "What this project has made, with its "
                                        "folders", "Ctrl R"))  # fmt: skip
        self.results_btn.clicked.connect(self.show_results.emit)
        hl.addWidget(self.results_btn)
        # two steps (stage 4, owner 2026-12-11): Check, then Make outputs; the next one is primary
        self.check_btn = QPushButton("Check")
        self.check_btn.setToolTip(tip("Check", "Masks, solve, autofix and the flag list. Nothing "
                                      "flagged: Make outputs starts by itself; else Fix opens "
                                      "on the first flagged frame"))  # fmt: skip
        self.check_btn.clicked.connect(self.start_check)
        hl.addWidget(self.check_btn)
        self.start_btn = QPushButton("Make outputs")
        self.start_btn.setObjectName("primary")
        self.start_btn.setToolTip(tip("Make outputs", "Makes the ticked outputs, as one job",
                                      "Ctrl Enter"))  # fmt: skip
        self.start_btn.clicked.connect(self.start)
        hl.addWidget(self.start_btn)
        self.phase = None  # app/checkflow.Phase, read from the files when they may have changed
        self._auto_make = False  # a check started here: Make outputs follows when it's clean
        outer.addWidget(header)
        from turntable2mesh.app.steps import LINES
        from turntable2mesh.app.widgets import step_line

        line = step_line(LINES["Process"])
        line.setContentsMargins(8, 4, 8, 0)
        outer.addWidget(line)
        # the inline problem: what is wrong, then the button that fixes it
        self.why_row = QFrame()
        self.why_row.setObjectName("problemrow")
        wrow = QHBoxLayout(self.why_row)
        wrow.setContentsMargins(8, 2, 8, 2)
        self.why = QLabel("")
        self.why.setObjectName("problem")
        wrow.addWidget(self.why, 1)
        self.fix_btn = QPushButton("")
        self.fix_btn.clicked.connect(self._go_fix)
        self.fix_btn.setVisible(False)
        wrow.addWidget(self.fix_btn)
        outer.addWidget(self.why_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setObjectName("props")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        self.preset_note = QLabel("")
        self.preset_note.setObjectName("dim")
        self.preset_note.setWordWrap(True)
        lay.addWidget(self.preset_note)
        outs = QWidget()
        ol = QVBoxLayout(outs)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(SPACINGS[OUTPUT_SPACING]["between"])
        self.boxes: dict[str, TargetBox] = {}
        # the window's defaults first (COLMAP, then the finished asset), the rest as listed
        order = list(APP_DEFAULT_TARGETS) + [n for n in T.TARGETS if n not in APP_DEFAULT_TARGETS]
        for name in order:
            if not T.TARGETS[name].built:
                continue  # features that aren't built don't appear (owner, 2026-11-21)
            b = TargetBox(name)
            if SPACINGS[OUTPUT_SPACING]["shade"] and len(self.boxes) % 2:
                b.setStyleSheet("QFrame#target { background: rgba(128, 128, 128, 30); }")
            b.changed.connect(self._changed)
            self.boxes[name] = b
            ol.addWidget(b)
        self.outputs_section = Section("Outputs", outs, key="process.outputs")
        lay.addWidget(self.outputs_section)
        self.message = QLabel("")
        self.message.setObjectName("problem")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        self.camera_note = QLabel("")
        self.camera_note.setObjectName("problem")
        lay.addWidget(self.camera_note)
        self.fix_text = fix_text = QLabel("")
        fix_text.setObjectName("problem")
        fix_text.setWordWrap(True)
        self.fix_head = Section("Will re-run: fixes", fix_text, key="process.fixes")
        self.fix_head.head.setToolTip(tip("Will re-run: fixes", "Parts made by code that had "
                                          "a bug; Start makes them again"))  # fmt: skip
        lay.addWidget(self.fix_head)
        old = QWidget()
        oldl = QVBoxLayout(old)
        oldl.setContentsMargins(0, 0, 0, 0)
        skip_text = QLabel("Tick one to make it again")
        skip_text.setToolTip(
            "These parts were made by an older version of the program; their inputs and files "
            "haven't changed, so Start leaves them. A ticked part is made again, with every step "
            "after it (the time shown)."
        )
        self.skip_text = skip_text
        skip_text.setObjectName("dim")
        oldl.addWidget(skip_text)
        self.skipped = QListWidget()
        self.skipped.setObjectName("skipped")
        self.skipped.setMinimumHeight(70)
        oldl.addWidget(self.skipped)
        # the list takes the column's spare height (ui2-7: folded panels close up)
        self.skip_head = Section("Built with older code", old, key="process.older", fill=True)
        lay.addWidget(self.skip_head)
        self.step_box = QWidget()
        srow = QHBoxLayout(self.step_box)
        srow.setContentsMargins(0, 0, 0, 0)
        self.command = QComboBox()
        for name, _ in self.COMMANDS:
            self.command.addItem(name)
        self.command.setToolTip(tip("Step", "One step of processing, on its own"))
        self.step_btn = QPushButton("Run step")
        self.step_btn.setToolTip(tip("Run step", "Runs the chosen step as a job"))
        self.step_btn.clicked.connect(self.start_step)
        for w in (QLabel("Step"), self.command, self.step_btn):
            srow.addWidget(w)
        srow.addStretch(1)
        self.step_section = Section("Run one step", self.step_box, open_=False,
                                    key="process.onestep")  # fmt: skip
        self.step_toggle = self.step_section.head  # (kept for tests)
        lay.addWidget(self.step_section)
        # folded panels close up; the open ones take the room (ui2-7)
        stack(lay, [self.outputs_section, self.fix_head, self.skip_head, self.step_section])

        # the right side: the project at a glance, and what Start will make
        side = QWidget()
        side.setObjectName("props")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(2)
        pw = QWidget()
        self.project_grid = QGridLayout(pw)
        self.project_grid.setContentsMargins(0, 0, 0, 0)
        self.project_grid.setVerticalSpacing(2)
        self.project_vals: dict[str, QLabel] = {}
        for i, k in enumerate(("Photos", "Rings", "Masks", "Anchors")):
            self.project_grid.addWidget(QLabel(k), i, 0)
            v = QLabel("–")
            v.setObjectName("dim")
            self.project_vals[k] = v
            self.project_grid.addWidget(v, i, 1)
        side_secs = [Section("Project", pw, key="process.project")]
        sl.addWidget(side_secs[0])
        self.summary = QLabel("")
        self.summary.setObjectName("dim")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side_secs.append(Section("Will make", self.summary, key="process.willmake"))
        sl.addWidget(side_secs[1])
        stack(sl, side_secs)
        from PySide6.QtWidgets import QSplitter

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setObjectName("processsplit")
        split.addWidget(scroll)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setCollapsible(0, False)
        split.setSizes([900, 260])
        keep_sizes(split, "process.split")
        outer.addWidget(split, 1)
        runner.changed.connect(self.refresh)
        self.load_presets()
        self.refresh()

    def hints(self) -> list[tuple[str, str, str]]:
        """What the mouse and keys do here (the window's status bar)."""
        return [("L", "", "tick / fold"), ("", "Ctrl Enter", "next step"),
                ("", "Ctrl R", "results"), ("W", "", "scroll")]  # fmt: skip

    # --- project, presets, targets ---------------------------------------------------------

    def set_project(self, root: Path) -> None:
        self.root = root
        self.ran_sets: dict[str, dict[str, Any]] = {}  # the settings the last make here used
        self._run_sets: dict[str, dict[str, Any]] | None = None
        self.scene = None  # the new project's frames follow (reload_scene)
        self.load_skipped()
        self._preset_chosen()

    def load_presets(self) -> None:
        from turntable2mesh.core import targets as T

        cur = self.preset.currentText()
        self.preset.blockSignals(True)
        self.preset.clear()
        self.preset.addItem(NO_PRESET)
        for n in T.list_presets():
            self.preset.addItem(n)
        i = self.preset.findText(cur)
        self.preset.setCurrentIndex(max(i, 0))
        self.preset.blockSignals(False)
        self._preset_chosen()

    def preset_name(self) -> str | None:
        t = self.preset.currentText()
        return None if t in ("", NO_PRESET) else t

    def _load_preset(self):
        from turntable2mesh.core import targets as T

        name = self.preset_name()
        return T.load_preset(name) if name else None

    def _preset_chosen(self, *_a) -> None:
        """A preset (or none) fills in the ticks; edits made here are dropped."""
        from turntable2mesh.core import targets as T

        try:
            pr = self._load_preset()
        except T.TargetError as e:
            self.preset_note.setText(str(e))
            pr = None
        else:
            self.preset_note.setText(pr.description if pr and pr.description else "")
        chosen = list(pr.targets) if pr and pr.targets else list(APP_DEFAULT_TARGETS)
        for name, b in self.boxes.items():
            b.reset_edits()
            b.check.blockSignals(True)
            b.check.setChecked(name in chosen and b.target.built)
            b.check.blockSignals(False)
            b.toggle.setEnabled(b.check.isChecked() and b.model is not None)
            if name in SHOWN:
                b.form.setEnabled(b.check.isChecked())
        self._changed()

    def targets(self) -> list[str]:
        return [n for n, b in self.boxes.items() if b.check.isChecked()]

    def edits_pending(self) -> bool:
        """A ticked output's setting changed here since Make outputs last ran here, or the
        finished asset on disk was made with other settings than a run would use now (the step
        list then reads Process as next, not done)."""
        return self.sets() != getattr(self, "ran_sets", {}) or bool(self.made_differently())

    def made_differently(self) -> list[str]:
        """The ticked finished asset's settings it was not made with (core/outputs.py
        finish_differs): Frames back on All after an asset made from a list is one (release
        check 2026-12-15: the button read "Up to date")."""
        res = getattr(self, "resolved", None)
        if self.root is None or res is None or "finish" not in res.targets:
            return []
        from turntable2mesh.core.outputs import finish_differs

        mode = res.settings.get("mesh", {}).get("mask_mode", {}).get("value", "nearest")
        vals = {k: v["value"] for k, v in res.settings.get("finish", {}).items()}
        try:
            return finish_differs(self.root, str(mode), vals)
        except Exception:  # noqa: BLE001 - a readout never breaks the screen
            log.debug("finish settings on disk", exc_info=True)
            return []

    def job_ended(self, ok: bool) -> None:
        """A job ended: a Make outputs started here that ended cleanly made its settings."""
        run_sets, self._run_sets = getattr(self, "_run_sets", None), None
        if ok and run_sets is not None:
            self.ran_sets = run_sets

    def sets(self) -> dict[str, dict[str, Any]]:
        return {n: dict(b.edited) for n, b in self.boxes.items()
                if b.check.isChecked() and b.edited}  # fmt: skip

    def resolve(self):
        """The resolved targets and settings (core/targets.resolve), or raises TargetError."""
        from turntable2mesh.core import targets as T
        from turntable2mesh.core.project import Project

        params = Project.open(self.root).project_params() if self.root is not None else {}
        return T.resolve(params, self.targets(), self._load_preset(), self.sets())

    def _changed(self) -> None:
        from turntable2mesh.core import targets as T

        self.resolved, err = None, ""
        if not self.targets():
            err = "Nothing ticked. Tick an output."
        else:
            try:
                self.resolved = self.resolve()
            except T.TargetError as e:
                err = "A setting isn't valid. Hover here for why."
                self._settings_tip = str(e)
        if self.resolved is not None:
            for n, b in self.boxes.items():
                if n in self.resolved.settings:
                    b.start_dir = self.root
                    b.fill(self.resolved.settings[n])
                    if b.frames is not None and b.frames.scene is not self.scene:
                        b.frames.set_scene(self.scene)
        self._settings_error = err
        self.refresh()
        self.ticks_changed.emit()

    # --- the big button --------------------------------------------------------------------

    def command_line(self) -> list[str]:
        """The run job's command (before the project path and the global options)."""
        cmd = ["run", "--targets", ",".join(self.targets())]
        if self.preset_name():
            cmd += ["--preset", self.preset_name()]
        for t, kv in self.sets().items():
            for k, v in kv.items():
                text = ("true" if v else "false") if isinstance(v, bool) else str(v)
                cmd += ["--set", f"{t}.{k}={text}"]
        return cmd

    def refresh(self) -> None:
        busy = self.runner.busy()
        self.block = blocker(self.root, busy)
        err = getattr(self, "_settings_error", "")
        if self.block is None and err:
            self.block = (err, None, None)
        fin = self.boxes.get("finish")
        if self.block is None and fin is not None and fin.check.isChecked():
            bad = fin.frames_problem()
            if bad:
                self.block = (f"Frames: {bad}. Change the list.", None, None)
        from turntable2mesh.app import checkflow as CF

        ph = self.phase
        checked = ph is not None and ph.has_list
        if self.block is None and ph is not None and not checked:
            self.block = ("No flag list yet. Press Check.", None, None)
        current = self.block is None and self._up_to_date()
        self.start_btn.setEnabled(self.block is None and not current)
        self.start_btn.setText("Up to date" if current else "Make outputs")
        self.start_btn.setToolTip(tip("Up to date", "Everything ticked is made; nothing to run")
                                  if current else tip("Make outputs", "Makes the ticked outputs, "
                                                      "as one job", "Ctrl Enter"))  # fmt: skip
        check_block = blocker(self.root, busy)
        self.check_btn.setEnabled(check_block is None and self.root is not None)
        # the next step is the primary button
        primary = self.check_btn if not checked else self.start_btn
        for b in (self.check_btn, self.start_btn):
            want = "primary" if b is primary else ""
            if b.objectName() != want:
                b.setObjectName(want)
                b.style().unpolish(b)
                b.style().polish(b)
        if self.block is None and ph is not None and ph.next == CF.FIX:
            n = len(ph.unfixed)
            self.block_note = (f"{n} flagged frame{'s' if n != 1 else ''} to fix.", "Fix",
                               None)  # fmt: skip
        else:
            self.block_note = None
        self.step_btn.setEnabled(self.root is not None and not busy)
        shown = self.block or self.block_note
        if shown is None:
            self.why.setText("")
            self.fix_btn.setVisible(False)
        else:
            text, screen, ring = shown
            self.why.setText(text)
            self.why.setToolTip(getattr(self, "_settings_tip", "") if text == err else "")
            self.fix_btn.setVisible(screen is not None)
            if screen:
                self.fix_btn.setText(f"Open {screen}")
                self.fix_btn.setToolTip(f"Opens {screen}" + (f" on {ring}" if ring else ""))
        self.why_row.setVisible(shown is not None)
        self.summary.setText(self._summary_text())

    def _up_to_date(self) -> bool:
        """Nothing ticked would run (no preset or setting changed here, every unit current)."""
        from turntable2mesh.app.jobs import up_to_date

        if self.resolved is None or self.preset_name() or self.sets() or self.included():
            return False
        if self.made_differently():
            return False
        return up_to_date(getattr(self, "_states", None), list(self.resolved.targets))

    def _summary_text(self) -> str:
        """What Start makes, one output per line, then how many settings differ."""
        if self.resolved is None:
            return ""
        if self._up_to_date():
            return "All up to date"
        names = [self.boxes[t].target.title.split(" (")[0] for t in self.resolved.targets]
        changed = sum(1 for keys in self.resolved.settings.values() for v in keys.values()
                      if v["from"] != "default")  # fmt: skip
        plural = "s" if changed > 1 else ""
        return "\n".join(names + [f"{changed} setting{plural} changed" if changed
                                  else "Default settings"])  # fmt: skip

    def reload_project_panel(self) -> None:
        """Photos, rings, masks and anchors, read from the project's files by a child process
        that a background thread waits on; the panel shows them when the read ends. Never on a
        click: reading the masks' state takes seconds on a big project (ui2-7: it froze the
        window for 14 s per tick; in a thread of its own it still stalled clicks)."""
        import threading

        self._panel_again = self._panel_reading
        if self._panel_reading:
            return  # one read at a time; another follows this one
        root = self.root
        if root is None:
            self._show_project_vals(None, {})
            return
        self._panel_reading = True

        def work() -> None:
            vals: dict[str, str] = {}
            try:
                vals = project_values(root)
            finally:
                try:
                    self._panel_read.emit((root, vals))  # queued to the window's thread
                except RuntimeError:  # the screen was closed while reading
                    pass

        threading.Thread(target=work, name="process-project-panel", daemon=True).start()

    def reload_scene(self) -> None:
        """The mesh's frames for the Frames count ("140 of 583"), read by a background thread
        (images.txt runs to tens of MB); never on a click."""
        import threading

        root = self.root
        for b in self.boxes.values():
            b.start_dir = root
            if b.frames is not None:
                b.frames.start_dir = str(root or "")
        if root is None:
            self._scene_done((None, None))
            return

        def work() -> None:
            names = None
            try:
                names = scene_names(root)
            except Exception:  # noqa: BLE001 - a count is a hint
                log.debug("mesh frames", exc_info=True)
            try:
                self._scene_read.emit((root, names))
            except RuntimeError:  # the screen was closed while reading
                pass

        threading.Thread(target=work, name="process-scene-read", daemon=True).start()

    def _scene_done(self, got: tuple) -> None:
        root, names = got
        if root != self.root:
            return
        self.scene = names
        for b in self.boxes.values():
            if b.frames is not None:
                b.frames.set_scene(names)
        self.refresh()

    def _panel_done(self, got: tuple) -> None:
        self._panel_reading = False
        root, vals = got
        if self._panel_again:  # the project or its files changed while reading
            self.reload_project_panel()
        if root == self.root:
            self._show_project_vals(root, vals)

    def _show_project_vals(self, root: Path | None, vals: dict[str, str]) -> None:
        for k, lab in self.project_vals.items():
            lab.setText(vals.get(k, "–"))

    def _go_fix(self) -> None:
        shown = self.block or getattr(self, "block_note", None)
        if not shown:
            return
        _text, screen, ring = shown
        if shown is getattr(self, "block_note", None) and self.phase and self.phase.unfixed:
            self.fix_anchors.emit(*self.phase.unfixed[0])  # the first flagged frame to fix
        elif screen == "Fix" and ring:
            self.fix_anchors.emit(ring, 0)
        elif screen:
            self.go_to.emit(screen)

    def start(self) -> str | None:
        """Start processing: one `run` job with the ticked outputs and their settings."""
        from turntable2mesh.app.jobs import process_options

        self.refresh()
        if self.block is not None:
            self.message.setText("")
            return self.block[0]
        cmd = self.command_line()
        cmd.insert(1, str(self.root))
        sets = self.sets()
        why = self.runner.start(self.root, cmd, gpu=self.gpu.currentIndex(),
                                options=process_options(self.included()))  # fmt: skip
        self._run_sets = sets if why is None else None
        self.message.setText(why or "")
        if why:
            log.warning("processing not started: %s", why)
        return why

    def read_phase(self) -> None:
        """Where Check / Fix / Make outputs stand, from the files (app/checkflow.py)."""
        from turntable2mesh.app import checkflow as CF

        self.phase = None
        if self.root is not None:
            try:
                self.phase = CF.phase(self.root)
            except Exception:  # noqa: BLE001 - a readout never breaks the screen
                log.debug("check phase", exc_info=True)

    def start_check(self) -> str | None:
        """Check: `run --check` (masks, solve, autofix, the flag list). When it ends cleanly,
        after_check() starts Make outputs or opens the first flagged frame."""
        from turntable2mesh.app.jobs import process_options

        if self.root is None:
            return "no project open"
        b = blocker(self.root, self.runner.busy())
        if b is not None:
            self.message.setText("")
            return b[0]
        why = self.runner.start(self.root, ["run", str(self.root), "--check"],
                                gpu=self.gpu.currentIndex(),
                                options=process_options(self.included()))  # fmt: skip
        self._auto_make = why is None
        self.message.setText(why or "")
        if why:
            log.warning("check not started: %s", why)
        return why

    def after_check(self, ok: bool) -> str:
        """A check this screen started has ended. Clean and nothing to fix: Make outputs
        starts. Frames to fix: Fix opens on the first. Returns what happened ("make", "fix",
        or "" when the check failed or wasn't started here)."""
        from turntable2mesh.app import checkflow as CF

        auto, self._auto_make = self._auto_make, False
        self.read_phase()
        self.refresh()
        if not (auto and ok) or self.phase is None:
            return ""
        if self.phase.next == CF.FIX and self.phase.unfixed:
            self.fix_anchors.emit(*self.phase.unfixed[0])
            return "fix"
        if self.phase.next == CF.MAKE and self.start_btn.isEnabled():
            return "make" if self.start() is None else ""
        return ""

    def primary(self) -> str | None:
        """Ctrl Enter: the primary button's action."""
        if self.check_btn.objectName() == "primary":
            return self.start_check() if self.check_btn.isEnabled() else None
        return self.start() if self.start_btn.isEnabled() else None

    # --- one step on its own ---------------------------------------------------------------

    def start_step(self) -> str | None:
        if self.root is None:
            return "no project open"
        from turntable2mesh.app.jobs import process_options
        from turntable2mesh.app.window import blocked_reason

        name, args = self.COMMANDS[self.command.currentIndex()]
        why = blocked_reason(self.root, self.STEP_KEYS.get(name, args[0]), name)
        if why:  # the same text the CLI prints (core/pipeline.py)
            self.message.setText(why)
            log.warning("job not started: %s", why)
            return why
        cmd = list(args) + [str(self.root)]
        why = self.runner.start(self.root, cmd, gpu=self.gpu.currentIndex(),
                                options=process_options(self.included()))  # fmt: skip
        self.message.setText(why or "")
        if why:
            log.warning("job not started: %s", why)
        return why

    # --- skipped units -----------------------------------------------------------------------

    def load_skipped(self) -> None:
        from turntable2mesh.app.jobs import (
            camera_override_pending,
            cost_words,
            fix_units,
            project_states,
            skippable_units,
            unit_key,
        )

        pending = self.root is not None and camera_override_pending(self.root)
        self.camera_note.setText("Focal length changed. Start re-runs the solve." if pending
                                 else "")  # fmt: skip
        self.camera_note.setToolTip(
            "A focal-length override (Setup) makes the solve out of date: Start re-runs the "
            "solve and every step after it."
        )
        self.camera_note.setVisible(pending)
        self.skipped.clear()
        self.read_phase()
        self._states = project_states(self.root) if self.root is not None else None
        units = skippable_units(self.root, self._states) if self.root is not None else []
        fixes = fix_units(self.root, self._states) if self.root is not None else []

        def cost(labels: list[str]) -> str:
            try:
                return cost_words(self.root, self._states or {}, [unit_key(u) for u in labels])
            except Exception as e:  # noqa: BLE001 - a cost line is a hint
                log.debug("cost: %s", e)
                return ""

        for unit, why in units:
            c = cost([unit])
            short = c.split(" with ")[0].split(",")[0]  # "about 2 h 19 min"
            it = QListWidgetItem(f"{unit} · {short}" if c else unit)
            it.setData(Qt.ItemDataRole.UserRole, unit)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            it.setToolTip(f"{c}\n{why}" if c else why)
            self.skipped.addItem(it)
        self.skip_head.setVisible(bool(units))  # an empty section isn't shown
        if fixes:
            c = cost([u for u, _ in fixes])
            short = c.split(" with ")[0].split(",")[0]
            self.fix_text.setText(", ".join(u for u, _ in fixes) + (f" · {short}" if c else ""))
            self.fix_text.setToolTip("\n".join(f"{u}: {why}" for u, why in fixes)
                                     + (f"\n{c}" if c else ""))  # fmt: skip
        else:
            self.fix_text.setText("")
        self.fix_head.setVisible(bool(fixes))
        self.refresh()
        self.reload_project_panel()
        self.reload_scene()

    def included(self) -> list[str]:
        out = []
        for i in range(self.skipped.count()):
            it = self.skipped.item(i)
            if it.data(Qt.ItemDataRole.UserRole) and it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out
