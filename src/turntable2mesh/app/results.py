"""Results (a first draft, survey stage 2): what a project made, one card per output in
60_exports/, each with Open folder, Open in Blender for a mesh (when Blender is set up), small
previews and a few key numbers; a gate that failed is explained in plain words at the top.

The outputs come from core/outputs.py, the same entries `status --json` reports; this file only
words them for the window. The gate note reads 50_reports/gate.json."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QProcess, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app.widgets import tip

log = logging.getLogger(__name__)

# folder name -> (plain name, what it is for); unknown folders get their own name
KNOWN = {
    "colmap": ("COLMAP", "Cameras, photos, masks."),
    "finish": ("Finished asset", "Light mesh, clean UVs."),
    "mesh-openmvs": ("Detailed mesh", "Full mesh, own texture."),
    "fullres": ("Full-size photos", "Photos, masks, cameras."),
    "realityscan": ("RealityScan", "RealityScan format."),
    "photocatch": ("PhotoCatch", "For PhotoCatch."),
    "splat-brush": ("Splat", "Brush splat."),
    "supersplat": ("SuperSplat", "For SuperSplat."),
}  # fmt: skip
# what each output is for, in full: the card's tooltip
MORE = {
    "colmap": "Camera positions with the photos and masks, for splat trainers and other COLMAP "
    "tools.",
    "finish": "A light mesh with a clean texture layout, for Blender or a game engine.",
    "mesh-openmvs": "The full mesh before it was made light, with its own texture.",
    "fullres": "The photos at full size with their masks and camera positions, for other tools.",
    "realityscan": "Photos, masks and camera positions in RealityScan's format.",
    "photocatch": "Photos and masks for PhotoCatch.",
    "splat-brush": "A splat trained with Brush.",
    "supersplat": "The splat ready to open in SuperSplat.",
}  # fmt: skip
PREVIEW = 150  # px, the long side of a preview


@dataclass
class Output:
    key: str  # folder name, or "finish/<mode>"
    title: str
    what_for: str
    folder: Path
    numbers: list[str] = field(default_factory=list)
    previews: list[Path] = field(default_factory=list)
    mesh: Path | None = None  # what Open in Blender opens
    problem: str = ""  # a part that is missing or unfinished


def _json(p: Path) -> dict[str, Any]:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _bytes(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def _numbers(base: str, f: dict[str, Any]) -> list[str]:
    """The window's short words for an output's facts (core/outputs.py words them in full)."""
    out: list[str] = []
    if base == "colmap":
        if f.get("images"):
            out.append(f"{f.get('registered', 0)}/{f['images']} placed")
        if f.get("mean_reproj_px") is not None:
            out.append(f"error {f['mean_reproj_px']:.2f} px")
        if f.get("not_solved_rings"):
            out.append(f"left out: {', '.join(f['not_solved_rings'])}")
    elif base == "finish":
        if not f:
            return out
        if f.get("faces"):
            out.append(f"{f['faces']:,} faces")
        if f.get("watertight") is not None:
            out.append("watertight" if f["watertight"] else "not watertight")
        # one fact for the texture: its size and the photos it was made from
        level = f.get("texture_level")
        src = (None if level is None else "full-size photos" if level == 0
               else f"1/{2**int(level)}-size photos")  # fmt: skip
        tex = [f"{f['atlas']}²"] if f.get("atlas") else []
        tex += [f"from {src}"] if src else []
        if tex:
            out.append(" ".join(["texture", *tex]))
        out.append("normal map" if f.get("normal_map") else "no normal map")
        out.append("millimetres" if f.get("millimetres") else "no scale")
    elif "files" in f:
        out.append(f"{f['files']} files · {_bytes(f.get('bytes', 0))}")
    return out


def outputs(root: Path) -> list[Output]:
    """Every output under 60_exports/, finished asset first: core/outputs.py's entries (what
    `status --json` reports), in the window's words."""
    from turntable2mesh.core import outputs as CO

    out: list[Output] = []
    for e in CO.outputs(root):
        base = e["key"].split("/")[0]
        title, what_for = KNOWN.get(base, (e["title"], e["what_for"]))
        if base == "finish" and e["key"] != "finish" and "(" in e["title"]:
            title += " (" + e["key"].split("/", 1)[1] + ")"  # several mask modes
        problem = "Not finished. Process again." if base == "finish" and e["problem"] else ""
        out.append(Output(e["key"], title, what_for, Path(e["folder"]),
                          _numbers(base, e.get("facts") or {}),
                          [Path(p) for p in e["previews"]],
                          Path(e["mesh"]) if e["mesh"] else None, problem))  # fmt: skip
    return out


def gate_note(root: Path) -> list[str] | None:
    """The plain reasons when the quality checks failed, else None."""
    from turntable2mesh.app import outcome

    g = _json(root / "50_reports" / "gate.json")
    if not g or (g.get("gate") or {}).get("pass", True):
        return None
    return outcome.gate_reasons(root)


def blender(root: Path) -> str | None:
    """Blender's program when it is set up (the [binaries] blender path, or on PATH)."""
    try:
        from turntable2mesh.core.config import binary
        from turntable2mesh.core.project import Project

        b = binary(Project.open(root).config, "blender")
    except Exception as e:  # noqa: BLE001 - no button rather than a broken screen
        log.debug("blender: %s", e)
        return None
    return b if (Path(b).is_file() or shutil.which(b)) else None


# shown on the card when the scene could not be built; the detail goes to the log
SCENE_PROBLEM = "Blender scene not made. Details in the log."
SCENE_MAKING = "Making the Blender scene…"


def scene_path(mesh: Path) -> Path:
    """The saved scene of a mesh, in the user cache (never in the project's output folders).
    Blender's snap is classic (unconfined), so it reads the default ~/.cache place too."""
    import hashlib

    from turntable2mesh.core.memguard import cache_root
    from turntable2mesh.finish.blender_scene import SCENE_VERSION

    h = hashlib.sha256(str(mesh.resolve()).encode()).hexdigest()[:16]
    return cache_root() / "blender" / f"{mesh.stem}-{h}-v{SCENE_VERSION}.blend"


def scene_log(blend: Path) -> Path:
    """Blender's output from the build (written by the window: read through a pipe, because the
    snap's Blender loses output sent straight to a file)."""
    return blend.with_name(blend.name + ".log")


def scene_check(blend: Path) -> Path:
    """The build's read-back line, written by finish/blender_scene.py itself."""
    return blend.with_name(blend.name + ".check")


def build_argv(prog: str, mesh: Path, blend: Path) -> list[str]:
    """The scene built by a background Blender with factory settings: never in the Blender the
    user looks at, whose add-ons and start-up file can make the import fail (blender-button,
    2026-12-15: an empty "(Unsaved)" scene)."""
    from turntable2mesh.finish import blender_scene

    script = str(Path(blender_scene.__file__))
    return [prog, "-b", "--factory-startup", "--python", script, "--", str(mesh), str(blend)]


def read_check(check_file: Path) -> dict[str, str] | None:
    """The "check:" line (finish/blender_scene.py check) as key=value, or None."""
    try:
        lines = check_file.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if line.startswith("check: "):
            return dict(kv.split("=", 1) for kv in line[7:].split() if "=" in kv)
    return None


def scene_problem(blend: Path) -> str:
    """'' when the saved scene exists and its read-back holds a mesh with faces; otherwise what
    is wrong, for the log."""
    if not blend.is_file() or blend.stat().st_size == 0:
        return f"no scene file at {blend}"
    c = read_check(scene_check(blend))
    if c is None:
        return f"no check line in {scene_check(blend)}"
    if c.get("file") != blend.name:
        return f"check line is for {c.get('file')}, not {blend.name}"
    try:
        meshes, faces = int(c.get("meshes", 0)), int(c.get("faces", 0))
    except ValueError:
        return f"unreadable check line in {scene_check(blend)}"
    if meshes < 1 or faces < 1:
        return f"scene holds {meshes} mesh(es), {faces} faces"
    return ""


def scene_current(mesh: Path, blend: Path) -> bool:
    """The saved scene is newer than the mesh and its textures and holds the mesh."""
    parts = [mesh] + [mesh.parent / n for n in ("colour.png", "normal.png", mesh.stem + ".mtl")]
    newest = max(p.stat().st_mtime for p in parts if p.exists())
    return blend.is_file() and blend.stat().st_mtime >= newest and not scene_problem(blend)


def start_detached(argv: list[str]) -> bool:
    """Start a program beside the window (tests replace this)."""
    from PySide6.QtCore import QProcess

    return bool(QProcess.startDetached(argv[0], argv[1:])[0])


def open_folder(folder: Path) -> bool:
    """The folder in the file manager (tests replace this)."""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def _thumb(p: Path) -> QPixmap:
    r = QImageReader(str(p))
    size = r.size()
    if size.isValid() and max(size.width(), size.height()) > PREVIEW:
        r.setScaledSize(size.scaled(QSize(PREVIEW, PREVIEW), Qt.AspectRatioMode.KeepAspectRatio))
    img = r.read()
    return QPixmap.fromImage(img) if not img.isNull() else QPixmap()


class OutputCard(QFrame):
    def __init__(self, o: Output, prog: str | None) -> None:
        super().__init__()
        self.output = o
        self.setObjectName("card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QHBoxLayout(self)
        self.pics = QHBoxLayout()
        self.pic_labels: list[QLabel] = []
        for _ in o.previews:
            lab = QLabel("…")
            lab.setFixedSize(PREVIEW, PREVIEW)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.pic_labels.append(lab)
            self.pics.addWidget(lab)
        lay.addLayout(self.pics)
        text = QVBoxLayout()
        title = QLabel(o.title)
        key = o.key.split("/", 1)[0]
        self.setToolTip(MORE.get(key, "") + (" Not finished: some of its parts haven't been made "
                                             "yet." if o.problem else ""))  # fmt: skip
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        text.addWidget(title)
        if o.what_for:
            w = QLabel(o.what_for)
            w.setWordWrap(True)
            text.addWidget(w)
        self.numbers = QLabel(" · ".join(o.numbers))
        self.numbers.setWordWrap(True)
        text.addWidget(self.numbers)
        if o.problem:
            p = QLabel(o.problem)
            p.setObjectName("problem")
            p.setWordWrap(True)
            text.addWidget(p)
        brow = QHBoxLayout()
        self.folder_btn = QPushButton("Folder")
        self.folder_btn.setToolTip(tip("Open folder", str(o.folder)))
        self.folder_btn.clicked.connect(lambda: open_folder(o.folder))
        brow.addWidget(self.folder_btn)
        self.blender_btn = QPushButton("Blender")
        self.blender_btn.setVisible(o.mesh is not None and prog is not None)
        if o.mesh is not None:
            self.blender_btn.setToolTip(tip("Open in Blender", f"Opens {o.mesh.name} in a new "
                                            "Blender window"))  # fmt: skip
            self.blender_btn.clicked.connect(lambda: self.open_blender(prog))
        brow.addWidget(self.blender_btn)
        brow.addStretch(1)
        text.addLayout(brow)
        self.scene_note = QLabel("")
        self.scene_note.setWordWrap(True)
        self.scene_note.setVisible(False)
        text.addWidget(self.scene_note)
        lay.addLayout(text, 1)
        self.build: QProcess | None = None
        self.build_log: Any = None

    def open_blender(self, prog: str | None) -> list[str] | None:
        """The saved scene in the user's Blender: built first (in the background, factory
        settings) when missing or older than the mesh, and opened only once its read-back holds
        the mesh. If the build fails, Blender isn't opened and the card says so. Returns what it
        started (the build, or the opening)."""
        if prog is None or self.output.mesh is None or self.build is not None:
            return None
        mesh = self.output.mesh
        blend = scene_path(mesh)
        if scene_current(mesh, blend):
            return self._open_scene(prog, blend)
        argv = build_argv(prog, mesh, blend)
        try:
            blend.parent.mkdir(parents=True, exist_ok=True)
            scene_check(blend).unlink(missing_ok=True)
            self.build_log = open(scene_log(blend), "wb")  # noqa: SIM115 - closed in _built
        except OSError as e:
            self._scene_failed(f"cannot make {blend.parent}: {e}", blend)
            return None
        self.build = QProcess(self)
        self.build.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.build.readyReadStandardOutput.connect(self._build_output)
        self.build.finished.connect(lambda code, _st: self._built(prog, blend, code))
        self.build.errorOccurred.connect(lambda err: self._build_error(err, blend))
        self.blender_btn.setEnabled(False)
        self._note(SCENE_MAKING, problem=False, detail=str(scene_log(blend)))
        log.info("blender scene: building %s (log %s)", blend, scene_log(blend))
        self.build.start(argv[0], argv[1:])
        return argv

    def _build_output(self) -> None:
        if self.build is not None and self.build_log is not None:
            self.build_log.write(bytes(self.build.readAllStandardOutput().data()))
            self.build_log.flush()

    def _close_log(self) -> None:
        self._build_output()
        if self.build_log is not None:
            self.build_log.close()
            self.build_log = None

    def _build_error(self, err: QProcess.ProcessError, blend: Path) -> None:
        if err == QProcess.ProcessError.FailedToStart and self.build is not None:
            self._close_log()
            self.build = None
            self._scene_failed("Blender did not start", blend)

    def _built(self, prog: str, blend: Path, code: int) -> None:
        self._close_log()
        self.build = None
        problem = scene_problem(blend)
        if code != 0:
            problem = f"Blender exited {code}" + (f"; {problem}" if problem else "")
        if problem:
            self._scene_failed(problem, blend)
        else:
            self._open_scene(prog, blend)

    def _open_scene(self, prog: str, blend: Path) -> list[str]:
        argv = [prog, str(blend)]
        self.blender_btn.setEnabled(True)
        self.scene_note.setVisible(False)
        start_detached(argv)
        return argv

    def _scene_failed(self, detail: str, blend: Path) -> None:
        log.warning("blender scene not made: %s (build log %s)", detail, scene_log(blend))
        self.blender_btn.setEnabled(True)
        self._note(SCENE_PROBLEM, problem=True, detail=f"{detail}. Build log: {scene_log(blend)}")

    def _note(self, text: str, problem: bool, detail: str) -> None:
        self.scene_note.setText(text)
        self.scene_note.setObjectName("problem" if problem else "")
        self.scene_note.style().unpolish(self.scene_note)
        self.scene_note.style().polish(self.scene_note)
        self.scene_note.setToolTip(detail)
        self.scene_note.setVisible(True)

    def load_previews(self) -> None:
        for lab, p in zip(self.pic_labels, self.output.previews, strict=True):
            pm = _thumb(p)
            if pm.isNull():
                lab.setText("No preview")
            else:
                lab.setPixmap(pm)


class ResultsScreen(QWidget):
    """What the project made. A window of its own for now (a draft); refresh() re-reads."""

    go_to = Signal(str)  # a screen name (the gate note's button goes to Masks)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Results")
        self.root: Path | None = None
        self.cards: list[OutputCard] = []
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        self.lay = QVBoxLayout(body)
        self.title = QLabel("Results")
        self.title.setStyleSheet("font-size: 22px; font-weight: 600;")
        self.lay.addWidget(self.title)
        self.gate = QFrame()
        self.gate.setObjectName("banner")
        g = QVBoxLayout(self.gate)
        self.gate_text = QLabel("")
        self.gate_text.setWordWrap(True)
        self.gate_text.setTextFormat(Qt.TextFormat.RichText)
        g.addWidget(self.gate_text)
        grow = QHBoxLayout()
        self.gate_btn = QPushButton("Masks")
        self.gate_btn.setToolTip(tip("Go to Masks", "Check the flagged frames"))
        self.gate_btn.clicked.connect(lambda: self.go_to.emit("Masks"))
        grow.addWidget(self.gate_btn)
        grow.addStretch(1)
        g.addLayout(grow)
        self.lay.addWidget(self.gate)
        self.empty = QLabel("Nothing made yet. Run Process.")
        self.empty.setToolTip("Nothing has been made yet. Start processing on the Process screen; "
                              "what it makes shows here.")  # fmt: skip
        self.empty.setWordWrap(True)
        self.lay.addWidget(self.empty)
        self.list = QVBoxLayout()
        self.lay.addLayout(self.list)
        self.lay.addStretch(1)

    def set_project(self, root: Path) -> None:
        self.root = root
        self.refresh()

    def refresh(self) -> None:
        for c in self.cards:
            c.setParent(None)
            c.deleteLater()
        self.cards = []
        root = self.root
        if root is None:
            return
        self.title.setText(f"Results · {root.name}")
        reasons = gate_note(root)
        self.gate.setVisible(reasons is not None)
        if reasons is not None:
            items = "".join(f"<li>{r}</li>" for r in reasons)
            self.gate_text.setText(f"<b>Cameras didn't pass the checks.</b> Fix the flagged "
                                   f"masks.<ul>{items}</ul>")  # fmt: skip
            self.gate.setToolTip("The camera positions didn't pass the quality checks, so the "
                                 "outputs after the COLMAP project weren't made. Better masks "
                                 "usually fix it: check the flagged frames on the Masks screen, "
                                 "then process again.")  # fmt: skip
        outs = outputs(root)
        self.empty.setVisible(not outs)
        prog = blender(root) if any(o.mesh for o in outs) else None
        for o in outs:
            card = OutputCard(o, prog)
            self.cards.append(card)
            self.list.addWidget(card)
        QTimer.singleShot(0, self._load_previews)  # the window shows before the pictures load

    def _load_previews(self) -> None:
        for c in self.cards:
            c.load_previews()
