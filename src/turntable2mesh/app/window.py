"""The main window: a step list on the left (the six screens, R3 order) with each step's state
(done, needs you, next, waiting), the screen in the middle, and the job line plus log pane at the
bottom. Every screen opens with one plain line saying where the owner is and what comes next
(app/steps.py). Import opens a project and shows its read-only overview; Process starts one job
at a time (the full Process screen comes later)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from turntable2mesh.app import checkflow as CF
from turntable2mesh.app import overview
from turntable2mesh.app import steps as ST
from turntable2mesh.app.fixpage import FixPage
from turntable2mesh.app.groups import GroupsScreen
from turntable2mesh.app.jobpanel import JobPanel, JobRunner
from turntable2mesh.app.masksview import MasksScreen
from turntable2mesh.app.newproject import NewProjectPanel
from turntable2mesh.app.process import ProcessScreen
from turntable2mesh.app.setup import SetupScreen
from turntable2mesh.app.theme import STATE_COLOUR

log = logging.getLogger(__name__)
STATE_ROLE = Qt.ItemDataRole.UserRole + 1  # a step's state (steps.StepState)


class StepDelegate(QStyledItemDelegate):
    """A sidebar row: the step's name, and under it its state in small coloured text with a
    glyph (✓ done, ● needs you, → next, ○ waiting)."""

    def __init__(self, colours: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.colours = colours

    def paint(self, painter, option, index) -> None:
        super().paint(painter, option, index)
        st = index.data(STATE_ROLE)
        if st is None:
            return
        painter.save()
        f = QFont(option.font)
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.82))
        painter.setFont(f)
        painter.setPen(QPen(QColor(self.colours[ST.COLOUR[st.state]])))
        r = option.rect
        painter.drawText(
            QRect(
                r.x() + 19, r.y() + r.height() // 2 + 1, r.width() - 24, r.height() // 2 - 3
            ),  # fmt: skip
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            f"{ST.GLYPH[st.state]} {st.state}",
        )
        painter.restore()

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt API
        super().initStyleOption(option, index)
        if index.data(STATE_ROLE) is not None:  # the name in the upper half
            option.displayAlignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
            option.state &= ~QStyle.StateFlag.State_HasFocus


class _LogBridge(QObject):
    line = Signal(str)


class QtLogHandler(logging.Handler):
    """Python logging -> the log pane (thread-safe through a queued signal). Lines that repeat on
    every config read ("no user config at …; using defaults") are shown once (stage 6: a fresh
    install filled the pane with them)."""

    ONCE = ("turntable2mesh.core.config",)  # loggers whose repeated lines show once

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.bridge = _LogBridge()
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                                            "%H:%M:%S"))  # fmt: skip
        self._seen: set[str] = set()

    def emit(self, record: logging.LogRecord) -> None:
        if record.name in self.ONCE:
            msg = record.getMessage()
            if msg in self._seen:
                return
            self._seen.add(msg)
        self.bridge.line.emit(self.format(record))


class ImportScreen(QWidget):
    """Open a project folder; its overview: counts, grouping state, every stage unit."""

    project_opened = Signal(Path)

    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.colours = colours
        from turntable2mesh.app.widgets import tip

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(8, 3, 8, 3)
        row.setSpacing(6)
        title = QLabel("Import")
        title.setObjectName("regiontitle")
        # one primary button: choosing the photo folder (Prepare takes over once one is chosen)
        self.new_btn = QPushButton("Photo folder…")
        self.new_btn.setObjectName("primary")
        self.new_btn.setToolTip(tip("Photo folder", "New project from photos (only read)",
                                    "Ctrl N"))  # fmt: skip
        self.new_btn.clicked.connect(self.choose_photos)
        self.open_btn = QPushButton("Open project…")
        self.open_btn.setToolTip(tip("Open project", "A project made earlier", "Ctrl O"))
        self.open_btn.clicked.connect(self.choose)
        self.path_label = QLabel("No project")
        self.path_label.setObjectName("dim")
        # what this machine is missing, in plain words (stage 6, app/setupcheck.py)
        self.check_btn = QPushButton("Check setup")
        self.check_btn.setToolTip(tip("Check setup", "What this computer needs, and how to get "
                                      "it"))  # fmt: skip
        row.addWidget(title)
        row.addWidget(self.new_btn)
        row.addWidget(self.open_btn)
        row.addWidget(self.path_label, 1)
        row.addWidget(self.check_btn)
        outer.addWidget(header)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)
        outer.addWidget(body, 1)
        from turntable2mesh.app.steps import LINES
        from turntable2mesh.app.widgets import step_line

        lay.addWidget(step_line(LINES["Import"]))
        from turntable2mesh.app.setupcheck import SetupBanner

        self.setup_banner = SetupBanner(colours)
        lay.addWidget(self.setup_banner)
        # recent projects (core/recent.py): one click opens one; the list shows while no project
        # is open, and after that it stays one click away under "Recent projects"
        self.recent_title = QLabel("Recent")
        self.recent_title.setObjectName("subtitle")
        lay.addWidget(self.recent_title)
        self.recent_list = QListWidget()
        self.recent_list.setObjectName("recent")
        self.recent_list.setToolTip("Click to open")
        self.recent_list.setMaximumHeight(190)
        self.recent_list.itemClicked.connect(self._recent_clicked)
        self.recent_list.itemActivated.connect(self._recent_clicked)  # Enter on the keyboard
        lay.addWidget(self.recent_list)
        self.refresh_recent()
        self.new_panel = NewProjectPanel(colours)
        lay.addWidget(self.new_panel)
        self.counts = QLabel("")
        lay.addWidget(self.counts)
        self.problems = QLabel("")
        self.problems.setObjectName("problem")
        self.problems.setWordWrap(True)
        lay.addWidget(self.problems)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Stage", "Unit", "State", "Finished", "Time",
                                              "Warnings", "Note"])  # fmt: skip
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)  # Stage fits its text
        hdr.setStretchLastSection(True)  # the spare width goes to Note (why a unit is stale)
        # stage 5 (owner, 2026-12-11): a short done / next line; the stage table under Details
        self.done_line = QLabel("")
        lay.addWidget(self.done_line)
        from turntable2mesh.app.panels import Section

        self.table.setMinimumHeight(220)
        self.details = Section("Details", self.table, open_=False, key="import.details",
                               fill=True)  # fmt: skip
        self.details.head.setToolTip(tip("Details", "Every stage part, its state and time"))
        lay.addWidget(self.details)
        from turntable2mesh.app.panels import stack

        stack(lay, [self.details])  # open: the table takes the room; folded: just its header

    def hints(self) -> list[tuple[str, str, str]]:
        return [("L", "", "open recent"), ("", "Ctrl N", "photo folder"),
                ("", "Ctrl O", "open project")]  # fmt: skip

    def choose_photos(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Photo folder (only ever read)")
        if d:
            self.new_panel.load(Path(d))
            self.primary_to_prepare(True)

    def primary_to_prepare(self, on: bool) -> None:
        """While the new-project panel is open, its Prepare is the one primary button."""
        self.new_btn.setObjectName("" if on else "primary")
        self.new_btn.style().unpolish(self.new_btn)
        self.new_btn.style().polish(self.new_btn)

    def choose(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open project folder")
        if d:
            self.open(Path(d))

    def refresh_recent(self) -> None:
        """The recent-projects list, newest first, without the project open now; hidden when
        empty."""
        from turntable2mesh.core import recent

        current = self.path_label.property("root")
        self.recent_list.clear()
        for p in recent.load():
            if current and str(p) == current:
                continue
            it = QListWidgetItem(f"{p.name}    {p.parent}")
            it.setData(Qt.ItemDataRole.UserRole, str(p))
            it.setToolTip(str(p))
            self.recent_list.addItem(it)
        has = self.recent_list.count() > 0
        self.recent_title.setVisible(has)
        self.recent_list.setVisible(has)

    def _recent_clicked(self, item: QListWidgetItem) -> None:
        self.open(Path(item.data(Qt.ItemDataRole.UserRole)))

    def open(self, folder: Path) -> bool:
        from turntable2mesh.core import recent

        folder = folder.expanduser().resolve()
        if not overview.is_project(folder):
            log.warning("%s is not a project folder (no project.toml)", folder)
            self.path_label.setText("Not a project folder")
            self.path_label.setToolTip(str(folder))
            return False
        ov = overview.load(folder)
        self.show_overview(ov)
        log.info("opened %s: %s frames, %s rings, %d stage records", ov.root,
                 ov.frames, ov.rings, len(ov.stages))  # fmt: skip
        recent.add(ov.root)
        self.path_label.setProperty("root", str(ov.root))
        self.refresh_recent()
        self.project_opened.emit(ov.root)
        return True

    def show_steps(self, root: Path | None, states: dict[str, ST.StepState]) -> None:
        """The sidebar's states, so the done line names the same next step (release check
        2026-12-15: it worked out its own, without the ticks and settings, and only when the
        overview was read again, so it said "next: Fix" after Fix saved the last anchors)."""
        self._steps = (root, dict(states))
        ov = getattr(self, "_ov", None)
        if ov is not None and ov.root == root:
            self.done_line.setText(done_line(ov, states))

    def show_overview(self, ov: overview.Overview) -> None:
        self._ov = ov
        root, states = getattr(self, "_steps", (None, None))
        self.path_label.setText(str(ov.root))
        rings = "–" if ov.rings is None else f"{ov.rings} rings, {ov.excluded} excluded"
        frames = "–" if ov.frames is None else str(ov.frames)
        self.counts.setText(f"<b>{ov.name}</b> · {frames} frames · {rings} · grouping "
                            f"{ov.grouping}")  # fmt: skip
        self.problems.setText("\n".join(ov.problems))
        self.done_line.setText(done_line(ov, states if root == ov.root else None))
        self.table.setRowCount(len(ov.stages))
        for i, r in enumerate(ov.stages):
            from turntable2mesh.app.widgets import duration

            short = r.note.split(":")[0].split(";")[0][:40]  # the whole note is the tooltip
            cells = [r.stage, r.unit or "", r.state, r.finished.replace("T", " "),
                     duration(r.duration_s), str(r.warnings) if r.warnings else "",
                     short]  # fmt: skip
            for j, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if j == 2:
                    it.setForeground(QColor(self.colours[STATE_COLOUR.get(r.state, "text")]))
                if j in (4, 5):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if j == 5 and r.warning_texts:
                    it.setToolTip("\n".join(r.warning_texts))
                elif r.note:
                    it.setToolTip(r.note)
                self.table.setItem(i, j, it)


def next_step(states: dict[str, ST.StepState]) -> str | None:
    """The step the sidebar points at: the first that needs you or is next."""
    return next((n for n in ST.NAMES if n in states and states[n].state in (ST.NEEDS, ST.NEXT)),
                None)  # fmt: skip


def done_line(ov: overview.Overview, states: dict[str, ST.StepState] | None = None) -> str:
    """The Import screen's short line: how many stage parts are done, how many need a re-run, and
    the next step: the sidebar's (`states`, the window's step states; read from the project
    when not given). Each item at most six words."""
    done = sum(1 for r in ov.stages if r.state == "done")
    redo = sum(1 for r in ov.stages if r.state in ("stale", "failed", "died", "cancelled"))
    items = [f"{done} of {len(ov.stages)} parts done" if ov.stages else "Nothing run yet"]
    if redo:
        items.append(f"{redo} to re-run")
    try:
        nxt = next_step(states if states is not None else ST.states(ov.root))
    except Exception:  # noqa: BLE001 - a readout never breaks the screen
        log.debug("next step", exc_info=True)
        nxt = None
    items.append(f"next: {nxt}" if nxt else "all done")
    return " · ".join(items)


# the status bar's hints for screens that don't give their own (hints())
SCREEN_HINTS = {
    "Setup": [("L", "", "edit a value"), ("", "Ctrl S", "save")],
    "Groups": [("L", "", "select ring"), ("W", "", "scroll")],
}


def blocked_reason(root: Path, step: str, action: str) -> str | None:
    """The steps `step` needs that haven't run (core/pipeline.blocked_text), or None. Steps the
    pipeline doesn't know (and an unreadable project) never block here: the CLI reports those."""
    from turntable2mesh.core import pipeline
    from turntable2mesh.core.project import Project

    if step not in pipeline.BY_KEY:
        return None
    try:
        return pipeline.blocked_text(Project.open(root), step, action=action,
                                     include_target=False)  # fmt: skip
    except Exception:  # noqa: BLE001
        log.debug("pre-check for %s skipped", step, exc_info=True)
        return None


class MainWindow(QMainWindow):
    def __init__(self, colours: dict[str, Any]) -> None:
        super().__init__()
        self.colours = colours
        self.setWindowTitle("turntable2mesh")
        self.resize(1280, 800)
        central = QWidget()
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.steps = QListWidget()
        self.steps.setObjectName("steps")
        self.steps.setFixedWidth(180)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.steps.setItemDelegate(StepDelegate(colours, self.steps))
        for name in ST.NAMES:
            item = QListWidgetItem(name)
            item.setSizeHint(QSize(170, 48))
            self.steps.addItem(item)
        self.stack = QStackedWidget()
        self.import_screen = ImportScreen(colours)
        self.stack.addWidget(self.import_screen)
        self.runner = JobRunner(self)
        self.process_screen = ProcessScreen(self.runner)
        self.setup_screen = SetupScreen(colours)
        self.groups_screen = GroupsScreen(colours)
        self.masks_screen = MasksScreen(colours)
        self.fix_page = FixPage(colours)
        screens = {"Setup": self.setup_screen, "Groups": self.groups_screen,
                   "Masks": self.masks_screen, "Fix": self.fix_page,
                   "Process": self.process_screen}  # fmt: skip
        for name in ST.NAMES[1:]:
            self.stack.addWidget(screens[name])
        self.steps.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.steps.setCurrentRow(0)
        h.addWidget(self.steps)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("log")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.job_panel = JobPanel(self.runner, colours)
        from turntable2mesh.app.banner import OutcomeBanner

        # a job that ended badly, in plain words with the fix (stage 5, app/outcome.py)
        self.outcome_banner = OutcomeBanner(colours)
        self.outcome_banner.fix_requested.connect(self.outcome_fix)
        # the job line and the log, folded to that one line by default (owner, 2026-12-11): one
        # click (or Ctrl Space) opens the log; its height is the user's to drag
        from turntable2mesh.app import panels
        from turntable2mesh.app.widgets import tip

        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        bl.addWidget(self.outcome_banner)
        jrow = QFrame()
        jrow.setObjectName("jobrow")
        jl = QHBoxLayout(jrow)
        jl.setContentsMargins(0, 0, 4, 0)
        jl.setSpacing(0)
        self.log_btn = QToolButton()
        self.log_btn.setObjectName("logtoggle")
        self.log_btn.setText("Log")
        self.log_btn.setCheckable(True)
        self.log_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.log_btn.setToolTip(tip("Log", "Opens or folds the log", "Ctrl Space"))
        self.log_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        jl.addWidget(self.log_btn)
        jl.addWidget(self.job_panel, 1)
        bl.addWidget(jrow)
        bl.addWidget(self.log_view, 1)
        dock = QDockWidget("Job and log")
        dock.setObjectName("log_dock")
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setTitleBarWidget(QWidget())  # no title strip: the job line is the header
        dock.setWidget(bottom)
        self.log_dock = dock
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.log_btn.toggled.connect(self.show_log)
        self.show_log(bool(panels.recall("log.open", False)))
        self.runner.line.connect(self.log_view.appendPlainText)
        self.runner.changed.connect(self._job_changed)
        self.setup_screen.saved.connect(self._settings_changed)
        self.groups_screen.recheck_requested.connect(self._group_job)
        self.groups_screen.confirm_requested.connect(self._group_job)
        self.groups_screen.edit_requested.connect(self._group_job)
        self.masks_screen.edit_requested.connect(self.edit_frame)
        self.masks_screen.thumb_made.connect(self.fix_page.set_thumb)
        self.masks_screen.loaded.connect(self.fix_page.set_view)
        self.fix_page.saved.connect(self.masks_screen.reload_ring)  # an edit written in the canvas
        self.runner.guard = self._picker_guard
        self.import_screen.new_panel.prepare_requested.connect(self.start_prepare)
        self.setup_dialog = None  # the Check setup window (app/setupcheck.py), made when opened
        self.import_screen.check_btn.clicked.connect(self.open_setup_check)
        self.import_screen.setup_banner.check_requested.connect(self.open_setup_check)
        self.refresh_setup_banner()
        self.process_screen.go_to.connect(lambda n: self.steps.setCurrentRow(ST.NAMES.index(n)))
        self.process_screen.fix_anchors.connect(self.edit_frame)
        self.process_screen.show_results.connect(self.open_results)
        self.results: Any = None  # the Results window, made when first opened
        self.handler = QtLogHandler()
        self.handler.bridge.line.connect(self.log_view.appendPlainText)
        lg = logging.getLogger("turntable2mesh")
        if lg.getEffectiveLevel() > logging.INFO:  # the pane shows INFO and up
            lg.setLevel(logging.INFO)
        lg.addHandler(self.handler)
        self.import_screen.project_opened.connect(self._opened)
        self.import_screen.new_panel.closed.connect(
            lambda: self.import_screen.primary_to_prepare(False)
        )
        self.masks_screen.loaded.connect(lambda v: self.refresh_steps(v))
        self.process_screen.ticks_changed.connect(self._retick_steps)
        self.fix_page.saved.connect(lambda *_: self.refresh_steps())
        # anchors saved (a ring's first ones write no masks, so `saved` doesn't fire): the Masks
        # screen's ring states and the sidebar follow at once (owner, 2026-11-22: all 8 rings
        # saved and Fix still said "needs you")
        self.fix_page.anchors_saved.connect(lambda *_: self.masks_screen.refresh_anchors())
        self.fix_page.anchors_saved.connect(lambda *_: self.refresh_steps(self.masks_screen.view))
        # Process reads the anchors again at once (first-run, 2026-12-13: it asked for them until
        # the project was reopened), and each time it is shown; its Anchors count too
        self.fix_page.anchors_saved.connect(lambda *_: self.process_screen.refresh())
        self.fix_page.anchors_saved.connect(lambda *_: self.process_screen.reload_project_panel())
        self.stack.currentChanged.connect(self._screen_shown)
        # the status bar, as in Blender: what the mouse and keys do now (left), messages over
        # it for a while, and the project at the right end
        from turntable2mesh.app.hintbar import HintBar

        self.hint_bar = HintBar(colours)
        self.statusBar().addWidget(self.hint_bar, 1)
        self.project_label = QLabel("No project")
        self.project_label.setObjectName("dim")
        self.statusBar().addPermanentWidget(self.project_label)
        self.stack.currentChanged.connect(lambda *_: self.show_hints())
        self.fix_page.hints_changed.connect(self.show_hints)
        self.fix_page.go_process.connect(
            lambda: self.steps.setCurrentRow(ST.NAMES.index("Process"))
        )
        self.show_hints()
        self._shortcuts()
        self.root: Path | None = None
        self.fix_target: tuple[str, int] | None = None
        self.refusal_box = None  # the last refused move to the Fix page (its message box)
        self.step_states: dict[str, ST.StepState] = {}
        self.refresh_steps()

    def _shortcuts(self) -> None:
        """The keys the tooltips and the status bar name (Blender: every action has one)."""
        from PySide6.QtGui import QKeySequence, QShortcut

        def key(seq: str, fn, widget=None) -> None:
            sc = QShortcut(QKeySequence(seq), widget or self, fn)
            if widget is not None:  # only while that screen is shown
                sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)

        key("Ctrl+Space", lambda: self.show_log(not self.log_btn.isChecked()))
        key("Ctrl+O", self.import_screen.choose, self.import_screen)
        key("Ctrl+N", self.import_screen.choose_photos, self.import_screen)
        key("Ctrl+S", self.setup_screen.save_btn.click, self.setup_screen)
        from turntable2mesh.app.widgets import tip

        self.setup_screen.save_btn.setToolTip(tip("Save", "Saves the camera and measurements",
                                                  "Ctrl S"))  # fmt: skip
        for seq in ("Ctrl+Return", "Ctrl+Enter"):
            key(seq, self.process_screen.primary, self.process_screen)
        key("Ctrl+R", self.open_results, self.process_screen)

    def show_log(self, on: bool) -> None:
        """Open or fold the log (folded: only the job line shows)."""
        from turntable2mesh.app import panels

        if self.log_btn.isChecked() != on:
            self.log_btn.setChecked(on)  # comes back here through toggled
            return
        self.log_btn.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.log_view.setVisible(on)
        if on:
            h = panels.recall("log.height", 220)
            self.resizeDocks([self.log_dock], [int(h) if isinstance(h, int) else 220],
                             Qt.Orientation.Vertical)  # fmt: skip
        else:
            if self.log_view.height() > 40:
                panels.remember("log.height", self.log_dock.height())
            self.resizeDocks([self.log_dock], [self.job_panel.sizeHint().height()],
                             Qt.Orientation.Vertical)  # fmt: skip
        panels.remember("log.open", on)

    def show_hints(self) -> None:
        """The status bar's hints from the screen shown (a screen without any shows none)."""
        w = self.stack.currentWidget()
        name = ST.NAMES[self.stack.currentIndex()]
        hints = w.hints() if hasattr(w, "hints") else SCREEN_HINTS.get(name, [])
        self.hint_bar.set_hints(hints + [("", "Ctrl Space", "log")])

    def _screen_shown(self, _i: int) -> None:
        if self.stack.currentWidget() is self.process_screen and self.root is not None:
            self.process_screen.refresh()

    def refresh_steps(self, masks=None) -> None:
        """The sidebar's states (done / needs you / next / waiting) from the project's files."""
        self.step_states = ST.states(
            self.root, masks, self.process_screen.targets(), self.process_screen.edits_pending()
        )
        self._show_step_states()

    def _retick_steps(self) -> None:
        """Ticks changed on Process: its state again from the last read, no file read (ui2-7:
        Process is done only when every ticked output is written and up to date)."""
        if self.step_states:
            self.step_states = ST.retick(
                self.step_states, self.process_screen.targets(), self.process_screen.edits_pending()
            )
            self._show_step_states()

    def _show_step_states(self) -> None:
        for i, name in enumerate(ST.NAMES):
            it = self.steps.item(i)
            st = self.step_states[name]
            it.setData(STATE_ROLE, st)
            it.setToolTip(f"{name}: {st.state}" + (f", {st.why}" if st.why else ""))
        self.steps.viewport().update()
        self.import_screen.show_steps(self.root, self.step_states)

    def _opened(self, root: Path) -> None:
        self.setWindowTitle(f"turntable2mesh: {root.name}")
        self.project_label.setText(root.name)
        self.project_label.setToolTip(str(root))
        self.root = root
        self.process_screen.set_project(root)
        self.setup_screen.set_project(root)
        self.groups_screen.set_project(root)
        self.fix_page.set_project(root, None)
        self.masks_screen.set_project(root)
        if not self.runner.busy():
            self.runner.pick_up(root)
        self.refresh_steps(self.masks_screen.view)

    def edit_frame(self, ring: str, index: int) -> None:
        """Masks -> Fix on one frame ("Edit this frame", or a double-click on a thumbnail).
        Refused (unsaved edits on another ring or frame): said where it was asked, with the way
        to the edit that holds the page (owner, 2026-11-22: a refusal shown only on the Fix page
        read as the Fix page ignoring the request)."""
        fix_row = ST.NAMES.index("Fix")
        why = self.fix_page.ring_change_refusal(ring, index)
        if why and self.steps.currentRow() != fix_row:
            self.statusBar().showMessage(why, 15000)
            self._refusal_box(why)
            return
        self.fix_target = (ring, index)
        self.steps.setCurrentRow(fix_row)
        self.fix_page.open_frame(ring, index)

    def _refusal_box(self, why: str) -> None:
        """A refused move to the Fix page, told on the screen it came from (not modal to the app:
        the window's other screens stay usable)."""
        from PySide6.QtWidgets import QMessageBox

        box = QMessageBox(QMessageBox.Icon.Warning, "Unsaved edits on the Fix page", why,
                          QMessageBox.StandardButton.Close, self)  # fmt: skip
        go = box.addButton("Show the unsaved edits", QMessageBox.ButtonRole.AcceptRole)
        go.clicked.connect(lambda: self.steps.setCurrentRow(ST.NAMES.index("Fix")))
        box.setWindowModality(Qt.WindowModality.WindowModal)
        self.refusal_box = box  # kept: tests read it, and it isn't collected while open
        box.open()

    def open_fix(self, ring: str | None, frame: int = 0, tool: str = "clicks") -> None:
        """`turntable2mesh prompt` (and --correct / --frame-cut): the Fix page at that ring and
        frame with the tool chosen; the anchor default is the first ring still needing anchors."""
        from turntable2mesh.core import prompts as P
        from turntable2mesh.core.project import Project
        from turntable2mesh.stages.group import load_grouping

        if self.root is None:
            return
        proj = Project.open(self.root)
        rings = [r.id for r in load_grouping(proj).rings]
        if ring is None:
            missing = P.missing(proj, rings)
            ring = missing[0] if missing else rings[0]
        self.edit_frame(ring, frame)
        self.fix_page.choose_tool(tool)

    def refresh_setup_banner(self) -> None:
        """The quick check again; the top Check setup button hides while the banner has one."""
        missing = self.import_screen.setup_banner.refresh()
        self.import_screen.check_btn.setVisible(not missing)

    def open_results(self) -> None:
        """The Results window for the open project (app/results.py, a first draft)."""
        from turntable2mesh.app.results import ResultsScreen

        if self.root is None:
            return
        if self.results is None:
            self.results = ResultsScreen()
            self.results.setParent(self, Qt.WindowType.Window)
            self.results.resize(1000, 760)
            self.results.go_to.connect(self._results_go_to)
        self.results.set_project(self.root)
        self.results.show()
        self.results.raise_()

    def _results_go_to(self, name: str) -> None:
        self.steps.setCurrentRow(ST.NAMES.index(name))
        self.raise_()
        self.activateWindow()

    def open_setup_check(self) -> None:
        """The Check setup window (not modal: the window stays usable while it checks)."""
        from turntable2mesh.app.setupcheck import SetupCheckDialog

        if self.setup_dialog is None:
            self.setup_dialog = SetupCheckDialog(self.colours, self)
            self.setup_dialog.finished.connect(lambda *_: self.refresh_setup_banner())
        self.setup_dialog.show()
        self.setup_dialog.raise_()
        if self.setup_dialog.proc is None:
            self.setup_dialog.open_check()

    def _picker_guard(self, root: Path, command: list) -> str | None:
        """A job on a ring held by an edit in the canvas (or a terminal) waits (picker_lock)."""
        from turntable2mesh.core import picker_lock
        from turntable2mesh.core.project import Project

        if not Project.is_project(root):  # prepare: the project doesn't exist yet
            return None
        return picker_lock.blocks_job(command, picker_lock.open_rings(Project.open(root)))

    def start_prepare(self, root: Path, cmd: list) -> str | None:
        """Prepare a new project (S3) as a job; the project opens when the job settles."""
        why = self.runner.start(root, cmd, gpu=0)
        panel = self.import_screen.new_panel
        if why:
            panel.message.setText(why)
            log.warning("prepare not started: %s", why)
        return why

    def _group_job(self, cmd: list) -> None:
        if self.root is not None:
            why = self.runner.start(self.root, cmd, gpu=None)
            if why:
                log.warning("group not started: %s", why)

    def _settings_changed(self) -> None:
        if self.root is not None:
            self.import_screen.show_overview(overview.load(self.root))
            self.process_screen.load_skipped()
            self.groups_screen.reload()
            self.refresh_steps(self.masks_screen.view)

    def _job_changed(self) -> None:
        """When a job settles, the overview shows what it changed; after `prepare`, the new
        project opens."""
        self.import_screen.new_panel.set_busy(self.runner.busy())
        self.groups_screen.set_busy(self.runner.busy())
        job = self.runner.job
        if job is not None and self.runner.outcome == "running":
            if getattr(self, "_banner_job", None) != id(job):  # a new job: the old news goes
                self._banner_job = id(job)
                self.outcome_banner.clear()
            return
        if not self.runner.outcome or job is None:
            return
        if getattr(self, "_shown_outcome", None) == id(job):
            return
        self._shown_outcome = id(job)
        self._banner_job = id(job)
        self.show_outcome()
        if job.command == "prepare" and overview.is_project(Path(job.project)):
            panel = self.import_screen.new_panel
            if panel.pending_dims:  # prepare has no option for them: written with `set`
                from turntable2mesh.app.lengths import cli_set

                cli_set(Path(job.project), "object.dimensions", panel.pending_dims)
                panel.pending_dims = []
            panel.hide()
            if self.root != Path(job.project).resolve():
                self.open_project(Path(job.project))
                return
        if self.root is not None:
            self.import_screen.show_overview(overview.load(self.root))
            ok = self.runner.outcome == "done" and self.runner.state.exit_code == 0
            self.process_screen.job_ended(ok)  # before the sidebar reads its settings
            self.process_screen.load_skipped()
            self.groups_screen.reload()
            self.refresh_steps(self.masks_screen.view)
        if CF.is_check(job.args):  # Check ended: Make outputs, or the first flagged frame
            if self.root is not None:
                self.masks_screen.reload()
            ok = self.runner.outcome == "done" and self.runner.state.exit_code == 0
            self.process_screen.after_check(ok)

    def show_outcome(self) -> None:
        """The banner for the job that just settled (app/outcome.py), or none."""
        from turntable2mesh.app import outcome as O

        if self.results is not None and self.results.isVisible():
            self.results.refresh()  # what the job made

        r, job = self.runner, self.runner.job
        if job is None:
            return
        root = Path(job.project) if (Path(job.project) / "project.toml").exists() else None
        try:
            b = O.explain(root, job.args, job.started, r.outcome, r.state.exit_code,
                          r.state.errors, job.log)  # fmt: skip
        except Exception:  # noqa: BLE001 - a banner never breaks the window
            log.debug("outcome banner", exc_info=True)
            b = None
        self.outcome_banner.show_banner(b)

    def outcome_fix(self, b) -> None:
        """The banner's fix button: a screen, Check setup, or more time for autofix."""
        from turntable2mesh.app import outcome as O

        if b is None:
            return
        if b.fix == O.SETUP:
            self.open_setup_check()
        elif b.fix == O.MORE_TIME:
            self.allow_more_time(b)
        elif b.fix == "Fix" and b.ring:
            self.open_fix(b.ring, 0, "clicks")
        elif b.fix in ST.NAMES:
            self.steps.setCurrentRow(ST.NAMES.index(b.fix))

    def allow_more_time(self, b) -> str | None:
        """One click (stage 5, owner 2026-12-11): the project's autofix time limit becomes the
        suggested one (`set params.autofix.time_limit_minutes`), then autofix runs again.
        Returns why not, else None."""
        from turntable2mesh.app import outcome as O
        from turntable2mesh.app.lengths import cli_set

        if self.root is None:
            return "no project open"
        n = O.more_time_default(b.minutes)
        ok, msg = cli_set(self.root, "params.autofix.time_limit_minutes", [str(n)])
        if not ok:
            self.statusBar().showMessage(f"Time limit not saved: {msg}", 15000)
            return msg
        why = self.runner.start(self.root, ["autofix", str(self.root), "--force"],
                                gpu=self.process_screen.gpu.currentIndex())  # fmt: skip
        if why:
            self.statusBar().showMessage(f"Mask fixing didn't start: {why}", 15000)
            return why
        self.statusBar().showMessage(f"Limit now {n} min. Running again.", 15000)
        return None

    def open_project(self, folder: Path) -> bool:
        return self.import_screen.open(folder)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.runner.detach()  # a running job keeps running
        self.masks_screen.shutdown()
        self.fix_page.shutdown()  # an open picker keeps running (its own window)
        logging.getLogger("turntable2mesh").removeHandler(self.handler)
        super().closeEvent(event)
