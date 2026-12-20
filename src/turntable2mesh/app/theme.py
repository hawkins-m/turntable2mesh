"""Theme tokens (core/theme.py: theme/default.toml + the user's ~/.config/turntable2mesh/theme.toml)
applied to Qt: a palette for native widgets and one style sheet generated from the same tokens."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from turntable2mesh.core.theme import DEFAULT_THEME, load_theme

log = logging.getLogger(__name__)
NO_USER_THEME = Path("/nonexistent/turntable2mesh-theme.toml")


def tokens(user: Path | None = None, mode: str = "dark", use_user: bool = True) -> dict[str, Any]:
    """{"fonts": {...}, **colours of `mode`}; use_user=False gives the repo's neutral theme."""
    t = load_theme(DEFAULT_THEME, user if use_user else NO_USER_THEME)
    return {"fonts": t.get("fonts", {}), **t[mode]}


UI_PT = 9  # Blender-like density (owner, 2026-12-11): 9 pt type, rows about 22 px


def font(family: str, size: int = UI_PT, fallback: str = "Sans Serif") -> QFont:
    families = set(QFontDatabase.families())
    if family not in families:
        log.info("font %r not installed, using %r", family, fallback)
        family = fallback
    return QFont(family, size)


def palette(c: dict[str, Any]) -> QPalette:
    p = QPalette()
    for role, key in (
        (QPalette.ColorRole.Window, "bg"),
        (QPalette.ColorRole.Base, "surface"),
        (QPalette.ColorRole.AlternateBase, "bg"),
        (QPalette.ColorRole.Button, "surface"),
        (QPalette.ColorRole.WindowText, "text"),
        (QPalette.ColorRole.Text, "text"),
        (QPalette.ColorRole.ButtonText, "text"),
        (QPalette.ColorRole.PlaceholderText, "text_dim"),
        (QPalette.ColorRole.Highlight, "accent"),
        (QPalette.ColorRole.HighlightedText, "on_accent"),
        (QPalette.ColorRole.ToolTipBase, "surface"),
        (QPalette.ColorRole.ToolTipText, "text"),
        (QPalette.ColorRole.Link, "accent_text"),
    ):
        p.setColor(role, QColor(c[key]))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(c["text_dim"]))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(c["text_dim"]))
    return p


def style_sheet(c: dict[str, Any]) -> str:
    mono = c["fonts"].get("mono", "monospace")
    head = QColor(c["surface"]).lighter(112).name()  # a panel's header strip
    dark = QColor(c["bg"]).darker(125).name()  # behind the image, as Blender's viewport
    cap = QColor(c["surface"]).lighter(135).name()  # key caps in the status bar
    return f"""
    QWidget {{ background: {c["bg"]}; color: {c["text"]}; }}
    QListWidget#steps {{ background: {c["surface"]}; border: none;
        border-right: 1px solid {c["border"]}; padding: 6px 0; outline: 0; }}
    QListWidget#steps::item {{ padding-left: 16px; border-left: 3px solid transparent; }}
    QListWidget#steps::item:selected {{ background: {c["bg"]}; color: {c["accent_text"]};
        border-left: 3px solid {c["accent"]}; }}
    QListWidget#steps::item:disabled {{ color: {c["text_dim"]}; }}
    QLabel#title {{ font-size: 11pt; font-weight: 700; }}
    QLabel#dim, QLabel#placeholder {{ color: {c["text_dim"]}; }}
    QLabel#problem {{ color: {c["warn"]}; }}
    QPushButton {{ background: {c["surface"]}; border: 1px solid {c["border"]}; border-radius: 4px;
        padding: 3px 10px; }}
    QPushButton:hover {{ border-color: {c["accent"]}; }}
    QPushButton#primary {{ background: {c["accent"]}; color: {c["on_accent"]}; border: none; }}
    QPushButton#secondary {{ padding: 3px 10px; font-size: 9pt; color: {c["text_dim"]}; }}
    QFrame#toolrail {{ background: {c["surface"]}; border: 1px solid {c["border"]};
        border-right: none; }}
    QFrame#railsep {{ color: {c["border"]}; background: {c["border"]}; max-height: 1px; }}
    QToolButton#tool {{ background: transparent; border: 1px solid transparent; border-radius: 4px;
        padding: 4px; }}
    QToolButton#tool:hover {{ border-color: {c["accent"]}; }}
    QToolButton#tool:checked {{ background: {c["accent"]}; border-color: {c["accent"]}; }}
    QToolButton#tool:disabled {{ background: transparent; }}
    QLabel#hint {{ color: {c["text_dim"]}; background: {c["surface"]}; padding: 3px 8px;
        border: 1px solid {c["border"]}; border-top: none; }}
    QLabel#zoomreadout {{ font-family: "{c["fonts"].get("mono", "monospace")}"; }}
    QListWidget#filmstrip {{ background: {c["surface"]}; border: 1px solid {c["border"]}; }}
    QPushButton:disabled, QPushButton#primary:disabled {{ background: {c["surface"]};
        color: {c["text_dim"]}; border: 1px solid {c["border"]}; }}
    QTableWidget {{ background: {c["surface"]}; gridline-color: {c["border"]};
        border: 1px solid {c["border"]}; selection-background-color: {c["accent"]};
        selection-color: {c["on_accent"]}; }}
    QHeaderView::section {{ background: {c["bg"]}; color: {c["text_dim"]}; border: none;
        border-bottom: 1px solid {c["border"]}; padding: 4px 6px; }}
    QPlainTextEdit#log {{ background: {c["surface"]}; border: 1px solid {c["border"]};
        font-family: "{mono}"; font-size: 9pt; }}
    QDockWidget::title {{ background: {c["surface"]}; padding: 4px 8px; color: {c["text_dim"]}; }}
    QStatusBar {{ color: {c["text_dim"]}; }}
    QWidget#jobpanel {{ background: {c["surface"]}; border-top: 1px solid {c["border"]}; }}
    QWidget#jobpanel QLabel {{ background: transparent; }}
    QLabel#jobcmd {{ font-family: "{mono}"; }}
    QProgressBar {{ background: {c["bg"]}; border: 1px solid {c["border"]}; border-radius: 3px;
        text-align: center; color: {c["text"]}; height: 14px; }}
    QProgressBar::chunk {{ background: {c["warm"]}; border-radius: 2px; }}
    QFrame#panel {{ background: {c["surface"]}; border: 1px solid {c["border"]};
        border-radius: 4px; }}
    QFrame#panel QLabel, QFrame#panel QCheckBox, QFrame#panel QWidget#sizes,
        QFrame#panel QWidget#lengths {{ background: transparent; }}
    QLabel#subtitle {{ font-size: 9.5pt; font-weight: 600; }}
    QLabel#stepline {{ color: {c["text_dim"]}; padding: 0 0 4px 0; }}
    QLabel#spinner {{ font-family: "{mono}"; font-weight: 600; }}
    QToolButton#more {{ background: {c["surface"]}; border: 1px solid {c["border"]};
        border-radius: 4px; padding: 5px 10px; color: {c["text_dim"]}; }}
    QToolButton#more:hover {{ border-color: {c["accent"]}; }}
    QLineEdit {{ background: {c["bg"]}; border: 1px solid {c["border"]}; border-radius: 4px;
        padding: 2px 5px; selection-background-color: {c["accent"]}; }}
    QLineEdit:focus {{ border-color: {c["accent"]}; }}
    QCheckBox {{ spacing: 8px; }}
    QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {c["text_dim"]};
        border-radius: 3px; background: {c["bg"]}; }}
    QCheckBox::indicator:checked {{ background: {c["accent"]}; border-color: {c["accent"]}; }}
    QCheckBox::indicator:hover {{ border-color: {c["accent"]}; }}
    QComboBox {{ background: {c["surface"]}; border: 1px solid {c["border"]}; border-radius: 4px;
        padding: 2px 6px; }}
    QSpinBox, QDoubleSpinBox {{ padding: 1px 4px; }}
    QToolButton#logtoggle {{ background: {c["surface"]}; border: none; padding: 2px 8px;
        color: {c["text_dim"]}; }}
    QFrame#jobrow {{ background: {c["surface"]}; border-top: 1px solid {c["border"]}; }}
    QFrame#problemrow {{ background: {c["surface"]}; }}
    QFrame#problemrow QLabel {{ background: transparent; }}
    QFrame#header {{ background: {c["surface"]}; border-bottom: 1px solid {c["border"]}; }}
    QFrame#header QLabel {{ background: transparent; }}
    QFrame#header QComboBox {{ padding: 1px 6px; }}
    QFrame#header QToolButton {{ background: transparent; border: 1px solid transparent;
        border-radius: 3px; padding: 1px 4px; }}
    QFrame#header QToolButton:hover {{ border-color: {c["accent"]}; }}
    QFrame#header QToolButton:checked {{ background: {c["accent"]}; color: {c["on_accent"]}; }}
    QLabel#regiontitle {{ font-weight: 700; font-size: 11pt; padding-right: 4px; }}
    QToolButton#panelhead {{ background: {head}; border: none; border-radius: 3px;
        padding: 3px 6px; font-weight: 600; text-align: left; color: {c["text"]}; }}
    QFrame#panelbody {{ background: {c["surface"]}; border: none; }}
    QFrame#panelbody QLabel, QFrame#panelbody QCheckBox, QFrame#panelbody QWidget#editbar,
        QFrame#panelbody QFrame#reviewbox, QFrame#panelbody QFrame#warnbar
        {{ background: transparent; }}
    QWidget#props, QScrollArea#propsscroll {{ background: {c["bg"]}; }}
    QFrame#viewport {{ background: {dark}; border: none; }}
    QSplitter::handle {{ background: {c["border"]}; }}
    QSplitter::handle:horizontal {{ width: 3px; }}
    QSplitter::handle:vertical {{ height: 3px; }}
    QLabel#keycap {{ background: {cap}; color: {c["text"]}; border-radius: 3px;
        padding: 0 4px; font-family: "{mono}"; font-size: 8.5pt; }}
    QLabel#hinttext {{ color: {c["text_dim"]}; background: transparent; }}
    QWidget#hintbar, QWidget#hintpair {{ background: transparent; }}
    QStatusBar {{ background: {c["surface"]}; border-top: 1px solid {c["border"]}; }}
    QStatusBar QLabel {{ background: transparent; }}
    QStatusBar::item {{ border: none; }}
    """


STATE_COLOUR = {"done": "ok", "older code": "text_dim", "stale": "warn", "running": "warm",
                "died": "error",
                "failed": "error", "cancelled": "warn", "unreadable": "error"}  # fmt: skip


def apply(app: QApplication, c: dict[str, Any]) -> None:
    app.setStyle("Fusion")  # same look on Wayland and X11, honours the palette
    app.setPalette(palette(c))
    app.setFont(font(c["fonts"].get("ui", "Sans Serif")))
    app.setStyleSheet(style_sheet(c))
