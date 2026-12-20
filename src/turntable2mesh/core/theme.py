"""Design tokens for the desktop app: the repo's neutral theme/default.toml, with an optional
user theme (~/.config/turntable2mesh/theme.toml, same keys, any subset) on top. The user theme
lives outside the repo, so a personal or branded look never enters it."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

DEFAULT_THEME = Path(__file__).resolve().parents[3] / "theme" / "default.toml"
USER_THEME = Path("~/.config/turntable2mesh/theme.toml").expanduser()


def load_theme(default: Path | None = None, user: Path | None = None) -> dict[str, Any]:
    """{"fonts": {...}, "dark": {...}, "light": {...}}: defaults merged with the user theme
    (one level deep, user values win)."""
    default, user = default or DEFAULT_THEME, user or USER_THEME
    theme = tomllib.loads(default.read_text())
    if user.exists():
        for section, values in tomllib.loads(user.read_text()).items():
            if isinstance(values, dict):
                theme.setdefault(section, {}).update(values)
    return theme
