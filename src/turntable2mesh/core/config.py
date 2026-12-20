"""User config: ~/.config/turntable2mesh/config.toml (see config.example.toml)."""

from __future__ import annotations

import logging
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CONFIG_PATH = Path("~/.config/turntable2mesh/config.toml").expanduser()

DEFAULTS: dict[str, Any] = {
    "binaries": {"colmap": "colmap", "exiftool": "exiftool"},
    "masking": {"sam2_model": "sam2.1_hiera_large"},
}


def config_path() -> Path:
    """The config file in use (missing = defaults)."""
    return CONFIG_PATH


def load_config(path: Path | None = None) -> dict[str, Any]:
    """User config merged over DEFAULTS (one level deep). Missing file = defaults."""
    path = path or config_path()
    cfg = {k: dict(v) for k, v in DEFAULTS.items()}
    if path.exists():
        with open(path, "rb") as fh:
            user = tomllib.load(fh)
        for section, values in user.items():
            if isinstance(values, dict):
                cfg.setdefault(section, {}).update(values)
            else:
                cfg[section] = values
    else:
        log.info("no user config at %s; using defaults", path)
    return cfg


# Where docs/INSTALL.md's build scripts install each tool. Used only when the config leaves the
# tool at its default (unset, or the bare program name not found on PATH) and the file is there,
# so a fresh install works without editing the config or PATH; a configured path always wins.
INSTALL_DEFAULTS: dict[str, str] = {
    "colmap": "~/bin/colmap",  # tools/colmap_install.sh's launcher
    "brush": "~/Applications/brush-randbg/app/brush_app",  # tools/brush_build.sh
    "openmvs_dir": "~/Applications/openMVS/install/bin/OpenMVS",  # tools/openmvs_build.sh
}


def install_default(name: str) -> str:
    """The install script's location for `name` when it exists there, else "".
    T2M_NO_INSTALL_DEFAULTS (set by the test suite) turns the lookup off."""
    raw = INSTALL_DEFAULTS.get(name)
    if not raw or os.environ.get("T2M_NO_INSTALL_DEFAULTS"):
        return ""
    p = Path(raw).expanduser()
    return str(p) if p.exists() else ""


def binary(cfg: dict[str, Any], name: str) -> str:
    """Configured path of an external binary, with ~ expanded. A bare default name that isn't on
    PATH falls back to the install script's location (INSTALL_DEFAULTS) when it exists."""
    value = cfg.get("binaries", {}).get(name) or name
    if "/" in value or value.startswith("~"):
        return str(Path(value).expanduser())
    if value == name and shutil.which(value) is None:
        return install_default(name) or value
    return value
