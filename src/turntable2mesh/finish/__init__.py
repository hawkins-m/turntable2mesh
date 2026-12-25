"""The finishing stage's geometry and image steps (stages/finish.py runs them): a working mesh, its
UV atlas, the colour bake from the OpenMVS texture and the UV layout picture. The normal map is
baked by Blender, run as a separate program (normal_bake.py is the script it runs).

The geometry libraries (Open3D, xatlas) are an optional extra: `uv sync --extra finish`.
"""

from __future__ import annotations

import importlib.util

LIBS = ("open3d", "xatlas")
EXTRA_HINT = "install the finishing extra: `uv sync --extra finish` (Open3D and xatlas)"


def missing_libs() -> list[str]:
    """The extra's libraries that aren't installed, found without importing them (Open3D takes
    seconds): `run` asks before it starts, and `doctor` lists them."""
    out = []
    for name in LIBS:
        try:
            present = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            present = False
        if not present:
            out.append(name)
    return out


def require_libs() -> None:
    """Raise ImportError with the install hint when Open3D or xatlas is missing."""
    missing = []
    for name in LIBS:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise ImportError(f"{', '.join(missing)} not installed: {EXTRA_HINT}")
