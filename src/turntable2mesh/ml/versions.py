"""Library versions for the GPU stages' manifest summaries.

Recorded for the record only: they are not part of any cache key, so an upgrade marks nothing
stale. Read without importing torch (the parent process never imports it; GPU work runs in a
subprocess from the same venv): torch and torchvision from their generated version.py files,
the SAM 2 commit from the install's PEP 610 record (direct_url.json).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
from importlib import metadata
from pathlib import Path

log = logging.getLogger(__name__)


def _version_file(package: str) -> dict[str, str]:
    """Plain string assignments in <package>/version.py, parsed, not imported."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return {}
    if spec is None or not spec.submodule_search_locations:
        return {}
    path = Path(next(iter(spec.submodule_search_locations))) / "version.py"
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return {}
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for t in targets:
                if isinstance(t, ast.Name):
                    out[t.id] = value.value
    return out


def sam2_rev() -> str | None:
    """The git commit SAM 2 was installed from, or None (not installed, or not from git)."""
    try:
        raw = metadata.distribution("sam-2").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    try:
        return json.loads(raw).get("vcs_info", {}).get("commit_id")
    except ValueError:
        return None


def ml_versions(sam2: bool = False) -> dict[str, str | None]:
    """{"torch", "torchvision", "hip"} (+ "sam2_rev" when `sam2`); None where unknown."""
    t = _version_file("torch")
    v = _version_file("torchvision")
    out: dict[str, str | None] = {
        "torch": t.get("__version__"),
        "torchvision": v.get("__version__"),
        "hip": t.get("hip"),
    }
    if sam2:
        out["sam2_rev"] = sam2_rev()
    return out
