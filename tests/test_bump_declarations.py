"""Every stage-version bump declares its output effect in the same commit (project rule):
this fails for a stage whose versions 2..VERSION aren't all in core/effects.py."""

from __future__ import annotations

import importlib
import pkgutil

import turntable2mesh.exporters
import turntable2mesh.stages
from turntable2mesh.core import effects


def _stage_modules():
    for pkg in (turntable2mesh.stages, turntable2mesh.exporters):
        for info in pkgutil.iter_modules(pkg.__path__):
            mod = importlib.import_module(f"{pkg.__name__}.{info.name}")
            if isinstance(getattr(mod, "VERSION", None), int) and hasattr(mod, "NAME"):
                yield mod


def test_every_bump_is_declared():
    missing, seen = [], 0
    for mod in _stage_modules():
        seen += 1
        unit = getattr(mod, "PROFILE", None)
        for v in range(2, mod.VERSION + 1):
            if not effects.is_declared(mod.NAME, unit, v):
                missing.append(f"{mod.__name__}: {mod.NAME} v{v}")
    assert seen >= 15  # the scan finds the stage modules
    assert not missing, "declare these in core/effects.py EFFECTS: " + ", ".join(missing)


def test_an_undeclared_bump_reads_may(tmp_path):
    from turntable2mesh.core.project import Project

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "p", tmp_path / "photos")
    assert not effects.is_declared("nosuch", None, 2)
    assert effects.bump_effect(proj, "nosuch", None, 1, 2) == ("may", ["v2 effect not declared"])
