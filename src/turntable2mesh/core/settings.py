"""Project settings that `turntable2mesh set` may change.

Each key is validated before project.toml is touched, and the file is edited in place with its
comments kept (core/tomledit.py). Camera overrides: `[camera]` holds the
override, `[camera.exif]` the EXIF original, written the first time any camera value is
overridden and never changed by `set`. Only a focal_mm override joins the solve's cache key (the
solve and everything after it go stale); model and lens are labels (solve.SOLVE_CAMERA_KEYS).
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from turntable2mesh.core import tomledit
from turntable2mesh.core.project import Project
from turntable2mesh.core.units import parse_length

CAMERA_KEYS = ("model", "lens", "focal_mm")


@dataclass(frozen=True)
class Setting:
    table: str
    key: str
    nargs: tuple[int, int]  # how many values (min, max)
    parse: Callable[[list[str]], Any]  # values -> what's stored; raises ValueError
    help: str


def _length(what: str) -> Callable[[list[str]], Any]:
    def f(vals: list[str]) -> str:
        parse_length(vals[0], what)
        return vals[0].strip()

    return f


def _lengths(vals: list[str]) -> list[str]:
    for v in vals:
        parse_length(v, "object dimension")
    return [v.strip() for v in vals]


def _focal(vals: list[str]) -> float:
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*(mm)?\s*", vals[0])
    if not m or float(m.group(1)) <= 0 or float(m.group(1)) > 2000:
        raise ValueError(f'focal length {vals[0]!r}: give millimetres, e.g. 35 or "35 mm"')
    return float(m.group(1))


def _text(what: str) -> Callable[[list[str]], Any]:
    def f(vals: list[str]) -> str:
        t = " ".join(vals).strip()
        if not t or len(t) > 200 or "\n" in t:
            raise ValueError(f"{what}: one line of text, at most 200 characters")
        return t

    return f


SETTINGS: dict[str, Setting] = {
    s.table + "." + s.key: s
    for s in (
        Setting("turntable", "diameter", (1, 1), _length("turntable diameter"),
                'turntable diameter with a unit, e.g. "19 cm" (the scale reference)'),
        Setting("object", "dimensions", (1, 3), _lengths,
                'one to three outer lengths of the object, the first the longest side, e.g. '
                '"205 mm" "112 mm" (two values: the two longest sides)'),
        Setting("camera", "focal_mm", (1, 1), _focal,
                "focal length override in mm (the EXIF value is kept in [camera.exif])"),
        Setting("camera", "lens", (1, 99), _text("lens"), "lens name override"),
        Setting("camera", "model", (1, 99), _text("camera model"), "camera model override"),
    )
}  # fmt: skip


# --- stage settings: params.<section>.<key> -------------------------------------------------
# The same settings models as `run --set` and the Process screen (core/targets.py), stored in
# project.toml [params.<section>] (the "project" layer). Plus stage sections that are not
# targets, with the stage's own params model (STAGE_SECTIONS).


def _autofix_model():
    from turntable2mesh.stages.autofix import AutofixParams

    return AutofixParams


STAGE_SECTIONS: dict[str, Callable[[], Any]] = {"autofix": _autofix_model}


def param_model(section: str):
    from turntable2mesh.core import targets as T

    for t in T.TARGETS.values():
        if t.section == section and t.built:
            return T.settings_model(t.name)
    if section in STAGE_SECTIONS:
        return STAGE_SECTIONS[section]()
    return None


def param_names() -> list[str]:
    from turntable2mesh.core import targets as T

    out = []
    for t in T.TARGETS.values():
        model = T.settings_model(t.name) if t.section and t.built else None
        if model is not None:
            out += [f"params.{t.section}.{k}" for k in model.model_fields]
    for section, model_fn in STAGE_SECTIONS.items():
        out += [f"params.{section}.{k}" for k in model_fn().model_fields]
    return out


def parse_param(name: str, values: list[str]) -> tuple[str, str, Any]:
    """(section, key, value) for `params.<section>.<key>`, validated by the section's model;
    the value is read as TOML (numbers, true / false, quoted text), else as plain text."""
    import tomllib

    from pydantic import TypeAdapter, ValidationError

    parts = name.split(".")
    model = param_model(parts[1]) if len(parts) == 3 else None
    if model is None or parts[2] not in model.model_fields:
        raise KeyError(f"unknown setting {name!r}; stage settings: params.<section>.<key>, e.g. "
                       "params.mesh.refine (list them with `set` and no name)")  # fmt: skip
    raw = " ".join(values).strip()
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw
    field = model.model_fields[parts[2]]
    try:
        value = TypeAdapter(field.annotation).validate_python(value, strict=False)
    except ValidationError as e:
        raise ValueError(f"{name}: {e.errors()[0]['msg']} (got {raw!r})") from e
    return parts[1], parts[2], value


def exif_originals(project: Project) -> dict[str, Any]:
    """{"model", "lens", "focal_mm"} from frames.json: the most common camera and lens, the
    median focal length. Raises FileNotFoundError before ingest."""
    from turntable2mesh.stages.ingest import load_frames

    frames = load_frames(project).frames
    out: dict[str, Any] = {}
    cams = Counter(f.exif.camera for f in frames if f.exif.camera)
    lenses = Counter(f.exif.lens for f in frames if f.exif.lens)
    focals = [f.exif.focal_mm for f in frames if f.exif.focal_mm]
    if cams:
        out["model"] = cams.most_common(1)[0][0]
    if lenses:
        out["lens"] = lenses.most_common(1)[0][0]
    if focals:
        out["focal_mm"] = float(statistics.median(focals))
    return out


def camera_overrides(project: Project) -> dict[str, Any]:
    """The [camera] overrides that are set (model, lens, focal_mm); {} when none."""
    cam = project.meta.get("camera", {})
    return {k: cam[k] for k in CAMERA_KEYS if k in cam}


def current(project: Project) -> dict[str, Any]:
    """Every settable key's value (None when not set), plus the EXIF originals when recorded."""
    out: dict[str, Any] = {}
    for name, s in SETTINGS.items():
        out[name] = project.meta.get(s.table, {}).get(s.key)
    exif = project.meta.get("camera", {}).get("exif")
    if exif:
        out["camera.exif"] = dict(exif)
    for section, keys in project.meta.get("params", {}).items():
        for k, v in keys.items() if isinstance(keys, dict) else []:
            out[f"params.{section}.{k}"] = v
    return out


def apply(project: Project, name: str, values: list[str] | None) -> dict[str, Any]:
    """Validate and store one setting (values None = remove it); returns what was written.
    Raises KeyError for an unknown name, ValueError for a bad value, FileNotFoundError for a
    camera override before ingest."""
    if name.startswith("params."):
        text = project.project_toml.read_text()
        if values is None:
            section, key = name.split(".")[1:3] if name.count(".") == 2 else ("", "")
            if not section:
                raise KeyError(f"unknown setting {name!r}")
            stored = None
        else:
            section, key, stored = parse_param(name, values)
        text = tomledit.set_key(text, f"params.{section}", key, stored)
        project.project_toml.write_text(text)
        project.meta = Project.open(project.root).meta
        return {name: stored}
    if name not in SETTINGS:
        raise KeyError(f"unknown setting {name!r}; settable: {', '.join(SETTINGS)}, "
                       "params.<section>.<key>")  # fmt: skip
    s = SETTINGS[name]
    stored = None
    if values is not None:
        lo, hi = s.nargs
        if not lo <= len(values) <= hi:
            n = f"{lo}" if lo == hi else f"{lo} to {hi}"
            raise ValueError(f"{name} takes {n} value(s), got {len(values)}")
        stored = s.parse(values)
    text = project.project_toml.read_text()
    written: dict[str, Any] = {name: stored}
    if s.table == "camera" and stored is not None and "exif" not in project.meta.get("camera", {}):
        orig = exif_originals(project)
        for k, v in orig.items():
            text = tomledit.set_key(text, "camera.exif", k, v)
        written["camera.exif"] = orig
    text = tomledit.set_key(text, s.table, s.key, stored)
    project.project_toml.write_text(text)
    reopened = Project.open(project.root)
    project.meta = reopened.meta
    return written
