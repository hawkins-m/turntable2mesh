"""Targets and presets.

Every output is a **target** that a run switches on or off, with its own settings. The repo ships
neutral defaults only (each target's settings model). A **preset** is a named set of targets and
settings in `~/.config/turntable2mesh/presets/<name>.toml`, outside the repo:

    description = "COLMAP export and an OpenMVS mesh"
    targets = ["colmap", "mesh"]
    [settings.mesh]
    mask_mode = "nearest"

Settings resolve in four layers, later ones winning: the repo's defaults, the preset, the project
(`project.toml [params.<section>]`, fixes for that scan), then command-line options
(`--set target.key=value`). Each resolved value records the layer it came from. The resolved
settings are applied to the opened project in memory (its `[params.<section>]`), so the stages
read them as usual and their cache keys follow; project.toml is never written.

No `--targets`, `--preset` or `--set` means today's `run`: the COLMAP export only.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

LAYERS = ("default", "preset", "project", "command line")
DEFAULT_TARGETS = ("colmap",)


@dataclass(frozen=True)
class Target:
    name: str
    title: str
    section: str | None  # project.toml [params.<section>] its stage reads; None: no settings
    # built first when missing or stale: "fullres", or another target (added to the run's
    # targets before this one by `resolve`, e.g. finish's mesh)
    needs: tuple[str, ...] = ()
    verified: bool = True  # tested end to end with the tool it is for
    built: bool = True  # False: listed, not available yet


TARGETS: dict[str, Target] = {
    t.name: t
    for t in (
        Target("colmap", "COLMAP export (60_exports/colmap/)", None),
        Target("mesh", "OpenMVS textured mesh (60_exports/mesh-openmvs/)", "mesh", ("fullres",)),
        Target("splat", "Brush Gaussian splat (60_exports/splat-brush/)", "splat", ("fullres",)),
        Target(
            "photocatch", "PhotoCatch package (60_exports/photocatch/)", "photocatch", ("fullres",)
        ),  # fmt: skip
        Target(
            "realityscan",
            "RealityScan package (60_exports/realityscan/)",
            "realityscan",
            ("fullres",),
            verified=False,
        ),
        Target(
            "finish", "Finished asset (60_exports/finish/)", "finish", ("fullres", "mesh")
        ),  # fmt: skip
        Target("postshot", "Postshot package", None, verified=False, built=False),
    )
}


def settings_model(name: str) -> type[BaseModel] | None:
    """The target's settings model (neutral defaults); None for a target without settings."""
    if name == "mesh":
        from turntable2mesh.stages.mesh import MeshParams

        return MeshParams
    if name == "splat":
        from turntable2mesh.stages.splat import SplatParams

        return SplatParams
    if name == "photocatch":
        from turntable2mesh.exporters.photocatch import PhotocatchParams

        return PhotocatchParams
    if name == "realityscan":
        from turntable2mesh.exporters.realityscan import RealityscanParams

        return RealityscanParams
    if name == "finish":
        from turntable2mesh.stages.finish import FinishParams

        return FinishParams
    return None


class TargetError(ValueError):
    pass


# --- presets ---------------------------------------------------------------------------------


def presets_dir() -> Path:
    from turntable2mesh.core import config

    return config.CONFIG_PATH.parent / "presets"


@dataclass
class Preset:
    name: str
    path: Path | None
    description: str = ""
    targets: list[str] = field(default_factory=list)
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)


def parse_preset(name: str, text: str, path: Path | None = None) -> Preset:
    try:
        d = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise TargetError(f"preset {name!r}: {e}") from e
    unknown = set(d) - {"description", "targets", "settings"}
    if unknown:
        raise TargetError(f"preset {name!r}: unknown keys {sorted(unknown)} (description, "
                          "targets, settings)")  # fmt: skip
    targets = d.get("targets", [])
    if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
        raise TargetError(f"preset {name!r}: targets must be a list of names")
    settings = d.get("settings", {})
    if not isinstance(settings, dict) or not all(isinstance(v, dict) for v in settings.values()):
        raise TargetError(f"preset {name!r}: [settings.<target>] tables only")
    return Preset(name, path, str(d.get("description", "")), list(targets), settings)


def load_preset(name: str) -> Preset:
    if not name or "/" in name or name.startswith("."):
        raise TargetError(f"preset name {name!r}: a plain name, as in presets/<name>.toml")
    p = presets_dir() / f"{name}.toml"
    if not p.is_file():
        have = list_presets()
        raise TargetError(f"no preset {name!r} in {presets_dir()}"
                          + (f" (there: {', '.join(have)})" if have else ""))  # fmt: skip
    return parse_preset(name, p.read_text(), p)


def list_presets() -> list[str]:
    d = presets_dir()
    return sorted(p.stem for p in d.glob("*.toml")) if d.is_dir() else []


# --- resolving -------------------------------------------------------------------------------


def parse_targets(text: str) -> list[str]:
    names = [t.strip() for t in text.split(",") if t.strip()]
    if not names:
        raise TargetError("--targets needs at least one name")
    return names


def parse_sets(items: list[str]) -> dict[str, dict[str, Any]]:
    """`target.key=value` options; values read as TOML (numbers, true / false, quoted strings),
    else taken as plain text."""
    out: dict[str, dict[str, Any]] = {}
    for it in items:
        left, sep, raw = it.partition("=")
        tname, dot, key = left.strip().partition(".")
        if not sep or not dot or not tname or not key:
            raise TargetError(f"--set {it!r}: use target.key=value (e.g. photocatch.fmt=jpeg)")
        try:
            value = tomllib.loads(f"v = {raw.strip()}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw.strip()
        out.setdefault(tname, {})[key] = value
    return out


@dataclass
class Resolved:
    targets: list[str]
    targets_from: str  # default / preset / command line
    preset: str | None
    preset_path: str | None
    # target -> key -> {"value": v, "from": layer}
    settings: dict[str, dict[str, dict[str, Any]]]

    def record(self) -> dict[str, Any]:
        return {"targets": self.targets, "targets_from": self.targets_from,
                "preset": self.preset, "preset_path": self.preset_path,
                "settings": self.settings}  # fmt: skip

    def describe(self) -> list[str]:
        """Plain lines for the console: targets, then every setting not at its default."""
        src = f"preset {self.preset}" if self.targets_from == "preset" else self.targets_from
        lines = [f"targets: {', '.join(self.targets)} (from {src})"]
        for t, keys in self.settings.items():
            changed = [f"{k}={v['value']!r} ({v['from']})" for k, v in keys.items()
                       if v["from"] != "default"]  # fmt: skip
            if changed:
                lines.append(f"  {t}: " + ", ".join(changed))
        return lines


def _check_names(names: list[str], what: str) -> None:
    for n in names:
        if n not in TARGETS:
            raise TargetError(f"{what}: unknown target {n!r} (targets: {', '.join(TARGETS)})")
        if not TARGETS[n].built:
            raise TargetError(f"{what}: {n} is listed but not built yet (unverified)")


def with_needs(names: list[str]) -> list[str]:
    """`names` with every target they need placed before them (finish -> mesh, finish): a
    finished asset is made from the mesh, so choosing finish makes the mesh first anyway (its
    settings then come from the layers like any chosen target's; `--set mesh.…` is allowed)."""
    out: list[str] = []
    for n in names:
        for d in TARGETS[n].needs:
            if d in TARGETS and d not in out:
                out.append(d)
        if n not in out:
            out.append(n)
    return out


def resolve(project_params: dict[str, dict[str, Any]], targets: list[str] | None = None,
            preset: Preset | None = None,
            sets: dict[str, dict[str, Any]] | None = None) -> Resolved:  # fmt: skip
    """The targets of a run and every setting with the layer it came from.
    `project_params` is project.toml's [params] table."""
    sets = sets or {}
    if targets is not None:
        chosen, src = list(targets), "command line"
    elif preset is not None and preset.targets:
        chosen, src = list(preset.targets), "preset"
    else:
        chosen, src = list(DEFAULT_TARGETS), "default"
    _check_names(chosen, "targets")
    chosen = with_needs(chosen)
    if preset is not None:
        _check_names(list(preset.settings), f"preset {preset.name}")
    _check_names(list(sets), "--set")
    for t in sets:
        if t not in chosen:
            raise TargetError(f"--set {t}.…: {t} is not one of this run's targets "
                              f"({', '.join(chosen)})")  # fmt: skip
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for t in chosen:
        model = settings_model(t)
        if model is None:
            extra = (preset.settings.get(t) if preset else None) or sets.get(t)
            if extra:
                raise TargetError(f"{t} has no settings")
            out[t] = {}
            continue
        sec = TARGETS[t].section
        layers = [
            ("default", model().model_dump(mode="json")),
            ("preset", (preset.settings.get(t, {}) if preset else {})),
            ("project", dict(project_params.get(sec, {}))),
            ("command line", sets.get(t, {})),
        ]
        fields = set(model.model_fields)
        for layer, vals in layers[1:]:
            bad = sorted(set(vals) - fields) if layer != "project" else []
            if bad:
                raise TargetError(f"{t}: unknown setting(s) {bad} in the {layer} "
                                  f"(settings: {', '.join(sorted(fields))})")  # fmt: skip
        merged: dict[str, dict[str, Any]] = {}
        for layer, vals in layers:
            for k, v in vals.items():
                merged[k] = {"value": v, "from": layer}
        try:  # every value valid for the stage
            model(**{k: v["value"] for k, v in merged.items() if k in fields})
        except ValidationError as e:
            raise TargetError(f"{t}: {e.errors()[0]['loc']}: {e.errors()[0]['msg']}") from e
        out[t] = merged
    return Resolved(chosen, src, preset.name if preset else None,
                    str(preset.path) if preset and preset.path else None, out)  # fmt: skip


def apply(project, res: Resolved) -> None:
    """The resolved settings onto the opened project, in memory only (`Project.run_overlay`,
    which `Project.params` reads on top of project.toml and `save_meta` never writes), so each
    stage's params_for reads them and its cache key follows."""
    overlay: dict[str, dict[str, Any]] = {}
    for t, keys in res.settings.items():
        sec = TARGETS[t].section
        if sec is None:
            continue
        # the resolved values already rank project over preset
        over = {k: v["value"] for k, v in keys.items() if v["from"] != "default"}
        if over:
            overlay[sec] = over
    project.run_overlay = overlay


def record_run(project, res: Resolved) -> Path:
    """The run's resolved targets and settings, each with its layer, next to the run's log
    (50_reports/logs/run-targets-<time>.json) and in the project log (debug: the console
    output of a run without the new options stays as before). Not a stage output."""
    from datetime import datetime

    from turntable2mesh.core.hashing import atomic_write_json

    d = project.reports_dir / "logs"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = d / f"run-targets-{stamp}.json"
    k = 2
    while path.exists():  # two runs in one second
        path = d / f"run-targets-{stamp}-{k}.json"
        k += 1
    atomic_write_json(path, res.record() | {"time": datetime.now().isoformat(timespec="seconds")})
    log.debug("run targets: %s (from %s)%s; recorded in %s", ", ".join(res.targets),
             res.targets_from, f", preset {res.preset}" if res.preset else "",
             project.rel(path))  # fmt: skip
    return path
