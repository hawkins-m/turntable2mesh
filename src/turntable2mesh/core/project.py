"""Project folder model (DESIGN.md §6)."""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import tomli_w

from turntable2mesh.core.config import load_config

log = logging.getLogger(__name__)

PROJECT_FORMAT = 1


class ProjectError(RuntimeError):
    pass


@dataclass
class Project:
    root: Path
    meta: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    # --- layout -----------------------------------------------------------------------
    @property
    def project_toml(self) -> Path:
        return self.root / "project.toml"

    @property
    def sources_json(self) -> Path:
        return self.root / "sources.json"

    @property
    def frames_json(self) -> Path:
        return self.root / "frames.json"

    @property
    def grouping_toml(self) -> Path:
        return self.root / "grouping.toml"

    @property
    def prompts_dir(self) -> Path:
        return self.root / "prompts"

    @property
    def source_copy_dir(self) -> Path:
        return self.root / "00_source"

    @property
    def proxy_dir(self) -> Path:
        return self.root / "10_proxy"

    @property
    def ml_dir(self) -> Path:
        return self.root / "10_proxy" / "ml"

    @property
    def masks_dir(self) -> Path:
        return self.root / "20_masks"

    @property
    def colmap_dir(self) -> Path:
        return self.root / "40_colmap"

    @property
    def reports_dir(self) -> Path:
        return self.root / "50_reports"

    @property
    def exports_dir(self) -> Path:
        return self.root / "60_exports"

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"

    @property
    def name(self) -> str:
        return self.meta.get("project", {}).get("name", self.root.name)

    @property
    def source_folder(self) -> Path:
        return Path(self.meta["source"]["folder"])

    def rel(self, path: Path) -> str:
        """Path relative to the project root (manifests never hold absolute paths)."""
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    def params(self, stage: str) -> dict[str, Any]:
        """Per-project parameter overrides for a stage ([params.<stage>] in project.toml), with
        a run's resolved target settings on top (core/targets.py; in memory, never saved)."""
        overlay = getattr(self, "run_overlay", None) or {}
        return dict(self.meta.get("params", {}).get(stage, {})) | dict(overlay.get(stage, {}))

    def project_params(self) -> dict[str, dict[str, Any]]:
        """project.toml's [params] table as written (no run overlay)."""
        return {k: dict(v) for k, v in self.meta.get("params", {}).items() if isinstance(v, dict)}

    # --- create / open ------------------------------------------------------------------
    @classmethod
    def create(cls, root: Path, source_folder: Path, copy: bool = False) -> Project:
        root = root.expanduser().resolve()
        source_folder = source_folder.expanduser().resolve()
        if (root / "project.toml").exists():
            raise ProjectError(f"{root} is already a project")
        if root == source_folder or source_folder in root.parents:
            raise ProjectError("the project folder can't be inside the photo folder")
        meta = {
            "project": {
                "name": root.name,
                "format": PROJECT_FORMAT,
                "created": datetime.now().isoformat(timespec="seconds"),
                "capture_mode": "turntable",
            },
            "source": {"folder": str(source_folder), "copy": copy},
            "params": {},
        }
        root.mkdir(parents=True, exist_ok=True)
        (root / "project.toml").write_text(tomli_w.dumps(meta))
        log.info("created project %s", root)
        return cls.open(root)

    @classmethod
    def open(cls, root: Path) -> Project:
        root = root.expanduser().resolve()
        path = root / "project.toml"
        if not path.exists():
            raise ProjectError(f"{root} is not a project (no project.toml)")
        with open(path, "rb") as fh:
            meta = tomllib.load(fh)
        fmt = meta.get("project", {}).get("format")
        if fmt != PROJECT_FORMAT:
            raise ProjectError(f"{path}: project format {fmt}, expected {PROJECT_FORMAT}")
        return cls(root=root, meta=meta, config=load_config())

    @staticmethod
    def is_project(path: Path) -> bool:
        return (path.expanduser() / "project.toml").exists()

    def turntable_diameter(self) -> dict | None:
        """{"text": as entered, "mm": normalised} from [turntable] diameter in project.toml,
        or None when it isn't set (the no-aids path runs without it). Raises ValueError for
        a value without a known unit."""
        from turntable2mesh.core.units import parse_length

        text = self.meta.get("turntable", {}).get("diameter")
        if text in (None, ""):
            return None
        return {"text": str(text), "mm": parse_length(str(text), "turntable diameter")}

    def set_turntable_diameter(self, text: str) -> dict:
        """Validate and store [turntable] diameter in project.toml."""
        from turntable2mesh.core.units import parse_length

        mm = parse_length(text, "turntable diameter")
        self.meta.setdefault("turntable", {})["diameter"] = text.strip()
        self.save_meta()
        return {"text": text.strip(), "mm": mm}

    def object_dimensions(self) -> list[dict]:
        """[{"text", "mm"}] from [object] dimensions in project.toml: one to three lengths with
        units, the outer size of the smallest box the object fits in (DESIGN.md §4.8). [] when not
        set. Raises ValueError for a bad unit, a non-list or more than three."""
        from turntable2mesh.core.units import parse_length

        raw = self.meta.get("object", {}).get("dimensions")
        if raw in (None, "", []):
            return []
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list) or not 1 <= len(raw) <= 3:
            raise ValueError(
                '[object] dimensions: one to three lengths, e.g. ["21 cm"] or '
                '["21 cm", "12 cm", "4.5 cm"]'
            )
        return [{"text": str(t), "mm": parse_length(str(t), "object dimension")} for t in raw]

    def save_meta(self) -> None:
        self.project_toml.write_text(tomli_w.dumps(self.meta))
