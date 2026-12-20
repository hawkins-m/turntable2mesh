"""`colmap` export profile (DESIGN.md §4.9): the universal interchange.

60_exports/colmap/
  images/<stem>.jpg        proxy copies (every frame that went into the solve)
  masks/<stem>.jpg.png     COLMAP masks (black = ignored)
  sparse/0/                main model only, as .bin and .txt
  database.db
  manifest.json            provenance roll-up of every stage manifest, the gate, weakly
                           registered / unregistered / excluded frames, capture warnings

Weakly registered frames stay in the model and are listed (decided 2026-11-07). Frames whose
pose disagrees with the solve (the audit's P list) are left out of images/, masks/ and the
model by default and listed in `left_out` with the reason (core/leftout.py; database.db keeps
them, as the solve made it). All paths in the manifest are relative to the export folder or the
project.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from turntable2mesh import __version__
from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import tool
from turntable2mesh.core import events, leftout
from turntable2mesh.core.hashing import atomic_write_json, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    Manifest,
    StageResult,
    UnitOutput,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages import mask, solve, validate
from turntable2mesh.stages.group import load_grouping
from turntable2mesh.stages.ingest import load_frames

log = logging.getLogger(__name__)

NAME = "export"
PROFILE = "colmap"
VERSION = 1


class ColmapExportParams(BaseModel):
    pass


def read_txt_names(project: Project, main_model: str) -> list[str]:
    """Image names in the solve's text copy of the main model."""
    lines = (project.colmap_dir / "txt" / str(main_model) / "images.txt").read_text().splitlines()
    rows = [ln for ln in lines if ln and not ln.startswith("#")]
    return [r.split()[9] for r in rows[0::2]]


def export_dir(project: Project):
    return project.exports_dir / PROFILE


def rollup(project: Project) -> list[dict[str, Any]]:
    """Every stage manifest without its per-file output list (the digest stands for it)."""
    out = []
    for p in sorted(project.manifests_dir.glob("*.json")):
        try:
            m = Manifest.model_validate_json(p.read_text())
        except ValueError:
            continue
        if m.stage == NAME:
            continue
        d = m.model_dump(exclude={"outputs"})
        d["n_outputs"] = len(m.outputs)
        out.append(d)
    return out


def cache_spec(project: Project, colmap_version: str) -> CacheSpec:
    inputs = {
        "solve": upstream_digest(project, solve.NAME),
        "validate": upstream_digest(project, validate.NAME),
    }
    left = leftout.pose_left_out(project)
    if left:  # only then, so a project with nothing left out keeps its key
        inputs["left_out"] = digest(left)
    return CacheSpec(
        stage=NAME,
        unit=PROFILE,
        version=VERSION,
        params=ColmapExportParams(),
        inputs=inputs,
        tools={"colmap": colmap_version},
    )


def run(project: Project, force: bool = False) -> StageResult:
    colmap = tool.colmap_binary(project.config)
    spec = cache_spec(project, tool.version(colmap))

    def body() -> UnitOutput:
        gate = json.loads(validate.gate_path(project).read_text())
        if "main_model" not in gate:
            raise RuntimeError("no main model to export")
        out = export_dir(project)
        if out.exists():
            shutil.rmtree(out)
        (out / "images").mkdir(parents=True)
        (out / "masks").mkdir()
        fi = {f.stem: f for f in load_frames(project).frames}
        left = leftout.pose_left_out(project)
        stems = [s for s in solve.solve_frames(project) if s not in left]
        for k, s in enumerate(stems):
            events.progress(NAME, PROFILE, k, len(stems), "copying images and masks")
            shutil.copy2(project.root / fi[s].proxy, out / "images" / f"{s}.jpg")
            shutil.copy2(mask.colmap_mask(project, s), out / "masks" / f"{s}.jpg.png")
        events.progress(NAME, PROFILE, len(stems), len(stems), "copying images and masks")
        sp = out / "sparse" / "0"
        shutil.copytree(project.colmap_dir / "sparse" / gate["main_model"], sp)
        log_path = project.colmap_dir / "logs" / "export.log"
        in_model = {Path(n).stem for n in read_txt_names(project, gate["main_model"])}
        gone = sorted(s for s in left if s in in_model)
        if gone:  # COLMAP drops the images and their observations; points left unseen go too
            names = out / "left_out.txt"
            names.write_text("".join(f"{s}.jpg\n" for s in gone))
            tmp = out / "sparse" / "deleted"
            tmp.mkdir()
            tool.run(colmap, C.image_deleter(sp, tmp, names), log_path)
            shutil.rmtree(sp)
            tmp.rename(sp)
            names.unlink()
        tool.run(colmap, C.model_converter(sp, sp), log_path)
        shutil.copy2(project.colmap_dir / "database.db", out / "database.db")
        g = load_grouping(project)
        frames = load_frames(project)
        unsolved = {r.id: r.frames for r in g.rings if not r.solve}
        manifest = {
            "profile": PROFILE,
            "project": project.name,
            "software": f"turntable2mesh {__version__}",
            "exported": datetime.now().isoformat(timespec="seconds"),
            "gate": gate["gate"],
            "images": len(stems),
            "registered": gate["registered"],
            "well_registered": gate["well_registered"],
            "mean_reproj_px": gate["mean_reproj_px"],
            "weakly_registered": gate["weakly_registered"],
            "unregistered": gate["unregistered"],
            "excluded": g.excluded,
            "left_out": left,
            "not_solved_rings": unsolved,
            "rings": {r.id: r.frames for r in g.rings if r.solve},
            "capture_warnings": frames.warning_counts,
            "stages": rollup(project),
        }
        atomic_write_json(out / "manifest.json", manifest)
        log.info(
            "export colmap: %d images, model %s -> %s",
            len(stems),
            gate["main_model"],
            project.rel(out),
        )
        return UnitOutput(
            paths=[out],
            summary={
                "images": len(stems),
                "left_out": sorted(left),
                "registered": gate["registered"],
                "gate_pass": gate["gate"]["pass"],
            },
            warnings=[] if gate["gate"]["pass"] else ["exported a model that fails the gate"],
        )

    return run_cached(project, spec, body, force=force)
