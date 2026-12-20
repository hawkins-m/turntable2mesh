"""Mesh (DESIGN.md §4.10): a textured mesh from the full-resolution export, with OpenMVS on the CPU.

OpenMVS is AGPL-3.0: it is run as separate programs found through `[binaries] openmvs_dir` in
the user config or the TURNTABLE2MESH_OPENMVS environment variable (the folder holding
InterfaceCOLMAP, DensifyPointCloud, ...), never linked, vendored or bundled. Build notes:
docs/INSTALL.md §3b.

Stages, one manifest each, unit = the mask mode (`[params.mesh] mask_mode`, the full-res
export's `mask_upsample` it was made with), all in 60_exports/mesh-openmvs/<mode>/:
  mesh_import       colmap/ (text model, images linked), masks/<stem>.mask.png, scene.mvs
  mesh_densify      dense.mvs, dense.ply           (masks honoured: label 0 ignored)
  mesh_reconstruct  mesh.ply
  mesh_refine       refined.ply                    (on by default, image level 2)
  mesh_texture      textured.obj / .mtl / atlas PNG(s), made in texture/ from image copies
                    capped at texture_max_image_px (TextureMesh loads every view's image at
                    full file size; R2's 61 MP images peak near the RAM limit)
  mesh_scale        scale.json, textured_scaled.obj (stages/scale.py; OBJ export only)
Then summary.json (that mode) and 60_exports/mesh-openmvs/latest.json, which always describes
the configured mode's mesh, written last.

While an OpenMVS stage runs it keeps a running record, manifests/running/<stage>.<unit>.json
(PID and its start ticks, started, step, log), and a machine-wide entry under the user cache;
`turntable2mesh status` reads them. A stage refuses to start while another OpenMVS stage is live
on this machine, or when free RAM is below its predicted peak x [params.mesh] ram_margin (1.10;
RAM_MODEL: fitted to the measured peaks by input size; detached jobs wait for RAM). The mesh is in
the solve's units; mesh_scale gives it real-world size when the project has a scale source
(markers, [turntable] diameter, [object] dimensions), and summary.json / latest.json then name
the scaled mesh (units = "mm") and its scale_source.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from turntable2mesh.core import events, memguard
from turntable2mesh.core.durations import fmt_duration
from turntable2mesh.core.hashing import atomic_write_json, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.resources import free_ram_gb  # noqa: F401 - the guard's reading; tests patch it here
from turntable2mesh.core.running import (  # noqa: F401 - re-exported for callers and tests
    is_live,
    pid_start_ticks,
    record_state,
    running_dir,
    running_records,
)
from turntable2mesh.core.stage import (
    CacheSpec,
    NeedsInput,
    StageResult,
    UnitOutput,
    accepted_digests,
    load_manifest,
    manifest_path,
    run_cached,
    upstream_digest,
)
from turntable2mesh.exporters import fullres

log = logging.getLogger(__name__)

VERSION = 1
STAGES = ("mesh_import", "mesh_densify", "mesh_reconstruct", "mesh_refine", "mesh_texture")
ENV = "TURNTABLE2MESH_OPENMVS"
CONFIG_KEY = "[binaries] openmvs_dir"
TOOLS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh")

# RAM guard: each OpenMVS stage's predicted peak (GiB) is
# max(floor, base + rate x size + per_m_faces x million faces of the stage's input mesh), fitted
# 2026-12-11 to the measured peaks (ru_maxrss of the OpenMVS program) of every recorded mesh run,
# OpenMVS v2.4.0 with the defaults. The fit is central (relative least squares), not the highest
# ratio: run-to-run spread is what the margin covers (`[params.mesh] ram_margin`, default 1.10;
# `mesh --ram-margin`). `size` is the input that set the peak:
#   densify      views; at 3600 px 12.4 GiB + 0.015 per view (8 runs, -19 to +15 %); any other
#                setting keeps the old rule (2560 px peaked at 8.5 and 24.6 GiB on the same inputs)
#   reconstruct  million dense points: 2.3 + 1.12 per M (12 runs, -16 to +18 %)
#   refine       MP (10^6 px) of all full-res views, summed, plus the input mesh's faces: level 3
#                -3.2 + 0.00036 per MP + 1.45 per M faces (7 runs, -17 to +7 %); level 2 0.00238
#                per MP + 0.096 per M faces (5 runs, -8 to +6 %); level 1 one run (0.00847 per MP)
#   texture      MP of all views as TextureMesh loads them (capped or full size; it keeps every
#                view decoded), plus the largest view's MP and the mesh's faces: 2.44 + 0.00361
#                per MP of all views + 0.204 per MP of the largest + 1.13 per M faces (21 runs incl.
#                the cap sweep: -15 to +15 %, except R2 at full size: 54.8 GiB measured while it
#                swapped for 89 min, so its real need, about 75, never showed)
# Finished stages append their measured peak, size and faces to ram_peaks.jsonl in the user cache,
# tagged with RAM_FIT; a later run whose peak passed its prediction x the default margin raises
# that stage's rate so it would have fitted (never lowers it). Records from before the fit are in
# the fit already and are not read again. `fallback` is used when the size can't be read: the
# highest peak measured for that stage; `faces_default` when the input mesh's faces can't be read.
RAM_FIT = "2026-12-11"
RAM_MODEL: dict[str, dict[str, Any]] = {
    "mesh_import": {"floor": 0.5, "base": 0.0, "rate": 0.0, "unit": None, "fallback": 0.5},
    "mesh_densify": {
        "floor": 24.6,
        "base": 0.0,
        "rate": 0.096,
        # 3600 px (the default), image level 1: the central fit
        "res_fits": {3600: {"base": 12.45, "rate": 0.01505}},
        "unit": "views",
        "fallback": 24.6,
        "min_size": 200,
    },  # fmt: skip
    "mesh_reconstruct": {
        "floor": 0.0,
        "base": 2.28,
        "rate": 1.117,
        "unit": "M dense points",
        "fallback": 33.3,
        "min_size": 5.0,
    },  # fmt: skip
    "mesh_refine": {
        "floor": 0.0,
        "base": 0.0,
        "rate": 0.002383,
        "per_m_faces": 0.0962,
        "unit": "MP of all views",
        "fallback": 52.1,
        "faces_default": 16.7,  # the most faces a refine has been given (R2)
        # per image level: level 1 measured once (54.8 GiB, 6470 MP); finer levels are taken as
        # 4x per level, coarser unmeasured ones at the nearest measured finer level's figures
        "levels": {
            1: {"base": 0.0, "rate": 0.00847, "per_m_faces": 0.0},
            3: {"base": -3.22, "rate": 0.00036, "per_m_faces": 1.449},
        },
        "level_floors": {3: 4.0},
        "min_size": 5000,
    },  # fmt: skip
    "mesh_texture": {
        "floor": 0.0,
        "base": 2.44,
        "rate": 0.00361,
        "per_mp_one_view": 0.2035,
        "per_m_faces": 1.133,
        "unit": "MP of all views (as loaded)",
        "fallback": 31.0,
        "faces_default": 12.0,  # the most faces textured (R2, full-size, unrefined)
        "min_size": 900.0,
    },  # fmt: skip
}
RAM_MARGIN = memguard.MARGIN
RAM_POLL_S = 60  # a detached job short of RAM re-checks this often


class MeshParams(BaseModel):
    mask_mode: Literal["nearest", "guided", "conservative"] = "nearest"
    # densify (OpenMVS defaults except tower_mode: its default appends a synthetic cylinder)
    max_resolution: int = 3600  # R2: a third fewer heatpipe holes than 2560
    resolution_level: int = 1
    number_views: int = 5
    number_views_fuse: int = 2
    tower_mode: int = 0
    # refine: on, at image level 2, RefineMesh's automatic decimation (no --decimate: 10 % floor).
    # Picked in blind comparisons: 3600 px + refine on R2, then auto decimation over
    # --decimate 0.3, plain 3600 px and live on R2 and the figure.
    # Level 1 peaked at 54.8 GB on the figure and waits for more RAM
    # Refine at image level 3 by default (blind grades: level 3 within 0.3
    # average rank of level 2 on both sets, at a quarter to a half of the RAM); level 2 is a setting
    refine: bool = True
    refine_resolution_level: int = 3
    # texture: seam levelling on. Needs OpenMVS v2.4.0 with upstream commit b9f03be reverted
    # (INSTALL 3b); unmodified v2.4.0 writes black faces with it: set false
    seam_leveling: bool = True
    export_type: Literal["obj", "ply", "glb", "gltf"] = "obj"
    max_texture_size: int = 8192
    # texture from copies of the images capped at this many pixels on the long side (0 = the
    # full-res images). TextureMesh has no max-resolution option and holds every view's image
    texture_max_image_px: int = 4096  # a blind cap test, then RAM
    # archival master: the scale stage writes master_scaled.ply (mm) from
    # mesh.ply, the full-size reconstruct output; only mesh_scale's cache key depends on it
    keep_master: bool = True
    # a mesh made with less than the default quality because the RAM guard predicted the default
    # would not fit (e.g. "refine off: level 2 needs 73 GiB free"); written into the texture
    # manifest's summary and summary.json / latest.json so the mesh says so (not in any key)
    reduced_for_ram: str = ""
    threads: int = 0  # 0 = all cores (not in the cache key)
    ram_wait_minutes: int = 30  # a detached job short of RAM waits this long (not in the key)
    # the guard starts a stage only with its predicted peak x this free;
    # `mesh --ram-margin` overrides it for one run (not in the key; recorded in each summary)
    ram_margin: float = Field(1.10, ge=1.0)


# --- OpenMVS --------------------------------------------------------------------------------


class OpenMVSMissing(RuntimeError):
    pass


def openmvs_dir(config: dict) -> Path:
    """The folder with the OpenMVS programs: TURNTABLE2MESH_OPENMVS, else [binaries]
    openmvs_dir. Raises OpenMVSMissing naming both when neither points at the programs."""
    b = config.get("binaries", {})
    raw = os.environ.get(ENV) or b.get("openmvs_dir") or b.get("openmvs_bin") or ""  # old key
    if not raw:  # tools/openmvs_build.sh's install folder, when it is there
        from turntable2mesh.core.config import install_default

        raw = install_default("openmvs_dir")
    hint = (
        f"set {CONFIG_KEY} in the user config (~/.config/turntable2mesh/config.toml) or the "
        f"{ENV} environment variable to the folder holding InterfaceCOLMAP, DensifyPointCloud, "
        "ReconstructMesh, RefineMesh and TextureMesh (build: docs/INSTALL.md section 3b)"
    )
    if not raw:
        raise OpenMVSMissing(f"OpenMVS not found: {hint}")
    d = Path(raw).expanduser()
    missing = [t for t in TOOLS if not (d / t).is_file()]
    if missing:
        raise OpenMVSMissing(f"OpenMVS not found in {d} (missing {', '.join(missing)}): {hint}")
    return d


def openmvs_version(d: Path) -> str:
    """Version from the program banner ("OpenMVS x64 v2.4.0")."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:  # it writes InterfaceCOLMAP-*.log into its cwd
        out = subprocess.run([str(d / "InterfaceCOLMAP"), "--help"], capture_output=True,
                             text=True, timeout=60, cwd=tmp)  # fmt: skip
    m = re.search(r"OpenMVS \S+ (v[\w.\-]+)", out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


# --- the v2.4.0 image-sampler bug (upstream b9f03be): seam levelling writes black textures ---
SAMPLER_BUG = (
    "OpenMVS in {d} has the v2.4.0 image-sampler bug (upstream commit b9f03be, fixed upstream in "
    "eeedab7; {detail}): with seam levelling it writes black for most faces, so this texture was "
    "made with seam levelling off (right colours, visible seams between patches). For seam "
    "levelling, build OpenMVS with tools/openmvs_build.sh (docs/INSTALL.md 3b), which reverts it"
)
PROBE_LOG = "openmvs_probe.json"  # the probe's results per TextureMesh file, in the user cache
_SAMPLER: dict[str, dict[str, Any]] = {}


def sampler_check(d: Path) -> dict[str, Any]:
    """The seam-levelling test of the TextureMesh in `d` (openmvs_probe.probe), run once per
    program file (path, size, mtime) and remembered in the user cache."""
    from turntable2mesh import openmvs_probe

    t = d / "TextureMesh"
    try:
        st = t.stat()
    except OSError as e:
        return {"ok": None, "detail": f"no TextureMesh: {e}"}
    key = f"{t}|{st.st_size}|{int(st.st_mtime)}"
    if key in _SAMPLER:
        return _SAMPLER[key]
    f = cache_root() / PROBE_LOG
    try:
        known = json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):
        known = {}
    if key not in known:
        r = openmvs_probe.probe(d)
        log.info("OpenMVS seam-levelling test (%s): %s", d, r["detail"])
        if r["ok"] is not None:
            known[key] = r
            try:
                cache_root().mkdir(parents=True, exist_ok=True)
                atomic_write_json(f, known)
            except OSError as e:
                log.warning("could not record the OpenMVS test: %s", e)
        _SAMPLER[key] = r
        return r
    _SAMPLER[key] = known[key]
    return known[key]


def seam_leveling_for(d: Path, wanted: bool) -> tuple[bool, str | None]:
    """(seam levelling to use, the reason when it was turned off). Off only when the build is
    known to have the sampler bug; a test that couldn't run leaves it as asked."""
    if not wanted:
        return False, None
    r = sampler_check(d)
    if r["ok"] is False:
        return False, SAMPLER_BUG.format(d=d, detail=r["detail"])
    if r["ok"] is None:
        log.warning("could not test OpenMVS's seam levelling (%s); it stays on", r["detail"])
    return True, None


def tools_record(d: Path) -> dict[str, str]:
    """For the manifests (and the cache key): the version and each program's sha256 (no
    paths: they are machine-specific)."""
    return {"openmvs": openmvs_version(d)} | {t: sha256_file(d / t)[:16] for t in TOOLS}


def _git(src: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(src), *args], capture_output=True, text=True,
                         timeout=60, check=True)  # fmt: skip
    return out.stdout.strip()


def build_source(d: Path, config: dict) -> Path | None:
    """The OpenMVS source checkout the programs in `d` were built from: `[binaries] openmvs_src`
    when set, else the OpenMVS_SOURCE_DIR of the CMake build whose install prefix holds `d`
    (found in the folders above `d`). None when there is none."""
    given = config.get("binaries", {}).get("openmvs_src")
    if given:
        return Path(given).expanduser()
    d = d.expanduser().resolve()
    for up in list(d.parents)[:4]:
        for cache in sorted(up.glob("*/CMakeCache.txt")):
            vals = {}
            for ln in cache.read_text(errors="replace").splitlines():
                k, _, v = ln.partition("=")
                if k.startswith(("CMAKE_INSTALL_PREFIX:", "OpenMVS_SOURCE_DIR:")):
                    vals[k.split(":")[0]] = v
            prefix, src = vals.get("CMAKE_INSTALL_PREFIX"), vals.get("OpenMVS_SOURCE_DIR")
            if prefix and src and d.is_relative_to(Path(prefix).resolve()):
                return Path(src)
    return None


def openmvs_source(config: dict, recorded: dict[str, str]) -> dict[str, Any]:
    """{"openmvs_commit", "openmvs_patches", "openmvs_patches_sha256", "openmvs_source"} for a
    mesh's made_by, read from the build's source checkout, never guessed:

    - only when the programs in the configured folder are the ones the manifest recorded (sha256
      prefixes), else every field is None with the reason in "openmvs_source";
    - openmvs_commit: the newest commit of the checkout that exists upstream (in a remote branch);
    - openmvs_patches: one short string per local commit on top of it ("<short hash> <subject>")
      and one listing the files changed but not committed;
    - openmvs_patches_sha256: sha256 of `git diff <commit>` (local commits and uncommitted
      edits, binary-safe): pins the exact source.
    Without a checkout, `[binaries] openmvs_commit` / `openmvs_patches` from the config are used
    as given (and said so); with neither, None."""
    import hashlib

    none = {"openmvs_commit": None, "openmvs_patches": None, "openmvs_patches_sha256": None}
    b = config.get("binaries", {})
    try:
        d = openmvs_dir(config)
    except OpenMVSMissing:
        return none | {"openmvs_source": "unknown: the OpenMVS folder isn't configured"}
    changed = [t for t in TOOLS if t in recorded and sha256_file(d / t)[:16] != recorded[t]]
    if changed:
        return none | {"openmvs_source": "unknown: the OpenMVS programs changed since this mesh "
                       f"was made ({', '.join(changed)})"}  # fmt: skip
    src = build_source(d, config)
    if src is not None and (src / ".git").exists():
        try:
            head = _git(src, "rev-parse", "HEAD")
            local = _git(src, "rev-list", "HEAD", "--not", "--remotes").split()
            base = _git(src, "rev-parse", f"HEAD~{len(local)}") if local else head
            patches = [_git(src, "log", "-1", "--format=%h %s", c) for c in reversed(local)]
            dirty = _git(src, "diff", "HEAD", "--name-only").split()
            if dirty:
                patches.append("uncommitted: " + ", ".join(dirty))
            diff = subprocess.run(["git", "-C", str(src), "diff", "--binary", base],
                                  capture_output=True, timeout=60, check=True).stdout  # fmt: skip
        except (subprocess.SubprocessError, OSError) as e:
            return none | {"openmvs_source": f"unknown: git failed in the build checkout ({e})"}
        return {"openmvs_commit": base, "openmvs_patches": patches,
                "openmvs_patches_sha256": hashlib.sha256(diff).hexdigest() if patches else None,
                "openmvs_source": "the build's source checkout"}  # fmt: skip
    if b.get("openmvs_commit"):
        pt = b.get("openmvs_patches")
        return {"openmvs_commit": str(b["openmvs_commit"]),
                "openmvs_patches": list(pt) if isinstance(pt, list) else None,
                "openmvs_patches_sha256": None,
                "openmvs_source": "the config ([binaries] openmvs_commit)"}  # fmt: skip
    return none | {"openmvs_source": "unknown: no source checkout found and no [binaries] "
                   "openmvs_commit"}  # fmt: skip


# --- paths, params ----------------------------------------------------------------------------


def root_dir(project: Project) -> Path:
    return project.exports_dir / "mesh-openmvs"


def out_dir(project: Project, mode: str) -> Path:
    return root_dir(project) / mode


def params_for(project: Project, **overrides) -> MeshParams:
    return MeshParams(**(project.params("mesh") | overrides))


def _key_params(p: MeshParams, stage: str) -> dict[str, Any]:
    """The params each stage's key depends on."""
    pick = {
        "mesh_import": ("mask_mode",),
        "mesh_densify": ("max_resolution", "resolution_level", "number_views",
                         "number_views_fuse", "tower_mode"),
        "mesh_reconstruct": (),
        "mesh_refine": ("refine_resolution_level",),
        "mesh_texture": ("refine", "seam_leveling", "export_type", "max_texture_size",
                         "texture_max_image_px"),
    }[stage]  # fmt: skip
    return {k: getattr(p, k) for k in pick}


def _key_model(p: MeshParams, stage: str) -> BaseModel:
    """A flat model of the params this stage's key depends on (what its manifest records)."""
    vals = _key_params(p, stage)
    model = create_model(f"{stage}_params", **{k: (type(v), v) for k, v in vals.items()})
    return model(**vals)


# --- running records and the machine-wide guard ---------------------------------------------


def cache_root() -> Path:
    """The user cache (machine-wide job and running records); see memguard.cache_root."""
    return memguard.cache_root()


def machine_dir() -> Path:
    return cache_root() / "running"


def live_openmvs_jobs(exclude_pid: int | None = None) -> list[dict]:
    out = []
    for f in sorted(machine_dir().glob("*.json")) if machine_dir().is_dir() else []:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not is_live(rec):
            f.unlink(missing_ok=True)  # a job that died without cleaning up
        elif rec.get("pid") != exclude_pid and rec.get("stage") in STAGES:
            out.append(rec)
    return out


ResourceBusy = memguard.ResourceBusy  # the guard's refusal (RuntimeError), shared with splat


RAM_LOG = "ram_peaks.jsonl"


def _view_sizes(project: Project, p: MeshParams) -> list[tuple[int, int]]:
    """(width, height) of every view of the export the mesh is made from (cameras.txt and
    images.txt of the mesh's COLMAP copy, else of the full-res export); empty without either."""
    for sp in (out_dir(project, p.mask_mode) / "colmap" / "sparse",
               fullres.export_dir(project) / "undistorted" / "sparse" / "0"):  # fmt: skip
        cams, ims = sp / "cameras.txt", sp / "images.txt"
        if not (cams.exists() and ims.exists()):
            continue
        wh = {}
        for ln in cams.read_text().splitlines():
            f = ln.split()
            if f and not ln.startswith("#"):
                wh[f[0]] = (int(f[2]), int(f[3]))
        out, odd = [], True
        for ln in ims.read_text().splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            if odd:  # an image line; the next one holds its 2D points
                out.append(wh.get(ln.split()[8], (0, 0)))
            odd = not odd
        return out
    return []


def ram_size(stage: str, project: Project | None, p: MeshParams | None) -> float | None:
    """The input size the stage's RAM figure scales with (RAM_MODEL), None when unknown."""
    if project is None or p is None:
        return None
    if stage == "mesh_reconstruct":
        ply = out_dir(project, p.mask_mode) / "dense.ply"
        return ply_counts(ply).get("vertices", 0) / 1e6 if ply.exists() else None
    views = _view_sizes(project, p)
    if not views:
        return None
    if stage == "mesh_densify":
        return float(len(views))
    if stage == "mesh_refine":
        return sum(w * h for w, h in views) / 1e6
    if stage == "mesh_texture":
        return sum(_loaded_mps(views, p))
    return None


def _loaded_mps(views: list[tuple[int, int]], p: MeshParams) -> list[float]:
    """MP of each view as TextureMesh loads it (the copies capped at texture_max_image_px)."""
    cap = p.texture_max_image_px
    out = []
    for w, h in views:
        f = min(1.0, cap / max(w, h)) if cap > 0 else 1.0
        out.append(w * f * h * f / 1e6)
    return out


def ram_faces(stage: str, project: Project | None, p: MeshParams | None) -> float | None:
    """Million faces of the mesh the stage reads (refine: mesh.ply; texture: refined.ply with
    refine on, else mesh.ply), None when the stage has no such term or the mesh isn't there."""
    if project is None or p is None or "per_m_faces" not in RAM_MODEL[stage]:
        return None
    name = "refined.ply" if stage == "mesh_texture" and p.refine else "mesh.ply"
    try:
        ply = out_dir(project, p.mask_mode) / name
    except AttributeError:  # not a project (tests, callers without one)
        return None
    return ply_counts(ply).get("faces", 0) / 1e6 if ply.exists() else None


def _densify_measured(p: MeshParams | None) -> int | None:
    """The max_resolution densify has its own fit for, None for any other setting."""
    m = RAM_MODEL["mesh_densify"]
    if p is not None and p.resolution_level == 1 and p.max_resolution in m["res_fits"]:
        return p.max_resolution
    return None


def _figures(stage: str, p: MeshParams | None) -> dict[str, float]:
    """{"base", "rate", "per_m_faces", "floor"} for the stage with these settings."""
    m = RAM_MODEL[stage]
    f = {"base": m["base"], "rate": m["rate"], "per_m_faces": m.get("per_m_faces", 0.0),
         "per_mp_one_view": m.get("per_mp_one_view", 0.0), "floor": m["floor"]}  # fmt: skip
    if stage == "mesh_densify":
        res = _densify_measured(p)
        if res:
            f |= m["res_fits"][res] | {"floor": 0.0}
    if stage == "mesh_refine" and p is not None:
        lv = p.refine_resolution_level
        levels = m["levels"]
        if lv in levels:
            f |= levels[lv]
        elif lv > 2:  # unmeasured coarser level: the nearest measured finer level's (higher)
            finer = [k for k in levels if 2 < k < lv]
            f |= levels[max(finer)] if finer else {}
        elif lv < 1:
            f |= {k: v * 4 ** (1 - lv) for k, v in levels[1].items()}
        f["floor"] = max([f["floor"]] + [v for k, v in m.get("level_floors", {}).items()
                                         if k <= lv])  # fmt: skip
    return f


def _ram_variant(stage: str, p: MeshParams | None) -> str:
    """What else, besides size, a measured ratio depends on (only peaks of the same variant
    raise each other's rate)."""
    if stage == "mesh_refine" and p is not None:
        return f"level {p.refine_resolution_level}"
    if stage == "mesh_densify" and p is not None:
        lv = "" if p.resolution_level == 1 else f", level {p.resolution_level}"
        return f"{p.max_resolution} px{lv}"
    return ""


def learned_rates() -> dict[tuple[str, str], float]:
    """Per (stage, variant): the rate at which the worst miss in this machine's record (a peak
    above its prediction x the default margin) would just have fitted. Only records written since
    the fit (RAM_FIT) count; the earlier ones are in the fit."""
    out: dict[tuple[str, str], float] = {}
    f = cache_root() / RAM_LOG
    if not f.exists():
        return out
    for ln in f.read_text().splitlines():
        try:
            r = json.loads(ln)
            if r.get("fit") != RAM_FIT:
                continue
            m = RAM_MODEL[r["stage"]]
            if m["unit"] is None or not r.get("size") or r["size"] < m["min_size"]:
                continue
            fig, fixed = r["figures"], r["fixed_gib"]
            pred = max(fig["floor"], fixed + fig["rate"] * r["size"])
            if r["peak_gib"] <= pred * RAM_MARGIN:
                continue
            k = (r["peak_gib"] / RAM_MARGIN - fixed) / r["size"]
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            continue
        key = (r["stage"], r.get("variant", ""))
        out[key] = max(out.get(key, 0.0), k)
    return out


def record_peak(stage: str, project: Project, p: MeshParams, peak_gib: float) -> None:
    """Append a finished stage's measured peak to the machine's record (user cache)."""
    size, fig = ram_size(stage, project, p), _figures(stage, p)
    fixed = _terms(stage, project, p, fig)[0] if size is not None else None
    rec = {"stage": stage, "variant": _ram_variant(stage, p), "size": size,
           "faces_m": ram_faces(stage, project, p), "unit": RAM_MODEL[stage]["unit"],
           "peak_gib": round(peak_gib, 2), "fit": RAM_FIT, "figures": fig, "fixed_gib": fixed,
           "project": project.root.name,
           "finished": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    try:
        cache_root().mkdir(parents=True, exist_ok=True)
        with open(cache_root() / RAM_LOG, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError as e:
        log.warning("could not record the RAM peak: %s", e)


def _terms(stage: str, project: Project | None, p: MeshParams | None,
           fig: dict[str, float]) -> tuple[float, str]:  # fmt: skip
    """(the part of the prediction that isn't rate x size: base, faces and largest-view terms,
    and its description) for a stage whose size is known."""
    m = RAM_MODEL[stage]
    fixed, basis = fig["base"], ""
    if fig["per_m_faces"]:
        fm = ram_faces(stage, project, p)
        if fm is None:
            fm = m["faces_default"]
            basis += f", {fm:.1f} M faces (the most measured; mesh not read)"
        else:
            basis += f", {fm:.2f} M faces"
        fixed += fig["per_m_faces"] * fm
    if fig["per_mp_one_view"] and p is not None:
        largest = max(_loaded_mps(_view_sizes(project, p), p), default=0.0)
        fixed += fig["per_mp_one_view"] * largest
        basis += f", {largest:.1f} MP the largest"
    return fixed, basis


def predicted_peak(stage: str, project: Project | None = None,
                   p: MeshParams | None = None) -> tuple[float, str]:  # fmt: skip
    """(predicted peak GiB, how it was worked out) for one OpenMVS stage."""
    m = RAM_MODEL[stage]
    size = ram_size(stage, project, p) if m["unit"] else None
    if m["unit"] and size is None:
        return m["fallback"], "highest measured peak; input size unknown"
    if not m["unit"]:
        return m["floor"], "measured"
    fig = _figures(stage, p)
    rate = max(fig["rate"], learned_rates().get((stage, _ram_variant(stage, p)), 0.0))
    fixed, extra = _terms(stage, project, p, fig)
    return max(fig["floor"], fixed + rate * size), f"{size:,.1f} {m['unit']}{extra}"


def ram_shortfall(stage: str, project: Project | None = None,
                  p: MeshParams | None = None) -> str | None:  # fmt: skip
    """None when there is enough free RAM for the stage (predicted peak x ram_margin, plus what
    other running guarded stages may still grow to: core/memguard.py), else why not: the predicted
    peak, what it was worked out from, and the free RAM."""
    chk, basis = _ram_check(stage, project, p)
    return None if chk.ok else chk.text(stage, basis)


def _ram_check(stage: str, project: Project | None, p: MeshParams | None,
               res: memguard.Reservation | None = None) -> tuple[memguard.Check, str]:  # fmt: skip
    """(the check, what the peak was worked out from), free RAM read once. With `res`, the
    reservation is taken when there is room (check and reservation under one lock)."""
    peak, basis = predicted_peak(stage, project, p)
    margin = p.ram_margin if p is not None else RAM_MARGIN
    if res is not None:
        return res.try_take(peak, lambda: free_ram_gb(), margin), basis
    others = memguard.live()
    growth = sum(o["growth_gib"] for o in others)
    need, free = peak * margin + growth, free_ram_gb()
    return memguard.Check(free >= need, peak, need, free, growth, others, margin), basis


def guard_jobs(stage: str) -> None:
    """Refuse to start while another OpenMVS stage is live on this machine."""
    others = live_openmvs_jobs(exclude_pid=os.getpid())
    if others:
        o = others[0]
        raise ResourceBusy(
            f"{stage}: another OpenMVS stage is running on this machine ({o['stage']} for "
            f"{o['project']}, PID {o['pid']}, since {o['started']}); OpenMVS jobs run one at a "
            "time (refining alone peaked at 52 GiB)"
        )


def guard(stage: str, project: Project | None = None, p: MeshParams | None = None) -> None:
    """Refuse to start an OpenMVS stage while another one is live on this machine, or with
    less free RAM than its predicted peak x ram_margin."""
    guard_jobs(stage)
    short = ram_shortfall(stage, project, p)
    if short:
        raise ResourceBusy(short)


class _Running:
    """The running record of one stage (project and machine-wide), removed when it finishes;
    on failure the project record stays with status "failed"."""

    def __init__(self, project: Project, stage: str, unit: str, logfile: Path, command: str,
                 ram_wait_s: float = 0, params: MeshParams | None = None):  # fmt: skip
        self.ram_wait_s = ram_wait_s
        self.params = params
        self.project, self.stage, self.unit = project, stage, unit
        pid = os.getpid()
        now = datetime.now().isoformat(timespec="seconds")
        self.rec = {
            "stage": stage, "unit": unit, "pid": pid, "pid_start_ticks": pid_start_ticks(pid),
            "started": now, "step": stage, "step_started": now, "log": project.rel(logfile),
            "command": command, "status": "running", "project": str(project.root),
            "events": events.path(),
        }  # fmt: skip
        self.path = running_dir(project) / f"{stage}.{unit}.json"
        self.mpath = machine_dir() / f"{pid}.{stage}.json"
        self.res = memguard.Reservation(f"{stage}[{unit}]", project.root.name)

    def __enter__(self):
        """Another live OpenMVS job: refuse. Short of RAM while another guarded stage runs (the
        splat beside the mesh): record "waiting for RAM" and re-check every POLL_OTHERS_S until
        there is room. Short with nothing else running: refuse, or (ram_wait_s > 0, detached
        jobs) wait the same way, re-checking every RAM_POLL_S, until the wait runs out."""
        deadline = time.monotonic() + self.ram_wait_s
        waited = False
        while True:
            guard_jobs(self.stage)
            chk, basis = _ram_check(self.stage, self.project, self.params, self.res)
            if chk.ok:
                break
            short = chk.text(self.stage, basis)
            if not chk.others and time.monotonic() >= deadline:
                if waited:
                    self.rec |= {"status": "failed", "error": f"{short} (waited "
                                 f"{fmt_duration(self.ram_wait_s)})"}  # fmt: skip
                    atomic_write_json(self.path, self.rec)
                    raise ResourceBusy(f"{short} (waited {fmt_duration(self.ram_wait_s)})")
                raise ResourceBusy(short)
            waited = True
            events.emit("waiting", self.stage, self.unit, msg=short)
            self.rec |= {"status": "waiting for RAM", "waiting": short}
            atomic_write_json(self.path, self.rec)
            poll = memguard.POLL_OTHERS_S if chk.others else RAM_POLL_S
            log.warning("%s; re-checking in %d s", short, poll)
            time.sleep(poll)
        if waited:
            events.emit("waiting", self.stage, self.unit, msg="room now", over=True)
        now = datetime.now().isoformat(timespec="seconds")
        also = f", others may still use {chk.growth:.1f}" if chk.growth > 0 else ""
        log.info("%s: predicted peak %.1f GiB (%s), %.1f GiB free%s", self.stage, chk.peak,
                 basis, chk.free, also)  # fmt: skip
        self.rec |= {"status": "running", "step_started": now,
                     "ram_predicted_gib": round(chk.peak, 1)}  # fmt: skip
        self.rec.pop("waiting", None)
        atomic_write_json(self.path, self.rec)
        atomic_write_json(self.mpath, self.rec)
        return self

    def step(self, step: str) -> None:
        self.rec["step"], self.rec["step_started"] = (
            step,
            datetime.now().isoformat(timespec="seconds"),
        )
        atomic_write_json(self.path, self.rec)

    def __exit__(self, et, e, tb):
        from turntable2mesh.core.cancel import Cancelled

        self.mpath.unlink(missing_ok=True)
        self.res.release()
        if et is None:
            self.path.unlink(missing_ok=True)
        else:
            now = datetime.now().isoformat(timespec="seconds")
            if issubclass(et, Cancelled | KeyboardInterrupt):
                self.rec |= {"status": "cancelled", "finished": now}
            else:
                self.rec |= {"status": "failed", "error": f"{et.__name__}: {e}"[:500],
                             "finished": now}  # fmt: skip
            atomic_write_json(self.path, self.rec)
        return False


# --- running one OpenMVS program -------------------------------------------------------------


def _die_with_parent() -> None:
    """The OpenMVS process gets SIGTERM when the job process dies (killed or crashed), so a
    killed job leaves no orphan holding 40 GB."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except OSError:
        pass


def run_tool(d: Path, tool: str, args: list[str], work: Path, logfile: Path) -> dict:
    """One OpenMVS program in `work`, output appended to `logfile`. Returns wall time, peak RSS
    (GB) and the output text; raises with the log tail on a non-zero exit."""
    cmd = [str(d / tool), "-w", str(work), *args]
    t0 = time.monotonic()
    before = set(work.glob(f"{tool}-*.log"))
    with open(logfile, "a") as fh:
        fh.write(f"\n### started {tool} {datetime.now().isoformat(timespec='seconds')}\n")
        fh.write("### " + " ".join(cmd) + "\n")
        fh.flush()
        try:
            proc = subprocess.Popen(cmd, cwd=work, stdout=fh, stderr=subprocess.STDOUT,
                                    preexec_fn=_die_with_parent)  # fmt: skip
            _, status, ru = os.wait4(proc.pid, 0)
        finally:
            move_tool_logs(work, tool, before, logfile.parent / "openmvs")
    code = os.waitstatus_to_exitcode(status)
    proc.returncode = code
    wall = time.monotonic() - t0
    peak = ru.ru_maxrss / 2**20  # kB -> GB
    with open(logfile, "a") as fh:
        fh.write(f"### {tool} exit {code}, {fmt_duration(wall)}, peak {peak:.2f} GB\n")
    if code != 0:
        tail = "".join(open(logfile, errors="replace").readlines()[-15:])
        raise RuntimeError(f"{tool} failed (exit {code}); log {logfile}:\n{tail}")
    return {"tool": tool, "wall_s": round(wall, 1), "peak_rss_gb": round(peak, 2)}


def move_tool_logs(work: Path, tool: str, before: set[Path], dest: Path) -> None:
    """OpenMVS 2.4 writes its own log (<tool>-<timestamp>.log, the same text run_tool captures)
    into its working folder, which is the export folder: the new ones go to the project's logs
    folder (50_reports/logs/openmvs) instead of piling up in the export pack."""
    new = sorted(set(work.glob(f"{tool}-*.log")) - before)
    if new:
        dest.mkdir(parents=True, exist_ok=True)
    for f in new:
        shutil.move(f, dest / f.name)


def ply_counts(path: Path) -> dict[str, int]:
    head = path.read_bytes()[:4096]
    head = head[: head.index(b"end_header")].decode("ascii", "replace")
    out = {}
    for name, key in (("vertex", "vertices"), ("face", "faces")):
        m = re.search(rf"element {name} (\d+)", head)
        if m:
            out[key] = int(m.group(1))
    return out


def obj_counts(path: Path) -> dict[str, int]:
    v = f = 0
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b"v "):
                v += 1
            elif line.startswith(b"f "):
                f += 1
    return {"vertices": v, "faces": f}


# --- the stages -----------------------------------------------------------------------------


def _export_mode(project: Project) -> str | None:
    m = load_manifest(project, fullres.NAME, fullres.PROFILE)
    # exports made before guided edges have no mask_upsample in their summary: they are nearest
    return m.summary.get("mask_upsample", "nearest") if m else None


def _spec(project: Project, stage: str, p: MeshParams, inputs: dict, tools: dict) -> CacheSpec:
    return CacheSpec(stage=stage, unit=p.mask_mode, version=VERSION,
                     params=_key_model(p, stage), inputs=inputs,
                     tools=tools)  # fmt: skip


def specs(project: Project, p: MeshParams, tools: dict) -> dict[str, CacheSpec]:
    """Each stage's cache spec; a stage's inputs are its upstream stage's output digest."""
    mode = p.mask_mode
    up = lambda s: upstream_digest(project, s, mode)  # noqa: E731
    out = {"mesh_import": _spec(project, "mesh_import", p,
                                {"fullres": upstream_digest(project, fullres.NAME,
                                                            fullres.PROFILE)},
                                tools)}  # fmt: skip
    out["mesh_densify"] = lambda: _spec(
        project, "mesh_densify", p, {"import": up("mesh_import")}, tools
    )
    out["mesh_reconstruct"] = lambda: _spec(project, "mesh_reconstruct", p,
                                            {"densify": up("mesh_densify")}, tools)  # fmt: skip
    out["mesh_refine"] = lambda: _spec(project, "mesh_refine", p,
                                       {"densify": up("mesh_densify"),
                                        "reconstruct": up("mesh_reconstruct")}, tools)  # fmt: skip
    mesh_from = "mesh_refine" if p.refine else "mesh_reconstruct"
    out["mesh_texture"] = lambda: _spec(project, "mesh_texture", p,
                                        {"densify": up("mesh_densify"), "mesh": up(mesh_from),
                                         "import": up("mesh_import")}, tools)  # fmt: skip
    return out


def _import_body(project: Project, p: MeshParams, d: Path, logfile: Path) -> UnitOutput:
    od = out_dir(project, p.mask_mode)
    und = fullres.export_dir(project) / "undistorted"
    if not (und / "sparse" / "0" / "images.txt").exists():
        raise NeedsInput(
            "no undistorted full-res export with a text model: run `turntable2mesh fullres`"
        )
    for sub in ("colmap", "masks"):
        if (od / sub).exists():
            shutil.rmtree(od / sub)
    (od / "colmap" / "sparse").mkdir(parents=True)
    for f in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copy2(und / "sparse" / "0" / f, od / "colmap" / "sparse" / f)
    (od / "colmap" / "images").symlink_to(os.path.relpath(und / "images", od / "colmap"))
    (od / "masks").mkdir()
    n = 0
    for m in sorted((und / "masks").glob("*.png")):
        stem = m.name.split(".")[0]  # IMG_0001.jpg.png -> IMG_0001.mask.png (OpenMVS naming)
        shutil.copy2(m, od / "masks" / f"{stem}.mask.png")
        n += 1
    r = run_tool(d, "InterfaceCOLMAP", ["-i", str(od / "colmap") + "/", "-o", "scene.mvs",
                                        "--image-folder", str(od / "colmap" / "images") + "/"],
                 od, logfile)  # fmt: skip
    return UnitOutput(paths=[od / "colmap" / "sparse", od / "masks", od / "scene.mvs"],
                      summary={"masks": n, "mask_mode": p.mask_mode, **_res(r)})  # fmt: skip


def _res(r: dict) -> dict:
    return {"wall_s": r["wall_s"], "peak_rss_gb": r["peak_rss_gb"]}


def _densify_body(project: Project, p: MeshParams, d: Path, logfile: Path) -> UnitOutput:
    od = out_dir(project, p.mask_mode)
    args = ["-i", "scene.mvs", "-o", "dense.mvs", "-m", str(od / "masks") + "/",
            "--ignore-mask-label", "0", "--tower-mode", str(p.tower_mode),
            "--max-resolution", str(p.max_resolution),
            "--resolution-level", str(p.resolution_level),
            "--number-views", str(p.number_views), "--number-views-fuse", str(p.number_views_fuse),
            "--remove-dmaps", "1", "--max-threads", str(p.threads)]  # fmt: skip
    r = run_tool(d, "DensifyPointCloud", args, od, logfile)
    for f in od.glob("depth*.dmap"):  # if --remove-dmaps left any
        f.unlink()
    c = ply_counts(od / "dense.ply")
    return UnitOutput(paths=[od / "dense.mvs", od / "dense.ply"],
                      summary={"points": c.get("vertices", 0), **_res(r)})  # fmt: skip


def _reconstruct_body(project: Project, p: MeshParams, d: Path, logfile: Path) -> UnitOutput:
    od = out_dir(project, p.mask_mode)
    r = run_tool(d, "ReconstructMesh", reconstruct_args(p), od, logfile)
    (od / "mesh.mvs").unlink(missing_ok=True)  # v2.4.0 writes mesh.ply; a stray .mvs isn't kept
    return UnitOutput(paths=[od / "mesh.ply"], summary={**ply_counts(od / "mesh.ply"), **_res(r)})


def reconstruct_args(p: MeshParams) -> list[str]:
    """ReconstructMesh's arguments: OpenMVS defaults (no decimation, 2 smoothing passes, holes of
    up to 30 edges closed), so mesh.ply is full size: the archival master's source."""
    return ["-i", "dense.mvs", "-o", "mesh.mvs", "--max-threads", str(p.threads)]


MASTER = "master_scaled.ply"


def _master_blocks(project: Project, mode: str, sm, scale_factor: float | None) -> dict:
    """{"master": …, "raw_geometry": …} for summary.json / latest.json:
    the full-size reconstruct mesh (mm copy when scaled) and the dense cloud, from the manifests.
    Empty when keep_master is off or the stages haven't run."""
    out: dict[str, Any] = {}
    p = params_for(project)
    rm = load_manifest(project, "mesh_reconstruct", mode)
    dm = load_manifest(project, "mesh_densify", mode)
    if not p.keep_master or (rm is None and dm is None):
        return out
    rec = (rm or dm).tools if (rm or dm) is not None else {}
    src = openmvs_source(project.config, rec)
    od = out_dir(project, mode)
    if p.keep_master and rm is not None:
        unscaled = project.rel(od / "mesh.ply")
        urec = rm.outputs.get(unscaled)
        master: dict[str, Any] = {
            "mesh": unscaled,
            "mesh_unscaled": unscaled,
            "units": "solve",
            "vertices": rm.summary.get("vertices"),
            "faces": rm.summary.get("faces"),
            "sha256": urec.sha256 if urec else None,
            "sha256_unscaled": urec.sha256 if urec else None,
            "textured": False,
            "source": "reconstruct",
            "refined": False,
            "decimated": False,
            "made_by": {
                "tool": "ReconstructMesh",
                "openmvs_version": rm.tools.get("openmvs"),
                **src,
                "args": reconstruct_args(p),
                "notes": "OpenMVS defaults: no decimation, 2 smoothing passes, holes up to 30 "
                "edges closed",
            },
            "is_default": False,
        }
        mfile = sm.summary.get("master_file") if sm is not None else None
        # the mm copy of this mesh.ply (inputs record data fingerprints: accepted_digests)
        if mfile and sm.inputs.get("master") in accepted_digests(project, rm):
            mrec = sm.outputs.get(mfile)
            master |= {"mesh": mfile, "units": "mm", "sha256": mrec.sha256 if mrec else None}
        out["master"] = master
    if p.keep_master and dm is not None:
        cloud = project.rel(od / "dense.ply")
        drec = dm.outputs.get(cloud)
        out["raw_geometry"] = {
            "point_cloud": cloud,
            "points": dm.summary.get("points"),
            "sha256": drec.sha256 if drec else None,
            "units": "solve",
            "scale_factor": scale_factor,  # mm per solve unit; None without a scale source
            "made_by": {
                "tool": "DensifyPointCloud",
                "openmvs_version": dm.tools.get("openmvs"),
                **src,
            },
        }
    return out


def _refine_body(project: Project, p: MeshParams, d: Path, logfile: Path) -> UnitOutput:
    od = out_dir(project, p.mask_mode)
    r = run_tool(d, "RefineMesh", ["-i", "dense.mvs", "-m", "mesh.ply", "-o", "refined.mvs",
                                   "--resolution-level", str(p.refine_resolution_level),
                                   "--max-threads", str(p.threads)], od, logfile)  # fmt: skip
    (od / "refined.mvs").unlink(missing_ok=True)
    return UnitOutput(paths=[od / "refined.ply"],
                      summary={**ply_counts(od / "refined.ply"), **_res(r)})  # fmt: skip


TEXTURE_DIR = "texture"


def texture_workdir(od: Path, cap: int) -> Path:
    """The folder TextureMesh runs in. With cap > 0: texture/ holds colmap/images/ as copies of
    the export's images at most `cap` px on the long side (smaller images are linked), and links
    to the scene, the point cloud and the masks. The scene's image paths are relative
    (colmap/images/<name>), so TextureMesh reads the copies; it rescales each camera to the file
    it loads and resizes masks to the image (nearest). With cap = 0: the export folder itself."""
    if cap <= 0:
        return od
    from PIL import Image

    w = od / TEXTURE_DIR
    if w.exists():
        shutil.rmtree(w)
    (w / "colmap" / "images").mkdir(parents=True)
    for name in ("dense.mvs", "dense.ply", "masks"):
        (w / name).symlink_to(os.path.join("..", name))
    for src in sorted((od / "colmap" / "images").iterdir()):
        dst = w / "colmap" / "images" / src.name
        with Image.open(src) as im:
            if max(im.size) <= cap:
                dst.symlink_to(src.resolve())
                continue
            f = cap / max(im.size)
            size = (max(1, round(im.size[0] * f)), max(1, round(im.size[1] * f)))
            im.convert("RGB").resize(size, Image.LANCZOS).save(dst, quality=95)
    return w


def texture_args(p: MeshParams, mesh: str) -> list[str]:
    s = "1" if p.seam_leveling else "0"
    return ["-i", "dense.mvs", "-m", mesh, "-o", "textured.mvs", "--ignore-mask-label", "0",
            "--global-seam-leveling", s, "--local-seam-leveling", s,
            "--export-type", p.export_type, "--max-texture-size", str(p.max_texture_size),
            "--max-threads", str(p.threads)]  # fmt: skip


def _texture_body(project: Project, p: MeshParams, d: Path, logfile: Path) -> UnitOutput:
    od = out_dir(project, p.mask_mode)
    for f in od.glob("textured*"):
        f.unlink()
    mesh = "refined.ply" if p.refine else "mesh.ply"
    work = texture_workdir(od, p.texture_max_image_px)
    r = run_tool(d, "TextureMesh", texture_args(p, str(od / mesh)), work, logfile)
    (work / "textured.mvs").unlink(missing_ok=True)
    if work != od:
        for f in work.glob("textured*"):
            shutil.move(str(f), od / f.name)
        shutil.rmtree(work / "colmap")  # the image copies; logs and args stay in texture/
    main = od / f"textured.{p.export_type}"
    if not main.exists():
        raise RuntimeError(f"TextureMesh wrote no {main.name}; log {logfile}")
    files = sorted(od.glob("textured*"))
    counts = (
        obj_counts(main)
        if p.export_type == "obj"
        else ply_counts(main)
        if p.export_type == "ply"
        else {}
    )
    atlases = []
    for f in files:
        if f.suffix.lower() in (".png", ".jpg"):
            from PIL import Image

            with Image.open(f) as im:
                atlases.append({"file": f.name, "size": list(im.size)})
    summary = {"mesh_file": project.rel(main), **counts, "atlases": atlases,
               "seam_leveling": p.seam_leveling, "units": "solve",
               "texture_max_image_px": p.texture_max_image_px, **_res(r)}  # fmt: skip
    if p.reduced_for_ram:
        summary["reduced_for_ram"] = p.reduced_for_ram
    warnings = []
    if not p.seam_leveling and params_for(project, mask_mode=p.mask_mode).seam_leveling:
        note = seam_leveling_for(d, True)[1]
        if note:
            summary["seam_leveling_off"] = note
            warnings.append(f"mesh_texture: {note}")
    return UnitOutput(paths=files, summary=summary, warnings=warnings)


BODIES = {
    "mesh_import": _import_body,
    "mesh_densify": _densify_body,
    "mesh_reconstruct": _reconstruct_body,
    "mesh_refine": _refine_body,
    "mesh_texture": _texture_body,
}


def logfile_for(project: Project) -> Path:
    d = project.reports_dir / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"mesh-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"


def run(project: Project, params: MeshParams | None = None, force: bool = False,
        logfile: Path | None = None, command: str = "",
        wait_for_ram: bool = False) -> list[StageResult]:  # fmt: skip
    """All mesh stages for one mask mode, in order (refine only when on), then summary.json
    and latest.json."""
    p = params or params_for(project)
    d = openmvs_dir(project.config)
    have = _export_mode(project)
    if have is None:
        raise NeedsInput("no full-res export: run `turntable2mesh fullres` first")
    if have != p.mask_mode:
        raise NeedsInput(
            f"the full-res export was made with mask_upsample = {have!r}, not {p.mask_mode!r}: "
            f"set [params.export] mask_upsample = {p.mask_mode!r} and run "
            "`turntable2mesh fullres`, "
            f"or set [params.mesh] mask_mode = {have!r}"
        )
    od = out_dir(project, p.mask_mode)
    od.mkdir(parents=True, exist_ok=True)
    logfile = logfile or logfile_for(project)
    if p.seam_leveling:  # a build with the sampler bug: texture without seam levelling, say so
        sl, note = seam_leveling_for(d, True)
        if note:
            log.warning("mesh_texture: %s", note)
            p = p.model_copy(update={"seam_leveling": sl})
    tools = tools_record(d)
    sp = specs(project, p, tools)
    order = [s for s in STAGES if s != "mesh_refine" or p.refine]
    results = []
    for i, stage in enumerate(order):
        events.progress("mesh", p.mask_mode, i, len(order), stage)
        spec = sp[stage] if isinstance(sp[stage], CacheSpec) else sp[stage]()

        def body(stage=stage) -> UnitOutput:
            wait = p.ram_wait_minutes * 60 if wait_for_ram else 0
            with _Running(
                project,
                stage,
                p.mask_mode,
                logfile,
                command,
                ram_wait_s=wait,
                params=p,
            ):
                out = BODIES[stage](project, p, d, logfile)
            if out.summary.get("peak_rss_gb"):
                pred, basis = predicted_peak(stage, project, p)
                out.summary |= {"ram_predicted_gib": round(pred, 2), "ram_basis": basis,
                                "ram_margin": p.ram_margin}  # fmt: skip
                record_peak(stage, project, p, out.summary["peak_rss_gb"])
            return out

        results.append(run_cached(project, spec, body, force=force, record=False))
    events.progress("mesh", p.mask_mode, len(order), len(order), "done")
    if p.export_type == "obj":
        from turntable2mesh.stages import scale

        try:
            results.append(scale.run(project, p.mask_mode, force=force))
        except (NeedsInput, ValueError) as e:  # e.g. an [object] dimension without a unit
            log.warning("mesh_scale: %s (the mesh stays in solve units)", e)
    write_summaries(project, p, tools)
    return results


def summary_for(project: Project, mode: str) -> dict | None:
    m = load_manifest(project, "mesh_texture", mode)
    if m is None:
        return None
    mesh = m.summary.get("mesh_file")
    rec = m.outputs.get(mesh) if mesh else None
    out = {
        "mesh": mesh,
        "mesh_sha256": rec.sha256 if rec else None,
        "manifest": project.rel(manifest_path(project, "mesh_texture", mode)),
        "vertices": m.summary.get("vertices"),
        "faces": m.summary.get("faces"),
        "units": m.summary.get("units", "solve"),
        "scale_source": "none",
        "mask_mode": mode,
        "openmvs_version": m.tools.get("openmvs"),
        "finished": m.finished,
    }
    if m.summary.get("reduced_for_ram"):
        out["reduced_for_ram"] = m.summary["reduced_for_ram"]  # quality lowered to fit in RAM
    sm = load_manifest(project, "mesh_scale", mode)
    fresh_scale = sm is not None and sm.inputs.get("mesh") in accepted_digests(project, m)
    if fresh_scale:  # not a stale scale
        out["scale_source"] = sm.summary.get("scale_source", "none")
        if "boxes" in sm.summary:
            out["boxes"] = sm.summary["boxes"]
        if sm.summary.get("units") == "mm":
            scaled = sm.summary["mesh_file"]
            srec = sm.outputs.get(scaled)
            out |= {"mesh": scaled, "mesh_sha256": srec.sha256 if srec else None,
                    "units": "mm", "scale_factor": sm.summary.get("scale_factor"),
                    "scale_manifest": project.rel(manifest_path(project, "mesh_scale", mode)),
                    "mesh_solve": mesh}  # fmt: skip
    fresh_sm = sm if fresh_scale else None
    out |= _master_blocks(project, mode, fresh_sm, out.get("scale_factor"))
    return out


def _write_if_changed(path: Path, obj: dict) -> None:
    try:
        if json.loads(path.read_text()) == obj:
            return
    except (OSError, ValueError):
        pass
    atomic_write_json(path, obj)


def write_summaries(project: Project, p: MeshParams, tools: dict | None = None) -> None:
    """summary.json for this mode; latest.json for the configured mode only (written last)."""
    s = summary_for(project, p.mask_mode)
    if s:
        _write_if_changed(out_dir(project, p.mask_mode) / "summary.json", s)
    configured = params_for(project).mask_mode
    latest = summary_for(project, configured)
    if latest:
        _write_if_changed(root_dir(project) / "latest.json", latest)


def doctor_check() -> tuple[bool, str]:
    """For `turntable2mesh doctor`: (found, text). Not finding it isn't a failure (optional)."""
    from turntable2mesh.core.config import load_config

    try:
        d = openmvs_dir(load_config())
    except OpenMVSMissing:
        return False, f"not found (optional, for meshes: set {CONFIG_KEY} or {ENV})"
    try:
        return True, f"{openmvs_version(d)} ({d})"
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"not found ({d}: {e})"
