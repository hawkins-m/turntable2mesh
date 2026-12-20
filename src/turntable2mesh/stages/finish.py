"""Finishing (DESIGN.md §4.11): a light asset with deliberate UVs from the OpenMVS mesh.
It runs after the mesh stage, beside it: no existing step, setting or export changes.

Units, one manifest each, unit = the mesh's mask mode, all in 60_exports/finish/<mode>/:
  finish_mesh     work.ply: the full mesh (refined.ply, or mesh.ply with refine off) decimated to
                  `target_faces`, pieces under `min_piece_faces` removed, a few Taubin passes;
                  holes left. With `supplied_mesh` set, that mesh is the working mesh as it is.
                  With `watertight` (off by default; `finish --watertight`), every boundary loop
                  is then closed with a smooth patch (finish/holefill.py; original vertices never
                  move) and work_filled.npz marks the faces added.
  finish_uv       asset.obj/.mtl (the working mesh with UVs), uv_meta.npz, uv_layout.png: seams by
                  angle, islands turned to the object's axes, one packed atlas; outer surfaces at
                  full density, interior at `interior_scale`, patch faces (watertight) in islands
                  of their own at `filled_scale`. A mesh arriving with UVs keeps them. Then folded,
                  creased-needle and degenerate triangles are collapsed (finish/repair.py; faces
                  keep their UVs, so the layout stays), and the OBJ gets smooth vertex normals
                  (smooth by angle, 30 degrees: finish/shading.py) that the normal map is baked for.
  finish_texture  openmvs/textured.obj + atlas(es): OpenMVS TextureMesh on the full mesh, from the
                  full-resolution images at the finest image level the RAM model says fits
                  (`texture_level` = -1) or the level set; default patching, never virtual faces.
                  `texture_frames` (a list file) textures from those frames only (a scene of them
                  is made with InterfaceCOLMAP; the solve is unchanged); `sharpness_weight` >= 0
                  sets TextureMesh's --sharpness-weight (-1: its default)
  finish_bake     colour.png: that texture baked onto the working mesh's UVs (closest point); the
                  faces the fold repair removed are baked too, as they were, so the atlas fill
                  around them stays as without the repair
  finish_normal   normal.png: tangent-space normal map from the full mesh, baked by Blender for the
                  OBJ's vertex normals; then a scan for sharp wedges (finish/wedges.py): a spot at
                  a remaining fold counts and is warned of, other spots are listed as in the scan
Then summary.json (the export's entry: every file in the folder with its hash, frames, sharpening,
shading, repairs, level, RAM predicted and measured, times) and, when the mesh has a scale,
asset_mm.obj/.mtl (the same asset in millimetres).

OpenMVS (AGPL-3.0) and Blender (GPL) are run as separate programs, never linked or bundled. The
geometry libraries are the optional `finish` extra (Open3D, xatlas: MIT).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field

from turntable2mesh.core import memguard
from turntable2mesh.core.hashing import atomic_write_json, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.resources import free_ram_gb
from turntable2mesh.core.stage import (
    CacheSpec,
    NeedsInput,
    StageResult,
    UnitOutput,
    load_manifest,
    manifest_path,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages import mesh as M

log = logging.getLogger(__name__)

NAME = "finish"
# each unit's version (core/effects.py declares every bump under the unit's name); VERSION is the
# highest, for the bump-declaration test
UNIT_VERSION = {
    "finish_mesh": 1,
    "finish_uv": 2,  # v2: folds repaired, smooth vertex normals
    "finish_texture": 1,
    "finish_bake": 2,  # v2: the faces the fold repair removed still get colour (atlas fill kept)
    "finish_normal": 2,  # v2: baked for the OBJ's vertex normals (they come with it), wedge scan
}
VERSION = max(UNIT_VERSION.values())
STAGES = ("finish_mesh", "finish_uv", "finish_texture", "finish_bake", "finish_normal")
DIR = "finish"
FILLED = "work_filled.npz"  # the faces watertight added (finish_mesh)

# TextureMesh peak RAM (GiB), fitted to every measured run (9 runs, 3 subjects, residual within
# 0.5 GiB). TextureMesh decodes every view at the chosen level and keeps
# all of them until the atlas is written (GenerateTexture and seam levelling sample them), so the
# peak follows the pixels summed over all views; each worker thread also holds float gradient,
# depth and face maps of one view; and per-face view data follows the face count.
TEXTURE_RAM = {
    "per_mp_all_views": 0.00338,  # GiB per million pixels, summed over the loaded views
    "per_mp_one_view": 0.423,  # GiB per million pixels of the largest view, at 32 threads
    "per_m_faces": 3.65,  # GiB per million faces of the mesh textured
    "threads_fitted": 32,
}
# With a TextureMesh that loads views on demand (--on-demand-images, the local full-resolution
# loader build), no view stays decoded: the run keeps only the patch crops
# (27-82 MP on the wallet, so a small multiple of the largest view). The peak is then the views
# being scored, one per thread, with their float maps. Fitted to the loader's three measured runs
# (2026-12-09: wallet level 1 at 32 threads 18.2 GiB, wallet level 0 at 8 threads 17.3 GiB,
# binchoutan level 0 at 32 threads 19.1 GiB), taking the highest per-thread cost of the three.
# Its output does not depend on the thread count, so fewer threads buy a finer level.
TEXTURE_RAM_ON_DEMAND = {
    "per_mp_crops": 0.01,  # GiB per million pixels of the largest view: the kept patch crops
    "per_mp_one_view": 0.877,  # GiB per million pixels of the largest view, at 32 threads
    "per_m_faces": 3.65,
    "threads_fitted": 32,
}
MIN_ON_DEMAND_THREADS = 4  # the fewest threads the planner gives an on-demand run
# The memory the on-demand texture run is planned to stay under (its threads are lowered until the
# prediction fits), as a share of total RAM unless `[params.finish] ram_target_gib` sets it. Half:
# the rest stays for the desktop and whatever else runs (ComfyUI, Blender, a browser), and covers
# the model's error (its per-thread term was fitted at 8 and 32 threads, within 0.5-4 GiB). Before
# 2026-12-11 the planner filled the whole RAM (wallet, level 0: 29 threads, 53.9 GiB predicted of
# 60.6). The loader's output does not depend on the thread count, so the target changes only time.
RAM_TARGET_SHARE = 0.5
ON_DEMAND_FLAG = "--on-demand-images"
RAM_LOG = "ram_peaks.jsonl"  # the mesh stage's record in the user cache; entries tagged by stage
MIN_RESOLUTION = 640  # TextureMesh --min-resolution default: no view is scaled below this
MAX_LEVEL = 4
NORMAL_SCRIPT = Path(__file__).resolve().parent.parent / "finish" / "normal_bake.py"


class FinishParams(BaseModel):
    target_faces: int = 100_000
    min_piece_faces: int = 1000
    smooth_passes: int = 3
    supplied_mesh: str = ""  # an OBJ (its UVs are kept) or PLY used as the working mesh
    atlas_size: int = 8192
    interior_scale: float = 0.5
    padding: int = 8
    uv_tidy: bool = False  # merge sliver islands, straighten long curved strips (finish/uvtidy.py)
    watertight: bool = False  # close every hole with a smooth patch (finish/holefill.py)
    filled_scale: float = 0.25  # texel density of the patch faces, relative to the outer surface
    texture_level: int = -1  # -1: the finest that fits the RAM model; else TextureMesh's level
    normal_map: bool = True
    # a file listing the frames to texture from (one name per line, `#` lines say how they were
    # chosen); empty: every frame of the mesh's scene
    texture_frames: str = ""
    sharpness_weight: float = -1.0  # TextureMesh --sharpness-weight; -1: TextureMesh's default
    threads: int = 0  # 0 = all cores (not in any key)
    # on-demand loader: plan the texture run to stay under this many GiB; 0 = RAM_TARGET_SHARE of
    # total RAM. Output does not depend on it (only threads change), so it is in no key.
    ram_target_gib: float = Field(0.0, exclude=True)


def params_for(project: Project, **overrides) -> FinishParams:
    return FinishParams(**(project.params(NAME) | overrides))


def out_dir(project: Project, mode: str) -> Path:
    return project.exports_dir / DIR / mode


# --- the TextureMesh RAM model and the level it picks ------------------------------------------


def level_size(w: int, h: int, level: int, min_res: int = MIN_RESOLUTION) -> tuple[int, int]:
    """The size TextureMesh loads a view at: halved `level` times, but the long side not below
    `min_res` (Image::RecomputeMaxResolution)."""
    long = max(w, h)
    target = long
    for _ in range(level):
        if target // 2 < min_res:
            break
        target //= 2
    f = target / long
    return max(1, round(w * f)), max(1, round(h * f))


def texture_ram_model(
    views: list[tuple[int, int]], faces: int, level: int, threads: int = 0, on_demand: bool = False
) -> float:
    """Predicted TextureMesh peak (GiB) before any learned correction. `on_demand`: the build
    loads views on demand (`texture_on_demand`)."""
    if not views:
        return 0.0
    sizes = [level_size(w, h, level) for w, h in views]
    mp = [w * h / 1e6 for w, h in sizes]
    th = threads if threads > 0 else (os.cpu_count() or TEXTURE_RAM["threads_fitted"])
    k = TEXTURE_RAM_ON_DEMAND if on_demand else TEXTURE_RAM
    kept = k["per_mp_crops"] * max(mp) if on_demand else k["per_mp_all_views"] * sum(mp)
    return (
        kept
        + k["per_mp_one_view"] * max(mp) * th / k["threads_fitted"]
        + k["per_m_faces"] * faces / 1e6
    )


_ON_DEMAND: dict[tuple[str, int, int], bool] = {}


def texture_on_demand(d: Path) -> bool:
    """Whether the TextureMesh in `d` can load views on demand (its --help lists
    --on-demand-images). Remembered per program file (path, size, mtime)."""
    t = d / "TextureMesh"
    try:
        st = t.stat()
    except OSError:
        return False
    key = (str(t), st.st_size, int(st.st_mtime))
    if key not in _ON_DEMAND:
        import tempfile

        try:
            with tempfile.TemporaryDirectory() as tmp:  # it writes TextureMesh-*.log into its cwd
                out = subprocess.run([str(t), "--help"], capture_output=True, text=True,
                                     timeout=60, cwd=tmp)  # fmt: skip
            _ON_DEMAND[key] = ON_DEMAND_FLAG in (out.stdout + out.stderr)
        except (OSError, subprocess.SubprocessError):
            _ON_DEMAND[key] = False
    return _ON_DEMAND[key]


def learned_factor(loader: str = "all-views") -> float:
    """The highest measured/predicted ratio of earlier finishing runs on this machine (>= 1), from
    runs of the same loader (records without one are all-views runs)."""
    f = M.cache_root() / RAM_LOG
    best = 1.0
    if not f.exists():
        return best
    for ln in f.read_text().splitlines():
        try:
            r = json.loads(ln)
            if (
                r.get("stage") == "finish_texture"
                and r.get("model_gib")
                and r.get("loader", "all-views") == loader
            ):
                best = max(best, float(r["peak_gib"]) / float(r["model_gib"]))
        except (ValueError, TypeError, KeyError):
            continue
    return best


def total_ram_gb() -> float:
    """The RAM this run may use: the machine's, or a container's limit when lower
    (core/resources.py). A name here so tests can patch it."""
    from turntable2mesh.core import resources

    return resources.total_ram_gb()


def ram_target(p: FinishParams) -> float:
    """The GiB the on-demand texture run is planned to stay under (RAM_TARGET_SHARE)."""
    return p.ram_target_gib if p.ram_target_gib > 0 else total_ram_gb() * RAM_TARGET_SHARE


def choose_level(
    views: list[tuple[int, int]],
    faces: int,
    budget_gib: float,
    threads: int = 0,
    factor: float = 1.0,
    on_demand: bool = False,
    target_gib: float = 0.0,
) -> tuple[int, list[dict[str, float]]]:
    """(the finest level whose predicted peak x margin fits the budget, the prediction per level).
    The coarsest level is returned when none fits (the RAM guard then decides).
    The on-demand loader's output does not depend on the thread count: for it each row also gives
    the most threads (up to `threads`, at least MIN_ON_DEMAND_THREADS) whose peak fits, and with
    `target_gib` > 0 its predicted peak must also stay at or under the target (no margin: the
    target already leaves room)."""

    def fits(pred: float) -> bool:
        return pred * memguard.MARGIN <= budget_gib and (
            not on_demand or target_gib <= 0 or pred <= target_gib
        )

    rows = []
    th_max = threads if threads > 0 else (os.cpu_count() or TEXTURE_RAM["threads_fitted"])
    for lv in range(MAX_LEVEL + 1):
        th = th_max
        if on_demand:
            floor = min(MIN_ON_DEMAND_THREADS, th_max)
            while th > floor:
                if fits(texture_ram_model(views, faces, lv, th, True) * factor):
                    break
                th -= 1
        model = texture_ram_model(views, faces, lv, th, on_demand)
        r: dict[str, float] = {
            "level": lv, "model_gib": round(model, 2), "predicted_gib": round(model * factor, 2)
        }  # fmt: skip
        if on_demand:
            r["threads"] = th
        rows.append(r)
    for r in rows:
        if fits(r["predicted_gib"]):
            return int(r["level"]), rows
    return MAX_LEVEL, rows


# --- inputs ---------------------------------------------------------------------------------


def full_mesh(project: Project, mode: str) -> tuple[Path, str]:
    """(the mesh stage's full mesh, the stage that made it)."""
    mp = M.params_for(project, mask_mode=mode)
    stage = "mesh_refine" if mp.refine else "mesh_reconstruct"
    path = M.out_dir(project, mode) / ("refined.ply" if mp.refine else "mesh.ply")
    if load_manifest(project, stage, mode) is None or not path.exists():
        raise NeedsInput(
            f"no {path.name} from the mesh stage ({mode}): run `turntable2mesh mesh` first"
        )
    return path, stage


def supplied_path(project: Project, p: FinishParams) -> Path | None:
    if not p.supplied_mesh:
        return None
    s = Path(p.supplied_mesh).expanduser()
    s = s if s.is_absolute() else project.root / s
    if not s.exists():
        raise NeedsInput(f"[params.finish] supplied_mesh not found: {s}")
    return s


def blender_bin(project: Project) -> str | None:
    from turntable2mesh.core.config import binary

    b = binary(project.config, "blender")
    return b if (Path(b).exists() or shutil.which(b)) else None


def blender_version(b: str) -> str:
    try:
        out = subprocess.run([b, "--version"], capture_output=True, text=True, timeout=60).stdout
        return out.splitlines()[0].strip() if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def photo_pixel(project: Project, mode: str, centre: np.ndarray) -> float | None:
    """Median over views of the full-resolution pixel footprint at the object's centre (mesh units):
    distance along the optical axis / focal length."""
    sp = M.out_dir(project, mode) / "colmap" / "sparse"
    cams, ims = sp / "cameras.txt", sp / "images.txt"
    if not (cams.exists() and ims.exists()):
        return None
    fx = {}
    for ln in cams.read_text().splitlines():
        f = ln.split()
        if f and not ln.startswith("#"):
            fx[f[0]] = float(f[4])
    out, odd = [], True
    for ln in ims.read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        if odd:
            f = ln.split()
            qw, qx, qy, qz = map(float, f[1:5])
            t = np.array(list(map(float, f[5:8])))
            R = np.array(
                [
                    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
                ]
            )
            z = (R @ centre + t)[2]
            if z > 0 and f[8] in fx:
                out.append(z / fx[f[8]])
        odd = not odd
    return float(np.median(out)) if out else None


def scale_factor(project: Project, mode: str) -> float | None:
    """mm per mesh unit from the mesh stage's scale (mesh_scale's manifest), when it has one. The
    factor is mm per solve unit, so it holds for every mesh made from the solve."""
    m = load_manifest(project, "mesh_scale", mode)
    s = m.summary if m else {}
    return float(s["scale_factor"]) if s.get("units") == "mm" and s.get("scale_factor") else None


# --- the unit bodies -----------------------------------------------------------------------


def _mesh_body(project: Project, p: FinishParams, mode: str) -> UnitOutput:
    from turntable2mesh.finish import objio, require_libs, workmesh

    od = out_dir(project, mode)
    od.mkdir(parents=True, exist_ok=True)
    for f in ("work.ply", "work.obj", "work.mtl", FILLED):
        (od / f).unlink(missing_ok=True)
    sup = supplied_path(project, p)
    if sup is not None:
        m = objio.load_mesh(sup)
        if m.has_uvs and p.watertight:
            raise NeedsInput(
                "watertight closes the working mesh before its UVs are made: a supplied mesh "
                "with UVs can't be closed; supply it without UVs (a PLY) or turn watertight off"
            )
        if not m.has_uvs and p.watertight:
            stats = {
                "supplied": project.rel(sup) if sup.is_relative_to(project.root) else str(sup),
                "supplied_uvs": False,
            }
            V, F = _close(od, m.V, m.F, stats)
            objio.save_ply(od / "work.ply", V, F)
            return UnitOutput(paths=[od / "work.ply", od / FILLED], summary=stats)
        if m.has_uvs:  # kept as it is, UVs and all (finish_uv copies them through)
            objio.save_obj(od / "work.obj", m.V, m.F, m.VT, m.FT, "colour.png")
            out = od / "work.obj"
        else:
            objio.save_ply(od / "work.ply", m.V, m.F)
            out = od / "work.ply"
        stats = {
            "supplied": project.rel(sup) if sup.is_relative_to(project.root) else str(sup),
            "faces": int(len(m.F)),
            "vertices": int(len(m.V)),
            "supplied_uvs": m.has_uvs,
        }
        return UnitOutput(paths=[out] + ([od / "work.mtl"] if m.has_uvs else []), summary=stats)
    require_libs()
    src, _ = full_mesh(project, mode)
    full = objio.load_ply(src)
    V, F, stats = workmesh.make_working_mesh(
        full.V, full.F, p.target_faces, p.min_piece_faces, p.smooth_passes
    )
    paths = [od / "work.ply"]
    if p.watertight:
        V, F = _close(od, V, F, stats)
        paths.append(od / FILLED)
    objio.save_ply(od / "work.ply", V, F)
    return UnitOutput(paths=paths, summary={"source": project.rel(src), **stats})


def _close(od: Path, V: np.ndarray, F: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fill every hole (watertight); work_filled.npz marks the added faces; stats gain the fill's
    figures and the closed mesh's topology."""
    from turntable2mesh.finish import holefill

    before = holefill.topology(V, F)
    V2, F2, filled, fs = holefill.fill_holes(V, F)
    after = holefill.topology(V2, F2)
    np.savez_compressed(od / FILLED, filled=filled)
    stats["watertight"] = {**fs, "before": before, "after": after}
    stats["faces"], stats["vertices"] = int(len(F2)), int(len(V2))
    if "boundary_edges" in stats:
        stats["boundary_edges"] = after["boundary_edges"]
    if not after["closed_manifold"] or after["pieces"] != 1:
        log.warning("watertight: the closed mesh is not one closed manifold piece: %s", after)
    return V2, F2


def filled_faces(project: Project, mode: str) -> np.ndarray | None:
    """The watertight patch faces of the working mesh (a face mask), or None."""
    f = out_dir(project, mode) / FILLED
    if not f.exists():
        return None
    return np.load(f)["filled"]


def _uv_body(project: Project, p: FinishParams, mode: str) -> UnitOutput:
    from turntable2mesh.finish import layout, objio, require_libs, uvs

    od = out_dir(project, mode)
    for f in ("asset.obj", "asset.mtl", "uv_meta.npz", "uv_layout.png"):
        (od / f).unlink(missing_ok=True)
    s = scale_factor(project, mode)
    units = "mm" if s else "solve units"
    k = s or 1.0
    if (od / "work.obj").exists():  # supplied with UVs: kept unchanged (no repair)
        m = objio.load_obj(od / "work.obj")
        st = uvs.supplied_uv_stats(m.V, m.F, m.VT, m.FT, p.atlas_size)
        summary = {"supplied": True, "atlas": p.atlas_size, **st}
        cls = None
        V, F, VT, FT = m.V, m.F, m.VT, m.FT
        np.savez_compressed(od / "uv_meta.npz", face_class=np.zeros(len(m.F), np.int64))
    else:
        require_libs()
        w = objio.load_ply(od / "work.ply")
        filled = filled_faces(project, mode) if p.watertight else None
        if filled is not None and len(filled) != len(w.F):
            raise RuntimeError(f"{FILLED} does not match work.ply: run finish with --force")
        Vo, Fo, VT, summary, meta = uvs.unwrap(
            w.V,
            w.F,
            p.atlas_size,
            p.interior_scale,
            p.padding,
            tidy_uvs=p.uv_tidy,
            filled=filled,
            filled_scale=p.filled_scale,
        )
        # one vertex per position (the mesh's own), texture coordinates per corner; xatlas keeps
        # the face order, so its faces are the working mesh's
        V, F, FT = w.V, w.F, Fo
        if supplied_path(project, p) is None:  # a supplied mesh is used as it is
            V, F, FT, meta, summary["repair"] = _repair(V, F, VT, FT, meta, s, p.atlas_size)
        np.savez_compressed(od / "uv_meta.npz", **meta)
        cls = meta["face_class"]
        summary["supplied"] = False
    from turntable2mesh.finish import shading

    CN, sharp = shading.smooth_corner_normals(V, F, shading.SMOOTH_ANGLE_DEG)
    VN, FN = shading.vn_table(CN)
    objio.save_obj(od / "asset.obj", V, F, VT, FT, "colour.png", "normal.png", VN, FN)
    summary["shading"] = {
        "vertex_normals": f"smooth by angle {shading.SMOOTH_ANGLE_DEG:g} degrees",
        "angle_deg": shading.SMOOTH_ANGLE_DEG,
        "sharp_edges": sharp,
        "normals": int(len(VN)),
    }
    px = photo_pixel(project, mode, V.mean(0))
    summary["units"] = units
    for key in ("texel_outer", "texel_outer_p95", "texel_interior", "texel_interior_p95",
                "texel_filled", "texel_filled_p95"):  # fmt: skip
        if key in summary:
            summary[key] = round(summary[key] * k, 5)
    for key in ("area_outer", "area_interior", "area_filled"):
        if key in summary:
            summary[key] = round(summary[key] * k * k, 1)
    warnings = []
    if px is not None:
        summary["photo_pixel"] = round(px * k, 5)
        t = summary.get("texel_outer")
        if t is not None and t > px * k * 1.0001:
            warnings.append(
                f"outer texels ({t:.4g} {units}) are larger than the photo pixel "
                f"({px * k:.4g} {units}): a {p.atlas_size} atlas can't hold this "
                "object at photo resolution"
            )
    layout.draw(VT, FT, cls, od / "uv_layout.png", summary, units=units)
    files = [od / f for f in ("asset.obj", "asset.mtl", "uv_meta.npz", "uv_layout.png")]
    return UnitOutput(paths=files, summary=summary, warnings=warnings)


def frames_file(project: Project, p: FinishParams) -> Path | None:
    if not p.texture_frames:
        return None
    f = Path(p.texture_frames).expanduser()
    f = f if f.is_absolute() else project.root / f
    if not f.is_file():
        raise NeedsInput(f"texture frames list not found: {f}")
    return f


def read_frames(f: Path) -> tuple[list[str], str]:
    """(frame names in the file's order, without repeats; the `#` lines, joined: how they were
    chosen)."""
    names, how = [], []
    for ln in f.read_text().splitlines():
        t = ln.strip()
        if t.startswith("#"):
            how.append(t.lstrip("#").strip())
            continue
        for w in t.split():
            if w not in names:
                names.append(w)
    return names, "\n".join(x for x in how if x)


def _scene_rows(project: Project, mode: str) -> list[tuple[str, str]]:
    """(image line, points line) of every view in the mesh's COLMAP copy, in file order."""
    ims = M.out_dir(project, mode) / "colmap" / "sparse" / "images.txt"
    lines = [ln for ln in ims.read_text().splitlines() if not ln.startswith("#")]
    rows = []
    i = 0
    while i < len(lines):
        if len(lines[i].split()) >= 10:
            rows.append((lines[i], lines[i + 1] if i + 1 < len(lines) else ""))
            i += 2
        else:
            i += 1
    return rows


def texture_frames(project: Project, p: FinishParams, mode: str) -> dict[str, Any] | None:
    """The frames to texture from and how they were chosen, or None for every frame. Names match
    the scene's image names with or without their extension."""
    f = frames_file(project, p)
    if f is None:
        return None
    names, how = read_frames(f)
    rows = _scene_rows(project, mode)
    by = {}
    for r in rows:
        n = r[0].split()[9]
        by[n] = n
        by[Path(n).stem] = n
    missing = [n for n in names if n not in by]
    if missing:
        raise NeedsInput(
            f"{len(missing)} frame(s) in {f.name} are not in the mesh's scene: "
            + ", ".join(missing[:10])
        )
    if not names:
        raise NeedsInput(f"{f} lists no frames")
    used = {by[n] for n in names}
    kept = [r[0].split()[9] for r in rows if r[0].split()[9] in used]  # the scene's order
    return {
        "file": project.rel(f) if f.is_relative_to(project.root) else str(f),
        "sha256": sha256_file(f),
        "count": len(kept),
        "of": len(rows),
        "frames": [Path(n).stem for n in kept],
        "how_chosen": how or "not stated in the frames file",
    }


def _view_sizes_for(project: Project, mode: str, frames: dict[str, Any] | None):
    sizes = M._view_sizes(project, M.params_for(project, mask_mode=mode))
    if frames is None:
        return sizes
    rows = _scene_rows(project, mode)
    keep = set(frames["frames"])
    cams = M.out_dir(project, mode) / "colmap" / "sparse" / "cameras.txt"
    wh = {}
    for ln in cams.read_text().splitlines():
        t = ln.split()
        if t and not ln.startswith("#"):
            wh[t[0]] = (int(t[2]), int(t[3]))
    return [wh.get(r[0].split()[8], (0, 0)) for r in rows if Path(r[0].split()[9]).stem in keep]


def subset_scene(
    project: Project, mode: str, w: Path, frames: dict[str, Any], d: Path, logfile: Path
) -> None:
    """dense.mvs in `w` holding only the chosen frames: the mesh's COLMAP model cut to them
    (cameras unchanged, no points), images and their masks linked under colmap/images (OpenMVS
    finds a mask beside its image as <stem>.mask.png), then InterfaceCOLMAP."""
    src = M.out_dir(project, mode)
    keep = set(frames["frames"])
    sp = w / "colmap" / "sparse"
    sp.mkdir(parents=True)
    im = w / "colmap" / "images"
    im.mkdir()
    shutil.copy2(src / "colmap" / "sparse" / "cameras.txt", sp / "cameras.txt")
    real = (src / "colmap" / "images").resolve()
    out = []
    for line, _pts in _scene_rows(project, mode):
        name = line.split()[9]
        stem = Path(name).stem
        if stem not in keep:
            continue
        mask = src / "masks" / f"{stem}.mask.png"
        if not mask.exists():
            raise NeedsInput(f"no mask for {name} in the mesh stage's masks/")
        (im / name).symlink_to(os.path.relpath(real / name, im))
        (im / f"{stem}.mask.png").symlink_to(os.path.relpath(mask.resolve(), im))
        out += [line, ""]
    (sp / "images.txt").write_text("\n".join(out) + "\n")
    (sp / "points3D.txt").write_text("")
    M.run_tool(d, "InterfaceCOLMAP", ["-i", str(w / "colmap") + "/", "-o", "dense.mvs",
                                      "--image-folder", str(im) + "/"], w, logfile)  # fmt: skip


def _repair(V, F, VT, FT, meta: dict, scale: float | None, size: int):
    """Folded / creased-needle / degenerate faces collapsed (finish/repair.py): (V, F, FT, the meta
    with its per-face arrays cut to the kept faces, the report in mesh units and mm)."""
    from turntable2mesh.finish import holefill, repair

    before = holefill.topology(V, F)
    V2, F2, keep, rep_ = repair.repair(V, F)
    V3, F3, used = repair.compact(V2, F2)
    FT2 = FT[keep]
    nf = len(F)
    cls_before = np.asarray(meta.get("face_class", np.zeros(nf, np.int64)))
    meta = {
        k: (
            v[keep]
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == nf and k != "vertex_source"
            else v
        )  # fmt: skip
        for k, v in meta.items()
    }
    after = holefill.topology(V3, F3)
    if before.get("closed_manifold") and not after.get("closed_manifold"):
        raise RuntimeError(f"the fold repair broke the closed mesh: {after}")
    k = scale or 1.0
    unit = "mm" if scale else "solve units"
    # atlas position of a site: the UV centre of the kept face around its kept vertex with the most
    # atlas area (a defect face itself often has none: the unwrap puts such faces at one point)
    P2 = VT[FT2] * [size, -size] + [0, size]
    uv_area = 0.5 * np.abs(
        (P2[:, 1, 0] - P2[:, 0, 0]) * (P2[:, 2, 1] - P2[:, 0, 1])
        - (P2[:, 1, 1] - P2[:, 0, 1]) * (P2[:, 2, 0] - P2[:, 0, 0])
    )
    sites = []
    for st in rep_["sites"]:
        around = np.nonzero((F2 == st["keep"]).any(1))[0]
        if len(around) and uv_area[around].max() > 0:
            c = P2[around[np.argmax(uv_area[around])]].mean(0)
            atlas = [int(c[0]), int(c[1])]
        else:
            atlas = None
        sites.append({"atlas": atlas,
                      "position": [round(c * k, 4) for c in st["at"]],
                      "faces_removed": len(st["removed"]),
                      "moved": round(st["moved"] * k, 5),
                      "surface_change": round(st["surface_change"] * k, 5)})  # fmt: skip
    report = {
        "units": unit,
        "before": rep_["before"],
        "after": rep_["after"],
        "collapses": rep_["collapses"],
        "faces_removed": rep_["faces_removed"],
        "faces_changed": rep_["faces_changed"],
        "largest_move": round(rep_["largest_move"] * k, 5),
        "largest_surface_change": round(rep_["largest_surface_change"] * k, 5),
        "left_unrepaired": rep_["left_unrepaired"],
        "rules": rep_["rules"],
        "topology_after": after,
        "sites": sites,
    }
    meta["repair_removed"] = np.nonzero(~keep)[0]  # face indices before the repair
    # the removed faces as they were (corners, texture coordinates, UV class): the colour bake
    # still fills their atlas spots, so the repair leaves the rest of the atlas as it was
    meta["removed_xyz"] = V[F[~keep]]
    meta["removed_uv"] = VT[FT[~keep]]
    meta["removed_class"] = cls_before[~keep]
    # each removed corner: its vertex in the delivered mesh (the repair never moves a vertex it
    # keeps), or -1 for a vertex the repair took away; and its index before the repair
    remap = np.full(len(V2), -1, np.int64)
    remap[used] = np.arange(len(used))
    meta["removed_vertex"] = remap[F[~keep]]
    meta["removed_vertex_before"] = F[~keep]
    log.info("fold repair: %d collapses, %d faces removed, %d defects left",
             rep_["collapses"], rep_["faces_removed"], rep_["left_unrepaired"])  # fmt: skip
    return V3, F3, FT2, meta, report


def texture_args(
    level: int,
    mesh_path: Path,
    seam_leveling: bool,
    threads: int,
    on_demand: bool = False,
    sharpness: float = -1.0,
) -> list[str]:
    s = "1" if seam_leveling else "0"
    extra = [ON_DEMAND_FLAG, "1"] if on_demand else []
    return [
        "-i",
        "dense.mvs",
        "-m",
        str(mesh_path),
        "-o",
        "textured.mvs",
        "--ignore-mask-label",
        "0",
        "--global-seam-leveling",
        s,
        "--local-seam-leveling",
        s,
        "--export-type",
        "obj",
        "--max-texture-size",
        "8192",
        "--resolution-level",
        str(level),
        "--virtual-face-images",
        "0",
        "--max-threads",
        str(threads),
        *extra,
        *(["--sharpness-weight", f"{sharpness:g}"] if sharpness >= 0 else []),
    ]


WORK_INPUTS = ("dense.mvs", "dense.ply", "masks", "colmap")  # texture_workdir's, removed after


def texture_workdir(project: Project, mode: str, subset: bool = False) -> Path:
    """openmvs/ with relative links to the mesh stage's scene, point cloud, masks and images (the
    scene's image paths are relative), so TextureMesh reads the full-resolution images and writes
    only here. With `subset`, empty: subset_scene makes the scene."""
    w = out_dir(project, mode) / "openmvs"
    if w.exists():
        shutil.rmtree(w)
    w.mkdir(parents=True)
    if subset:
        return w
    src = M.out_dir(project, mode)
    for name in WORK_INPUTS:
        if (src / name).exists():
            (w / name).symlink_to(os.path.relpath(src / name, w))
    return w


def clear_work_inputs(w: Path) -> None:
    """Remove the scene TextureMesh read (links, or the frame subset's scene) from openmvs/: the
    export folder keeps only what was made."""
    for name in WORK_INPUTS:
        f = w / name
        if f.is_symlink() or f.is_file():
            f.unlink()
        elif f.is_dir():
            shutil.rmtree(f)


def seam_leveling(project: Project, mode: str) -> tuple[bool, str | None]:
    """The mesh settings' seam levelling, turned off (with the reason) when the OpenMVS build has
    the v2.4.0 sampler bug (mesh.seam_leveling_for)."""
    mp = M.params_for(project, mask_mode=mode)
    if not mp.seam_leveling:
        return False, None
    return M.seam_leveling_for(M.openmvs_dir(project.config), True)


def texture_plan(project: Project, p: FinishParams, mode: str) -> dict[str, Any]:
    """The level to texture at and why: views, faces, the prediction per level, the budget."""
    src, _ = full_mesh(project, mode)
    frames = texture_frames(project, p, mode)
    views = _view_sizes_for(project, mode, frames)
    faces = M.ply_counts(src).get("faces", 0)
    on_demand = texture_on_demand(M.openmvs_dir(project.config))
    loader = "on-demand" if on_demand else "all-views"
    factor = learned_factor(loader)
    budget = total_ram_gb()
    target = ram_target(p) if on_demand else 0.0
    level, rows = choose_level(views, faces, budget, p.threads, factor, on_demand, target)
    if p.texture_level >= 0:
        level = p.texture_level
    pred = next(r for r in rows if r["level"] == level)
    extra: dict[str, Any] = {}
    if on_demand:
        extra = {"threads": int(pred["threads"]), "ram_target_gib": round(target, 1)}
    return {
        **extra,
        "level": level,
        "chosen": "set" if p.texture_level >= 0 else "RAM model",
        "loader": loader,
        "views": len(views),
        "faces": faces,
        "budget_gib": round(budget, 1),
        "learned_factor": round(factor, 3),
        "predicted_gib": pred["predicted_gib"],
        "model_gib": pred["model_gib"],
        "per_level": rows,
        "frames": frames,
        "sharpness_weight": p.sharpness_weight if p.sharpness_weight >= 0 else None,
    }


def _texture_body(
    project: Project, p: FinishParams, mode: str, plan: dict[str, Any], logfile: Path
) -> UnitOutput:
    d = M.openmvs_dir(project.config)
    src, _ = full_mesh(project, mode)
    others = M.live_openmvs_jobs(exclude_pid=os.getpid())
    if others:
        o = others[0]
        raise M.ResourceBusy(
            f"finish_texture: another OpenMVS stage is running ({o['stage']} for "
            f"{o['project']}, PID {o['pid']}); OpenMVS jobs run one at a time"
        )
    res = memguard.Reservation(f"finish_texture[{mode}]", project.root.name)
    try:
        memguard.wait_for_room(
            res,
            lambda: (plan["predicted_gib"], f"level {plan['level']}, {plan['views']} views"),
            free_ram_gb,
            "finish_texture",
            mode,
        )
        frames = plan.get("frames")
        w = texture_workdir(project, mode, subset=frames is not None)
        if frames is not None:
            subset_scene(project, mode, w, frames, d, logfile)
        sl, sl_note = seam_leveling(project, mode)
        try:
            r = M.run_tool(
                d,
                "TextureMesh",
                texture_args(
                    plan["level"],
                    src.resolve(),
                    sl,
                    plan.get("threads", p.threads),
                    _od(plan),
                    p.sharpness_weight,
                ),
                w,
                logfile,
            )
        finally:
            clear_work_inputs(w)
    finally:
        res.release()
    (w / "textured.mvs").unlink(missing_ok=True)
    main = w / "textured.obj"
    if not main.exists():
        raise RuntimeError(f"TextureMesh wrote no textured.obj; log {logfile}")
    _record_peak(project, mode, plan, r["peak_rss_gb"])
    files = sorted(w.glob("textured*"))
    summary = {
        "level": plan["level"],
        "chosen": plan["chosen"],
        "views": plan["views"],
        "faces": plan["faces"],
        "predicted_gib": plan["predicted_gib"],
        "per_level": plan["per_level"],
        "budget_gib": plan["budget_gib"],
        "seam_leveling": sl,
        **(
            {
                "loader": "on-demand",
                "threads": plan.get("threads", 0),
                "ram_target_gib": plan.get("ram_target_gib"),
            }
            if _od(plan)
            else {}
        ),  # fmt: skip
        "args": texture_args(plan["level"], Path(src.name), sl, 0, _od(plan), p.sharpness_weight),
        "frames": frames,
        "sharpness_weight": p.sharpness_weight if p.sharpness_weight >= 0 else None,
        **M.obj_counts(main),
        "wall_s": r["wall_s"],
        "peak_rss_gb": r["peak_rss_gb"],
        **({"seam_leveling_off": sl_note} if sl_note else {}),
    }
    return UnitOutput(paths=files, summary=summary,
                      warnings=[f"finish_texture: {sl_note}"] if sl_note else [])  # fmt: skip


def _od(plan: dict[str, Any] | None) -> bool:
    return bool(plan) and plan.get("loader") == "on-demand"


def _record_peak(project: Project, mode: str, plan: dict[str, Any], peak: float) -> None:
    rec = {
        "stage": "finish_texture",
        "loader": plan.get("loader", "all-views"),
        "variant": f"level {plan['level']}",
        "size": plan["views"],
        "unit": "views",
        "model_gib": plan["model_gib"],
        "predicted_gib": plan["predicted_gib"],
        "peak_gib": round(peak, 2),
        "project": project.root.name,
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        M.cache_root().mkdir(parents=True, exist_ok=True)
        with open(M.cache_root() / RAM_LOG, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError as e:
        log.warning("could not record the RAM peak: %s", e)


def _bake_body(project: Project, p: FinishParams, mode: str) -> UnitOutput:
    from turntable2mesh.finish import bake, objio, require_libs

    require_libs()
    od = out_dir(project, mode)
    src = objio.load_obj(od / "openmvs" / "textured.obj")
    work = objio.load_obj(od / "asset.obj")
    filled = _filled_in_uvs(od, len(work.F))
    work, filled, n_removed = _with_removed_faces(od, work, filled)
    info = bake.bake_colour(src, work, p.atlas_size, od / "colour.png", filled=filled)
    if n_removed:
        info["removed_faces_baked"] = n_removed
    k = scale_factor(project, mode) or 1.0
    info["distance_to_source"] = {a: round(b * k, 5) for a, b in info["distance_to_source"].items()}
    info["units"] = "mm" if k != 1.0 else "solve units"
    return UnitOutput(paths=[od / "colour.png"], summary=info)


def _with_removed_faces(od: Path, work, filled: np.ndarray | None):
    """(the mesh to bake colour from, its patch-face mask, how many faces were added back): the
    asset with the faces the fold repair removed put back in their old places, as they were, so
    their atlas spots get colour and the empty-atlas fill around every chart stays as it was
    without the repair. No face of the asset uses those texels. A removed corner whose vertex the
    asset keeps uses that vertex (it never moved), so removed patch faces are coloured with their
    patch as before."""
    from turntable2mesh.finish.objio import Mesh

    f = od / "uv_meta.npz"
    if not f.exists():
        return work, filled, 0
    meta = np.load(f)
    if "removed_xyz" not in meta or not len(meta["repair_removed"]):
        return work, filled, 0
    idx, xyz, uv, cls = (meta[k] for k in ("repair_removed", "removed_xyz", "removed_uv",
                                           "removed_class"))  # fmt: skip
    vid = meta["removed_vertex"].copy()
    before = meta["removed_vertex_before"]
    n = len(work.F) + len(idx)
    gone = np.zeros(n, bool)
    gone[idx] = True
    kept_pos = np.nonzero(~gone)[0]
    if len(kept_pos) != len(work.F):
        raise RuntimeError("uv_meta.npz does not match asset.obj: run finish with --force")
    # vertices the repair took away: one new vertex each, where they were
    lost = vid < 0
    ub, first = np.unique(before[lost], return_index=True)
    nv = len(work.V)
    vid[lost] = nv + np.searchsorted(ub, before[lost])
    newV = xyz[lost][first]
    F = np.zeros((n, 3), np.int64)
    FT = np.zeros((n, 3), np.int64)
    F[kept_pos], FT[kept_pos] = work.F, work.FT
    F[idx] = vid
    nt = len(work.VT)
    FT[idx] = nt + np.arange(3 * len(idx)).reshape(-1, 3)
    out = Mesh(
        V=np.concatenate([work.V, newV.reshape(-1, 3)]),
        F=F,
        VT=np.concatenate([work.VT, uv.reshape(-1, 2)]),
        FT=FT,
    )
    fl = np.zeros(n, bool)
    if filled is not None:
        fl[kept_pos] = filled
    fl[idx] = cls == 2
    return out, (fl if fl.any() else None), int(len(idx))


def _filled_in_uvs(od: Path, n_faces: int) -> np.ndarray | None:
    """The patch faces (UV class 2) of asset.obj, or None when there are none."""
    f = od / "uv_meta.npz"
    if not f.exists():
        return None
    cls = np.load(f)["face_class"]
    if len(cls) != n_faces or not (cls == 2).any():
        return None
    return cls == 2


def normal_distances(project: Project, mode: str) -> tuple[float, float]:
    """(cage extrusion, max ray distance) in mesh units: the working mesh's largest distance from
    the full mesh (finish_mesh's check), at least 1e-4 of the object's size; rays reach 2x that."""
    m = load_manifest(project, "finish_mesh", mode)
    d = (m.summary.get("distance_to_full") or {}).get("max") if m else None
    from turntable2mesh.finish import objio

    V = objio.load_obj(out_dir(project, mode) / "asset.obj").V
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    cage = max(float(d or 0.0), 1e-4 * diag)
    return cage, 2 * cage


def _normal_body(project: Project, p: FinishParams, mode: str, logfile: Path) -> UnitOutput:
    import time

    b = blender_bin(project)
    if b is None:
        raise NeedsInput(
            "Blender not found (for the normal map): set [binaries] blender or put "
            "blender on PATH, or set [params.finish] normal_map = false"
        )
    od = out_dir(project, mode)
    src, _ = full_mesh(project, mode)
    cage, ray = normal_distances(project, mode)
    out = od / "normal.png"
    out.unlink(missing_ok=True)
    cmd = [
        b,
        "-b",
        "--factory-startup",
        "--python",
        str(NORMAL_SCRIPT),
        "--",
        str(od / "asset.obj"),
        str(src.resolve()),
        str(out),
        str(p.atlas_size),
        f"{cage:.6g}",
        f"{ray:.6g}",
    ]
    t0 = time.monotonic()
    with open(logfile, "a") as fh:
        fh.write(f"\n### started normal bake {datetime.now().isoformat(timespec='seconds')}\n")
        fh.write("### " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            preexec_fn=M._die_with_parent,
        )
        _, status, ru = os.wait4(proc.pid, 0)
    code = os.waitstatus_to_exitcode(status)
    if code != 0 or not out.exists():
        raise RuntimeError(f"Blender's normal bake failed (exit {code}); log {logfile}")
    summary = {
        "cage_extrusion": cage,
        "max_ray_distance": ray,
        "wall_s": round(time.monotonic() - t0, 1),
        "peak_rss_gb": round(ru.ru_maxrss / 2**20, 2),
    }
    from turntable2mesh.finish import bake, objio

    work = objio.load_obj(od / "asset.obj")
    filled = _filled_in_uvs(od, len(work.F))
    if filled is not None:  # no surface there to bake from: flat
        summary["flat_on_patches"] = bake.flatten_normals(
            out, work, filled, p.atlas_size, max(1, p.padding // 2)
        )
    summary["baked_for"] = "the OBJ's vertex normals" if _has_vn(od / "asset.obj") else "smooth"
    from turntable2mesh.finish import wedges

    meta = od / "uv_meta.npz"
    cls = np.load(meta)["face_class"] if meta.exists() else None
    scan = wedges.scan(out, work.VT, work.FT, cls, p.atlas_size, work.V, work.F)
    summary["wedge_scan"] = scan
    warnings = []
    if scan["wedges"]:
        where = ", ".join(f"({w['x']}, {w['y']}) {w['faces']}" for w in scan["found"][:8])
        warnings.append(
            f"finish_normal: {scan['wedges']} sharp wedge(s) at folds in normal.png at atlas "
            f"{where}" + (" ..." if scan["wedges"] > 8 else "")
        )
    return UnitOutput(paths=[out], summary=summary, warnings=warnings)


def _has_vn(obj: Path) -> bool:
    with open(obj, "rb") as fh:
        return any(ln.startswith(b"vn ") for ln in fh)


# --- specs, run, summary --------------------------------------------------------------------


class _Key(BaseModel):
    """The params a unit's key depends on (only what changes its output)."""

    model_config = {"extra": "allow"}
    # settings that join a key only when set (the default keys stay as they were): one gone is
    # the setting back at its default, a settings change (core/effects.py classify)
    WHEN_SET: ClassVar[frozenset[str]] = frozenset(
        {"frames", "sharpness_weight", "watertight", "filled_scale"}
    )


def _key(**kw) -> _Key:
    return _Key(**kw)


def specs(
    project: Project, p: FinishParams, mode: str, plan: dict | None, tools: dict[str, str]
) -> dict[str, Any]:
    up = lambda s: upstream_digest(project, s, mode)  # noqa: E731
    sup = supplied_path(project, p)
    if sup is not None:
        mesh_in = {"supplied": sha256_file(sup)}
    else:
        _, stage = full_mesh(project, mode)
        mesh_in = {"mesh": up(stage)}
    # watertight joins the keys only when on, so the default keys (and caches) stay as they were
    wt = {"watertight": True} if p.watertight else {}
    mesh_key = (
        _key(supplied=bool(sup), **wt)
        if sup
        else _key(
            target_faces=p.target_faces,
            min_piece_faces=p.min_piece_faces,
            smooth_passes=p.smooth_passes,
            **wt,
        )
    )
    out: dict[str, Any] = {
        "finish_mesh": lambda: CacheSpec(
            "finish_mesh", UNIT_VERSION["finish_mesh"], mesh_key, mesh_in, {}, mode
        ),
        "finish_uv": lambda: CacheSpec(
            "finish_uv",
            UNIT_VERSION["finish_uv"],
            _key(
                atlas_size=p.atlas_size,
                interior_scale=p.interior_scale,
                padding=p.padding,
                uv_tidy=p.uv_tidy,
                **({"watertight": True, "filled_scale": p.filled_scale} if p.watertight else {}),
            ),
            {
                "mesh": up("finish_mesh"),
                "scale": up("mesh_scale") if scale_factor(project, mode) else "",
            },
            {"xatlas": tools.get("xatlas", "")},
            mode,
        ),
    }

    def tex_spec():
        _, stage = full_mesh(project, mode)
        fr = (plan or {}).get("frames")
        return CacheSpec(
            "finish_texture",
            UNIT_VERSION["finish_texture"],
            _key(
                level=plan["level"] if plan else -1,
                seam_leveling=seam_leveling(project, mode)[0],
                **({"loader": "on-demand"} if _od(plan) else {}),
                # the frame subset and sharpening join the key only when set, so the default keys
                # (and caches) stay as they were
                **({"frames": fr["frames"]} if fr else {}),
                **({"sharpness_weight": p.sharpness_weight} if p.sharpness_weight >= 0 else {}),
            ),
            {"densify": up("mesh_densify"), "mesh": up(stage), "import": up("mesh_import")},
            {"openmvs": tools.get("openmvs", "")},
            mode,
        )

    out["finish_texture"] = tex_spec
    out["finish_bake"] = lambda: CacheSpec(
        "finish_bake",
        UNIT_VERSION["finish_bake"],
        _key(atlas_size=p.atlas_size),
        {"texture": up("finish_texture"), "uv": up("finish_uv")},
        {},
        mode,
    )

    def normal_spec():
        _, stage = full_mesh(project, mode)
        return CacheSpec(
            "finish_normal",
            UNIT_VERSION["finish_normal"],
            _key(atlas_size=p.atlas_size),
            {"uv": up("finish_uv"), "mesh": up(stage), "work": up("finish_mesh")},
            {"blender": tools.get("blender", "")},
            mode,
        )

    out["finish_normal"] = normal_spec
    return out


def logfile_for(project: Project) -> Path:
    d = project.reports_dir / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"finish-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"


def run(
    project: Project,
    params: FinishParams | None = None,
    mode: str | None = None,
    force: bool = False,
    logfile: Path | None = None,
) -> list[StageResult]:
    """Every finishing unit for one mask mode, in order, then summary.json (and asset_mm.obj)."""
    p = params or params_for(project)
    mode = mode or M.params_for(project).mask_mode
    full_mesh(project, mode)  # NeedsInput before anything is written
    od = out_dir(project, mode)
    od.mkdir(parents=True, exist_ok=True)
    logfile = logfile or logfile_for(project)
    d = M.openmvs_dir(project.config)
    tools = {"openmvs": M.tools_record(d).get("openmvs", "")}
    try:
        import xatlas

        tools["xatlas"] = getattr(xatlas, "__version__", "xatlas")
    except ImportError:
        pass
    b = blender_bin(project) if p.normal_map else None
    if b:
        tools["blender"] = blender_version(b)
    plan = texture_plan(project, p, mode)
    log.info(
        "finish_texture: level %d (%s), predicted %.1f GiB of %.1f%s",
        plan["level"],
        plan["chosen"],
        plan["predicted_gib"],
        plan["budget_gib"],
        f" ({plan['threads']} threads, target {plan['ram_target_gib']} GiB)" if _od(plan) else "",
    )
    sp = specs(project, p, mode, plan, tools)
    bodies = {
        "finish_mesh": lambda: _mesh_body(project, p, mode),
        "finish_uv": lambda: _uv_body(project, p, mode),
        "finish_texture": lambda: _texture_body(project, p, mode, plan, logfile),
        "finish_bake": lambda: _bake_body(project, p, mode),
        "finish_normal": lambda: _normal_body(project, p, mode, logfile),
    }
    results = []
    for stage in STAGES:
        if stage == "finish_normal" and not p.normal_map:
            continue
        with open(logfile, "a") as fh:
            fh.write(f"started {stage} {datetime.now().isoformat(timespec='seconds')}\n")
        res = run_cached(project, sp[stage](), bodies[stage], force=force)
        results.append(in_todays_words(res))
    write_summary(project, p, mode)
    return results


def in_todays_words(res: StageResult) -> StageResult:
    """A unit result as the terminal and the window's log print it: a wedge scan cached by older
    code ("relief") reads "in the scan"."""
    from turntable2mesh.finish import wedges

    if res.summary.get("wedge_scan"):
        res.summary["wedge_scan"] = wedges.plain(res.summary["wedge_scan"])
    return res


def write_summary(project: Project, p: FinishParams, mode: str) -> dict[str, Any] | None:
    """summary.json: the finished asset's files with hashes, how each part was made, times and RAM;
    asset_mm.obj/.mtl when the mesh has a scale. Written only when every unit has a manifest."""
    from turntable2mesh.finish import wedges

    od = out_dir(project, mode)
    ms = {s: load_manifest(project, s, mode) for s in STAGES}
    need = [s for s in STAGES if s != "finish_normal" or p.normal_map]
    if any(ms[s] is None for s in need):
        return None
    s = scale_factor(project, mode)
    files: dict[str, Any] = {}
    if s:
        _write_scaled(od / "asset.obj", od / "asset_mm.obj", s)
    for key, name in (
        ("mesh", "asset.obj"),
        ("mesh_mm", "asset_mm.obj"),
        ("colour", "colour.png"),
        ("normal", "normal.png"),
        ("uv_layout", "uv_layout.png"),
        ("openmvs_texture", "openmvs/textured.obj"),
    ):
        f = od / name
        if f.exists() and (key != "normal" or p.normal_map):
            files[key] = {"file": project.rel(f), "sha256": sha256_file(f)}
    t = ms["finish_texture"]
    out = {
        "mask_mode": mode,
        "files": files,
        "units": "mm" if s else "solve",
        "scale_factor": s,
        "working_mesh": {
            k: ms["finish_mesh"].summary.get(k)
            for k in (
                "faces",
                "vertices",
                "faces_full",
                "pieces_removed",
                "boundary_edges",
                "supplied",
                "supplied_uvs",
                "watertight",
            )
            if k in ms["finish_mesh"].summary
        },
        "uv": {
            k: v
            for k, v in ms["finish_uv"].summary.items()
            if k not in ("resources", "repair", "shading")
        },
        "frames": (
            {k: v for k, v in t.summary["frames"].items()}
            if t.summary.get("frames")
            else {"count": t.summary.get("views"), "chosen": "every frame of the mesh's scene"}
        ),
        "sharpening": (
            {"sharpness_weight": t.summary["sharpness_weight"], "set": True}
            if t.summary.get("sharpness_weight") is not None
            else {"sharpness_weight": None, "set": False, "note": "TextureMesh's default"}
        ),
        "shading": ms["finish_uv"].summary.get("shading"),
        "repair": _repair_summary(ms["finish_uv"].summary.get("repair")),
        "texture": {
            "tool": "TextureMesh",
            "openmvs_version": t.tools.get("openmvs"),
            **{
                k: t.summary.get(k)
                for k in (
                    "level",
                    "chosen",
                    "views",
                    "predicted_gib",
                    "peak_rss_gb",
                    "wall_s",
                    "args",
                )  # fmt: skip
            },
            **({"loader": "on-demand"} if t.summary.get("loader") == "on-demand" else {}),
        },
        "bake": {k: v for k, v in ms["finish_bake"].summary.items() if k != "resources"},
        "normal": (
            {
                k: (wedges.plain(v) if k == "wedge_scan" else v)
                for k, v in ms["finish_normal"].summary.items()
                if k != "resources"
            }
            | {"space": "tangent (MikkTSpace)", "tool": ms["finish_normal"].tools.get("blender")}
        )
        if p.normal_map and ms["finish_normal"]
        else None,
        "steps": {
            st: {
                "duration_s": round(ms[st].duration_s, 1),
                "peak_gib": (
                    ms[st].summary.get("peak_rss_gb")
                    or (ms[st].summary.get("resources") or {}).get("peak_rss_gib")
                ),
            }
            for st in need
        },
        "manifests": {st: project.rel(manifest_path(project, st, mode)) for st in need},
    }
    out["contents"] = folder_contents(od)
    atomic_write_json(od / "summary.json", out)
    return out


def _repair_summary(r: dict | None) -> dict | None:
    if not r:
        return None
    return {k: v for k, v in r.items() if k != "topology_after"} | {
        "closed_manifold_after": r.get("topology_after", {}).get("closed_manifold")
    }


def folder_contents(od: Path) -> dict[str, dict[str, Any]]:
    """Every file in the export folder but summary.json (it can't hold its own hash): path from
    the folder -> size and sha256; a link is listed as a link with its target."""
    out: dict[str, dict[str, Any]] = {}
    for root, dirs, files in os.walk(od):
        r = Path(root)
        for n in sorted(files) + sorted(d for d in dirs if (r / d).is_symlink()):
            f = r / n
            rel = f.relative_to(od).as_posix()
            if rel == "summary.json":
                continue
            if f.is_symlink():
                out[rel] = {"link": os.readlink(f)}
            else:
                out[rel] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
    return dict(sorted(out.items()))


def _write_scaled(src: Path, dst: Path, s: float) -> None:
    """The asset in millimetres: vertex lines scaled, everything else as it is; own .mtl copy."""
    lines = []
    for ln in src.read_text().splitlines():
        if ln.startswith("v "):
            x, y, z = (float(v) * s for v in ln.split()[1:4])
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        elif ln.startswith("mtllib"):
            lines.append(f"mtllib {dst.with_suffix('.mtl').name}")
        else:
            lines.append(ln)
    dst.write_text("\n".join(lines) + "\n")
    shutil.copyfile(src.with_suffix(".mtl"), dst.with_suffix(".mtl"))


def summary_text(summary: dict[str, Any]) -> list[str]:
    u = summary["uv"]
    units = u.get("units", "")
    lines = [
        f"working mesh: {summary['working_mesh'].get('faces', 0):,} faces",
        f"UVs: {u.get('islands', '?')} islands, fill {100 * u.get('fill', 0):.1f} %, "
        f"outer texel {u.get('texel_outer', float('nan')):.4g} {units}",
        f"texture: TextureMesh level {summary['texture']['level']} "
        f"({summary['texture']['chosen']}), peak {summary['texture'].get('peak_rss_gb')} GiB"
        + (", views loaded on demand" if summary["texture"].get("loader") == "on-demand" else ""),
    ]
    fr = summary.get("frames") or {}
    if fr.get("frames"):
        lines.append(f"frames: {fr['count']} of {fr['of']} from {fr['file']}")
    sh = summary.get("sharpening") or {}
    if sh.get("set"):
        lines.append(f"sharpening: TextureMesh sharpness weight {sh['sharpness_weight']:g}")
    r = summary.get("repair")
    if r:
        lines.append(
            f"repair: {r['collapses']} folded/degenerate spots collapsed "
            f"({r['faces_removed']} faces), {r['left_unrepaired']} left"
        )
    sd = summary.get("shading")
    if sd:
        lines.append(f"shading: {sd['vertex_normals']} ({sd['sharp_edges']:,} sharp edges)")
    from turntable2mesh.finish import wedges

    ws = wedges.plain((summary.get("normal") or {}).get("wedge_scan"))
    if ws is not None:
        lines.append(
            (
                "normal map wedge scan: none at folds"
                if not ws["wedges"]
                else f"normal map wedge scan: {ws['wedges']} at folds, at atlas "
                + ", ".join(f"({x['x']}, {x['y']})" for x in ws["found"][:6])
            )
            + (f"; {ws['in_scan']} spot(s) in the scan, not at a fold" if ws.get("in_scan") else "")
        )
    w = summary["working_mesh"].get("watertight")
    if w:
        a = w.get("after", {})
        lines.insert(
            1,
            f"watertight: {w['loops_filled']} holes closed ({w['faces_added']:,} faces added); "
            f"boundary edges {a.get('boundary_edges')}, pieces {a.get('pieces')}, "
            f"closed manifold {'yes' if a.get('closed_manifold') else 'NO'}",
        )
    return lines
