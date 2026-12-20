"""Mask (DESIGN.md §4.4): SAM 2 object masks per ring, combined with the BiRefNet backdrop masks,
cleaned, QA-checked, and written as COLMAP masks.

Per ring (cache unit = ring; inputs = backdrop masks, the ring's frames, its prompts file):
  1. SAM 2 video propagation from the prompts (GPU worker; all stale rings in one job), or
     image mode for single-frame rings;
  2. final = (fg > 0.5) ∩ dilate(object), contact-line erosion;
  3. turntable region: from the ring's clean plate when the geometry stage has one, else
     fitted over the ring and checked for plausibility (area, and b/a against
     the camera elevation); an implausible fit makes check (a) "unavailable" for the ring;
  4. speck cleanup inside the region; QA (a) dropped parts, (b) kept-area jumps and dips,
     (d) kept turntable inside the object outline: computed and written to qa.csv only,
     not tagged on the sheets or the CLI line until it's tuned;
     (w) frames outside the propagation window of a correction (±window_frames) keep their
     anchors-only mask; one the corrections would have changed by > window_flag_px and
     > window_flag_rel x the ring's median would-be change is flagged for review, never
     changed (DESIGN.md §4.4 step 6);
  5. outputs: 20_masks/<ring>/{object,final}/<stem>.png (ML size), COLMAP masks
     20_masks/colmap/<stem>.jpg.png (proxy size, 0/255, nearest), and in
     50_reports/masks/<ring>/: contact_sheet.jpg (three-color), flagged_sheet.jpg, qa.csv.
     Frames with applied per-frame cuts also keep their mask without the cuts (same speck
     cleanup) at proxy size in 20_masks/colmap_uncut/<stem>.jpg.png, indexed in
     20_masks/<ring>/uncut.json with the sha256 of the COLMAP mask written in the same run:
     the fullres export clears the cut polygons on it at full size, so the exported cut
     edge is the user's polygon at full resolution, and refuses an uncut mask from another
     run.

The round-base rule (`base_fit`, [params.mask] base_fit = "auto" | "off"): when the solve shows
a round base (`stages/base_fit.py` states the tests), step 2 also keeps the BiRefNet pixels
inside the base's projected foot that touch the final mask, before per-frame cuts. Sets without
a round base, or before the first solve, are skipped with a note in the summary.
"""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict

from turntable2mesh.core import events
from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.core.durations import fmt_duration
from turntable2mesh.core.hashing import atomic_write_json, digest, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    NeedsInput,
    StageResult,
    UnitOutput,
    freshness,
    load_manifest,
    manifest_path,
    needs_run,
    run_cached,
    upstream_digest,
)
from turntable2mesh.gpu.runner import run_gpu_task
from turntable2mesh.ml import registry
from turntable2mesh.ml.versions import ml_versions
from turntable2mesh.qa import checks, cleanup, overlay, turntable
from turntable2mesh.stages import backdrop, base_fit, geometry
from turntable2mesh.stages.group import (
    Ring,
    camera_elevation,
    load_grouping,
    position_signature,
)
from turntable2mesh.stages.ingest import load_frames

log = logging.getLogger(__name__)

NAME = "mask"
VERSION = 8  # 2: check (d), cut prompts; 3: propagation window; 4: relative window flag;
# 5: a correction's lasso / cut builds on the frame's current mask; 6: round-base rule;
# 7: a lasso is exact on the frame where it is drawn (after SAM 2 and the clean-up);
# 8: check (b) doesn't join a part-turn ring's first and last frames as neighbours
# The version in SAM 2's part of the key (`sam_spec`): bumps that change only post-processing
# leave it, so SAM 2 doesn't re-run for them.
SAM_VERSION = 5
# params that change only post-processing: not in SAM 2's part of the key
POST_ONLY = {"base_fit", "base_fit_large_px", "base_fit_large_rel"}
SAM2 = "sam2.1-hiera-large"


class MaskParams(BaseModel):
    dilate_px: int = 4
    erode_px: int = 2  # contact-line erosion
    reach_px: int = 6
    speck_frac: float = 0.002
    min_flag_blob: int = 300  # QA (a): flag when the largest dropped blob >= this (ML px)
    color_tol: float = 14.0
    jump_rel: float = 0.15
    jump_abs: float = 0.002
    d_min_ratio: float = 32.0  # QA (d): turntable/object appearance likelihood ratio
    d_min_enclosed: float = 0.97  # QA (d): share of the ring around a blob that is kept
    d_min_flag_blob: int = 300  # QA (d): flag when the largest enclosed blob >= this (ML px)
    # propagation window (DESIGN.md §4.4 step 6): corrections change masks
    # only within this many frames of the corrected frame; None = the whole ring
    window_frames: int | None = 6
    # flag a frame outside the window only when its would-be change exceeds window_flag_px
    # AND window_flag_rel x the ring's median would-be change (ring-wide jitter of
    # ~500-1,350 px flagged 48 GPU-set frames at a fixed 1,000 px)
    window_flag_px: int = 2500
    window_flag_rel: float = 2.0
    # the round-base rule (stages/base_fit.py): "auto" runs it when the solve shows a round
    # base; frames adding more than max(large_px, large_rel x the ring's median) are listed
    base_fit: Literal["auto", "off"] = "auto"
    base_fit_large_px: int = 2000
    base_fit_large_rel: float = 3.0


# --- paths ----------------------------------------------------------------------------


def ring_dir(project: Project, ring: str) -> Path:
    return project.masks_dir / ring


def report_dir(project: Project, ring: str) -> Path:
    return project.reports_dir / "masks" / ring


def colmap_mask(project: Project, stem: str) -> Path:
    return project.masks_dir / "colmap" / f"{stem}.jpg.png"


def uncut_mask(project: Project, stem: str) -> Path:
    """A frame's proxy-size mask without its per-frame cuts (frames with applied cuts only)."""
    return project.masks_dir / "colmap_uncut" / f"{stem}.jpg.png"


def uncut_index(project: Project, ring: str) -> Path:
    return ring_dir(project, ring) / "uncut.json"


# the cut inputs' format: bumping it re-runs post-processing (not SAM 2) of rings with cuts only
CUTS_FORMAT = 2  # 2: uncut masks kept (the fullres export cuts them at full size)


def frame_index(project: Project) -> dict:
    return {f.stem: f for f in load_frames(project).frames}


def ml_size(frame) -> tuple[int, int]:
    im = Image.open(frame)
    return im.size


def prompt_px(fp: P.FramePrompt, size: tuple[int, int]) -> dict:
    out = {
        "frame": fp.frame,
        "pos": P.to_px(fp.pos, size),
        "neg": P.to_px(fp.neg, size),
        "lasso": [P.to_px(poly, size) for poly in fp.lasso],
        "cut": [P.to_px(poly, size) for poly in fp.cut],
    }
    if getattr(fp, "only_frame", False):  # "This frame": SAM 2 changes this frame only
        out["only"] = True
    return out


def frame_lassos(rp: P.RingPrompts | None, size: tuple[int, int]) -> dict[int, list]:
    """Frame -> its lassos as [(keep polygons, remove polygons)] in px of `size` (w, h): the
    anchor's, then the correction's (the later edit wins). Frames without lassos are left out."""
    out: dict[int, list] = {}
    if rp is None:
        return out
    for fp in [*rp.anchors, *rp.corrections]:
        if fp.lasso or fp.cut:
            out.setdefault(fp.frame, []).append(
                ([P.to_px(pl, size) for pl in fp.lasso], [P.to_px(pl, size) for pl in fp.cut])
            )
    return out


def has_lassos(rp: P.RingPrompts | None) -> bool:
    return bool(rp) and any(fp.lasso or fp.cut for fp in [*rp.anchors, *rp.corrections])


def link_frames(project: Project, ring: Ring, fi: dict) -> Path:
    """20_masks/<ring>/frames/00000.jpg … symlinks to the ML proxies (SAM 2's video loader
    reads a folder of index-named JPEGs)."""
    d = ring_dir(project, ring.id) / "frames"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.iterdir():
        old.unlink()
    for k, stem in enumerate(ring.frames):
        os.symlink(project.root / fi[stem].ml, d / f"{k:05d}.jpg")
    return d


# --- stage ----------------------------------------------------------------------------


def params_for(project: Project, **overrides) -> MaskParams:
    return MaskParams(**(project.params(NAME) | overrides))


def cache_spec(
    project: Project,
    ring: Ring,
    params: MaskParams,
    rp: P.RingPrompts,
    geo: StageResult | None = None,
    cuts: FC.RingCuts | None = None,
    base: str | None = None,
) -> CacheSpec:
    """The ring's cache key. Per-frame cuts join it only when the ring has some (rings without
    cuts keep their key); `sam_spec` is the same without them: SAM 2 re-runs only when that
    one changes."""
    inputs = {
        # local: a ring reads only its own frames' backdrop masks, so photos added to the
        # project (backdrop extended, earlier masks unchanged) leave the ring up to date
        "backdrop": upstream_digest(project, backdrop.NAME, local=True),
        "ring": digest(ring.model_dump(include={"frames", "mode"})),
        "prompts": rp.digest,
    }
    tt, how = geometry.mask_region(geo)
    if tt is not None:  # only rings with a clean-plate region get the extra input (Phase 1
        # rings keep their cache key)
        inputs["plate_region"] = digest({"region": geometry.region_dict(tt), "source": how})
    if cuts is not None and cuts.cuts:
        inputs["frame_cuts"] = digest({"cuts": cuts.digest, "format": CUTS_FORMAT})
    if base is not None:  # only rings with a detected round base (others keep their key)
        inputs["base_fit"] = base
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        unit=ring.id,
        params=params,
        inputs=inputs,
        tools={"sam2": registry.MODELS[SAM2].sha256},
    )


class _Params(BaseModel):
    model_config = ConfigDict(extra="allow")


def sam_spec(spec: CacheSpec) -> CacheSpec:
    """The part of a ring's cache key that the SAM 2 output depends on (no per-frame cuts, no
    round base, no post-processing-only params or versions)."""
    return CacheSpec(
        stage=spec.stage,
        version=SAM_VERSION,
        unit=spec.unit,
        params=_Params(**spec.params.model_dump(mode="json", exclude=POST_ONLY)),
        inputs={k: v for k, v in spec.inputs.items() if k not in ("frame_cuts", "base_fit")},
        tools=spec.tools,
    )


def base_basis(project: Project, rings: list[Ring]) -> str:
    """What SAM 2's object masks depend on, for every ring: the round-base record is refitted
    only when this changes (not after every re-solve)."""
    rps = {r.id: P.load(project, r.id) for r in rings}
    return digest(
        {
            "backdrop": upstream_digest(project, backdrop.NAME),
            "rings": {
                r.id: [r.frames, r.mode, rps[r.id].digest] for r in rings if rps[r.id] is not None
            },
        }
    )


def base_record(project: Project, rings: list[Ring], fi: dict, write: bool = True) -> dict:
    """The round-base record for the current SAM 2 outputs: the stored one when its basis
    matches, else fitted from the current model (`base_fit.fit`; write=False only looks)."""
    basis = base_basis(project, rings)
    rec = base_fit.load(project)
    if rec is not None and rec.get("basis") == basis:
        return rec

    def obj(ring: str, stem: str) -> np.ndarray:
        return np.asarray(Image.open(ring_dir(project, ring) / "object" / f"{stem}.png")) > 127

    sizes = {s: Image.open(project.root / f.ml).size for s, f in fi.items()}
    return base_fit.fit(project, rings, basis, sizes, obj, write=write)


def base_fit_pending(project: Project) -> bool:
    """True when the rule is on, a solved model exists and no record matches the current SAM 2
    outputs: `run` then masks and solves once more (a new project's first solve)."""
    if params_for(project).base_fit != "auto" or base_fit.main_model(project) is None:
        return False
    g = load_grouping(project)
    rec = base_fit.load(project)
    return rec is None or rec.get("basis") != base_basis(project, g.rings)


def sam_output_current(project: Project, ring: Ring, spec: CacheSpec) -> bool:
    """True when the ring's stored SAM 2 object masks were made from the current SAM 2 inputs
    (only per-frame cuts changed), so post-processing can run without SAM 2."""
    m = load_manifest(project, NAME, ring.id)
    if m is None:
        return False
    sk = sam_spec(spec).key
    if m.summary.get("sam_key", m.key) != sk:
        return False
    od = ring_dir(project, ring.id) / "object"
    return all((od / f"{s}.png").exists() for s in ring.frames)


def _sam_jobs(
    project: Project, rings: list[Ring], rps: dict, fi: dict, window: int | None = None
) -> tuple[list, list]:
    video, image = [], []
    for ring in rings:
        rp = rps[ring.id]
        rd = ring_dir(project, ring.id)
        images = [str(project.root / fi[s].ml) for s in ring.frames]
        fgs = [str(backdrop.fg_dir(project) / f"{s}.png") for s in ring.frames]
        outs = [str(rd / "object" / f"{s}.png") for s in ring.frames]
        size = ml_size(images[0])
        if ring.mode == "image":
            a = rp.anchors[0]
            image.append(
                {"image": images[0], "fg": fgs[0], "prompt": prompt_px(a, size), "out": outs[0]}
            )
        else:
            video.append(
                {
                    "ring": ring.id,
                    "frames_dir": str(link_frames(project, ring, fi)),
                    "images": images,
                    "fgs": fgs,
                    "outs": outs,
                    "anchors": [prompt_px(a, size) for a in rp.anchors],
                    "corrections": [prompt_px(c, size) for c in rp.corrections],
                    "window": window,
                }
            )
    return video, image


# --- older code and held rings ---------------------------------------------------------------


def _planned_spec(project: Project, g, r: Ring, params: MaskParams, rps: dict, cuts: dict,
                  geo: dict) -> CacheSpec:  # fmt: skip
    """The ring's cache key as it stands before SAM 2 runs, with the round-base part of the
    stored record (as `add.masks_current` builds it), so it compares with the manifest."""
    feet = None
    if params.base_fit == "auto" and r.mode == "video" and base_fit.main_model(project) is not None:
        try:
            rec = _pre_base_record(project, g)
            feet = base_fit.feet_digest(rec, r.frames) if rec else None
        except Exception as e:  # noqa: BLE001 - can't tell: the key reads stale, the ring runs
            log.debug("%s: round base not read: %s", r.id, e)
    return cache_spec(project, r, params, rps[r.id], geo.get(r.id), cuts[r.id], feet)


_PRE_BASE: dict = {}


def _pre_base_record(project: Project, g) -> dict | None:
    k = (str(project.root), base_basis(project, g.rings))
    if k not in _PRE_BASE:
        _PRE_BASE.clear()
        _PRE_BASE[k] = base_record(project, g.rings, frame_index(project), write=False)
    return _PRE_BASE[k]


def _older_code_rings(project: Project, g, todo: list[Ring], params: MaskParams, rps: dict,
                      cuts: dict, geo: dict) -> set[str]:  # fmt: skip
    """Rings Process leaves as they are: built with older code (not a declared fix, not
    included). Decided before SAM 2, so SAM 2 never re-runs for them."""
    from turntable2mesh.core.effects import skip_reason

    out = set()
    for r in todo:
        spec = _planned_spec(project, g, r, params, rps, cuts, geo)
        if freshness(project, spec) == "done":
            continue
        why = skip_reason(project, load_manifest(project, NAME, r.id), spec)
        if why:
            log.info("mask[%s]: left as it is (%s)", r.id, why)
            out.add(r.id)
    return out


def held_rings(project: Project) -> list[str]:
    """In a project with added photos: the rings the last solve holds (recorded in its
    ring_inputs), less the rings its latest registration added (still being fixed)."""
    from turntable2mesh.core.sources import has_added_photos
    from turntable2mesh.core.stage import Manifest

    if not has_added_photos(project):
        return []
    from turntable2mesh.stages import solve

    m = load_manifest(project, solve.NAME)
    if m is None and solve.held_manifest_path(project).exists():
        m = Manifest.model_validate_json(solve.held_manifest_path(project).read_text())
    if m is None:
        return []
    new = set((m.summary.get("register") or {}).get("new_rings") or [])
    return [r for r in (m.summary.get("ring_inputs") or {}) if r not in new]


def backup_rings(project: Project, rings: list[str]) -> Path:
    """Copy the rings' masks, COLMAP masks, prompts, cuts and manifests to
    70_backups/remask-<time>/ before they are re-masked."""
    import shutil
    from datetime import datetime

    g = load_grouping(project)
    frames = {r.id: r.frames for r in g.rings}
    d = project.root / "70_backups" / f"remask-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)

    def cp(src: Path) -> None:
        if not src.exists():
            return
        dst = d / src.relative_to(project.root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copy2,
                            dirs_exist_ok=True)  # fmt: skip
        else:
            shutil.copy2(src, dst)

    for ring in rings:
        cp(ring_dir(project, ring))
        cp(P.prompts_path(project, ring))
        cp(FC.cuts_path(project, ring))
        cp(manifest_path(project, NAME, ring))
        for s in frames.get(ring, []):
            cp(colmap_mask(project, s))
            cp(uncut_mask(project, s))
    return d


def held_guard(project: Project, rings: list[str], replace_held: bool = False,
               covered: list[str] = ()) -> Path | None:  # fmt: skip
    """Before re-masking `rings`: refuse when they (with `covered`, rings already guarded and
    backed up in this run) cover every ring the solve holds (nothing would be left to hold),
    else back up the held ones and say they'll be re-registered."""
    held = held_rings(project)
    hit = [r for r in held if r in rings and r not in covered]
    if not hit:
        return None
    if set(held) <= set(hit) | set(covered) and not replace_held:
        raise NeedsInput(
            f"mask: this would re-mask every ring the solve holds ({', '.join(held)}), so the "
            "next solve could hold nothing and would need --resolve (a full re-solve can put "
            "rings on the wrong side). Nothing was written. "
            f"To do it anyway: turntable2mesh mask {project.root} --replace-held"
        )
    d = backup_rings(project, hit)
    log.warning("mask: re-masking held ring(s) %s; backed up to %s. The next solve registers "
                "them again (their poses can move); the other rings stay held",
                ", ".join(hit), d)  # fmt: skip
    return d


def run(
    project: Project,
    gpu: int,
    params: MaskParams | None = None,
    rings: list[str] | None = None,
    force: bool = False,
    sam: bool = True,
    replace_held: bool = False,
) -> list[StageResult]:
    """Mask the rings (default: all). `sam=False` (a per-frame cut save) refuses to run SAM 2:
    it raises when a ring's SAM 2 output isn't current.

    Rings built with older code are left as they are under Process (core/effects.py), decided
    before SAM 2 runs. In a project with added photos, re-masking a ring the solve holds backs
    up that ring first; re-masking every held ring is refused before anything is written unless
    `replace_held` (the solve would hold nothing and need --resolve)."""
    params = params or params_for(project)
    from turntable2mesh.core.pipeline import blocked_text

    g = load_grouping(project)
    todo = [r for r in g.rings if rings is None or r.id in rings]
    if not g.confirmed or P.missing(project, [r.id for r in todo]):
        text = blocked_text(project, "mask", action="mask", include_target=False)
        if text and rings is not None:  # only the chosen rings' anchor clicks block this run
            miss = P.missing(project, [r.id for r in todo])
            text = "\n".join(
                ln if ". anchor clicks:" not in ln else
                ln.split(":")[0] + ": " + ", ".join(miss) + "  [needs you]"
                for ln in text.splitlines()
            )  # fmt: skip
        raise NeedsInput(text or "grouping not confirmed or anchors missing")
    rps = {r.id: P.load(project, r.id) for r in todo}
    cuts = {r.id: FC.load(project, r.id) for r in todo}
    geo = geometry.run(project, todo)  # clean-plate regions, marker angles (cached)
    specs = {
        r.id: cache_spec(project, r, params, rps[r.id], geo.get(r.id), cuts[r.id]) for r in todo
    }
    older = set() if force else _older_code_rings(project, g, todo, params, rps, cuts, geo)
    will = [r for r in todo if r.id not in older
            and (force or freshness(project, _planned_spec(project, g, r, params, rps, cuts, geo))
                 != "done")]  # fmt: skip
    held_guard(project, [r.id for r in will], replace_held)
    need_sam = [r for r in todo if r.id not in older
                and (force or not sam_output_current(project, r, specs[r.id]))]  # fmt: skip
    if need_sam and not sam:
        raise RuntimeError(
            f"SAM 2 output isn't current for {', '.join(r.id for r in need_sam)}: "
            "a per-frame cut needs the ring masked first (turntable2mesh run)"
        )
    fi = frame_index(project)
    sam_report: dict = {}
    if need_sam:
        weights = registry.weights_path(project.config, SAM2)
        registry.verify(weights, registry.MODELS[SAM2])
        video, image = _sam_jobs(project, need_sam, rps, fi, params.window_frames)
        events.progress(NAME, None, 0, len(todo), f"SAM 2 on {len(need_sam)} ring(s)")
        if video:
            res = run_gpu_task("sam2_rings", {"weights": str(weights), "rings": video}, gpu=gpu)
            sam_report.update(res["rings"])
            log.info("SAM 2: models loaded in %s on %s", fmt_duration(res["load_s"]), res["device"])
        if image:
            res = run_gpu_task("sam2_frames", {"weights": str(weights), "items": image}, gpu=gpu)
            for it in image:
                sam_report[Path(it["out"]).parent.parent.name] = {"frames": 1}
    rec: dict | None = None
    if params.base_fit == "auto":  # after SAM 2: the fit reads the object masks
        rec = base_record(project, g.rings, fi)
        specs = {
            r.id: cache_spec(project, r, params, rps[r.id], geo.get(r.id), cuts[r.id],
                             base_fit.feet_digest(rec, r.frames) if r.mode == "video" else None)
            for r in todo
        }  # fmt: skip
    stale = [r for r in todo if force or needs_run(project, specs[r.id])]
    extra = [r.id for r in stale if r not in will]  # e.g. a round-base change after SAM 2
    if extra:
        held_guard(project, extra, replace_held, covered=[r.id for r in will])
    for r in stale:
        if r not in need_sam:
            log.info("%s: per-frame cuts or the round base changed only; no SAM 2", r.id)
    results = []
    for i, r in enumerate(todo):
        events.progress(NAME, None, i, len(todo), r.id)
        results.append(
            run_cached(
                project,
                specs[r.id],
                lambda r=r: _postprocess(
                    project,
                    r,
                    params,
                    fi,
                    sam_report.get(r.id, _previous_sam(project, r)),
                    geometry.mask_region(geo.get(r.id)),
                    cuts[r.id],
                    sam_spec(specs[r.id]).key,
                    _base_for(rec, params, r),
                    rps[r.id],
                ),
                force=force,
            )
        )
    events.progress(NAME, None, len(todo), len(todo), "done")
    return results


# --- post-processing (CPU) -------------------------------------------------------------


def _base_for(rec: dict | None, p: MaskParams, ring: Ring) -> dict:
    """What `_postprocess` needs of the round-base record for one ring."""
    if p.base_fit == "off":
        return {"status": "off", "note": "[params.mask] base_fit = off"}
    if rec is None:
        return {"status": "no record", "note": ""}
    out = {"status": rec.get("status"), "note": rec.get("note", "")}
    if ring.mode != "video":
        return out | {"status": "skipped", "note": "single-frame ring"}
    if rec.get("status") == "detected":
        out["feet"] = {s: rec.get("feet", {}).get(s) for s in ring.frames}
    return out


def _previous_sam(project: Project, ring: Ring) -> dict:
    """The SAM 2 report of the last run (kept when only per-frame cuts changed)."""
    m = load_manifest(project, NAME, ring.id)
    return dict(m.summary.get("sam2", {})) if m else {}


def window_limit(changes: list[int], p: MaskParams) -> tuple[float, float]:
    """(ring median, flag limit) for would-be changes outside the propagation window: a
    frame is flagged above max(window_flag_px, window_flag_rel x median)."""
    med = float(np.median(changes)) if changes else 0.0
    return med, max(p.window_flag_px, p.window_flag_rel * med)


def _load_masks(project: Project, ring: Ring, fi: dict):
    rd = ring_dir(project, ring.id)
    rgbs = [np.asarray(Image.open(project.root / fi[s].ml).convert("RGB")) for s in ring.frames]
    fgs = [
        np.asarray(Image.open(backdrop.fg_dir(project) / f"{s}.png"), np.float32) / 255
        for s in ring.frames
    ]
    objs = [
        np.asarray(Image.open(rd / "object" / f"{s}.png"), np.float32) / 255 for s in ring.frames
    ]
    return rgbs, fgs, objs


def _postprocess(
    project: Project,
    ring: Ring,
    p: MaskParams,
    fi: dict,
    sam: dict,
    plate: tuple[turntable.Turntable | None, str] = (None, ""),
    cuts: FC.RingCuts | None = None,
    sam_key: str = "",
    base: dict | None = None,
    rp: P.RingPrompts | None = None,
) -> UnitOutput:
    rgbs, fgs, objs = _load_masks(project, ring, fi)
    shape = fgs[0].shape
    finals = [
        cleanup.combine(fg, o, p.erode_px, p.reach_px, p.dilate_px)
        for fg, o in zip(fgs, objs, strict=True)
    ]
    base = base or {"status": "no record", "note": ""}
    base_px: list[int] | None = None
    base_box: dict[int, list[int]] = {}
    if base.get("feet") is not None:  # the round base, before per-frame cuts (cuts win)
        base_px = []
        for i, stem in enumerate(ring.frames):
            add = base_fit.add_foot(finals[i], fgs[i] > 0.5, base["feet"].get(stem))
            base_px.append(int(add.sum()))
            if add.any():
                finals[i] = finals[i] | add
                ys, xs = np.nonzero(add)
                base_box[i] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    # a lasso means exactly what it covers on the frame where it is drawn (SAM 2 took it as a
    # prompt, and carries it to the other frames; `combine` grew the object back into thin
    # remove strips). Before per-frame cuts: a cut is a later, explicit edit of the frame.
    lasso_keep: dict[int, np.ndarray] = {}
    lasso_rows: list[dict] = []
    for i, la in frame_lassos(rp, (shape[1], shape[0])).items():
        if 0 <= i < len(finals):
            before = finals[i]
            finals[i], lasso_keep[i] = cleanup.exact_lassos(before, fgs[i], la)
            lasso_rows.append({"frame": i, "added_px": int((finals[i] & ~before).sum()),
                               "removed_px": int((before & ~finals[i]).sum())})  # fmt: skip
    cut_rows: list[dict] = []
    uncut: dict[int, np.ndarray] = {}  # frame -> its mask without cuts (frames with applied cuts)
    if cuts is not None:  # per-frame cuts, re-applied to every run's masks (logged per frame)
        for i in range(len(finals)):
            fc = cuts.for_frame(i)
            if fc:
                before = finals[i]
                finals[i], rows_i = FC.apply(finals[i], fc)
                cut_rows += rows_i
                if any(r["status"] == "applied" for r in rows_i):
                    uncut[i] = before
    elev = None
    if ring.mode == "video":
        elev = camera_elevation(
            [position_signature(project.root / fi[s].ml) for s in ring.frames[::2]]
        )
    plate_tt, plate_how = plate
    if plate_tt is not None:  # measured on the ring's clean plate
        tt = plate_tt
        ok, why = turntable.plausibility(tt, shape)
    else:
        tt = turntable.fit(fgs, objs, rgbs)
        ok, why = turntable.plausibility(tt, shape, elev)
    region = tt.region(shape) if ok else np.zeros(shape, bool)
    region_g = tt.region(shape, grow=8) if ok else region
    ref = checks.backdrop_reference(rgbs, fgs)
    rows, hits_all = [], []
    for i, stem in enumerate(ring.frames):
        specks = 0
        if ok:
            pre = finals[i]
            finals[i], specks = cleanup.clean_specks(finals[i], region, p.speck_frac)
            if i in lasso_keep:  # what a keep lasso holds isn't a speck (cuts stay applied)
                back = pre & ~finals[i] & lasso_keep[i]
                finals[i] = finals[i] | back
                specks -= int(back.sum())
            if i in uncut:
                uncut[i], _ = cleanup.clean_specks(uncut[i], region, p.speck_frac)
            hits, blobs = checks.dropped(fgs[i], finals[i], region_g, rgbs[i], ref, p.color_tol)
        else:
            hits, blobs = np.zeros(shape, bool), []
        hits_all.append(hits)
        rows.append(
            {
                "frame": i,
                "stem": stem,
                "specks_removed_px": specks,
                "qa_a_px": int(hits.sum()),
                "qa_a_max_blob": blobs[0][0] if blobs else 0,
                "qa_a_blob_bbox": list(blobs[0][1:]) if blobs else "",
                "kept_px": int(finals[i].sum()),
            }
        )
    model = checks.appearance_model(rgbs, fgs, finals, region, region_g) if ok else None
    for i, r in enumerate(rows):
        d_hits, d_blobs = (
            checks.kept_turntable(
                finals[i], region_g, rgbs[i], model, p.d_min_ratio, min_enclosed=p.d_min_enclosed
            )
            if model is not None
            else (np.zeros(shape, bool), [])
        )
        r["qa_d_px"] = int(d_hits.sum())
        r["qa_d_max_blob"] = d_blobs[0][0] if d_blobs else 0
        r["qa_d_blob_bbox"] = list(d_blobs[0][1:5]) if d_blobs else ""
    kept = [int((f & region).sum()) if ok else int(f.sum()) for f in finals]
    jumps = checks.kept_jumps(kept, p.jump_rel, p.jump_abs, shape[0] * shape[1],
                              closed=ring.turn != "part")  # fmt: skip
    outside = {int(k): v for k, v in sam.get("outside_window_px", {}).items()}
    w_med, w_lim = window_limit(list(outside.values()), p)
    if base_px is not None:  # the column only where the rule ran (others keep their qa.csv)
        for r, n in zip(rows, base_px, strict=True):
            r["base_px"] = n
    for r, j in zip(rows, jumps, strict=True):
        r["window_px"] = outside.get(r["frame"], "")
        r["flag_w"] = outside.get(r["frame"], 0) > w_lim
        r["flag_a"] = ok and r["qa_a_max_blob"] >= p.min_flag_blob
        r["flag_b"] = j["flag"] if ring.mode == "video" else False
        r["flag_d"] = r["qa_d_max_blob"] >= p.d_min_flag_blob
        r["b_kind"] = j["kind"]
        r["b_jump_px"] = j["jump_px"]

    rd, rep = ring_dir(project, ring.id), report_dir(project, ring.id)
    (rd / "final").mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    (project.masks_dir / "colmap").mkdir(parents=True, exist_ok=True)
    outs: list[Path] = [rd / "object", rd / "final"]
    tiles, flagged = [], []
    uncut_idx: dict[str, dict] = {}
    for i, stem in enumerate(ring.frames):
        fin = finals[i]
        Image.fromarray(fin.astype(np.uint8) * 255).save(rd / "final" / f"{stem}.png")
        big = fi[stem].proxy_size
        cm = colmap_mask(project, stem)
        Image.fromarray(fin.astype(np.uint8) * 255).resize(tuple(big), Image.NEAREST).save(cm)
        outs.append(cm)
        um = uncut_mask(project, stem)
        if i in uncut:
            um.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(uncut[i].astype(np.uint8) * 255).resize(tuple(big), Image.NEAREST).save(
                um
            )
            uncut_idx[stem] = {
                "colmap_mask_sha256": sha256_file(cm),
                "cuts": [
                    r["cut"] for r in cut_rows if r["frame"] == i and r["status"] == "applied"
                ],
            }
            # not a stage output: the solve keys on the mask outputs, and the uncut copies
            # matter only to the fullres export (which checks them by sha256 and keys on them)
        elif um.exists():  # no applied cut any more (undone, flagged): drop the stale copy
            um.unlink()
        bad = rows[i]["flag_a"] or rows[i]["flag_b"] or rows[i]["flag_w"]  # (d): qa.csv only
        im = overlay.overlay(
            rgbs[i],
            fgs[i],
            fin,
            region=region if bad and ok else None,
            hits=hits_all[i] if bad else None,
        )
        im.thumbnail((320, 320))
        d = ImageDraw.Draw(im)
        d.text((4, 2), f"{i}", fill="white", font_size=18)
        if bad:
            tag = "+".join(k[-1] for k in ("flag_a", "flag_b", "flag_w") if rows[i][k])
            d.rectangle((0, 0, im.width - 1, im.height - 1), outline=(255, 255, 0), width=5)
            d.text((30, 2), f"QA {tag}", fill="yellow", font_size=18)
            b = overlay.overlay(
                rgbs[i], fgs[i], fin, region=region if ok else None, hits=hits_all[i]
            )
            b.thumbnail((800, 800))
            flagged.append(overlay.label(b, f"{ring.id} frame {i} ({stem}) QA {tag}"))
        tiles.append(im)
    overlay.sheet(tiles, rep / "contact_sheet.jpg")
    overlay.sheet(flagged, rep / "flagged_sheet.jpg", cols=2)
    with open(rep / "qa.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    warnings = [] if ok else [f"{ring.id}: QA (a) unavailable: {why}"]
    flagged_cuts = [r for r in cut_rows if r["status"] == "flagged"]
    for r in flagged_cuts:
        warnings.append(
            f"{ring.id} f{r['frame']}: per-frame cut {r['cut']} not applied: it would remove "
            f"{r['removed_px']} px (saved {r['saved_px']}, limit {r['limit_px']}); review it"
        )
    for r in cut_rows:
        log.info(
            "%s f%d: per-frame cut %s %s (%d px; saved %d, limit %d)",
            ring.id, r["frame"], r["cut"], r["status"], r["removed_px"], r["saved_px"],
            r["limit_px"],
        )  # fmt: skip
    if uncut_idx:
        atomic_write_json(uncut_index(project, ring.id), uncut_idx)
    elif uncut_index(project, ring.id).exists():
        uncut_index(project, ring.id).unlink()
    if cut_rows:
        with open(rep / "frame_cuts.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cut_rows[0]))
            w.writeheader()
            w.writerows(cut_rows)
    elif (rep / "frame_cuts.csv").exists():
        (rep / "frame_cuts.csv").unlink()
    summary = {
        "frames": len(rows),
        "mode": ring.mode,
        "turntable": tt.as_list() if tt else None,
        "turntable_ok": ok,
        "turntable_note": why,
        "turntable_source": plate_how or "ring-wide fit",
        "elevation_deg": round(elev, 1) if elev is not None else None,
        "flag_a": [r["frame"] for r in rows if r["flag_a"]],
        "flag_b": [f"{r['frame']}:{r['b_kind']}" for r in rows if r["flag_b"]],
        "flag_w": [r["frame"] for r in rows if r["flag_w"]],  # outside the window, for review
        "window_median_px": round(w_med),
        "kept_in_region": kept,
        "qa_d_available": model is not None,
        "qa_d_frames": sum(r["flag_d"] for r in rows),  # untuned; see qa.csv
        "specks_removed_frames": sum(r["specks_removed_px"] > 0 for r in rows),
        "sam2": sam,
        "sam_key": sam_key,
        "frame_cuts_applied": sum(r["status"] == "applied" for r in cut_rows),
        "frame_cuts_flagged": [f"{r['frame']}:{r['cut']}" for r in flagged_cuts],
        "base_fit": _base_summary(base, base_px, base_box, ring, p),
        "exact_lassos": lasso_rows,  # px each frame's own lassos changed after SAM 2
        "versions": ml_versions(sam2=True),  # for the record; not in the cache key
    }
    outs += [rep / "contact_sheet.jpg", rep / "qa.csv"]
    if cut_rows:
        outs.append(rep / "frame_cuts.csv")
    if flagged:
        outs.append(rep / "flagged_sheet.jpg")
    elif (rep / "flagged_sheet.jpg").exists():
        (rep / "flagged_sheet.jpg").unlink()
    for r in lasso_rows:
        log.info("%s f%d: lassos applied exactly (+%d px kept, -%d px removed after SAM 2)",
                 ring.id, r["frame"], r["added_px"], r["removed_px"])  # fmt: skip
    bf = summary["base_fit"]
    if bf.get("applied"):
        log.info("%s: round base added to %d of %d frames (median %d px, max %d px); %d over "
                 "%d px listed", ring.id, bf["frames_changed"], len(rows), bf["added_px_median"],
                 bf["added_px_max"], len(bf["large"]), bf["large_limit_px"])  # fmt: skip
    log.info(
        "%s: (a) %s, (b) %s%s",
        ring.id,
        summary["flag_a"],
        summary["flag_b"],
        "" if ok else f" [(a) unavailable: {why}]",
    )
    return UnitOutput(paths=outs, warnings=warnings, summary=summary)


def _base_summary(base: dict, px: list[int] | None, boxes: dict[int, list[int]], ring: Ring,
                  p: MaskParams) -> dict:  # fmt: skip
    """The mask summary's `base_fit`: what the round-base rule did on this ring. `large` lists
    the frames over max(base_fit_large_px, base_fit_large_rel x the ring's median) with the
    added pixels' box (ML px): the flags stage shows them on the Masks screen."""
    out: dict = {"status": base.get("status"), "note": base.get("note", ""), "applied": False}
    if px is None:
        return out
    med = float(np.median(px)) if px else 0.0
    lim = max(p.base_fit_large_px, p.base_fit_large_rel * med)
    return out | {
        "applied": True,
        "frames_changed": sum(n > 0 for n in px),
        "added_px_total": int(sum(px)),
        "added_px_median": round(med),
        "added_px_max": max(px) if px else 0,
        "large_limit_px": round(lim),
        "large": [
            {"frame": i, "stem": ring.frames[i], "added_px": n, "bbox": boxes[i]}
            for i, n in enumerate(px)
            if n > lim
        ],  # fmt: skip
    }
