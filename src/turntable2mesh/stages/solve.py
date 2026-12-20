"""Solve (DESIGN.md §4.6): masked COLMAP SfM of the proxies, CPU SIFT by default.

  1. layout: 40_colmap/images/<stem>.jpg (relative symlinks to 10_proxy), one image list per
     lens group; masks from 20_masks/colmap/<stem>.jpg.png (black = ignored);
  2. feature extraction per lens group: one shared camera, `camera_model` (a param; RAW
     proxies have no in-camera lens correction), the EXIF focal length as the start;
  3. adaptive SIFT: when the median keypoints per frame is below a threshold that scales with
     the proxy size (`low_texture_features_per_mp` x megapixels), re-extract into a fresh
     database with low-texture SIFT (as the figure set needs). The old fixed 800 was set on
     1600 px JPEGs and never fired at 3200 px;
  4. features detected on SfM-only proxies (default; `sfm_proxies = false` turns it off): a
     fixed, set-wide sharpened/local-contrast copy in 40_colmap/sfm_images, hashed in the
     manifest (DESIGN.md §4.1; stages/sfm_proxy.py);
     exhaustive matching; 5. mapper with defaults (multiple models kept: the validate stage
     ignores fragments contained in the main model); 6. every model to TXT + model_analyzer.

Only frames of rings with `solve = true` go in. Outputs: 40_colmap/{database.db, sparse/<n>,
txt/<n>, lists/, logs/}; the solve summary (features, SIFT mode, times, models) is in the
manifest.

Photos added to a solved project (`turntable2mesh add`; DESIGN.md §4.6): the solve
registers the new frames into the existing model instead of solving again (colmap/register.py):
the rings whose masks are unchanged since the last solve are held (poses and camera bit-equal),
rings with changed masks are removed and registered again, new rings are registered. When the
held frames' inputs changed (proxies re-decoded, settings or COLMAP changed), it stops and says
so: a full re-solve of every frame runs only with `--resolve` (on the Radeon a full re-solve with
the added rings put three passed rings on the wrong side of the card).
"""

from __future__ import annotations

import contextvars
import copy
import logging
import os
import shutil
import sqlite3
import statistics
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import memory, tool
from turntable2mesh.colmap import model as M
from turntable2mesh.colmap.register import renumber_images
from turntable2mesh.core import events
from turntable2mesh.core.durations import fmt_duration
from turntable2mesh.core.hashing import atomic_write_json, digest, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.resources import ResourceSampler, _rss_kib, free_ram_gb
from turntable2mesh.core.stage import (
    CacheSpec,
    Manifest,
    NeedsInput,
    StageError,
    StageResult,
    UnitOutput,
    digest_set,
    load_manifest,
    outputs_unchanged,
    run_cached,
    same_input,
    upstream_digest,
)
from turntable2mesh.stages import mask, sfm_proxy
from turntable2mesh.stages.group import load_grouping
from turntable2mesh.stages.ingest import load_frames
from turntable2mesh.stages.sfm_proxy import SfmProxyParams

log = logging.getLogger(__name__)

NAME = "solve"
# 2: SfM-only proxies by default, their files hashed in the manifest; 3: silhouette join;
# 4: turntable registration of folded rings; 5: strategy auto (board-level rings registered last)
# 6: fixed RANSAC seeds (repeatable verification and registration); the turntable judge needs
# the ring judged (a result holding too few of its frames isn't applied)
# 7: frames the turntable registration leaves misfitting or under-observed get one retry, then
# are left out, named (left_out_frames)
# 8: turning rings that misfit their masks go through the turntable registration together
# (kept if fewer of their frames are off); frames that fitted before keep their pose
# 9: the silhouette join also joins separate models (then new points and a joint bundle
# adjustment); when most turning rings misfit their masks at once, their blocks are fitted to
# each other by the join instead of the per-ring repair
# 10: multi-start mapping (seeds in batches of 4, the best start kept, the next ones tried when
# its repair fails the gate); a join is applied only when the moved part's cameras end up about
# as far from the object as the fixed part's; the weak staged attempt is gone
# 12: the joint bundle adjustment after a join across models runs after the staged registration,
# so it uses the board-level rings' links (the wallet: 19 shared points between the parts before,
# thousands after); join_guard
VERSION = 12


class SolveParams(BaseModel):
    camera_model: Literal["SIMPLE_RADIAL", "RADIAL", "OPENCV"] = "SIMPLE_RADIAL"
    # 800 keypoints at the 1600 x 1067 proxies the trigger was set on = 470 per MP; at
    # 3200 x 2134 that is ~3,200 (the figure's 952 now triggers, the GPU set's 4,125 not)
    low_texture_features_per_mp: float = 470.0
    low_texture: Literal["auto", "on", "off"] = "auto"
    use_gpu: bool = False  # OpenGL SIFT on AMD is opt-in (DESIGN.md §4.6)
    matcher: Literal["exhaustive"] = "exhaustive"
    # SfM-only proxies (default): features are detected on a fixed, set-wide
    # sharpened/local-contrast copy; the mapper still reads the normal proxies (DESIGN.md §4.1)
    sfm_proxies: bool = True
    sfm_filter: SfmProxyParams = SfmProxyParams()
    # silhouette join: parts of the main model that share no 3D points are
    # fitted to each other's masks with one similarity transform each
    silhouette_join: Literal["auto", "off"] = "auto"
    join_min_frames: int = 10  # a smaller part is left as it is (reported)
    join_max_outside_pct: float = 5.0  # a fit leaving more points outside the masks isn't applied
    # images sharing fewer points than this don't link parts (stray matches: the MSI's sides came
    # out linked by single points, no pair sharing two); a fit is applied only when the parts as
    # solved leave more than join_max_outside_pct outside each other's masks
    join_min_shared: int = 10
    # the joint bundle adjustment after a join across models is kept only if every join still
    # fits the masks (join_max_outside_pct). "report": an explicit per-project override that keeps
    # the adjusted model and only reports the figures (the wallet: a flipped
    # object reads about 5 % outside even where the parts belong). Off ("block") by default.
    join_guard: Literal["block", "report"] = "block"
    # a fit is applied only when the moved part's cameras end up this close to as far from the
    # object as the fixed part's (moved / fixed median distance; join.camera_distance_ratio). The
    # similarity's own scale says nothing: 0.027-136.5 on joins that were right; the
    # distance ratio was 0.87-0.91 on the 16 measured
    join_distance_range: tuple[float, float] = (0.5, 2.0)
    # join across models: each separate model of the mapper's with at
    # least join_min_frames frames is fitted to the main one by the same join and check, then the
    # whole model gets new points from the database's matches and a joint bundle adjustment
    join_models: Literal["auto", "off"] = "auto"
    # block problem: when more than this share of the turning rings misfit
    # their masks (ring_misfit_max) at once, the rings are named (summary block_problem), the
    # per-ring repair is skipped and the gate fails. Good solves: at most 3 of 11 rings (0.27,
    # the Radeon's clock-seeded auto run); misplaced blocks: 10 of 11 (0.91, the seed-0 Radeon),
    # 4 of 4 (1.0, the two misjoined MSI auto runs)
    block_misfit_share: float = 0.5
    # turntable registration: a turning ring that fails turn coverage is
    # registered again into the model with near-in-order matches only and repaired with the
    # turntable fit; kept only if every such ring then passes
    turntable_rings: Literal["auto", "off"] = "auto"
    turntable_max_gap: int = 4  # frames apart in shooting order that still match
    turntable_max_rot_deg: float = 1.0  # a frame further off the turntable fit is repaired
    # misfit rings: a turning ring whose frames' median mask misfit
    # (share of the model's points landing outside the frame's mask beyond the 0.75 % edge band)
    # passes ring_misfit_max goes through the turntable registration too (such rings together),
    # kept only if fewer of their frames are then off (Radeon auto: good rings <= 0.4 %,
    # G_mid / H_mid / L_level 2.1 / 2.8 / 4.6 %).
    # Frames the turntable registration leaves above frame_misfit_max (the P threshold) or
    # under-observed get one retry with the ring's good frames held, then are left out, named.
    ring_misfit_max: float = 0.01
    frame_misfit_max: float = 0.03
    # the guard (on by default since 2026-11-28): misfit rings' frames that fitted before their
    # turntable registration and end up off get their old pose back in the retry instead of being
    # left out. Radeon: 12 frames out of the exports instead of 20, reprojection 0.541 px against
    # 0.536 without it (0.525 before the step)
    turntable_keep_fitted: bool = True
    # strategy (DESIGN.md §4.6): auto maps every ring that isn't board
    # level, then registers the rest ring by ring into the held model (board-level rings last,
    # never in the seed); full maps every ring at once (solve version 4 and before)
    strategy: Literal["auto", "full"] = "auto"
    link_threshold: float = 0.05  # rings with a normalised link this strong are one block
    # mapper / image_registrator / point_triangulator threads: -1 = every core (COLMAP's
    # default); 1 makes a solve repeat exactly under any CPU load, slower (with
    # fixed seeds the multi-threaded mapper still differed in 3 of 6 runs)
    mapper_threads: int = -1
    staged_max_rounds: int = 6
    # multi-start: the mapper runs with seeds 0, 1, ... in batches of
    # start_batch, each start single-threaded (so it repeats exactly) with its joins and staged
    # registration, then scored by its turning rings' mask misfit. The escalation stops at the
    # first batch with a clean start (no turning ring over ring_misfit_max, none lost); else the
    # best repairable start (at most start_repairable_max rings over, not a block problem) is
    # taken; with none usable after start_max seeds the gate fails, the starts named. The kept
    # start's repair (turntable registration, the misfit rings, the frame retry) is checked by
    # the gate; failing it, the next-ranked usable start already mapped is tried. At most
    # start_parallel starts run at once, fewer when free RAM says so (colmap/memory.py). Every
    # step of the solve then runs with the kept start's seed and one thread.
    multi_start: bool = True
    start_batch: int = 4
    start_max: int = 12
    start_parallel: int = 4
    start_repairable_max: int = 3


REF_MP = 1600 * 1067 / 1e6  # proxy size the original 800-keypoint trigger was set on


def low_texture_threshold(per_mp: float, sizes: list[tuple[int, int]]) -> float:
    """Median-keypoint threshold for the proxies' size (the largest lens group's, if mixed)."""
    w, h = max(sizes, key=lambda s: s[0] * s[1])
    return per_mp * w * h / 1e6


@dataclass
class LensGroup:
    name: str
    stems: list[str]
    focal_px: float | None
    size: tuple[int, int]


def params_for(project: Project, **overrides) -> SolveParams:
    cfg = project.config.get("colmap", {})
    base: dict[str, Any] = {}
    if "camera_model" in cfg:
        base["camera_model"] = cfg["camera_model"]
    if "low_texture_features_per_mp" in cfg:
        base["low_texture_features_per_mp"] = cfg["low_texture_features_per_mp"]
    elif "low_texture_median_features" in cfg:  # old key: a count at the 1600 px reference
        base["low_texture_features_per_mp"] = cfg["low_texture_median_features"] / REF_MP
        log.info(
            "[colmap] low_texture_median_features is deprecated; read as %.0f per MP",
            base["low_texture_features_per_mp"],
        )
    if "sift_on_gpu" in cfg:
        base["use_gpu"] = bool(cfg["sift_on_gpu"])
    if cfg.get("matcher", "exhaustive") != "exhaustive":
        raise NeedsInput(
            f"[colmap] matcher = {cfg['matcher']!r} isn't supported yet; use 'exhaustive'"
        )
    return SolveParams(**(base | project.params(NAME) | overrides))


# --- the COLMAP run, independent of the project (tested on a synthetic ring) --------------


def _median_keypoints(db: Path) -> float:
    counts = M.keypoint_counts(db)
    return float(statistics.median(counts.values())) if counts else 0.0


def solve_folder(
    colmap: str,
    work: Path,
    image_dir: Path,
    mask_dir: Path,
    groups: list[LensGroup],
    p: SolveParams,
    feature_dir: Path | None = None,
    seed_names: set[str] | None = None,
) -> dict[str, Any]:
    """Extract, match and map the images of `groups` (names <stem>.jpg in image_dir) into
    work/{database.db, sparse, txt, lists, logs}. Features come from `feature_dir` when given
    (same names; the SfM-only proxies), the mapper reads `image_dir`. `seed_names`: the mapper
    runs on these images only (a copy of the database without the others; every image is
    still extracted and matched). Returns the summary."""
    summary = prepare_folder(colmap, work, mask_dir, groups, p, feature_dir or image_dir)
    events.progress(NAME, None, 2, 3, "mapping")
    m = map_folder(colmap, work, image_dir, p, seed_names)
    summary["times_s"]["map_s"] = round(m["map_s"], 1)
    summary["models"] = m["models"]
    if seed_names is not None:
        summary["seed_frames"] = len(seed_names)
    _log_models(summary)
    return summary


def _log_models(summary: dict) -> None:
    log.info("solve: %d images, %s SIFT (median %.0f keypoints), models %s", summary["images"],
             "low-texture" if summary["sift"] == "low_texture" else "default",
             summary["median_keypoints"], [f"{m['model']}: {m['images']:.0f}"
                                          for m in summary["models"]
                                          if m["images"] is not None])  # fmt: skip


def prepare_folder(colmap: str, work: Path, mask_dir: Path, groups: list[LensGroup],
                   p: SolveParams, feature_dir: Path) -> dict[str, Any]:  # fmt: skip
    """Extract and match (work/{database.db, lists, logs}): the summary without models."""
    logs, lists = work / "logs", work / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    for g in groups:
        (lists / f"{g.name}.txt").write_text("".join(f"{s}.jpg\n" for s in g.stems))
    db = work / "database.db"
    times: dict[str, float] = {}
    mp = max(g.size[0] * g.size[1] for g in groups) / 1e6
    plans: list[memory.SiftPlan] = []

    def extract(low: bool) -> float:
        db.unlink(missing_ok=True)
        # RAM guard: SIFT threads capped by free RAM (colmap/memory.py), read before each pass
        plan = memory.plan_sift(mp, free_ram_gb())
        log.info("%s", plan.describe())
        plans.append(plan)
        dt = 0.0
        for g in groups:
            params = C.camera_params(p.camera_model, g.focal_px, g.size) if g.focal_px else None
            args = C.feature_extractor(
                db, feature_dir, mask_dir, lists / f"{g.name}.txt", p.camera_model, params,
                use_gpu=p.use_gpu, low_texture=low, num_threads=plan.threads,
            )  # fmt: skip
            dt += tool.run(colmap, args, logs / f"feature_extractor_{g.name}.log")
        return dt

    low = p.low_texture == "on"
    threshold = low_texture_threshold(p.low_texture_features_per_mp, [g.size for g in groups])
    events.progress(NAME, None, 0, 3, "feature extraction")
    times["extract_s"] = extract(low)
    med_first = _median_keypoints(db)
    if p.low_texture == "auto" and med_first < threshold:
        log.info(
            "median %.0f keypoints per frame < %.0f: re-extracting with low-texture SIFT",
            med_first,
            threshold,
        )
        low = True
        times["extract_low_texture_s"] = extract(True)
    med = _median_keypoints(db)
    events.progress(NAME, None, 1, 3, "matching")
    renumber_images(db)  # IDs in name order, whatever order the extractor's threads finished in
    times["match_s"] = tool.run(colmap, C.exhaustive_matcher(db, p.use_gpu), logs / "matcher.log")
    n = sum(len(g.stems) for g in groups)
    return {
        "images": n,
        "lens_groups": {g.name: len(g.stems) for g in groups},
        "camera_model": p.camera_model,
        "sift": "low_texture" if low else "default",
        "median_keypoints_first": med_first,
        "low_texture_threshold": round(threshold),
        "median_keypoints": med,
        "times_s": {k: round(v, 1) for k, v in times.items()},
        # per extraction pass: threads, predicted peak, free RAM (summary only, not the key)
        "sift_memory": [vars(pl) for pl in plans],
    }


def map_folder(colmap: str, work: Path, image_dir: Path, p: SolveParams,
               seed_names: set[str] | None = None,
               database: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """The mapper on `database` (default work/database.db) into work/{sparse, txt}, every model
    converted to text: {"models": [...], "map_s": seconds}. `seed_names`: on these images only."""
    db = database or work / "database.db"
    logs = work / "logs"
    sparse = work / "sparse"
    sparse.mkdir()
    map_db = db
    if seed_names is not None:
        from turntable2mesh.colmap import staged

        map_db = work / "seed.db"
        staged.subset_database(db, map_db, seed_names)
    map_s = tool.run(colmap, C.mapper(map_db, image_dir, sparse, p.mapper_threads),
                     logs / "mapper.log")  # fmt: skip
    if map_db != db:
        map_db.unlink()
    models = []
    for mdir in sorted((d for d in sparse.iterdir() if d.is_dir()), key=lambda d: int(d.name)):
        txt = work / "txt" / mdir.name
        txt.mkdir(parents=True)
        tool.run(colmap, C.model_converter(mdir, txt), logs / f"model_converter_{mdir.name}.log")
        stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(mdir)))
        models.append({"model": mdir.name, **stats})
    return {"models": models, "map_s": map_s}


# --- stage ----------------------------------------------------------------------------


def join_sides(project: Project, work: Path, colmap: Path, params: SolveParams,
               summary: dict) -> dict[str, Any]:  # fmt: skip
    """The silhouette join on the main model (colmap/join.py): each part not linked to the largest
    one (no two images sharing `join_min_shared` points), and with at least `join_min_frames`
    frames, is moved by the similarity that best fits both parts to each other's masks. Applied
    only when the parts as solved leave more than `join_max_outside_pct` of either part's points
    outside the other's masks, and the fit leaves at most that and improves on them. Points seen
    from both parts are dropped (one transform can't put them right). Rewrites sparse/<main> and
    txt/<main> in place."""
    from turntable2mesh.colmap import join as J

    main = max(summary.get("models") or [{}], key=lambda m: m.get("images") or 0).get("model")
    if main is None:
        return {"applied": False, "reason": "no model"}
    txt, bin_ = work / "txt" / main, work / "sparse" / main
    mod = M.read_txt(txt)
    ps = J.parts(mod, min_shared=params.join_min_shared)
    out: dict[str, Any] = {"model": main, "parts": [len(x) for x in ps], "joins": []}
    if len(ps) < 2:
        why = f"one part: images linked by at least {params.join_min_shared} shared points"
        return out | {"applied": False, "reason": why}

    mask_of = _mask_loader(project)
    applied = False
    for moved in ps[1:]:
        if len(moved) < params.join_min_frames:
            why = f"fewer than {params.join_min_frames} frames"
            out["joins"].append({"frames": len(moved), "applied": False, "reason": why})
            continue
        mod = M.read_txt(txt)
        fixed = set(im.name for im in mod.images.values()) - moved
        try:
            r = J.fit(mod, fixed, moved, mask_of)
        except ValueError as e:
            out["joins"].append({"frames": len(moved), "applied": False, "reason": str(e)})
            continue
        a, b = r["after"], r["before"]

        def worst(x: dict) -> float:
            return max(x["fixed_in_moved_outside_pct"], x["moved_in_fixed_outside_pct"])

        lim = params.join_max_outside_pct
        dist = J.camera_distance_ratio(mod, fixed, moved, r["params"], r["center"])
        dist_ok = _distance_ok(dist, params)
        ok = worst(b) > lim and worst(a) <= lim and a["mean_px"] < b["mean_px"] and dist_ok
        keep = ("rotation_deg", "scale", "translation", "before", "after")
        rec = {"frames": len(moved), "first": sorted(moved)[0], "applied": ok,
               "camera_distance_ratio": round(dist, 4)}  # fmt: skip
        if worst(b) <= lim:
            rec["reason"] = "the parts as solved already fit each other's masks"
        elif not dist_ok:
            rec["reason"] = _distance_reason(dist, params)
        rec |= {k: r[k] for k in keep}
        if ok:
            tmp = work / "txt" / f".{main}.joined"
            rec |= J.apply_txt(txt, tmp, moved, r["params"], r["center"])
            shutil.rmtree(txt)
            tmp.rename(txt)
            shutil.rmtree(bin_)
            bin_.mkdir()
            tool.run(
                colmap,
                C.model_converter(txt, bin_, "BIN"),
                work / "logs" / "model_converter_join.log",
            )
            applied = True
        log.info("silhouette join: %d frames (from %s) %s: rotation %.1f degrees, scale %.3f, "
                 "camera distance ratio %.3f; outside the masks %s -> %s", len(moved),
                 rec["first"], "joined" if ok else "NOT joined", r["rotation_deg"], r["scale"],
                 dist, b, a)  # fmt: skip
        out["joins"].append(rec)
    if applied:
        stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
        summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                             for m in summary["models"]]  # fmt: skip
    return out | {"applied": applied}


def _mask_loader(project: Project):
    def mask_of(name: str) -> np.ndarray:
        from PIL import Image

        return np.asarray(Image.open(mask.colmap_mask(project, Path(name).stem)).convert("L")) > 127

    return mask_of


def _worst(x: dict) -> float:
    return max(x["fixed_in_moved_outside_pct"], x["moved_in_fixed_outside_pct"])


def _distance_ok(ratio: float, params: SolveParams) -> bool:
    lo, hi = params.join_distance_range
    return bool(np.isfinite(ratio)) and lo <= ratio <= hi


def _distance_reason(ratio: float, params: SolveParams) -> str:
    lo, hi = params.join_distance_range
    return (f"the moved part's cameras would end up {ratio:.3f} times as far from the object as "
            f"the fixed part's (allowed {lo}-{hi}): a degenerate fit")  # fmt: skip


def _set_main(colmap: str, work: Path, main: str, src_bin: Path, summary: dict,
              tag: str) -> None:  # fmt: skip
    """Make the binary model `src_bin` sparse/<main> (and txt/<main>), and its stats the main
    model's in the summary."""
    bin_, txt = work / "sparse" / main, work / "txt" / main
    tmp = work / "sparse" / f".{main}.{tag}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src_bin, tmp)
    shutil.rmtree(bin_)
    tmp.rename(bin_)
    _model_txt(colmap, bin_, txt, work / "logs" / f"model_converter_{tag}.log")
    stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
    summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                         for m in summary["models"]]  # fmt: skip


def _joint_adjust(colmap: str, work: Path, stage: Path, txt: Path, params: SolveParams,
                  anchor: set[str]) -> tuple[Path, Path, dict]:  # fmt: skip
    """The text model `txt` (parts just fitted to each other) as binary, then new points from
    the database's matches (poses held), then a bundle adjustment of every pose and point
    (intrinsics held), with two frames of the fixed part held so that position, turn and scale
    stay put. Returns (the joined binary model, the adjusted one, the BA summary)."""
    from turntable2mesh.colmap.register import run_held_ba

    joined, tri, ba = stage / "joined", stage / "tri", stage / "ba"
    for d in (joined, tri, ba):
        if d.exists():
            shutil.rmtree(d)
    joined.mkdir(parents=True)
    tri.mkdir()
    tool.run(colmap, C.model_converter(txt, joined, "BIN"), stage / "model_converter.log")
    db, images = work / "database.db", work / "images"
    tool.run(colmap, C.point_triangulator(db, images, joined, tri, params.mapper_threads),
             stage / "triangulator.log")  # fmt: skip
    held = set(sorted(anchor)[:2])
    res, _ = run_held_ba(tri, ba, held, stage / "joint_ba.log", threads=params.mapper_threads)
    return joined, ba, res


def join_models(project: Project, work: Path, colmap: str, params: SolveParams,
                summary: dict) -> dict[str, Any]:  # fmt: skip
    """The silhouette join across models: each separate model of the
    mapper's with at least join_min_frames frames is merged into the main one (colmap/join
    merge_txt) and fitted to it with the same check as join_sides (applied when the parts as
    merged misfit each other's masks beyond join_max_outside_pct and the fit leaves at most that;
    merged as it is when they already fit). Joined models are removed. The new points from the
    database's matches and the joint bundle adjustment come later, after the staged registration
    (adjust_joins), so that rings registered there (board-level rings, often the only link
    between the parts) take part; the joined parts are returned under "_pairs" for it."""
    from turntable2mesh.colmap import join as J

    main = _main(summary)
    if main is None:
        return {"applied": False, "reason": "no model"}
    others = [m["model"] for m in sorted(summary.get("models") or [],
                                         key=lambda m: -(m.get("images") or 0))
              if m.get("model") != main
              and (m.get("images") or 0) >= params.join_min_frames]  # fmt: skip
    out: dict[str, Any] = {"model": main, "joins": []}
    if not others:
        why = f"no other model with at least {params.join_min_frames} frames"
        return out | {"applied": False, "reason": why}
    txt = work / "txt" / main
    mask_of = _mask_loader(project)
    lim = params.join_max_outside_pct
    pairs: list[tuple[set[str], set[str]]] = []
    for other in others:
        tmp = work / "txt" / f".{main}.merge"
        theirs = {im.name for im in M.read_txt(work / "txt" / other).images.values()}
        rec: dict[str, Any] = {"model": other, "frames": len(theirs), "first": sorted(theirs)[0]}
        try:
            rec["merge"] = J.merge_txt(txt, work / "txt" / other, tmp)
            mod = M.read_txt(tmp)
            moved = theirs - {im.name for im in M.read_txt(txt).images.values()}
            fixed = {im.name for im in mod.images.values()} - moved
            r = J.fit_both(mod, fixed, moved, mask_of)
        except ValueError as e:
            out["joins"].append(rec | {"applied": False, "reason": str(e)})
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        a, b = r["after"], r["before"]
        fits = _worst(b) <= lim
        dist = J.camera_distance_ratio(mod, fixed, moved, r["params"], r["center"])
        dist_ok = _distance_ok(dist, params)
        ok = fits or (_worst(a) <= lim and a["mean_px"] < b["mean_px"] and dist_ok)
        rec |= {"applied": ok, **{k: r[k] for k in ("rotation_deg", "scale", "translation",
                                                     "before", "after")},
                "camera_distance_ratio": round(dist, 4)}  # fmt: skip
        if fits:
            rec["reason"] = "the models as solved already fit each other's masks: merged as is"
        elif not dist_ok:
            rec["reason"] = _distance_reason(dist, params)
            shutil.rmtree(txt)
            tmp.rename(txt)
        elif ok:
            dst = work / "txt" / f".{main}.joined"
            rec |= J.apply_txt(tmp, dst, moved, r["params"], r["center"])
            shutil.rmtree(txt)
            dst.rename(txt)
        shutil.rmtree(tmp, ignore_errors=True)
        if ok:
            shutil.rmtree(work / "txt" / other)
            shutil.rmtree(work / "sparse" / other)
            summary["models"] = [m for m in summary["models"] if m.get("model") != other]
            pairs.append((fixed, moved))
        log.info("join across models: model %s (%d frames, from %s) %s: rotation %.1f degrees, "
                 "scale %.3f; outside the masks %s -> %s", other, len(theirs), rec["first"],
                 "joined" if ok else "NOT joined", r["rotation_deg"], r["scale"], b, a)  # fmt: skip
        out["joins"].append(rec)
    if not pairs:
        return out | {"applied": False}
    # the merged model becomes sparse/<main>: the staged registration reads the binary model
    merged = work / "model_join" / "merged"
    shutil.rmtree(merged, ignore_errors=True)
    merged.mkdir(parents=True)
    tool.run(colmap, C.model_converter(txt, merged, "BIN"), work / "logs" / "model_join_merged.log")
    _set_main(colmap, work, main, merged, summary, "model_join_merged")
    return out | {"applied": True, "_pairs": pairs}


def adjust_joins(project: Project, work: Path, colmap: str, params: SolveParams, summary: dict,
                 pairs: list[tuple[set[str], set[str]]]) -> dict[str, Any]:  # fmt: skip
    """The joint adjustment of the joins across models (join_models), on the main model as it
    stands after the staged registration: new points from the database's matches, then a bundle
    adjustment of every pose and point with two of the main model's own frames held. Each join's
    outside-mask figures are recorded before and after. The adjusted model is kept when every
    join still fits (join_max_outside_pct); with join_guard "report" it is kept either way and
    the guard's verdict is only recorded."""
    from turntable2mesh.colmap import join as J

    main = _main(summary)
    txt = work / "txt" / main
    mask_of = _mask_loader(project)
    lim = params.join_max_outside_pct
    before_mod = M.read_txt(txt)
    in_model = {im.name for im in before_mod.images.values()}
    pairs = [(f & in_model, m & in_model) for f, m in pairs]
    before = [J.check(before_mod, f, m, mask_of) for f, m in pairs]
    links = J.cross_points(before_mod, pairs)
    stage = work / "model_join"
    main_names = set.intersection(*(f for f, _m in pairs))  # the main model's own frames
    joined, ba, bares = _joint_adjust(colmap, work, stage, txt, params, main_names)
    after = _model_txt(colmap, ba, stage / "txt", stage / "model_converter_ba.log")
    checks = [J.check(after, f, m, mask_of) for f, m in pairs]
    held = all(_worst(c) <= lim for c in checks)
    keep = held or params.join_guard == "report"
    rec = {"ba": bares, "checks_before": before, "checks": checks, "shared_points": links,
           "frames": len(in_model), "guard": params.join_guard, "guard_passed": held,
           "kept": keep}  # fmt: skip
    _set_main(colmap, work, main, ba if keep else joined, summary, "model_join")
    if keep and not held:
        log.warning("join across models: joint bundle adjustment kept although a join no longer "
                    "fits the masks (join_guard = report; limit %.1f %%): %s -> %s", lim, before,
                    checks)  # fmt: skip
    else:
        log.info("join across models: joint bundle adjustment on %d frames (%s points seen from "
                 "both parts) %s (outside the masks %s -> %s)", len(in_model), links,
                 "kept" if keep else "NOT kept (a join no longer fitted)", before,
                 checks)  # fmt: skip
    return rec


def ring_misfit(project: Project, mod: M.Model, ring_ids: list[str]) -> dict[str, float]:
    """ring id -> median mask misfit of its registered frames (colmap/join.frame_misfit)."""
    from turntable2mesh.colmap import join as J

    g = load_grouping(project)
    mis = J.frame_misfit(mod, [f"{s}.jpg" for r in g.rings if r.id in ring_ids for s in r.frames],
                         _mask_loader(project))  # fmt: skip
    out = {}
    for r in g.rings:
        v = [mis[f"{s}.jpg"] for s in r.frames if f"{s}.jpg" in mis]
        if r.id in ring_ids and v:
            out[r.id] = round(float(np.median(v)), 5)
    return out


def _fit_record(project: Project, mod: M.Model, ring_ids: list[str],
                params: SolveParams) -> dict[str, Any]:  # fmt: skip
    """How well `ring_ids` fit their masks in `mod`: median misfit per ring and `off`, how many
    of their frames misfit beyond frame_misfit_max, are under-observed or unregistered."""
    from turntable2mesh.colmap import join as J
    from turntable2mesh.stages import validate as V

    g = load_grouping(project)
    names = [f"{s}.jpg" for r in g.rings if r.id in ring_ids for s in r.frames]
    mis = J.frame_misfit(mod, names, _mask_loader(project))
    obs = {im.name: im.n_obs for im in mod.images.values()}
    min_obs = V.params_for(project).min_obs
    off = sum(1 for n in names if n not in mis or mis[n] > params.frame_misfit_max
              or obs.get(n, 0) < min_obs)  # fmt: skip
    med = {}
    for r in g.rings:
        v = [mis[f"{s}.jpg"] for s in r.frames if f"{s}.jpg" in mis]
        if r.id in ring_ids and v:
            med[r.id] = round(float(np.median(v)), 5)
    return {"median": med, "off": off, "frames": len(names)}


def misfit_rings(project: Project, work: Path, params: SolveParams, summary: dict,
                 skip: list[str]) -> dict[str, float]:  # fmt: skip
    """Turning rings of the main model (not in `skip`) whose median mask misfit passes
    ring_misfit_max: ring id -> misfit."""
    main = _main(summary)
    if main is None:
        return {}
    ids = [r.id for r in load_grouping(project).rings
           if r.solve and r.mode == "video" and r.id not in skip]  # fmt: skip
    mis = ring_misfit(project, M.read_txt(work / "txt" / main), ids)
    summary["ring_misfit"] = mis
    return {r: v for r, v in mis.items() if v > params.ring_misfit_max}


def fitted_frames(
    project: Project, work: Path, params: SolveParams, summary: dict, ring_ids: list[str]
) -> dict[str, tuple]:
    """name -> (R, t) for the frames of `ring_ids` that fit their masks now (misfit at most
    frame_misfit_max, at least the gate's min_obs observations): the guard's poses."""
    from turntable2mesh.colmap import join as J
    from turntable2mesh.stages import validate as V

    main = _main(summary)
    if main is None:
        return {}
    mod = M.read_txt(work / "txt" / main)
    names = [f"{s}.jpg" for r in load_grouping(project).rings if r.id in ring_ids
             for s in r.frames]  # fmt: skip
    mis = J.frame_misfit(mod, names, _mask_loader(project))
    min_obs = V.params_for(project).min_obs
    return {im.name: (im.R, im.t) for im in mod.images.values()
            if im.name in mis and mis[im.name] <= params.frame_misfit_max
            and im.n_obs >= min_obs}  # fmt: skip


def _main(summary: dict) -> str | None:
    return max(summary.get("models") or [{}], key=lambda m: m.get("images") or 0).get("model")


def turntable_rings(project: Project, work: Path, colmap: Path, params: SolveParams,
                    summary: dict, also: list[str] | None = None,
                    fit_better: bool = False) -> dict[str, Any]:  # fmt: skip
    """Turntable registration (colmap/turntable.py) of the main model's rings that fail turn
    coverage, and of the rings in `also` (strategy auto: board-level rings the staged
    registration couldn't keep, wholly or partly outside the model): their frames are taken out,
    registered again with everything else held, and the result replaces sparse/<main> and
    txt/<main> only if every one of those rings then passes turn coverage and circularity, and the
    reprojection gate holds. `fit_better` (the misfit rings): only the
    rings in `also`, and the result is kept only if fewer of their frames are then misfitting
    (frame_misfit_max), under-observed (the gate's min_obs) or unregistered."""
    from turntable2mesh.colmap import turntable as TT
    from turntable2mesh.colmap.register import run_held_ba
    from turntable2mesh.stages import validate as V

    main = max(summary.get("models") or [{}], key=lambda m: m.get("images") or 0).get("model")
    if main is None:
        return {"applied": False, "reason": "no model"}
    txt, bin_ = work / "txt" / main, work / "sparse" / main
    g = load_grouping(project)
    vp = V.params_for(project)
    before = V.evaluate({main: M.read_txt(txt)}, {}, g, vp)
    folded = [] if fit_better else list(before.get("turn_failed") or [])
    folded += [r for r in also or [] if r not in folded]
    if not folded:
        return {"applied": False, "reason": "no ring fails turn coverage"}
    rings = [TT.Ring(r.id, list(r.frames), r.turn != "part") for r in g.rings if r.id in folded]
    out: dict[str, Any] = {"rings": folded}
    fit_before = _fit_record(project, M.read_txt(txt), folded, params) if fit_better else {}
    base = work / "turntable_base"
    names = {f"{s}.jpg" for r in rings for s in r.stems}
    run_held_ba(bin_, base, set(), work / "logs" / "turntable_drop.log",
                drop=names & set(M.read_poses_bin(bin_)), ba=False)  # fmt: skip

    why: dict[str, str] = {}

    def judge(mod: M.Model) -> dict[str, bool]:
        r = V.evaluate({main: mod}, {}, g, vp)
        why.clear()
        why.update(judge_reasons(r, [x.id for x in rings], vp))
        return {x.id: x.id not in why for x in rings} | {
            "circularity_ok": r["gate"]["circularity_ok"],
            "reproj_ok": r["gate"]["reproj_ok"],
        }

    stage = work / "turntable"
    p = TT.Params(max_gap=params.turntable_max_gap, max_rot_deg=params.turntable_max_rot_deg,
                  max_order_deg=V.params_for(project).turn_back_deg,
                  threads=params.mapper_threads)  # fmt: skip
    try:
        res = TT.register_rings(str(colmap), stage, work / "database.db", base, work / "images",
                                rings, p, judge)  # fmt: skip
    except (RuntimeError, ValueError, tool.ColmapError) as e:
        log.warning("turntable registration of %s failed: %s", ", ".join(folded), e)
        return out | {"applied": False, "reason": str(e)}
    finally:
        shutil.rmtree(base, ignore_errors=True)
    ok = all((res["judge"] or {}).values())
    if fit_better:
        after = _model_txt(str(colmap), Path(res["model_dir"]), stage / "fit_txt",
                           work / "logs" / "model_converter_tt_fit.log")  # fmt: skip
        fit_after = _fit_record(project, after, folded, params)
        out["fit"] = {"before": fit_before, "after": fit_after}
        ok = ok and fit_after["off"] < fit_before["off"]
    out |= {k: v for k, v in res.items() if k != "model_dir"} | {"applied": ok}
    if why:
        out["judge_why"] = dict(why)
    if ok:
        shutil.rmtree(bin_)
        shutil.copytree(res["model_dir"], bin_)
        shutil.rmtree(txt)
        txt.mkdir()
        tool.run(colmap, C.model_converter(bin_, txt), work / "logs" / "model_converter_tt.log")
        stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
        summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                             for m in summary["models"]]  # fmt: skip
    (stage / "database.db").unlink(missing_ok=True)  # a copy; the logs stay
    log.info("turntable registration of %s: %s (judge %s)", ", ".join(folded),
             "applied" if ok else "NOT applied", res["judge"])  # fmt: skip
    for rid, w in why.items():
        log.info("turntable registration: %s rejected: %s", rid, w)
    return out


def judge_reasons(r: dict, ring_ids: list[str], vp: Any) -> dict[str, str]:
    """Why the turntable step's check rejects each of `ring_ids` (absent: it passes), from
    validate.evaluate's result `r`: not judged (a ring with too few registered frames isn't judged
    by the gate at all, so it must not pass here: a synthetic run applied a result holding none
    of the ring's frames), turn coverage (the failing steps and the net turn) or circularity."""
    out: dict[str, str] = {}
    turns, circ = r.get("turn") or {}, r.get("circularity") or {}
    for rid in ring_ids:
        if rid not in turns:
            n = (r.get("rings") or {}).get(rid, {}).get("registered", 0)
            out[rid] = (f"not judged: {n} frames registered ({vp.min_ring_frames} needed for "
                        "the turn and circularity checks)")  # fmt: skip
        elif rid in (r.get("turn_failed") or []):
            t = turns[rid]
            steps = ", ".join(f"{x['why']} {x['step_deg']} deg at {x['frame']} after {x['after']}"
                              for x in (t.get("fail") or [])[:3])  # fmt: skip
            more = len(t.get("fail") or []) - 3
            net = t.get("net_turn_deg")
            out[rid] = ("turn coverage: " + (steps or "failed")
                        + (f" (+{more} more)" if more > 0 else "")
                        + (f"; net turn {net} deg" if net is not None else ""))  # fmt: skip
        elif rid in (r.get("bad_rings") or []):
            c = circ.get(rid) or {}
            vals = ", ".join(f"{k} {c[k]:.4f}" for k in ("off_plane_rel", "radial_rel") if k in c)
            out[rid] = f"circularity: {vals or 'failed'} (limit {vp.max_circ})"
    return out


# --- strategy auto ---------------------------------------------------------------------------

LEVEL_BORDER_DEG = 3.0  # an elevation this close to the grouper's level limit is borderline


def board_level(project: Project) -> tuple[list[str], list[dict]]:
    """(board-level ring ids, cross-check notes). Board level is the grouping's height name
    (`level`, from the camera elevation the grouper measured, or the user's name). The measured
    elevation is the cross-check: a note when it is within LEVEL_BORDER_DEG of the level limit
    or says otherwise than the name (the linkage verdict is added after matching)."""
    import json

    from turntable2mesh.stages import group

    g = load_grouping(project)
    limit = group.GroupParams().level_max_deg
    elev: dict[str, float] = {}
    det = project.reports_dir / "grouping" / "details.json"
    if det.exists():
        for r in json.loads(det.read_text()).get("rings", []):
            if isinstance(r, dict) and r.get("id") and r.get("elevation_deg") is not None:
                elev[r["id"]] = float(r["elevation_deg"])
    level, notes = [], []
    for r in g.rings:
        if not r.solve or r.mode != "video":
            continue
        is_level = (r.level or r.height).startswith("level")
        if is_level:
            level.append(r.id)
        e = elev.get(r.id)
        if e is None:
            continue
        says = e < limit
        if abs(e - limit) <= LEVEL_BORDER_DEG or says != is_level:
            notes.append({"ring": r.id, "name": r.level or r.height, "elevation_deg": round(e, 1),
                          "elevation_says_level": says, "borderline": abs(e - limit)
                          <= LEVEL_BORDER_DEG})  # fmt: skip
    return level, notes


def _model_txt(colmap: str, model: Path, out: Path, log_file: Path) -> M.Model:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tool.run(colmap, C.model_converter(model, out), log_file)
    return M.read_txt(out)


def staged_rings(project: Project, work: Path, colmap: str, params: SolveParams,
                 summary: dict, level: list[str], notes: list[dict]) -> dict[str, Any]:  # fmt: skip
    """Register into the main model, one ring at a time with everything already in it held:
    first the rings that aren't board level and didn't make it into the model, then the board-
    level rings (the seed never had them). Each ring is judged by the gate on the rings in the
    model so far: well registered (min_registered_ratio of its frames), circular, reprojection
    under the limit, held frames unchanged. A ring that fails is retried after the others (if any
    ring was kept since its attempt), then left to the turntable registration (board level) or
    left out. (The third, weak-threshold attempt is gone: in 66 attempts over every set it never
    kept a ring, and it took 42-64 min of each MSI solve.) A ring that
    registers well but folds (turn coverage) is kept for the turntable registration that
    follows. Rewrites sparse/<main> and txt/<main>."""
    from turntable2mesh.colmap import staged as S
    from turntable2mesh.stages import validate as V

    main = max(summary.get("models") or [{}], key=lambda m: m.get("images") or 0).get("model")
    if main is None:
        return {"applied": False, "reason": "no model"}
    bin_, txt = work / "sparse" / main, work / "txt" / main
    g = load_grouping(project)
    vp = V.params_for(project)
    rings = {r.id: r for r in g.rings if r.solve}
    ring_of = {f"{s}.jpg": r.id for r in rings.values() for s in r.frames}
    links = S.ring_links(work / "database.db", ring_of)
    others = [r for r in rings if r not in level]
    blocks = S.blocks(others, links, params.link_threshold)
    # linkage cross-check of the board-level call (logged, not used): a ring linked to the
    # main block above the threshold looks like part of it
    for n in notes:
        if n["ring"] in rings:
            best = max((S.norm_link(links, n["ring"], o) for o in others if o != n["ring"]),
                       default=0.0)  # fmt: skip
            n["links_like_level"] = best < params.link_threshold
            n["strongest_link"] = round(best, 4)
            log.warning("board level, cross-check: %s", n)
    have = set(M.read_poses_bin(bin_))
    in_model = [r for r in rings if any(f"{s}.jpg" in have for s in rings[r].frames)]
    queue_main = [r for r in others if r not in in_model]
    queue_level = [r for r in level if r not in in_model]
    out: dict[str, Any] = {
        "model": main,
        "board_level": level,
        "blocks": blocks,
        "seed_rings": sorted(in_model),
        "level_checks": notes,
        "steps": [],
    }
    current = bin_
    left: list[str] = []
    folded: list[str] = []
    k = 0
    tried_with: dict[str, int] = {}  # ring -> rings in the model at its last attempt
    for phase, queue in (("main", queue_main), ("level", queue_level)):
        deferred: list[str] = []
        for attempt in ("default", "retry"):
            q = queue if attempt == "default" else deferred
            deferred = []
            while q:
                q.sort(key=lambda r: -sum(S.link(links, r, m) for m in in_model))
                rid = q.pop(0)
                if attempt == "retry" and tried_with.get(rid) == len(in_model):
                    deferred.append(rid)  # the model hasn't changed: the same attempt again
                    continue
                tried_with[rid] = len(in_model)
                k += 1
                names = {f"{s}.jpg" for s in rings[rid].frames}
                st = work / "staged" / f"{k:02d}_{rid}"
                try:
                    reg = S.register_ring(colmap, st, work / "database.db", current,
                                          work / "images", names,
                                          max_rounds=params.staged_max_rounds,
                                          threads=params.mapper_threads)  # fmt: skip
                except tool.ColmapError as e:
                    log.warning("staged: %s failed to register: %s", rid, e)
                    out["steps"].append({"ring": rid, "attempt": attempt, "error": str(e)})
                    deferred.append(rid)
                    continue
                mod = _model_txt(colmap, reg["model_dir"], st / "txt", st / "conv.log")
                keep = set(in_model) | {rid}
                sub = g.model_copy(update={"rings": [r for r in g.rings if r.id in keep]})
                res = V.evaluate({main: mod}, {}, sub, vp)
                rr = res["rings"][rid]
                well = rr["well_registered"] >= vp.min_registered_ratio * rr["frames"]
                turn = rid not in (res.get("turn_failed") or [])
                ok = (reg["held_check"]["ok"] and well and rid not in res["bad_rings"]
                      and res["gate"]["reproj_ok"])  # fmt: skip
                step = {"ring": rid, "phase": phase, "attempt": attempt, "rounds": reg["rounds"],
                        "registered": rr["registered"], "well": rr["well_registered"],
                        "of": rr["frames"], "reproj_px": res["mean_reproj_px"], "turn_ok": turn,
                        "circular": rid not in res["bad_rings"],
                        "held_ok": reg["held_check"]["ok"], "kept": ok, "s": reg["s"]}  # fmt: skip
                out["steps"].append(step)
                log.info("staged %s (%s, %s): %d/%d registered, %.3f px, turn %s -> %s", rid,
                         phase, attempt, rr["registered"], rr["frames"], res["mean_reproj_px"],
                         "ok" if turn else "FAILED", "kept" if ok else "not kept")  # fmt: skip
                if ok:
                    current = reg["model_dir"]
                    in_model.append(rid)
                    if not turn:
                        folded.append(rid)
                else:
                    deferred.append(rid)
            if not deferred:
                break
        left += deferred
    if current != bin_:
        tmp = work / "sparse" / f".{main}.staged"
        shutil.copytree(current, tmp)
        shutil.rmtree(bin_)
        tmp.rename(bin_)
        _model_txt(colmap, bin_, txt, work / "logs" / "model_converter_staged.log")
        stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
        summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                             for m in summary["models"]]  # fmt: skip
    return out | {"applied": current != bin_, "registered_rings": in_model,
                  "folded": folded, "left_out": left}  # fmt: skip


def leave_out_failing(project: Project, work: Path, colmap: str, summary: dict) -> list[str]:
    """After the turntable registration: rings of the main model that still fail turn coverage
    or circularity are taken out of it (frames dropped, nothing else moves) and named."""
    from turntable2mesh.colmap.register import run_held_ba
    from turntable2mesh.stages import validate as V

    main = max(summary.get("models") or [{}], key=lambda m: m.get("images") or 0).get("model")
    if main is None:
        return []
    bin_, txt = work / "sparse" / main, work / "txt" / main
    g = load_grouping(project)
    res = V.evaluate({main: M.read_txt(txt)}, {}, g, V.params_for(project),
                     left_frames=summary.get("left_out_frames") or {})  # fmt: skip
    bad = sorted(set(res.get("turn_failed") or []) | set(res["bad_rings"]))
    if not bad:
        return []
    names = {f"{s}.jpg" for r in g.rings if r.id in bad for s in r.frames}
    tmp = work / "sparse" / f".{main}.left"
    run_held_ba(bin_, tmp, set(), work / "logs" / "leave_out.log",
                drop=names & set(M.read_poses_bin(bin_)), ba=False)  # fmt: skip
    shutil.rmtree(bin_)
    tmp.rename(bin_)
    _model_txt(colmap, bin_, txt, work / "logs" / "model_converter_left.log")
    stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
    summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                         for m in summary["models"]]  # fmt: skip
    log.warning("solve: left out %s (still failing turn coverage or circularity)", ", ".join(bad))
    return bad


def _drop_frames(colmap: str, work: Path, main: str, names: set[str], summary: dict,
                 tag: str) -> None:  # fmt: skip
    """Take `names` out of sparse/<main> and txt/<main> (nothing else moves)."""
    from turntable2mesh.colmap.register import run_held_ba

    bin_, txt = work / "sparse" / main, work / "txt" / main
    tmp = work / "sparse" / f".{main}.{tag}"
    run_held_ba(bin_, tmp, set(), work / "logs" / f"{tag}.log",
                drop=names & set(M.read_poses_bin(bin_)), ba=False)  # fmt: skip
    shutil.rmtree(bin_)
    tmp.rename(bin_)
    _model_txt(colmap, bin_, txt, work / "logs" / f"model_converter_{tag}.log")
    stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
    summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                         for m in summary["models"]]  # fmt: skip


def settle_frames(project: Project, work: Path, colmap: str, params: SolveParams,
                  summary: dict, ring_ids: list[str],
                  keep: dict[str, tuple] | None = None) -> dict[str, Any]:  # fmt: skip
    """After the turntable registration of `ring_ids`: their frames that
    misfit their masks beyond frame_misfit_max, or have fewer than the gate's min_obs
    observations, are taken out and registered once more with the rings' other frames held
    (near-in-order matches, turntable repair of the new frames only). Frames still misfitting,
    under-observed or unregistered after that are left out of the model and named (summary
    left_out_frames, reason "pose disagrees with solve"); the gate judges them as out of the
    solve and every export names them."""
    from turntable2mesh.colmap import join as J
    from turntable2mesh.colmap import turntable as TT
    from turntable2mesh.colmap.register import run_held_ba
    from turntable2mesh.core.leftout import POSE_REASON
    from turntable2mesh.stages import validate as V

    main = _main(summary)
    if main is None or not ring_ids:
        return {"checked": [], "bad": {}}
    g = load_grouping(project)
    min_obs = V.params_for(project).min_obs
    mask_of = _mask_loader(project)
    names = [f"{s}.jpg" for r in g.rings if r.id in ring_ids for s in r.frames]

    def bad_in(mod: M.Model, want: list[str]) -> dict[str, dict]:
        mis = J.frame_misfit(mod, want, mask_of)
        by = {im.name: im for im in mod.images.values()}
        out = {}
        for n in want:
            im = by.get(n)
            if im is None:
                out[n] = {"misfit": None, "n_obs": 0}
            elif mis.get(n, 1.0) > params.frame_misfit_max or im.n_obs < min_obs:
                out[n] = {"misfit": mis.get(n), "n_obs": im.n_obs}
        return out

    txt, bin_ = work / "txt" / main, work / "sparse" / main
    mod = M.read_txt(txt)
    have = {im.name for im in mod.images.values()}
    bad = {n: v for n, v in bad_in(mod, names).items() if n in have}
    rec: dict[str, Any] = {"checked": sorted(ring_ids), "frames": len(names),
                           "bad": {Path(n).stem: v for n, v in sorted(bad.items())}}  # fmt: skip
    if not bad:
        return rec
    log.warning("turntable registration left %d frame(s) misfitting or under-observed (%s); "
                "retrying them with their rings' other frames held", len(bad),
                ", ".join(sorted(Path(n).stem for n in bad)[:6]))  # fmt: skip
    rings = [TT.Ring(r.id, list(r.frames), r.turn != "part") for r in g.rings
             if r.id in ring_ids and any(f"{s}.jpg" in bad for s in r.frames)]  # fmt: skip
    base, stage = work / "turntable_retry_base", work / "turntable_retry"
    # the guard (misfit rings): a frame that fitted before the misfit
    # rings' turntable registration (`keep`: name -> its pose then) gets that pose back and is
    # held, instead of being registered again
    restore = {n: keep[n] for n in bad if keep and n in keep}
    src = bin_
    if restore:
        rt = work / "turntable_restore"
        TT.set_poses_txt(txt, rt / "txt", {Path(n).stem: v for n, v in restore.items()})
        (rt / "bin").mkdir(parents=True, exist_ok=True)
        tool.run(str(colmap), C.model_converter(rt / "txt", rt / "bin", "BIN"),
                 work / "logs" / "model_converter_restore.log")  # fmt: skip
        src = rt / "bin"
        rec["restored"] = sorted(Path(n).stem for n in restore)
    run_held_ba(src, base, set(), work / "logs" / "turntable_retry_drop.log",
                drop=set(bad) - set(restore), ba=False)  # fmt: skip
    p = TT.Params(max_gap=params.turntable_max_gap, max_rot_deg=params.turntable_max_rot_deg,
                  max_order_deg=V.params_for(project).turn_back_deg,
                  threads=params.mapper_threads)  # fmt: skip
    still = bad
    try:
        res = TT.register_rings(str(colmap), stage, work / "database.db", base, work / "images",
                                rings, p)  # fmt: skip
        after = _model_txt(str(colmap), Path(res["model_dir"]), stage / "txt",
                           work / "logs" / "model_converter_retry.log")  # fmt: skip
        still_r = bad_in(after, sorted(bad))
        rec["retry"] = {"registered": res["registered"], "rounds": res["rounds"],
                        "repaired": res["repaired"],
                        "fixed": sorted(Path(n).stem for n in bad if n not in still_r)}  # fmt: skip
        if len(still_r) < len(bad):  # the retry helped: its model replaces the one before
            shutil.rmtree(bin_)
            shutil.copytree(res["model_dir"], bin_)
            _model_txt(str(colmap), bin_, txt, work / "logs" / "model_converter_retry_main.log")
            still = still_r
    except (RuntimeError, ValueError, tool.ColmapError) as e:
        log.warning("turntable retry failed: %s", e)
        rec["retry"] = {"error": str(e)}
    finally:
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(work / "turntable_restore", ignore_errors=True)
        (stage / "database.db").unlink(missing_ok=True)
    if restore:
        rec["restored_kept"] = sorted(Path(n).stem for n in restore if n not in still)
    if still:
        _drop_frames(str(colmap), work, main, set(still), summary, "left_frames")
        log.warning("solve: left out %d frame(s) whose pose disagrees with the solve: %s",
                    len(still), ", ".join(sorted(Path(n).stem for n in still)))  # fmt: skip
    else:
        stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(bin_)))
        summary["models"] = [m if m.get("model") != main else {"model": main, **stats}
                             for m in summary["models"]]  # fmt: skip
    rec["left_out"] = {Path(n).stem: {"reason": POSE_REASON, **v} for n, v in sorted(still.items())}
    return rec


# --- after the mapper, and the repair (one start's steps, then the kept start's) -----------


def after_mapping(project: Project, work: Path, colmap: str, params: SolveParams, summary: dict,
                  level: list[str], notes: list[dict]) -> list[str]:  # fmt: skip
    """The joins and the staged registration on the mapper's output in `work`. Returns the rings
    the staged registration left out.

    When a join across models applied, its joint adjustment (adjust_joins) runs after the staged
    registration, so that the staged rings (board-level rings, which may be the only link between
    the joined parts) take part, and the silhouette join comes after the adjustment (it saw the
    adjusted model before solve version 12, and before it the joined parts share no point yet).
    Otherwise: the silhouette join, then the staged registration, as before."""
    pairs: list[tuple[set[str], set[str]]] = []
    if params.silhouette_join == "auto" and params.join_models == "auto":
        mj = join_models(project, work, colmap, params, summary)
        pairs = mj.pop("_pairs", [])
        summary["model_join"] = mj
    if params.silhouette_join == "auto" and not pairs:
        summary["silhouette_join"] = join_sides(project, work, colmap, params, summary)
    left: list[str] = []
    if params.strategy == "auto":
        st = staged_rings(project, work, colmap, params, summary, level, notes)
        summary["staged"] = st
        left += st.get("left_out", [])
    if pairs:
        summary["model_join"]["joint_ba"] = adjust_joins(project, work, colmap, params, summary,
                                                         pairs)  # fmt: skip
        if params.silhouette_join == "auto":
            summary["silhouette_join"] = join_sides(project, work, colmap, params, summary)
    return left


def repair(project: Project, work: Path, colmap: str, params: SolveParams, summary: dict,
           level: list[str], left: list[str]) -> list[str]:  # fmt: skip
    """The turntable registration (folded rings, board-level rings the staged registration left),
    the misfit rings (follow-up A), the frame retry (follow-up B), then the rings still failing
    left out (strategy auto). Returns the rings left out of the solve."""
    left = list(left)
    done: list[str] = []
    if params.turntable_rings == "auto":
        also = [r for r in left if r in level]  # registered there from near-only matches
        tt = turntable_rings(project, work, colmap, params, summary, also=also)
        summary["turntable"] = tt
        if tt.get("applied"):
            left = [r for r in left if r not in also]
        done = list(tt.get("rings") or []) if tt.get("applied") else []
        # rings that aren't folded but misfit their masks
        mis = misfit_rings(project, work, params, summary, skip=left + done)
        n_rings = len(summary.get("ring_misfit") or {})
        keep = None
        if mis and len(mis) > params.block_misfit_share * n_rings:
            # most rings misfit at once: a block problem, not one or two bad rings. Left as
            # it is and named: the gate fails on it (validate version 5). Neither the per-ring
            # repair nor a rigid fit of ring blocks fixed one
            summary["block_problem"] = {"rings": sorted(mis), "turning_rings": n_rings,
                                        "share_max": params.block_misfit_share}  # fmt: skip
            log.warning("solve: %d of %d turning rings misfit their masks (block problem: "
                        "%s); no per-ring repair, the gate will fail", len(mis), n_rings,
                        ", ".join(sorted(mis)))  # fmt: skip
            mis = {}
        if mis:
            log.info("solve: rings misfitting their masks, to the turntable registration: %s",
                     mis)  # fmt: skip
            # together (the Radeon's L_level fits only when G_mid and H_mid move with it:
            # 4.6 -> 4.7 % alone, 0.15 % together), kept if fewer of their frames are left
            # misfitting or under-observed; settle_frames then takes the rest
            keep = (fitted_frames(project, work, params, summary, list(mis))
                    if params.turntable_keep_fitted else None)  # fmt: skip
            tm = turntable_rings(project, work, colmap, params, summary, also=list(mis),
                                 fit_better=True)  # fmt: skip
            summary["turntable_misfit"] = tm | {"misfit": mis}
            if tm.get("applied"):
                done += list(mis)
        st_f = settle_frames(project, work, str(colmap), params, summary, done, keep=keep)
        summary["turntable_frames"] = st_f
        if st_f.get("left_out"):
            summary["left_out_frames"] = st_f["left_out"]
    if params.strategy == "auto":
        left += leave_out_failing(project, work, colmap, summary)
        summary["left_out_rings"] = sorted(set(left))
        if left:
            log.warning("solve: rings left out of the solve: %s", ", ".join(sorted(set(left))))
    if summary.get("block_problem"):
        recheck_block_problem(project, work, params, summary, skip=left + done)
    return left


def recheck_block_problem(project: Project, work: Path, params: SolveParams, summary: dict,
                          skip: list[str]) -> None:  # fmt: skip
    """The block problem is named right after the turntable registration, before the frame
    retry and the leave-out, and those can fix it (MSI seeds 3 and 6: no ring over 1 % on the
    final model). So it's checked again on the final model: kept (with the
    final misfits) if most turning rings still misfit their masks, else moved to
    block_problem_cleared. The frames the clean-up left out still count against the gate's
    left-out limit (validate left_out_ok), so dropping frames can't hide a block problem."""
    bp = summary["block_problem"]
    main = _main(summary)
    if main is None:
        return
    ids = [r.id for r in load_grouping(project).rings
           if r.solve and r.mode == "video" and r.id not in skip]  # fmt: skip
    fin = ring_misfit(project, M.read_txt(work / "txt" / main), ids)
    still = {r: v for r, v in fin.items() if v > params.ring_misfit_max}
    final = {r: round(v, 5) for r, v in sorted(fin.items())}
    if still and len(still) > params.block_misfit_share * len(fin):
        bp["final_misfit"] = final
        log.warning("solve: the block problem holds on the final model: %d of %d turning rings "
                    "misfit their masks (%s)", len(still), len(fin),
                    ", ".join(sorted(still)))  # fmt: skip
        return
    summary["block_problem_cleared"] = bp | {"final_misfit": final}
    del summary["block_problem"]
    log.info("solve: the block problem (%s) is gone on the final model, after the frame retry "
             "and the leave-out: %d of %d turning rings over %.0f %% (%s)",
             ", ".join(bp.get("rings") or []), len(still), len(fin), 100 * params.ring_misfit_max,
             ", ".join(sorted(still)) or "none")  # fmt: skip


# --- multi-start mapping ---------------------------------------------------------------------
# Seed luck: on the Radeon 4 of 12 mapper seeds come out clean, 4 need the per-ring repair and
# 4 put ring blocks in the wrong place; nothing early tells them apart. So the mapper runs with
# several seeds and the best start is kept. Fixed seeds 0-3 are the Radeon's four worst, hence
# the escalation in batches (start_batch) instead of one fixed set.

START_CLASSES = ("clean", "repairable", "unusable", "failed")
USABLE = ("clean", "repairable")
_start_tag: contextvars.ContextVar[str | None] = contextvars.ContextVar("start_tag", default=None)


@contextmanager
def _start_logging() -> Iterator[None]:
    """Log lines from a start's thread carry its seed ("[start s05] ...")."""
    old = logging.getLogRecordFactory()

    def factory(*a, **k):
        rec = old(*a, **k)
        tag = _start_tag.get()
        if tag and isinstance(rec.msg, str):
            rec.msg = f"[{tag}] {rec.msg}"
        return rec

    logging.setLogRecordFactory(factory)
    try:
        yield
    finally:
        logging.setLogRecordFactory(old)


def start_score(project: Project, work: Path, params: SolveParams, summary: dict,
                level: list[str]) -> dict[str, Any]:  # fmt: skip
    """A start's score after its joins and staged registration (before any repair): the turning
    rings whose median mask misfit passes ring_misfit_max (`over`), the turning rings that aren't
    board level and are missing from the model (`lost`; board-level rings the staged
    registration couldn't keep go to the turntable registration), the frames over
    frame_misfit_max (`P`), the registered count and the mean reprojection."""
    from turntable2mesh.colmap import join as J

    main = _main(summary)
    if main is None:
        return {"error": "no model"}
    mod = M.read_txt(work / "txt" / main)
    turning = [r.id for r in load_grouping(project).rings if r.solve and r.mode == "video"]
    mis = ring_misfit(project, mod, turning)
    fm = J.frame_misfit(mod, [im.name for im in mod.images.values()], _mask_loader(project))
    return {"over": sorted(r for r, v in mis.items() if v > params.ring_misfit_max),
            "lost": sorted(r for r in turning if r not in mis and r not in level),
            "turning_rings": len(mis),
            "P": int(sum(v > params.frame_misfit_max for v in fm.values())),
            "registered": len(mod.images), "reproj": round(mod.mean_reproj(), 4),
            "ring_misfit": mis}  # fmt: skip


def classify_start(score: dict, params: SolveParams) -> str:
    """clean: no turning ring over or lost; repairable (follow-up A's case): at most
    start_repairable_max, and not more than block_misfit_share of the rings; else unusable."""
    if score.get("error"):
        return "failed"
    bad = len(score["over"]) + len(score["lost"])
    if bad == 0:
        return "clean"
    n = score["turning_rings"] + len(score["lost"])
    if bad <= params.start_repairable_max and bad <= params.block_misfit_share * n:
        return "repairable"
    return "unusable"


def start_rank(rec: dict) -> tuple:
    """Best first: class, rings over or lost, P, more registered, lower reprojection, seed."""
    sc = rec["score"]
    if rec["class"] == "failed":
        return (START_CLASSES.index("failed"), 0, 0, 0, 0.0, rec["seed"])
    return (START_CLASSES.index(rec["class"]), len(sc["over"]) + len(sc["lost"]), sc["P"],
            -sc["registered"], sc["reproj"], rec["seed"])  # fmt: skip


def start_batches(params: SolveParams) -> list[list[int]]:
    return [list(range(i, min(i + params.start_batch, params.start_max)))
            for i in range(0, params.start_max, params.start_batch)]  # fmt: skip


def escalate(params: SolveParams, run_batch: Callable[[list[int]], list[dict]]) -> dict[str, Any]:
    """Run the seed batches until one yields a clean start (each record: seed, class, score);
    then rank every start mapped so far. `usable`: the seeds to try, best first."""
    records: list[dict] = []
    batches = start_batches(params)
    reached = 0
    for seeds in batches:
        reached += 1
        records += run_batch(seeds)
        if any(r["class"] == "clean" for r in records):
            break
    ranked = sorted(records, key=start_rank)
    return {"batch_reached": reached, "batches": len(batches), "ranked": ranked,
            "usable": [r["seed"] for r in ranked if r["class"] in USABLE]}  # fmt: skip


def start_dir(work: Path, seed: int) -> Path:
    return work / "starts" / f"s{seed:02d}"


# --- resume after a crash --------------------------------------------------------------------
# A multi-start solve keeps its database and every seed's output. A re-run whose inputs,
# extraction/matching settings and database match (by hash) reuses the database; each seed
# whose settings also match reuses its kept output and score. Only what's missing re-runs,
# then the repair. `solve --fresh` redoes everything. The results are the same: every start
# is single-threaded and seeded.

PREPARE_VERSION = 1  # bump when extraction or matching changes what database.db holds
START_VERSION = 2  # bump when a start's steps (mapper, joins, staged registration, score) change
# Every SolveParams field is in exactly one set (tests/test_resume.py):
PREPARE_PARAMS = frozenset({"camera_model", "low_texture_features_per_mp", "low_texture",
                            "use_gpu", "matcher", "sfm_proxies", "sfm_filter"})  # fmt: skip
START_PARAMS = frozenset({
    "silhouette_join", "join_min_frames", "join_max_outside_pct", "join_min_shared",
    "join_distance_range", "join_models", "block_misfit_share", "ring_misfit_max",
    "frame_misfit_max", "strategy", "link_threshold", "mapper_threads", "staged_max_rounds",
    "start_repairable_max", "join_guard"})  # fmt: skip
REPAIR_PARAMS = frozenset({"turntable_rings", "turntable_max_gap", "turntable_max_rot_deg",
                           "turntable_keep_fitted"})  # fmt: skip
SELECTION_PARAMS = frozenset({"multi_start", "start_batch", "start_max", "start_parallel"})
KEPT_ON_RESUME = ("database.db", "lists", "sfm_images", "starts", "prepare.json")


def prepare_key(params: SolveParams, spec: CacheSpec) -> str:
    """What database.db (and sfm_images) depend on: the stage's inputs, the COLMAP version and
    the extraction/matching settings."""
    prm = params.model_dump(mode="json", include=set(PREPARE_PARAMS))
    return digest({"version": PREPARE_VERSION, "inputs": spec.inputs, "tools": spec.tools,
                   "params": prm})  # fmt: skip


def database_sha256(db: Path) -> str:
    """The database file's hash, any write-ahead log folded in first."""
    con = sqlite3.connect(db)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()
    return sha256_file(db)


def resumable(work: Path, key: str) -> tuple[dict | None, str]:
    """The last run's extraction and matching record (prepare.json) when its key and its
    database's hash still match; else None and why."""
    f = work / "prepare.json"
    if not f.exists():
        return None, "no kept database" if work.exists() else ""
    import json

    try:
        rec = json.loads(f.read_text())
    except ValueError:
        return None, "prepare.json unreadable"
    if rec.get("key") != key:
        return None, "inputs or extraction/matching settings changed"
    db = work / "database.db"
    if not db.exists() or database_sha256(db) != rec.get("database_sha256"):
        return None, "the kept database changed"
    return rec, ""


def start_key(project: Project, p1: SolveParams, seed: int, level: list[str],
              seed_names: set[str] | None, prep: dict) -> str:  # fmt: skip
    """What one start's result depends on: the database, the grouping's solved rings, the seed,
    the board-level rings, the mapped frames and the start's settings."""
    rings = [r.model_dump(mode="json") for r in load_grouping(project).rings if r.solve]
    return digest({
        "version": START_VERSION, "prepare": prep["key"], "database": prep["database_sha256"],
        "seed": seed, "level": sorted(level), "rings": rings,
        "seed_frames": sorted(seed_names) if seed_names is not None else None,
        "params": p1.model_dump(mode="json", include=set(START_PARAMS))})  # fmt: skip


def kept_start(work: Path, seed: int, key: str) -> dict | None:
    """A start's record from the last run (starts/sNN/start.json) if its key matches and its
    models are still there."""
    import json

    f = start_dir(work, seed) / "start.json"
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if rec.get("key") != key or not (start_dir(work, seed) / "sparse").is_dir():
        return None
    return rec["start"]


def run_start(project: Project, work: Path, colmap: str, params: SolveParams, seed: int,
              seed_names: set[str] | None, level: list[str],
              notes: list[dict], key: str | None = None) -> dict:  # fmt: skip
    """One start in work/starts/s<seed>: the mapper with this seed (on a copy of the database),
    the joins and the staged registration, then its score. Runs in a thread of its own."""
    from turntable2mesh.core import cancel

    if cancel.cancelling():
        raise cancel.Cancelled("SIGTERM")
    sdir = start_dir(work, seed)
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True)
    os.symlink(os.path.relpath(work / "images", sdir), sdir / "images")
    peaks: list[float] = []
    tool.peaks.set(peaks)
    _start_tag.set(f"start s{seed:02d}")
    t = time.monotonic()
    rec: dict[str, Any] = {"seed": seed, "dir": sdir.relative_to(work).as_posix()}
    summ: dict[str, Any] = {}
    left: list[str] = []
    with C.using_seed(seed):
        try:
            shutil.copy2(work / "database.db", sdir / "database.db")
            m = map_folder(colmap, sdir, sdir / "images", params, seed_names)
            summ["models"] = m["models"]
            rec["map_s"] = round(m["map_s"])
            log.info("mapper: models %s", [f"{x['model']}: {x['images']:.0f}" for x in
                                          m["models"] if x["images"] is not None])  # fmt: skip
            left = after_mapping(project, sdir, colmap, params, summ, level, notes)
            sc = start_score(project, sdir, params, summ, level)
        except (tool.ColmapError, RuntimeError, ValueError, OSError) as e:
            log.warning("failed: %s", e)
            sc = {"error": str(e)}
        finally:
            (sdir / "database.db").unlink(missing_ok=True)  # a copy
            shutil.rmtree(sdir / "staged", ignore_errors=True)
    rec |= {"class": classify_start(sc, params), "score": sc, "summary": summ, "left": left,
            "wall_s": round(time.monotonic() - t),
            "peak_colmap_gib": round(max(peaks, default=0.0) / 1024, 2)}  # fmt: skip
    if key is not None:  # for a resume (kept_start)
        try:
            atomic_write_json(sdir / "start.json", {"key": key, "start": rec})
        except (TypeError, ValueError) as e:
            log.warning("start record not written (no resume for this seed): %s", e)
    if sc.get("error"):
        log.info("scored: failed")
    else:
        log.info("scored %s: rings over %s, lost %s, P %d, %d registered, %.3f px (%s)",
                 rec["class"], sc["over"] or "none", sc["lost"] or "none", sc["P"],
                 sc["registered"], sc["reproj"], fmt_duration(rec["wall_s"]))  # fmt: skip
    return rec


def _promote(work: Path, rec: dict) -> None:
    """A start's models become the solve's (work/sparse, work/txt); the repair runs there and
    writes its logs to work/logs (extraction may have been skipped, so it may not exist yet)."""
    sdir = work / rec["dir"]
    (work / "logs").mkdir(exist_ok=True)
    for sub in ("sparse", "txt"):
        shutil.rmtree(work / sub, ignore_errors=True)
        if (sdir / sub).exists():
            shutil.copytree(sdir / sub, work / sub)
        else:
            (work / sub).mkdir()
    for d in work.glob("turntable*"):  # the last attempt's repair
        shutil.rmtree(d, ignore_errors=True)


def _start_row(r: dict) -> dict:
    sc = {k: v for k, v in r["score"].items() if k != "ring_misfit"}
    return {"seed": r["seed"], "class": r["class"], **sc,
            **{k: r[k] for k in ("map_s", "wall_s", "peak_colmap_gib", "memory")
               if k in r}}  # fmt: skip


def _start_join(summ: dict) -> str:
    """What joined inside a start: "models joined", "parts joined", both, or "none"."""
    done = [what for key, what in (("model_join", "models joined"),
                                   ("silhouette_join", "parts joined"))
            if (summ.get(key) or {}).get("applied")]  # fmt: skip
    return ", ".join(done) or "none"


def solve_starts(project: Project, work: Path, colmap: str, params: SolveParams, summary: dict,
                 level: list[str], notes: list[dict], seed_names: set[str] | None,
                 frames: int, prep: dict | None = None) -> dict[str, Any]:  # fmt: skip
    """Multi-start mapping after extraction and matching: the starts in
    batches (escalate), the best usable start promoted and repaired, the gate checked; failing
    it, the next-ranked usable start, until one passes. When none passes, the first attempt's
    result is kept (the gate fails on it); when no start is usable, the best start is kept as
    mapped and the gate fails on summary multi_start.failed. Returns the solve summary."""
    from turntable2mesh.stages import validate as V

    p1 = params.model_copy(update={"mapper_threads": 1})  # every start repeats exactly
    n_map = len(seed_names) if seed_names is not None else frames
    plans: list[dict] = []

    keys = {}
    reused: list[int] = []
    mem_warnings: list[str] = []

    def run_batch(seeds: list[int]) -> list[dict]:
        kept: dict[int, dict] = {}
        for s in seeds:
            if prep is not None:
                keys[s] = start_key(project, p1, s, level, seed_names, prep)
                r = kept_start(work, s, keys[s])
                if r is not None:
                    kept[s] = r
                    reused.append(s)
                    log.info("resuming seed %d from starts/s%02d (kept from the last run: "
                             "scored %s)", s, s, r["class"])  # fmt: skip
        todo = [s for s in seeds if s not in kept]
        out: dict[int, dict] = {}
        if todo:
            plan = memory.plan_starts(n_map, free_ram_gb(), min(params.start_parallel, len(todo)))
            log.info("%s; seeds %s", plan.describe(), ", ".join(map(str, todo)))
            plans.append({"seeds": todo, **vars(plan)})
            events.progress(NAME, None, 2, 3, f"mapping (seeds {todo[0]}-{todo[-1]})")
            ex = ThreadPoolExecutor(max_workers=plan.parallel, thread_name_prefix="start")
            base_kib = _rss_kib(os.getpid())
            py = ResourceSampler(interval=0.5)
            try:
                with _start_logging(), py:
                    futs = {s: ex.submit(contextvars.copy_context().run, run_start, project,
                                         work, colmap, p1, s, seed_names, level, notes,
                                         keys.get(s))
                            for s in todo}  # fmt: skip
                    out = {s: f.result() for s, f in futs.items()}
            except BaseException:
                ex.shutdown(wait=True, cancel_futures=True)
                raise
            ex.shutdown(wait=True)
            py_share = max(0, py.peak[1] - base_kib) / 2**20 / plan.parallel if py.ok else 0.0
            for s in todo:
                r = out[s]
                if r["peak_colmap_gib"]:
                    memory.record_start_peak(n_map, r["peak_colmap_gib"], project.root.name)
                m = memory.start_memory(r["peak_colmap_gib"], py_share, plan.per_start_gib,
                                        _start_join(r["summary"]))  # fmt: skip
                r["memory"] = m
                if m["warn"]:
                    w = memory.start_memory_warning(project.root.name, n_map, s, m, plan.parallel)
                    log.warning("multi-start %s", w)
                    mem_warnings.append(w)
        return [kept.get(s) or out[s] for s in seeds]

    t = time.monotonic()
    ms = escalate(params, run_batch)
    ranked = ms["ranked"]
    rec_ms: dict[str, Any] = {
        "batch_reached": ms["batch_reached"], "batches": ms["batches"], "plans": plans,
        "resumed_seeds": sorted(reused), "memory_warnings": mem_warnings,
        "starts": [_start_row(r) for r in ranked], "usable": ms["usable"], "attempts": [],
        "wall_s": round(time.monotonic() - t)}  # fmt: skip
    log.info("multi-start: batch %d of %d reached; ranked %s", ms["batch_reached"], ms["batches"],
             ", ".join(f"s{r['seed']:02d} {r['class']}" for r in ranked))  # fmt: skip
    usable = [r for r in ranked if r["class"] in USABLE]

    def as_summary(r: dict) -> dict:
        out = copy.deepcopy(summary) | copy.deepcopy(r["summary"])
        out["times_s"] = {**summary["times_s"], "map_s": r.get("map_s")}
        out["models"] = out.get("models") or []
        return out

    if not usable:
        best = ranked[0]
        _promote(work, best)
        final = as_summary(best)
        final["left_out_rings"] = sorted(set(best["left"]))
        rec_ms |= {"kept": best["seed"], "failed": True}
        names = ", ".join(f"s{r['seed']:02d} {r['class']}" for r in ranked)
        log.warning("multi-start: no usable start in %d seeds (%s): the gate will fail; kept "
                    "seed %d as mapped", len(ranked), names, best["seed"])  # fmt: skip
        final["multi_start"] = rec_ms
        return final
    first: dict | None = None
    snap = work / "starts" / "first_attempt"
    final = None
    for i, r in enumerate(usable):
        _promote(work, r)
        summ = as_summary(r)
        with C.using_seed(r["seed"]):
            repair(project, work, colmap, p1, summ, level, list(r["left"]))
        gate = V.judge(project, summ)["gate"]
        rec_ms["attempts"].append({"seed": r["seed"], "class": r["class"], "gate": gate})
        if gate["pass"]:
            final = summ
            break
        more = i + 1 < len(usable)
        log.warning("multi-start: seed %d's repair fails the gate (%s)%s", r["seed"],
                    ", ".join(k for k, v in gate.items() if k != "pass" and not v),
                    f"; trying seed {usable[i + 1]['seed']} next" if more else "")  # fmt: skip
        if first is None and more:
            first = summ
            shutil.rmtree(snap, ignore_errors=True)
            for sub in ("sparse", "txt"):
                shutil.copytree(work / sub, snap / sub)
    if final is None:
        if first is not None:  # none passed: the first (best-ranked) attempt's result stays
            for sub in ("sparse", "txt"):
                shutil.rmtree(work / sub)
                shutil.copytree(snap / sub, work / sub)
            final = first
        else:
            final = summ
    shutil.rmtree(snap, ignore_errors=True)
    passed = [a["seed"] for a in rec_ms["attempts"] if a["gate"]["pass"]]
    rec_ms["kept"] = passed[0] if passed else usable[0]["seed"]
    final["multi_start"] = rec_ms
    log.info("multi-start: kept seed %d (%s)", rec_ms["kept"],
             "passes the gate" if passed else "no attempt passes the gate")  # fmt: skip
    return final


def solve_frames(project: Project) -> list[str]:
    """Stems that go into the solve: every frame of a ring with solve = true."""
    g = load_grouping(project)
    return [s for r in g.rings if r.solve for s in r.frames]


def lens_groups(project: Project, stems: list[str]) -> list[LensGroup]:
    fi = {f.stem: f for f in load_frames(project).frames}
    by: dict[str, list[str]] = {}
    for s in stems:
        by.setdefault(fi[s].lens_group or "default", []).append(s)
    from turntable2mesh.core.settings import camera_overrides

    want_mm = camera_overrides(project).get("focal_mm")
    out = []
    for name, ss in sorted(by.items()):
        focals = [fi[s].focal_px for s in ss if fi[s].focal_px]
        sizes = {tuple(fi[s].proxy_size) for s in ss}
        if len(sizes) != 1:
            raise NeedsInput(f"lens group {name}: proxies of different sizes {sorted(sizes)}")
        focal = float(statistics.median(focals)) if focals else None
        exif_mm = [fi[s].exif.focal_mm for s in ss if fi[s].exif.focal_mm]
        if want_mm and focal and exif_mm:
            # [camera] focal_mm override: the EXIF prior scaled by override / EXIF focal length,
            # so the sensor geometry the EXIF gave stays
            focal *= float(want_mm) / float(statistics.median(exif_mm))
        elif want_mm:
            log.warning("lens group %s: no EXIF focal length to scale; [camera] focal_mm ignored",
                        name)  # fmt: skip
        out.append(LensGroup(name, ss, focal, sizes.pop()))
    return out


def cache_spec(project: Project, params: SolveParams, colmap_version: str) -> CacheSpec:
    g = load_grouping(project)
    solved = [r for r in g.rings if r.solve]
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        inputs={
            "ingest": upstream_digest(project, "ingest"),
            "masks": digest_set({r.id: upstream_digest(project, mask.NAME, r.id) for r in solved}),
            "rings": digest([r.model_dump(include={"id", "frames"}) for r in solved]),
        }
        | _override_inputs(project),
        tools={"colmap": colmap_version},
    )


# The [camera] override fields the solve reads: only focal_mm (lens_groups scales the EXIF focal
# prior by it). camera.model and camera.lens are labels: nothing in the solve reads them (the
# sensor size comes from the frames' EXIF, the lens groups from ingest): they stay out of the key.
SOLVE_CAMERA_KEYS = ("focal_mm",)


def _override_inputs(project: Project) -> dict[str, str]:
    """[camera] overrides the solve reads join the key only when set (projects without them keep
    their key)."""
    from turntable2mesh.core.settings import camera_overrides

    ov = {k: v for k, v in camera_overrides(project).items() if k in SOLVE_CAMERA_KEYS}
    return {"camera_overrides": digest(ov)} if ov else {}


def ring_inputs(project: Project) -> dict[str, str]:
    """{solved ring: its masks' data fingerprint, ring frames}: recorded with every solve, so
    photos added later can tell which rings are unchanged (held) and which aren't."""
    g = load_grouping(project)
    return {r.id: digest({"mask": str(upstream_digest(project, mask.NAME, r.id)),
                          "frames": r.frames}) for r in g.rings if r.solve}  # fmt: skip


@dataclass
class RegisterPlan:
    prev: Manifest
    model: str  # the model folder the new frames join (validate's main model)
    held: list[str]  # rings
    reregister: list[str]
    new: list[str]
    rings: dict[str, str]  # ring_inputs now


def held_manifest_path(project: Project) -> Path:
    """The last solve's manifest while a registration runs (the run deletes solve.json first),
    so an interrupted registration can start again from the same state."""
    return project.colmap_dir / ".solve_before_register.json"


def _prev_rings(project: Project, prev: Manifest) -> dict[str, str] | None:
    """The last solve's ring_inputs: recorded since 2026-11-24, else worked out from its
    manifest when every ring it solved is unchanged (the state `add` requires)."""
    if "ring_inputs" in prev.summary:
        return dict(prev.summary["ring_inputs"])
    lists = project.colmap_dir / "lists"
    solved = {ln.strip().removesuffix(".jpg") for f in lists.glob("*.txt")
              for ln in f.read_text().splitlines() if ln.strip()}  # fmt: skip
    g = load_grouping(project)
    old = [r for r in g.rings if r.solve and set(r.frames) <= solved]
    if not old or {s for r in old for s in r.frames} != solved:
        return None
    masks = digest_set({r.id: upstream_digest(project, mask.NAME, r.id) for r in old})
    rings = digest([r.model_dump(include={"id", "frames"}) for r in old])
    if not same_input(prev.inputs.get("masks"), masks) or prev.inputs.get("rings") != rings:
        return None
    now = ring_inputs(project)
    return {r.id: now[r.id] for r in old}


def register_plan(project: Project, params: SolveParams, spec: CacheSpec
                  ) -> tuple[RegisterPlan | None, str]:  # fmt: skip
    """How to add photos to the last solve without solving again, or (None, why not)."""
    prev = load_manifest(project, NAME)
    if prev is None and held_manifest_path(project).exists():
        prev = Manifest.model_validate_json(held_manifest_path(project).read_text())
    if prev is None:
        return None, "there is no earlier solve to add the photos to"
    if not outputs_unchanged(project, prev):
        return None, "the last solve's files changed since it ran"
    if prev.params != params.model_dump(mode="json") or prev.tools != spec.tools:
        return None, "the solve settings or the COLMAP version changed since the last solve"
    cur = spec.inputs["ingest"]
    st = prev.inputs.get("ingest")
    if not (same_input(st, cur) or (hasattr(cur, "extended") and st in cur.extended)):
        return None, "the proxies were decoded again since the last solve"
    if prev.inputs.get("camera_overrides") != spec.inputs.get("camera_overrides"):
        return None, "[camera] focal_mm changed since the last solve"
    before = _prev_rings(project, prev)
    if before is None:
        return None, "the rings or masks of the last solve changed before photos were added"
    now = ring_inputs(project)
    held = [r for r in now if r in before and before[r] == now[r]]
    rereg = [r for r in now if r in before and before[r] != now[r]]
    new = [r for r in now if r not in before]
    if not held:
        return None, "every ring of the last solve changed: nothing is left to hold"
    vm = load_manifest(project, "validate")
    model = str(vm.summary.get("main_model")) if vm and vm.summary.get("main_model") is not None \
        else max(prev.summary.get("models", [{"model": "0", "images": 0}]),
                 key=lambda m: m.get("images") or 0)["model"]  # fmt: skip
    return RegisterPlan(prev, model, held, rereg, new, now), ""


def _register_body(project: Project, params: SolveParams, plan: RegisterPlan,
                   colmap: str) -> UnitOutput:  # fmt: skip
    from turntable2mesh.colmap import register as R

    work = project.colmap_dir
    g = load_grouping(project)
    by_id = {r.id: r for r in g.rings}
    todo = [s for rid in plan.reregister + plan.new for s in by_id[rid].frames]
    rereg = {f"{s}.jpg" for rid in plan.reregister for s in by_id[rid].frames}
    fi = {f.stem: f for f in load_frames(project).frames}
    summary = {k: v for k, v in plan.prev.summary.items() if k not in ("resources", "register")}
    outs = [work / "database.db", work / "lists", work / "sparse", work / "txt"]
    if params.sfm_proxies:
        outs.append(work / "sfm_images")
    if not todo:
        return UnitOutput(paths=outs, summary=summary | {"ring_inputs": plan.rings})
    missing = [s for s in todo if not mask.colmap_mask(project, s).exists()]
    if missing:
        raise NeedsInput(f"no COLMAP mask for {len(missing)} frames, e.g. {missing[0]}")
    images = work / "images"
    for s in todo:
        link = images / f"{s}.jpg"
        if not link.is_symlink():
            os.symlink(os.path.relpath(project.root / fi[s].proxy, images), link)
    feature_dir = images
    if params.sfm_proxies:
        feature_dir = work / "sfm_images"
        sfm_proxy.make(
            [(project.root / fi[s].proxy, feature_dir / f"{s}.jpg") for s in todo
             if not (feature_dir / f"{s}.jpg").exists()],
            params.sfm_filter,
        )  # fmt: skip
    model = work / "sparse" / plan.model
    groups = []
    for lg in lens_groups(project, todo):
        old = [ln.strip() for ln in (work / "lists" / f"{lg.name}.txt").read_text().splitlines()
               if ln.strip() and ln.strip() not in rereg] if (work / "lists" / f"{lg.name}.txt"
                                                             ).exists() else []  # fmt: skip
        cam = R.camera_for(work / "database.db", old) if old else None
        if cam is None:
            raise StageError(f"lens group {lg.name} has no camera in the solved model; photos "
                             "from a new lens group can't be added yet")  # fmt: skip
        groups.append(R.NewGroup(lg.name, lg.stems, cam))
    plan_ram = memory.plan_sift(
        max(gr.size[0] * gr.size[1] for gr in lens_groups(project, todo)) / 1e6, free_ram_gb()
    )
    stage = work / ".register"
    reg = R.register_into(
        colmap, stage, work / "database.db", model, images, feature_dir,
        project.masks_dir / "colmap", groups, params.camera_model,
        low_texture=plan.prev.summary.get("sift") == "low_texture", use_gpu=params.use_gpu,
        num_threads=plan_ram.threads, reregister=rereg or None,
        mapper_threads=params.mapper_threads,
    )  # fmt: skip
    # swap the result in: the model, its text copy, the database, the image lists
    final = Path(reg.pop("model_dir"))
    shutil.rmtree(model)
    shutil.copytree(final, model)
    txt = work / "txt" / plan.model
    if txt.exists():
        shutil.rmtree(txt)
    txt.mkdir(parents=True)
    tool.run(colmap, C.model_converter(model, txt), work / "logs" / "model_converter_register.log")
    os.replace(stage / "database.db", work / "database.db")
    for gr in groups:
        lst = work / "lists" / f"{gr.name}.txt"
        have = [ln for ln in lst.read_text().splitlines() if ln.strip()]
        add = [f"{s}.jpg" for s in gr.stems if f"{s}.jpg" not in have]
        lst.write_text("".join(f"{n}\n" for n in have + add))
    stats = M.parse_analyzer(tool.output(colmap, C.model_analyzer(model)))
    models = [m if str(m.get("model")) != plan.model else {"model": plan.model, **stats}
              for m in summary.get("models", [])]  # fmt: skip
    shutil.rmtree(stage)
    import pycolmap

    reg |= {"model": plan.model, "held_rings": plan.held, "new_rings": plan.new,
            "reregistered_rings": plan.reregister}  # fmt: skip
    summary |= {
        "images": len(solve_frames(project)),
        "lens_groups": {k: len([ln for ln in (work / "lists" / f"{k}.txt").read_text()
                                .splitlines() if ln.strip()])
                        for k in summary.get("lens_groups", {})},
        "models": models,
        "register": reg,
        "ring_inputs": plan.rings,
        "versions": {**summary.get("versions", {}), "pycolmap": pycolmap.__version__},
    }  # fmt: skip
    log.info("solve: registered %d of %d new frames into model %s (%d held); not registered: %s",
             reg["registered"], reg["new_frames"], plan.model, reg["held_frames"],
             ", ".join(reg["not_registered"]) or "none")  # fmt: skip
    return UnitOutput(paths=outs, summary=summary)


def run(project: Project, params: SolveParams | None = None, force: bool = False,
        resolve: bool = False, fresh: bool = False) -> StageResult:  # fmt: skip
    """`resolve`: in a project with added photos, solve every frame from scratch instead of
    registering the new ones into the last solve. `fresh`: no resume from a kept database or
    kept seed outputs (multi-start; resumable)."""
    params = params or params_for(project)
    colmap = tool.colmap_binary(project.config)
    spec = cache_spec(project, params, tool.version(colmap))
    from turntable2mesh.core.sources import has_added_photos
    from turntable2mesh.core.stage import needs_run

    # needs_run: a solve built with older code is left as it is under Process, not re-registered
    if has_added_photos(project) and not resolve and (force or needs_run(project, spec)):
        plan, why = register_plan(project, params, spec)
        if plan is None:
            raise NeedsInput(
                f"solve: photos were added to this project, but they can't be registered into "
                f"the last solve: {why}. To solve every frame from scratch: turntable2mesh solve "
                f"{project.root} --resolve (a full re-solve can lose the thin links between "
                "rings)"
            )
        hp = held_manifest_path(project)
        if load_manifest(project, NAME) is not None:  # kept until the new manifest is written
            hp.write_text(plan.prev.model_dump_json(indent=1))
        res = run_cached(project, spec, lambda: _register_body(project, params, plan, colmap),
                         force=True)  # fmt: skip
        hp.unlink(missing_ok=True)
        return res

    def body() -> UnitOutput:
        work = project.colmap_dir
        pkey = prepare_key(params, spec)
        prep, why = (None, "") if fresh or not params.multi_start else resumable(work, pkey)
        if prep is not None:
            prep["resumed"] = True
            n_kept = len(list((work / "starts").glob("s*/start.json")))
            log.info("solve: resuming from %s: the kept database (extraction and matching, "
                     "hash checked) and up to %d kept seed outputs; only what's missing or "
                     "changed re-runs (solve --fresh redoes everything)", work, n_kept)  # fmt: skip
            for child in work.iterdir():  # the rest is rebuilt
                if child.name not in KEPT_ON_RESUME:
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
        else:
            if why:
                log.info("solve: not resuming (%s): a full run", why)
            if work.exists():
                shutil.rmtree(work)  # the stage's own output; rebuilt from scratch
        images = work / "images"
        images.mkdir(parents=True)
        stems = solve_frames(project)
        fi = {f.stem: f for f in load_frames(project).frames}
        for s in stems:
            os.symlink(os.path.relpath(project.root / fi[s].proxy, images), images / f"{s}.jpg")
        mask_dir = project.masks_dir / "colmap"
        missing = [s for s in stems if not mask.colmap_mask(project, s).exists()]
        if missing:
            raise NeedsInput(f"no COLMAP mask for {len(missing)} frames, e.g. {missing[0]}")
        feature_dir = None
        sfm_s = 0.0
        if params.sfm_proxies and prep is not None:
            feature_dir = work / "sfm_images"  # kept with the database
            sfm_s = float(prep.get("sfm_s") or 0.0)
        elif params.sfm_proxies:
            feature_dir = work / "sfm_images"
            feature_dir.mkdir()
            t = time.monotonic()
            sfm_proxy.make(
                [(project.root / fi[s].proxy, feature_dir / f"{s}.jpg") for s in stems],
                params.sfm_filter,
            )
            sfm_s = time.monotonic() - t
            log.info("SfM-only proxies: %d frames in %s", len(stems), fmt_duration(sfm_s))
        level, level_notes = board_level(project) if params.strategy == "auto" else ([], [])
        seed = None
        if level:  # board-level rings are never in the seed; they're registered last
            g = load_grouping(project)
            out_ids = set(level)
            seed = {f"{s}.jpg" for r in g.rings if r.solve and r.id not in out_ids
                    for s in r.frames}  # fmt: skip
            log.info("solve (auto): mapping without the board-level rings %s", ", ".join(level))
        groups = lens_groups(project, stems)

        def finish(summary: dict) -> None:
            summary["strategy"] = params.strategy
            if params.sfm_proxies:
                summary["sfm_proxies"] = params.sfm_filter.model_dump() | {
                    "seconds": round(sfm_s, 1)}  # fmt: skip
            summary["ring_inputs"] = ring_inputs(project)  # photos added later: what to hold

        if params.multi_start:
            if prep is not None:
                summary = copy.deepcopy(prep["summary"])
            else:
                summary = prepare_folder(colmap, work, mask_dir, groups, params,
                                         feature_dir or images)  # fmt: skip
                prep = {"key": pkey, "database_sha256": database_sha256(work / "database.db"),
                        "summary": summary, "sfm_s": round(sfm_s, 1), "resumed": False}  # fmt: skip
                atomic_write_json(work / "prepare.json", prep)
            if seed is not None:
                summary["seed_frames"] = len(seed)
            finish(summary)
            summary["resumed"] = {"database": prep.get("resumed", True)}
            summary = solve_starts(project, work, colmap, params, summary, level, level_notes,
                                   seed, len(stems), prep)  # fmt: skip
            summary["resumed"]["seeds"] = summary["multi_start"].get("resumed_seeds", [])
        else:
            summary = solve_folder(colmap, work, images, mask_dir, groups, params, feature_dir,
                                   seed_names=seed)  # fmt: skip
            finish(summary)
            left = after_mapping(project, work, colmap, params, summary, level, level_notes)
            repair(project, work, colmap, params, summary, level, left)
        outs = [work / "database.db", work / "lists", work / "sparse", work / "txt"]
        if feature_dir is not None:
            outs.append(feature_dir)  # per-file sha256 in the manifest (DESIGN.md §4.1)
        warns = list((summary.get("multi_start") or {}).get("memory_warnings") or [])
        return UnitOutput(paths=outs, summary=summary, warnings=warns)

    return run_cached(project, spec, body, force=force or fresh)
