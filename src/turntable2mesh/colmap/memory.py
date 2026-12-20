"""RAM of COLMAP's CPU SIFT extraction and the thread count that keeps it inside free RAM.

COLMAP's feature extractor runs one SIFT worker per thread (`FeatureExtraction.num_threads`,
default -1 = every core, 32 here), and each worker holds its own scale-space pyramid of a whole
image. Two solves of 3200 x 2132 proxies (6.82 MP) on this machine give the rate:

- RadeonHD3870 trial (2026-11-22, 420 frames): 12 threads peaked at 23.1 GiB (summary.resources
  peak_rss_total, at extraction; matching and mapping stayed below it); with 32 threads it was
  killed at a 45 GB cap;
- AsukaLangley_GreatAdventure (326 frames, 32 threads): the solve peaked at 53.9 GiB (55,219 MiB).

So the extraction peak is about 4.6 GiB + 0.226 GiB per thread per megapixel of the largest
proxy (1.54 GiB per thread at 3200 x 2132), and it doesn't depend on the frame count. The
thread count changes only how fast extraction runs: each image's keypoints come from that image
alone, so the solve's outputs and its cache key are the same for any thread count.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from turntable2mesh.colmap.tool import ColmapError

SIFT_BASE_GIB = 4.62
SIFT_GIB_PER_THREAD_MP = 0.226
RAM_MARGIN = 1.10  # the same 10 % the OpenMVS guard keeps (stages/mesh.py)
MIN_THREADS = 4  # below this the solve refuses: matching also needs room (~2 h for 420 frames)


class SolveMemoryShort(ColmapError):
    """Not enough free RAM for even MIN_THREADS SIFT threads; the message is for the user."""


@dataclass(frozen=True)
class SiftPlan:
    threads: int
    predicted_peak_gib: float
    free_gib: float
    cores: int
    megapixels: float

    def describe(self) -> str:
        why = "every core" if self.threads == self.cores else "capped by free RAM"
        return (f"SIFT extraction: {self.threads} threads ({why}; {self.cores} cores), predicted "
                f"peak {self.predicted_peak_gib:.1f} GiB at {self.megapixels:.2f} MP per image, "
                f"{self.free_gib:.1f} GiB free")  # fmt: skip


def sift_peak_gib(threads: int, megapixels: float) -> float:
    return SIFT_BASE_GIB + SIFT_GIB_PER_THREAD_MP * megapixels * threads


def plan_sift(megapixels: float, free_gib: float, cores: int | None = None) -> SiftPlan:
    """The most threads (at most one per core) whose predicted peak plus 10 % fits in free RAM.
    Raises SolveMemoryShort when fewer than MIN_THREADS fit."""
    cores = cores or os.cpu_count() or 1
    per = SIFT_GIB_PER_THREAD_MP * megapixels
    fit = int((free_gib / RAM_MARGIN - SIFT_BASE_GIB) // per)
    threads = min(cores, fit)
    if threads < min(MIN_THREADS, cores):
        need = sift_peak_gib(min(MIN_THREADS, cores), megapixels) * RAM_MARGIN
        raise SolveMemoryShort(
            f"solve: SIFT extraction needs {need:.1f} GiB free for {min(MIN_THREADS, cores)} "
            f"threads at {megapixels:.2f} MP per image (with the 10 % margin), {free_gib:.1f} GiB "
            "free; close other programs or wait"
        )
    return SiftPlan(threads, round(sift_peak_gib(threads, megapixels), 1), round(free_gib, 1),
                    cores, round(megapixels, 2))  # fmt: skip


# --- multi-start mapping (re-measured 2026-12-05) --------------------------------------------
# One start = one single-threaded mapper and its joins and staged registration, in a thread of
# the solve. Two parts, both measured (summary resources of the multi-start runs):
# - its COLMAP programs, one at a time: the largest peaked at 2.82 GiB on the MSI (325 frames
#   mapped), 2.40 GiB on the Radeon (424) and 4.13 GiB on HIS run 3 (589): up to 0.0087 GiB per
#   mapped frame, rounded up to 0.009. START_MARGIN (1.5) goes on top of that.
# - the solve's own Python, which a start grows while it runs (peak_rss_self above the 0.4 GiB
#   base, shared over the starts at once; re-measured 2026-12-05 on all three sets): MSI 1.36 GiB
#   (1 at once; 0.81 a start with 4), Radeon 1.64 (8 starts one at a time; 0.59 with 4), HIS run 3
#   0.98 (4 at once). START_PYTHON_GIB is the largest x 1.5, rounded up to 0.5 GiB. The earlier 4.4
#   came from the pruned MSI run (pair list, parked), where every start joined two models (4 at
#   once: 17.7 GiB). The joint bundle adjustment itself runs in its own process (held_ba.py, its
#   peak counted with the start's COLMAP part); the 4.4 is the join's work in the solve itself.
#   No exhaustive run on these sets joins models inside a start. Python keeps memory it has used,
#   so on a set where starts do join, that share can sit beside the start's later COLMAP programs:
#   4.4 + 2.82 = 7.2 GiB against 6.9 set aside for an MSI start. Each run's starts are checked
#   against their budget (start_memory below) and warned about over 80 %.
# START_HEADROOM_GIB is kept free once, whatever the count (the repair after the batch, page
# cache, other programs growing). Free RAM is read live when each batch starts (MemAvailable), so
# other programs (Blender, ComfyUI) count. Each finished start's COLMAP peak is appended to the RAM
# record (ram_peaks.jsonl in the user cache). The highest per-frame rate among the newest
# LEARN_LAST records raises the rate, never below the built-in one. Records from before
# 2026-12-05 (stage "solve_start") counted the solve's RSS too (colmap/tool.py) and are ignored:
# they set 19.2 GiB per start for the MSI, against 2.8 measured, and capped e's 3 and 4 starts.
START_COLMAP_GIB_PER_FRAME = 0.009
START_PYTHON_GIB = 2.5
START_MARGIN = 1.5
START_HEADROOM_GIB = 4.0
START_RAM_STAGE = "solve_start2"
START_WARN_SHARE = 0.8  # a start using more than this share of its budget is warned about
LEARN_LAST = 20


def learned_start_rate() -> float:
    """The highest measured COLMAP peak per mapped frame among the newest LEARN_LAST start records
    here (0 when none)."""
    import json

    from turntable2mesh.core.memguard import cache_root

    f = cache_root() / "ram_peaks.jsonl"
    if not f.exists():
        return 0.0
    rates = []
    for ln in f.read_text().splitlines():
        try:
            r = json.loads(ln)
            if r.get("stage") == START_RAM_STAGE and r.get("size"):
                rates.append(float(r["peak_gib"]) / float(r["size"]))
        except (ValueError, TypeError, ZeroDivisionError):
            continue
    return max(rates[-LEARN_LAST:], default=0.0)


def record_start_peak(frames: int, peak_gib: float, project: str) -> None:
    """Append a finished start's measured COLMAP peak to the machine's RAM record."""
    import json
    from datetime import datetime

    from turntable2mesh.core.memguard import cache_root

    rec = {"stage": START_RAM_STAGE, "variant": "", "size": frames, "unit": "frames",
           "peak_gib": round(peak_gib, 2), "project": project,
           "finished": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    try:
        cache_root().mkdir(parents=True, exist_ok=True)
        with open(cache_root() / "ram_peaks.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


@dataclass(frozen=True)
class StartPlan:
    parallel: int
    per_start_gib: float
    free_gib: float
    wanted: int
    rate: float

    def describe(self) -> str:
        why = "as set" if self.parallel == self.wanted else "capped by free RAM"
        return (f"multi-start: {self.parallel} start(s) at once ({why}; {self.wanted} "
                f"wanted), predicted {self.per_start_gib:.1f} GiB each (margin included) + "
                f"{START_HEADROOM_GIB:.0f} GiB headroom, {self.free_gib:.1f} GiB free")  # fmt: skip


def start_peak_gib(frames: int, rate: float | None = None) -> float:
    """RAM to set aside for one start: its COLMAP peak with the margin, plus its Python share."""
    rate = max(START_COLMAP_GIB_PER_FRAME, rate or 0.0)
    return START_MARGIN * rate * frames + START_PYTHON_GIB


def plan_starts(frames: int, free_gib: float, wanted: int, rate: float | None = None) -> StartPlan:
    """How many starts may run at once: at most `wanted`, and only as many as fit in free RAM
    less the headroom. Raises SolveMemoryShort when not even one fits."""
    rate = max(START_COLMAP_GIB_PER_FRAME, learned_start_rate() if rate is None else rate)
    per = start_peak_gib(frames, rate)
    fit = int(max(0.0, free_gib - START_HEADROOM_GIB) // per)
    if fit < 1:
        raise SolveMemoryShort(
            f"solve: one mapper start needs {per + START_HEADROOM_GIB:.1f} GiB free for {frames} "
            f"frames (with its margin and the headroom), {free_gib:.1f} GiB free; close other "
            "programs or wait"
        )
    return StartPlan(min(wanted, fit), round(per, 2), round(free_gib, 1), wanted, rate)


# --- each start's measured use against its budget ----------------------------------------------
# Every multi-start run records, per start: its COLMAP peak (each program's own, the held
# bundle adjustment's process included), the solve's Python share (the solve's peak RSS during
# the batch above its RSS when the batch began, over the starts at once: threads of one process
# can't be told apart), and whether a join happened inside it, next to the budget the plan set
# aside. A start over START_WARN_SHARE of its budget is warned about; the budget doesn't change.


def start_memory(colmap_gib: float, python_gib: float, budget_gib: float, join: str) -> dict:
    """One start's measured use next to its budget (`join`: what joined inside the start)."""
    used = colmap_gib + python_gib
    return {"colmap_gib": round(colmap_gib, 2), "python_gib": round(python_gib, 2),
            "used_gib": round(used, 2), "budget_gib": round(budget_gib, 2),
            "python_budget_gib": START_PYTHON_GIB,
            "colmap_budget_gib": round(max(0.0, budget_gib - START_PYTHON_GIB), 2),
            "share": round(used / budget_gib, 3) if budget_gib > 0 else None,
            "join": join,
            "warn": budget_gib > 0 and used > START_WARN_SHARE * budget_gib}  # fmt: skip


def start_memory_warning(project: str, frames: int, seed: int, m: dict, at_once: int) -> str:
    """The warning for a start over START_WARN_SHARE of its budget: the set, the frame count and
    whether a join happened inside the start."""
    joined = "no join" if m["join"] == "none" else f"a join happened ({m['join']})"
    return (f"memory: start s{seed:02d} of {project} ({frames} frames) used {m['used_gib']:.1f} "
            f"GiB of its {m['budget_gib']:.1f} GiB budget ({m['share']:.0%}, over "
            f"{START_WARN_SHARE:.0%}): COLMAP {m['colmap_gib']:.1f} of "
            f"{m['colmap_budget_gib']:.1f}, "
            f"Python {m['python_gib']:.1f} of {m['python_budget_gib']:.1f} (shared over {at_once} "
            f"at once); {joined}")  # fmt: skip
