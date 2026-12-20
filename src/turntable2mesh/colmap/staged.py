"""Pieces of the solve's `auto` strategy (DESIGN.md §4.6): ring links
and blocks from the matched database, a seed database without the rings registered later, and
registering one ring into a held model.

Links: the verified inlier matches between two rings' frames (two_view_geometries rows),
normalised by the rings' own internal matches, L_ab / sqrt(L_aa L_bb). Rings whose link reaches
the threshold are one block (0.05 sat inside the gap on both test sets: the Radeon's strongest
cross-block link 0.012 against 0.07 inside a block, the MSI's 0.023 against 0.11).
"""

from __future__ import annotations

import logging
import math
import shutil
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import model as M
from turntable2mesh.colmap import tool
from turntable2mesh.colmap.register import drop_from_database, held_unchanged, run_held_ba

log = logging.getLogger(__name__)

PAIR_BASE = 2147483647
# image_registrator thresholds to get a ring started (the turntable path's WEAK)
WEAK = ["--Mapper.abs_pose_min_num_inliers", "15", "--Mapper.abs_pose_min_inlier_ratio", "0.15"]


def ring_links(database: Path, ring_of: dict[str, str]) -> dict[tuple[str, str], int]:
    """(ring a, ring b) with a <= b -> verified inlier matches between their frames (a == b: the
    ring's own). `ring_of`: image name (<stem>.jpg) -> ring id; other images are ignored."""
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        names = dict(con.execute("SELECT image_id, name FROM images"))
        out: dict[tuple[str, str], int] = defaultdict(int)
        for pid, rows in con.execute(
            "SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"
        ):
            ra = ring_of.get(names.get(pid // PAIR_BASE, ""))
            rb = ring_of.get(names.get(pid % PAIR_BASE, ""))
            if ra and rb:
                out[tuple(sorted((ra, rb)))] += rows  # type: ignore[index]
        return dict(out)
    finally:
        con.close()


def link(links: dict[tuple[str, str], int], a: str, b: str) -> int:
    return links.get(tuple(sorted((a, b))), 0)  # type: ignore[arg-type]


def norm_link(links: dict[tuple[str, str], int], a: str, b: str) -> float:
    return link(links, a, b) / math.sqrt(max(link(links, a, a), 1) * max(link(links, b, b), 1))


def blocks(
    rings: list[str], links: dict[tuple[str, str], int], threshold: float
) -> list[list[str]]:
    """Rings joined (transitively) by a normalised link >= threshold; largest-linked first."""
    parent = {r: r for r in rings}

    def find(r: str) -> str:
        while parent[r] != r:
            r = parent[r]
        return r

    for i, a in enumerate(rings):
        for b in rings[i + 1 :]:
            if norm_link(links, a, b) >= threshold:
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = defaultdict(list)
    for r in rings:
        groups[find(r)].append(r)
    out = [sorted(g) for g in groups.values()]
    return sorted(out, key=lambda g: (-sum(link(links, a, b) for a in g for b in g if a <= b), g))


def subset_database(src: Path, dst: Path, keep: set[str]) -> int:
    """Copy `src` to `dst` without the images not in `keep`; returns how many were dropped."""
    shutil.copy2(src, dst)
    con = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
    try:
        allnames = {n for (n,) in con.execute("SELECT name FROM images")}
    finally:
        con.close()
    return drop_from_database(dst, allnames - keep)


def register_ring(
    colmap: str,
    stage: Path,
    database: Path,
    model: Path,
    image_dir: Path,
    ring_names: set[str],
    weak: bool = False,
    max_rounds: int = 6,
    threads: int = -1,
) -> dict:
    """Register `ring_names` into `model` (its frames and camera held) on a copy of `database`
    holding only the model's frames and the ring's, in `stage` (emptied first): rounds of
    image_registrator + point_triangulator + held bundle adjustment until a round adds no frame.
    `weak`: the first round registers with WEAK thresholds (to get the ring started), the rest
    with the defaults. Returns {model_dir, registered, rounds, held_check, s}."""
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    held = set(M.read_poses_bin(model))
    db = stage / "database.db"
    subset_database(database, db, held | ring_names)
    t = time.monotonic()
    current, got, rounds = model, 0, []
    for k in range(1, max_rounds + 1):
        rd = stage / f"round{k}"
        reg, tri, ba = rd / "reg", rd / "tri", rd / "ba"
        reg.mkdir(parents=True)
        tri.mkdir()
        extra = WEAK if (weak and k == 1) else []
        tool.run(colmap, C.image_registrator(db, current, reg, threads) + extra,
                 stage / f"reg_{k}.log")  # fmt: skip
        tool.run(colmap, C.point_triangulator(db, image_dir, reg, tri, threads),
                 stage / f"tri_{k}.log")  # fmt: skip
        run_held_ba(tri, ba, held, stage / f"ba_{k}.log", restore_from=model, threads=threads)
        n = len(ring_names & set(M.read_poses_bin(ba)))
        rounds.append(n)
        current = ba
        if n <= got:
            break
        got = n
    check = held_unchanged(model, current, held)
    db.unlink(missing_ok=True)  # a copy; the logs stay
    return {"model_dir": current, "registered": got, "rounds": rounds, "held_check": check,
            "s": round(time.monotonic() - t, 1)}  # fmt: skip
