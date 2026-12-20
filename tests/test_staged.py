"""Strategy auto pieces (colmap/staged.py) on a synthetic database: ring links, blocks, the seed
database copy."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from turntable2mesh.colmap import staged as S


def _db(path: Path, rings: dict[str, int], pairs: dict[tuple[str, str], int]) -> dict[str, str]:
    """Rings of n frames; `pairs` (ring a, ring b) -> inlier rows on each cross pair (a == b:
    on each pair inside the ring)."""
    con = sqlite3.connect(path)
    con.execute("create table images (image_id integer primary key, name text)")
    for t in ("keypoints", "descriptors"):
        con.execute(f"create table {t} (image_id integer, rows int)")
    con.execute("create table matches (pair_id integer primary key, rows int)")
    con.execute("create table two_view_geometries (pair_id integer primary key, rows int)")
    ring_of, ids = {}, []
    for r, n in rings.items():
        for k in range(n):
            name = f"{r}{k:02d}.jpg"
            i = len(ids) + 1
            con.execute("insert into images values (?, ?)", (i, name))
            ids.append((i, r))
            ring_of[name] = r
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            (ia, ra), (ib, rb) = ids[a], ids[b]
            rows = pairs.get(tuple(sorted((ra, rb))), 0)
            con.execute("insert into matches values (?, ?)", (ia * S.PAIR_BASE + ib, rows))
            con.execute(
                "insert into two_view_geometries values (?, ?)", (ia * S.PAIR_BASE + ib, rows)
            )
    con.commit()
    con.close()
    return ring_of


def test_links_and_blocks(tmp_path):
    rings = {"A": 4, "B": 4, "C": 4, "L": 4}
    pairs = {("A", "A"): 100, ("B", "B"): 100, ("C", "C"): 100, ("L", "L"): 100,
             ("A", "B"): 20, ("B", "C"): 1, ("C", "L"): 30}  # fmt: skip
    ring_of = _db(tmp_path / "d.db", rings, pairs)
    links = S.ring_links(tmp_path / "d.db", ring_of)
    assert S.link(links, "A", "A") == 6 * 100 and S.link(links, "B", "A") == 16 * 20
    assert round(S.norm_link(links, "A", "B"), 4) == round(320 / 600, 4)
    assert S.blocks(["A", "B", "C"], links, 0.05) == [["A", "B"], ["C"]]
    assert S.blocks(["A", "B", "C", "L"], links, 0.05) == [["C", "L"], ["A", "B"]]  # by inliers


def test_subset_database_keeps_only_the_named_images(tmp_path):
    ring_of = _db(tmp_path / "d.db", {"A": 3, "B": 2}, {("A", "A"): 5, ("A", "B"): 5})
    keep = {n for n, r in ring_of.items() if r == "A"}
    dropped = S.subset_database(tmp_path / "d.db", tmp_path / "s.db", keep)
    con = sqlite3.connect(tmp_path / "s.db")
    names = {n for (n,) in con.execute("select name from images")}
    pairs = con.execute("select count(*) from two_view_geometries").fetchone()[0]
    con.close()
    assert dropped == 2 and names == keep and pairs == 3  # the A-A pairs only
    con = sqlite3.connect(tmp_path / "d.db")  # the source is untouched
    assert con.execute("select count(*) from images").fetchone()[0] == 5
    con.close()
