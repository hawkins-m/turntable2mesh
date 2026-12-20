"""Blind comparison sheets: the row plan, the key and the scoring (made after the
level 2 / level 3 refine grades showed a right-tile habit).

Rules every sheet follows:

- **Position and letter are both shuffled, independently:** a letter never says where its tile is
  (the refine sheets had K always left of M, so a right-tile habit read as a letter habit).
- **Every row has a "can't tell" answer** (`?`): indifference is recorded as indifference, never
  forced into a rank.
- **Every row is shown twice,** the second time with the tiles in another order and new letters,
  apart from the first; a variant that wins both times was seen, a winner that flips with the
  order was not.

The renderer (outside the repo: it reads private renders) lays tiles left to right as
`Row.order` says, labels each with `Row.letters`, and prints "rank, or ? for can't tell".
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from math import comb

LETTERS = "KMPQRSTVWX"  # no A/B (they read as a ranking), no I/O (they read as digits)


@dataclass
class Row:
    item: str  # what the row shows (a view, a crop)
    shown: int  # 0 = first showing, 1 = the repeat
    order: list[str]  # variants, left to right
    letters: list[str]  # the letter on each tile, left to right

    def letter_of(self, variant: str) -> str:
        return self.letters[self.order.index(variant)]

    def variant_of(self, letter: str) -> str:
        return self.order[self.letters.index(letter)]


def plan(items: list[str], variants: list[str], rng: random.Random | None = None) -> list[Row]:
    """Each item twice: tile order and letters drawn independently per showing; the repeat
    always in a different order (for two variants: swapped); rows shuffled so an item's two
    showings are not next to each other (when there are three items or more)."""
    rng = rng or random.SystemRandom()
    if len(variants) < 2:
        raise ValueError("a blind row needs two variants or more")
    rows = []
    for it in items:
        first = variants[:]
        rng.shuffle(first)
        second = first[:]
        while second == first:
            rng.shuffle(second)
        for k, order in enumerate((first, second)):
            rows.append(Row(it, k, order, rng.sample(LETTERS, len(variants))))
    for _ in range(200):
        rng.shuffle(rows)
        if len(items) < 3 or all(a.item != b.item for a, b in zip(rows, rows[1:], strict=False)):
            break
    return rows


def key_lines(rows: list[Row], title: str = "") -> list[str]:
    out = [title, ""] if title else []
    for i, r in enumerate(rows, 1):
        where = positions(len(r.order))
        tiles = ", ".join(f"{where[k]} {r.letters[k]} = {v}" for k, v in enumerate(r.order))
        out.append(f"row {i} ({r.item}, showing {r.shown + 1} of 2): {tiles}")
    return out


def positions(n: int) -> list[str]:
    return ["left", "right"] if n == 2 else [f"tile {k + 1}" for k in range(n)]


@dataclass
class Scores:
    rows: int
    cant_tell: int
    avg_rank: dict[str, float]  # over the rows that were ranked (1 = best)
    wins: dict[str, int]
    first_position_picks: dict[str, int]  # how often the best pick sat in each position
    letter_picks: dict[str, int]
    consistent: int  # items ranked both times with the same winner
    flipped: int  # items ranked both times with different winners
    position_p: float  # chance of a position habit this strong (two variants; else 1.0)
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """'can't tell' unless the winners hold over the repeats; else the variant ranked best."""
        if self.consistent + self.flipped == 0 or self.consistent <= self.flipped:
            return "can't tell"
        return min(self.avg_rank, key=self.avg_rank.get)


def score(rows: list[Row], answers: list[str]) -> Scores:
    """`answers[i]` for displayed row i: its letters best first (e.g. "MK"), or "?" for can't
    tell. A partial ranking ranks the letters given; the rest share the next ranks."""
    if len(answers) != len(rows):
        raise ValueError(f"{len(answers)} answers for {len(rows)} rows")
    variants = rows[0].order
    ranks: dict[str, list[float]] = {v: [] for v in variants}
    wins: Counter = Counter()
    pos: Counter = Counter()
    let: Counter = Counter()
    best: dict[tuple[str, int], str] = {}
    cant = 0
    for r, a in zip(rows, answers, strict=True):
        a = a.strip().upper().replace(" ", "")
        if a in ("?", ""):
            cant += 1
            continue
        picked = [r.variant_of(c) for c in a]
        rest = [v for v in r.order if v not in picked]
        for k, v in enumerate(picked, 1):
            ranks[v].append(float(k))
        for v in rest:  # unranked tiles share the remaining ranks
            ranks[v].append((len(picked) + 1 + len(r.order)) / 2)
        wins[picked[0]] += 1
        pos[positions(len(r.order))[r.order.index(picked[0])]] += 1
        let[a[0]] += 1
        best[(r.item, r.shown)] = picked[0]
    items = {r.item for r in rows}
    both = [(best[(i, 0)], best[(i, 1)]) for i in items if (i, 0) in best and (i, 1) in best]
    ranked = len(rows) - cant
    p = 1.0
    if len(variants) == 2 and ranked:
        k = max(pos.values())
        p = min(1.0, 2 * sum(comb(ranked, j) for j in range(k, ranked + 1)) / 2**ranked)
    s = Scores(
        rows=len(rows),
        cant_tell=cant,
        avg_rank={v: round(sum(x) / len(x), 2) if x else float("nan") for v, x in ranks.items()},
        wins=dict(wins),
        first_position_picks=dict(pos),
        letter_picks=dict(let),
        consistent=sum(a == b for a, b in both),
        flipped=sum(a != b for a, b in both),
        position_p=round(p, 4),
    )
    if p < 0.05:
        s.notes.append(f"the best pick followed the tile position (two-sided p = {p:.3f})")
    if cant:
        s.notes.append(f"{cant} of {len(rows)} rows: can't tell")
    return s
