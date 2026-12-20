"""The owner's wording rule for on-screen text (2026-12-11), as a check the tests run:

  a quick statement of what is wrong and how to fix it. Buttons one or two words. Labels and
  status six words at most, no sentences in panels. An inline problem is ten words at most:
  what is wrong, then the fix. Long explanations only in a popup, a tooltip or the log, one
  click away. Time reads "min".

Tooltips, popups and the log are one click away and aren't checked. A stat line ("298 frames ·
10 rings · 2 need you") is several labels: each item is checked on its own. Numbers, paths and
placeholders aren't words."""

from __future__ import annotations

import html
import re

BUTTON, LABEL, PROBLEM = 2, 6, 10  # most words
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[A-Za-z]")


def plain(text: str) -> str:
    """The text as read on screen: no tags, entities read, mnemonics and ellipses gone."""
    t = html.unescape(_TAG.sub(" ", text or "")).replace("&", "")
    return t.replace("\N{HORIZONTAL ELLIPSIS}", " ").replace("...", " ")


def words(text: str) -> int:
    """Words in `text`: tokens with a letter that aren't paths or placeholders."""
    n = 0
    for tok in plain(text).split():
        if "/" in tok or tok.startswith("{") or not _WORD.search(tok):
            continue
        n += 1
    return n


def limit(kind: str) -> int:
    return {"button": BUTTON, "problem": PROBLEM}.get(kind, LABEL)


def breaks(text: str, kind: str) -> str | None:
    """Why `text` (a "button", "label" or "problem") breaks the rule, or None."""
    t = plain(text).strip()
    if not t:
        return None
    if re.search(r"\b\d+ m\b(?! ?[A-Za-z])|\b\d+ m \d+ s\b", t):
        return "time reads min"
    most = limit(kind)
    if kind != "button" and "\N{MIDDLE DOT}" in t:  # a stat line: each item is a label
        parts = [p for p in t.split("\N{MIDDLE DOT}") if p.strip()]
        bad = [p.strip() for p in parts if words(p) > most]
        return f"item over {most} words: {bad[0]!r}" if bad else None
    lines = [ln for ln in t.splitlines() if ln.strip()]
    for ln in lines or [t]:
        if words(ln) > most:
            return f"{words(ln)} words (most {most})"
    return None


def widget_texts(root) -> list[tuple[str, str, str]]:
    """(kind, text, where) for every visible text widget under `root` (a QWidget)."""
    from PySide6.QtWidgets import QAbstractButton, QCheckBox, QGroupBox, QLabel, QRadioButton

    out = []
    for w in [root, *root.findChildren(QLabel), *root.findChildren(QAbstractButton),
              *root.findChildren(QGroupBox)]:  # fmt: skip
        if not w.isVisibleTo(root) and w is not root:
            continue
        where = f"{type(w).__name__}#{w.objectName()}" if w.objectName() else type(w).__name__
        if isinstance(w, (QCheckBox, QRadioButton)):
            out.append(("label", w.text(), where))
        elif isinstance(w, QAbstractButton):  # a panel's head is its title: a label
            out.append(("label" if w.objectName() == "panelhead" else "button", w.text(), where))
        elif isinstance(w, QGroupBox):
            out.append(("label", w.title(), where))
        elif isinstance(w, QLabel):
            kind = "problem" if w.objectName() in ("problem", "banner", "warn") else "label"
            text = getattr(w, "full", None) or w.text()  # an ElidedLabel's whole text
            out.append((kind, text, where))
    return [(k, t, wh) for k, t, wh in out if plain(t).strip()]
