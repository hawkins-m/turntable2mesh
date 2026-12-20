"""The no-image-files pre-commit hook (project rule: no photo-derived data in the repo): images
and RAWs are refused everywhere except the theme and the walkthrough's PNG screenshots in
docs/img/walkthrough/ (screenshots of the app showing the owner's own object)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _hook() -> dict:
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    return next(h for repo in cfg["repos"] for h in repo["hooks"] if h["id"] == "no-image-files")


def _refused(path: str) -> bool:
    h = _hook()
    return bool(re.search(h["files"], path)) and not re.search(h["exclude"], path)


def test_walkthrough_pngs_are_allowed() -> None:
    assert not _refused("docs/img/walkthrough/01-window.png")
    assert not _refused("theme/icon.png")


def test_everything_else_is_still_refused() -> None:
    for p in (
        "docs/img/walkthrough/frame.jpg",  # photos stay out, even in that folder
        "docs/img/walkthrough/DSC00016.ARW",
        "docs/img/walkthrough/sub/01.png",  # only directly in the folder
        "docs/img/other.png",
        "docs/img/walkthrough.png",
        "tests/fixtures/x.png",
    ):
        assert _refused(p), p
