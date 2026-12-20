"""Stage 9: Undo last save on the Fix page. The button undoes the shown ring's newest save through
the CLI (`prompt --undo`, hash-checked); saving, undoing and saving the same fix again leaves the
mask files byte-identical to saving once. Synthetic project (test_mask), offscreen."""

from __future__ import annotations

import os

import pytest
from test_edit_canvas import (
    _draw_cut,
    page,  # noqa: F401 (fixture)
)
from test_fix_page import SRC, _tree_hash
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app import undo as U

pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _cli_path(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)


def _files(root, *parts: str) -> dict[str, str]:
    import hashlib

    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for part in parts for f in sorted((root / part).rglob("*")) if f.is_file()}  # fmt: skip


def _diff(a: dict, b: dict) -> list[str]:
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def _stamps_out(text: str) -> str:
    """A cut's id carries the time it was made (`A_mid_f005_20261211T023050`), and its record a
    `created` time: the only bytes two saves of the same cut can't share."""
    import re

    text = re.sub(r"\d{8}T\d{6}", "<time>", text)
    return re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", "<time>", text)


def _save_cut(qtbot, proj, fp, frac=0.4):
    from PySide6.QtCore import Qt

    _draw_cut(qtbot, proj, fp, frac=frac)
    qtbot.keyClick(fp.canvas, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: fp.session.preview is not None and not fp.worker.busy, timeout=60000)
    with qtbot.waitSignal(fp.saved, timeout=60000):
        qtbot.keyClick(fp.canvas, Qt.Key.Key_Y)
    qtbot.waitUntil(lambda: not fp.worker.busy, timeout=60000)


def _undo(qtbot, fp, answer=True):
    asked = []
    fp.confirm_undo = lambda text: asked.append(text) or answer
    why = fp.undo_last_save()
    if why is None:
        qtbot.waitUntil(lambda: not fp.worker.busy, timeout=60000)
    return why, asked


def test_describe_and_refusal_words():
    rec = {"action": "frame_cut", "frame": 5, "time": "2026-12-11T02:14:09", "ring": "A_mid"}
    assert U.describe(rec) == "the frame cut on frame 5, saved at 02:14"
    assert U.describe({"action": "save", "frame": None}) == "the lasso fix"
    assert U.describe({"action": "anchors"}) == "the anchor points"
    assert "changed since" in U.refusal_words("files changed since save x: [..]")
    assert U.refusal_words("undo the newer saves of A first: [..]").startswith("Undo newer")
    assert U.refusal_words("odd") == "Not undone. See log."


def test_button_off_with_nothing_saved_and_while_editing(qtbot, page):  # noqa: F811
    proj, win, fp = page
    assert fp.undo_btn.text() == "Undo save"
    assert not fp.undo_btn.isEnabled() and "Nothing saved" in fp.undo_btn.toolTip()
    assert fp.undo_last_save() == "nothing to undo"
    _save_cut(qtbot, proj, fp)
    assert fp.undo_btn.isEnabled() and "frame cut on frame 5" in fp.undo_btn.toolTip()
    assert "Undo save" in fp.edit_status.text()
    _draw_cut(qtbot, proj, fp, frac=0.3)  # an unsaved edit holds the ring
    assert not fp.undo_btn.isEnabled() and "Save or discard" in fp.undo_btn.toolTip()
    fp.drop_edit()
    assert fp.undo_btn.isEnabled()


def test_save_undo_save_is_byte_identical_to_saving_once(qtbot, page):  # noqa: F811
    """Pass mark 6."""
    from turntable2mesh.picker import saves

    proj, win, fp = page
    before = _tree_hash(proj.root, "prompts", "20_masks")
    _save_cut(qtbot, proj, fp)
    once = _tree_hash(proj.root, "prompts", "20_masks")
    files_once = _files(proj.root, "prompts", "20_masks")
    texts_once = {k: (proj.root / k).read_text() for k in files_once if k.endswith(".json")}
    assert once != before
    why, asked = _undo(qtbot, fp)
    assert why is None and len(asked) == 1 and "the frame cut on frame 5" in asked[0]
    assert fp.edit_status.text().startswith("Undone: the frame cut on frame 5")
    assert _tree_hash(proj.root, "prompts", "20_masks") == before
    assert [s.get("undone") is not None for s in saves.list_saves(proj)] == [True]
    assert not fp.undo_btn.isEnabled()  # the only save is undone
    assert "A_mid/5" in win.masks_screen.changed  # the Masks screen reloads the ring
    _save_cut(qtbot, proj, fp)
    diff = _diff(_files(proj.root, "prompts", "20_masks"), files_once)
    # every mask image and prompt file byte-identical; the cut records differ only in the time
    assert [k for k in diff if not k.endswith(".json")] == []
    for k in diff:
        assert _stamps_out((proj.root / k).read_text()) == _stamps_out(texts_once[k]), k
    assert _tree_hash(proj.root, "20_masks") != before  # (the cut is really in the masks)


def test_no_answer_changes_nothing(qtbot, page):  # noqa: F811
    proj, win, fp = page
    _save_cut(qtbot, proj, fp)
    once = _tree_hash(proj.root, "prompts", "20_masks")
    why, asked = _undo(qtbot, fp, answer=False)
    assert why == "not now" and asked
    assert _tree_hash(proj.root, "prompts", "20_masks") == once and fp.undo_btn.isEnabled()


def test_refused_when_the_masks_changed_after_the_save(qtbot, page):  # noqa: F811
    from turntable2mesh.stages import mask

    proj, win, fp = page
    _save_cut(qtbot, proj, fp)
    f = mask.ring_dir(proj, "A_mid") / "final" / "IMG_0005.png"
    f.write_bytes(f.read_bytes() + b"\0")  # something else wrote the mask afterwards
    changed = _tree_hash(proj.root, "prompts", "20_masks")
    why, _ = _undo(qtbot, fp)
    assert why is None
    text = fp.edit_status.text()
    assert "Can't undo: changed since" in text
    assert _tree_hash(proj.root, "prompts", "20_masks") == changed  # nothing restored
