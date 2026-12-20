"""A lasso is exact on the frame where it is drawn (owner, 2026-11-22: a remove lasso along the
PCB's bottom edge left the turntable green inside it; SAM 2 weighed it as a hint, and the
clean-up's dilation grew the object back into the thin strip). On that frame a remove lasso
removes everything inside it and a keep lasso keeps everything inside it except real backdrop;
the other frames still follow SAM 2 (here: faked, ground truth whatever the prompt)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from test_mask import setup  # noqa: F401 (fixture)

from turntable2mesh.core import prompts as P
from turntable2mesh.qa import cleanup
from turntable2mesh.stages import mask


def _final(proj, k: int) -> np.ndarray:
    return np.asarray(Image.open(mask.ring_dir(proj, "A_mid") / "final" / f"IMG_{k:04d}.png")) > 127


def _fg(proj, k: int) -> np.ndarray:
    from turntable2mesh.stages import backdrop

    return np.asarray(Image.open(backdrop.fg_dir(proj) / f"IMG_{k:04d}.png")) > 127


def _anchors(proj) -> None:
    a = [P.FramePrompt(frame=f, pos=[(0.5, 0.4)]) for f in (0, 6)]
    P.save(proj, P.RingPrompts(ring="A_mid", anchors=a))


def _rect(x0, y0, x1, y1, w, h):
    """A rectangle in fractions of a (w, h) frame (the prompts file's units)."""
    return [(x0 / w, y0 / h), (x1 / w, y0 / h), (x1 / w, y1 / h), (x0 / w, y1 / h)]


def test_exact_lassos_rules():
    final = np.zeros((40, 40), bool)
    final[5:35, 5:35] = True
    fg = np.ones((40, 40), np.float32)
    fg[:, 30:] = 0  # real backdrop on the right
    cut = [[(10, 10), (20, 10), (20, 12), (10, 12)]]
    out, _ = cleanup.exact_lassos(final, fg, [([], cut)])
    assert not out[10:12, 10:20].any() and out[13, 15]
    keep = [[(0, 0), (40, 0), (40, 4), (0, 4)]]
    out, k = cleanup.exact_lassos(final, fg, [(keep, [])])
    assert out[0:4, 0:30].all() and not out[0:4, 31:].any(), "real backdrop stays out"
    assert k[0:4, 0:30].all()
    # a later prompt wins: an anchor's remove, then a correction's keep over it
    out, _ = cleanup.exact_lassos(final, fg, [([], cut), (cut, [])])
    assert out[10:12, 10:20].all()


@pytest.fixture
def masked(setup):  # noqa: F811
    proj, calls = setup
    _anchors(proj)
    (res,) = mask.run(proj, gpu=1)
    assert res.status == "done" and res.summary["exact_lassos"] == []
    return proj, calls, {k: _final(proj, k) for k in (0, 1, 5, 6, 7)}


def test_remove_lasso_over_kept_pixels_leaves_none_kept_on_its_frame(masked):
    proj, calls, before = masked
    f0 = before[0]
    h, w = f0.shape
    ys, xs = np.nonzero(f0)
    y = int(np.median(ys))
    x0, x1 = int(xs.min()) - 2, int(xs.max()) + 3
    strip = _rect(x0, y, x1, y + 3, w, h)  # a 3 px strip across the whole object
    inside = cleanup.poly_fill((h, w), [P.to_px(strip, (w, h))])
    assert (f0 & inside).sum() > 20, "SAM 2 (faked) keeps those pixels"
    rp = P.load(proj, "A_mid")
    rp.anchors[0].cut = [strip]
    P.save(proj, rp)
    (res,) = mask.run(proj, gpu=1)
    assert res.status == "done"
    after = _final(proj, 0)
    assert not (after & inside).any(), "nothing kept inside the remove lasso"
    assert (after & ~inside).sum() == (f0 & ~inside).sum(), "outside it: as before"
    for k in (1, 5, 6, 7):  # the other frames follow SAM 2
        assert (_final(proj, k) == before[k]).all()
    (row,) = res.summary["exact_lassos"]
    assert row["frame"] == 0 and row["removed_px"] == int((f0 & inside).sum())


def test_keep_lasso_keeps_all_but_real_backdrop_on_its_frame(masked):
    proj, calls, before = masked
    f6 = before[6]
    fg6 = _fg(proj, 6)
    h, w = f6.shape
    ys, xs = np.nonzero(fg6 & ~f6)  # the turntable: foreground for the backdrop model
    y = int(np.median(ys))
    rect = _rect(0, y - 2, w, y + 2, w, h)  # across the frame: turntable and real backdrop
    inside = cleanup.poly_fill((h, w), [P.to_px(rect, (w, h))])
    assert (inside & fg6 & ~f6).any() and (inside & ~fg6).any()
    rp = P.load(proj, "A_mid")
    rp.anchors[1].lasso = [rect]
    P.save(proj, rp)
    (res,) = mask.run(proj, gpu=1)
    after = _final(proj, 6)
    assert after[inside & fg6].all(), "everything the backdrop model keeps inside is kept"
    assert not after[inside & ~fg6].any(), "real backdrop stays out"
    for k in (0, 1, 5, 7):
        assert (_final(proj, k) == before[k]).all()


def test_rings_without_lassos_never_enter_the_rule(setup, monkeypatch):  # noqa: F811
    """The v7 bump's evidence: without a lasso or cut the rule never runs, so the masks and
    qa.csv are byte for byte what version 6 wrote."""
    from turntable2mesh.core import effects

    proj, calls = setup
    _anchors(proj)

    def boom(*a, **k):
        raise AssertionError("exact_lassos ran on a ring without lassos")

    monkeypatch.setattr(cleanup, "exact_lassos", boom)
    (res,) = mask.run(proj, gpu=1)
    assert res.status == "done" and res.summary["exact_lassos"] == []
    head = (mask.report_dir(proj, "A_mid") / "qa.csv").read_text().splitlines()[0]
    assert "lasso" not in head
    assert not effects._has_lassos(proj)
    rp = P.load(proj, "A_mid")
    rp.anchors[0].cut = [[(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]]
    P.save(proj, rp)
    assert effects._has_lassos(proj)
    assert effects.declared("mask", None, 7).when == "has_lassos"


def test_live_preview_applies_the_lasso_exactly(tmp_path):
    """The live overlay on an anchor frame: SAM 2 keeps a disc, a remove lasso across it leaves
    nothing kept inside (red), a keep lasso keeps what the backdrop model keeps (green)."""
    from turntable2mesh.app import anchor_live as AL

    w, h = 120, 80
    img, fgp = tmp_path / "ml.png", tmp_path / "fg.png"
    Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(img)
    fg = np.ones((h, w), np.uint8) * 255
    fg[:, 100:] = 0
    Image.fromarray(fg).save(fgp)

    class Server:
        def request(self, req):
            m = np.zeros((h, w), np.uint8)
            m[20:60, 30:90] = 255  # SAM 2's object, whatever the lasso
            Image.fromarray(m).save(req["out"])
            return {"ok": True}

    got = {}
    live = AL.LivePreview(lambda ring, frame, final, s, err: got.update(final=final, err=err))
    cut = [[30, 38], [90, 38], [90, 41], [30, 41]]
    keep = [[0, 0], [120, 0], [120, 5], [0, 5]]
    live._run(Server(), {"ring": "A_mid", "frame": 0, "image": str(img), "fg": str(fgp),
                         "prompt": {"pos": [[60, 30]], "neg": [], "lasso": [keep],
                                    "cut": [cut]}})  # fmt: skip
    final = got["final"] > 0.5
    assert not got["err"]
    assert not final[38:41, 30:90].any(), "nothing kept inside the remove lasso"
    assert final[25, 60] and final[0:5, 0:100].all() and not final[0:5, 100:].any()
