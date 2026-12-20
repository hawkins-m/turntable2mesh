"""The round-base rule (stages/base_fit.py, mask stage v6): detection tests on synthetic point
clouds, the foot addition, the mask stage's use of the record (no SAM 2 re-run, skipped sets
unchanged byte for byte, the large-addition list), and the flags entry for the Masks screen."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.app.masks import plain_reason
from turntable2mesh.core import effects
from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import atomic_write_json, sha256_file
from turntable2mesh.stages import base_fit, flags, mask
from turntable2mesh.stages.group import load_grouping

UP = np.array([0.0, 0.0, 1.0])
RNG = np.random.default_rng(3)


def _figure(base_pts: np.ndarray, n: int = 4000) -> np.ndarray:
    """A figure standing on `base_pts` (z 0..0.1): a narrower body up to height 1."""
    t = RNG.uniform(0, 2 * np.pi, n)
    z = RNG.uniform(0.12, 1.0, n)
    r = 0.3 * RNG.uniform(0.2, 1.0, n)
    return np.vstack([base_pts, np.column_stack([r * np.cos(t), r * np.sin(t), z])])


def _disc(n: int = 3000, radius: float = 1.0) -> np.ndarray:
    t = RNG.uniform(0, 2 * np.pi, n)
    z = RNG.uniform(0, 0.1, n)
    r = radius * (1 - 0.02 * z / 0.1) + RNG.normal(0, 0.002, n)  # slightly tapered side
    return np.column_stack([r * np.cos(t), r * np.sin(t), z])


def test_a_round_base_is_detected():
    d = base_fit.detect(_figure(_disc()), UP)
    assert d["ok"], d
    assert d["resid_rel_radius"] < 0.01 and d["sectors"] == 12
    assert abs(d["circle"]["radius"] - 1.0) < 0.03


def test_a_square_base_an_arc_and_two_feet_are_skipped():
    s = RNG.uniform(-1, 1, 3000)
    side = RNG.integers(0, 4, 3000)
    xy = np.where(side[:, None] < 2, np.column_stack([s, np.where(side == 0, -1.0, 1.0)]),
                  np.column_stack([np.where(side == 2, -1.0, 1.0), s]))  # fmt: skip
    square = np.column_stack([xy, RNG.uniform(0, 0.1, 3000)])
    d = base_fit.detect(_figure(square), UP)
    assert not d["ok"] and "not a circle" in d["note"]
    disc = _disc()
    arc = disc[np.arctan2(disc[:, 1], disc[:, 0]) > 0]  # half the base seen
    d = base_fit.detect(_figure(arc), UP)
    assert not d["ok"] and "sectors" in d["note"]
    feet = np.vstack([_disc(400, 0.15) + [0.5, 0, 0], _disc(400, 0.15) - [0.5, 0, 0]])
    assert not base_fit.detect(_figure(feet), UP)["ok"]


def test_the_foot_adds_only_kept_pixels_that_touch_the_mask():
    final = np.zeros((100, 100), bool)
    final[20:70, 30:70] = True
    fg = final.copy()
    fg[70:80, 30:70] = True  # the foot, kept by the backdrop model
    fg[90:95, 10:20] = True  # a separate kept blob inside the polygon
    fg[70:80, 75:90] = True  # kept, touching nothing... and outside the polygon
    poly = [[0, 65], [72, 65], [72, 99], [0, 99]]
    add = base_fit.add_foot(final, fg, poly)
    assert add[70:80, 30:70].all() and add.sum() == 400
    assert not base_fit.add_foot(final, fg, None).any()


def _record(proj, feet: dict, status: str = "detected") -> dict:
    g = load_grouping(proj)
    rec = {"format": 1, "basis": mask.base_basis(proj, g.rings), "status": status,
           "note": "test", "feet": feet if status == "detected" else {}}  # fmt: skip
    atomic_write_json(base_fit.record_path(proj), rec)
    return rec


@pytest.fixture
def masked(mask_setup):  # noqa: F811
    proj, calls = mask_setup
    P.save(
        proj,
        P.RingPrompts(
            ring="A_mid",
            anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.4)]),
                     P.FramePrompt(frame=6, pos=[(0.5, 0.4)])],
        ),
    )  # fmt: skip
    mask.run(proj, gpu=1)
    return proj, calls


def _finals(proj) -> list[np.ndarray]:
    g = load_grouping(proj)
    d = mask.ring_dir(proj, "A_mid") / "final"
    return [np.asarray(Image.open(d / f"{s}.png")) > 127 for s in g.rings[0].frames]


def _hashes(proj) -> dict[str, str]:
    files = sorted((proj.masks_dir / "colmap").glob("*.png"))
    files += [mask.report_dir(proj, "A_mid") / "qa.csv"]
    files += sorted((mask.ring_dir(proj, "A_mid") / "final").glob("*.png"))
    return {f.name: sha256_file(f) for f in files}


def test_mask_stage_adds_the_foot_without_sam_and_lists_large_frames(masked):
    proj, calls = masked
    before = _finals(proj)
    whole = [[0, 0], [479, 0], [479, 319], [0, 319]]
    _record(proj, {"IMG_0003": whole})  # frame 3: SAM 2 dropped its top; the backdrop kept it
    (res,) = mask.run(proj, gpu=1, sam=False, params=mask.params_for(proj, base_fit_large_px=50))
    assert res.status == "done" and calls == ["sam2_rings"]  # no SAM 2 re-run
    after = _finals(proj)
    gained = [int((a & ~b).sum()) for a, b in zip(after, before, strict=True)]
    assert gained[3] > 50 and sum(gained) == gained[3]
    bf = res.summary["base_fit"]
    assert bf["applied"] and bf["frames_changed"] == 1 and bf["added_px_max"] == gained[3]
    assert [x["frame"] for x in bf["large"]] == [3] and len(bf["large"][0]["bbox"]) == 4
    qa = (mask.report_dir(proj, "A_mid") / "qa.csv").read_text().splitlines()
    assert "base_px" in qa[0]
    # the flags stage lists it for the Masks screen
    big = flags.base_large(proj)
    assert big["IMG_0003"]["added_px"] == gained[3]
    rows = [{"pose_unreliable": False, "ring": "A_mid", "frame": 3, "stem": "IMG_0003",
             "flag": False, "clusters": []}]  # fmt: skip
    (e,) = flags.frame_entries(rows, {}, {}, {}, big)
    assert e["base"]["added_px"] == gained[3] and not e["flag_masks"]
    assert flags.classes(e) == "+base" and "round base added" in flags._reason(e)
    assert plain_reason(e)[-1][1] == "base"
    assert effects._round_base_detected(proj)


def test_a_skipped_record_or_off_changes_nothing(masked):
    proj, calls = masked
    old = _hashes(proj)
    _record(proj, {}, status="skipped")
    (res,) = mask.run(proj, gpu=1, sam=False)
    assert res.status == "cached" and _hashes(proj) == old  # a skipped set keeps its key
    rerun = mask.params_for(proj, base_fit_large_px=1999)  # post-processing re-runs, not SAM 2
    (res,) = mask.run(proj, gpu=1, sam=False, params=rerun)
    assert res.status == "done" and _hashes(proj) == old  # masks and qa.csv byte for byte
    assert res.summary["base_fit"] == {"status": "skipped", "note": "test", "applied": False}
    assert not effects._round_base_detected(proj)
    _record(proj, {"IMG_0003": [[0, 0], [479, 0], [479, 319], [0, 319]]})
    off = mask.params_for(proj, base_fit="off")
    (res,) = mask.run(proj, gpu=1, sam=False, params=off)
    assert _hashes(proj) == old and res.summary["base_fit"]["status"] == "off"
    assert calls == ["sam2_rings"]


def test_sam_key_ignores_the_round_base(masked):
    proj, _ = masked
    g = load_grouping(proj)
    r = g.rings[0]
    rp = P.load(proj, r.id)
    a = mask.cache_spec(proj, r, mask.params_for(proj), rp)
    b = mask.cache_spec(proj, r, mask.params_for(proj, base_fit="off", base_fit_large_px=9), rp,
                        base="abc")  # fmt: skip
    assert a.key != b.key and mask.sam_spec(a).key == mask.sam_spec(b).key
    assert mask.sam_spec(a).version == 5  # SAM 2's part keeps its version


def test_record_kept_across_resolves_refit_on_new_prompts(masked, monkeypatch):
    proj, _ = masked
    _record(proj, {}, status="skipped")
    fits = []
    monkeypatch.setattr(base_fit, "fit", lambda *a, **k: fits.append(1) or {"status": "x"})
    g = load_grouping(proj)
    fi = mask.frame_index(proj)
    assert mask.base_record(proj, g.rings, fi)["status"] == "skipped" and fits == []
    rp = P.load(proj, "A_mid")
    rp.anchors[0].pos.append((0.45, 0.45))
    P.save(proj, rp)
    assert mask.base_record(proj, g.rings, fi)["status"] == "x" and fits == [1]
    assert not mask.base_fit_pending(proj)  # no solved model: nothing to fit on


def test_record_is_json(masked):
    proj, _ = masked
    _record(proj, {"IMG_0000": [[1, 2], [3, 4], [5, 6]]})
    assert json.loads(base_fit.record_path(proj).read_text())["status"] == "detected"
