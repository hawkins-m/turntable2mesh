"""Per-frame cut (R1 follow-ups): apply without SAM 2, undo, re-apply after a re-mask, over-reach
flag; and refused correction previews writing their change maps."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from PIL import Image
from test_correction import FakeRemask, _cut_on, _setup  # noqa: F401
from test_correction import project as correction_project  # noqa: F401 (fixture)
from test_mask import setup as mask_setup  # noqa: F401 (fixture)

from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.picker import correction as C
from turntable2mesh.picker import frame_cut as FCut
from turntable2mesh.picker import saves
from turntable2mesh.stages import ingest, mask

FULL = (1920, 1280)  # full-resolution size given to the synthetic frames (4 x the ML size)


def _ready(proj):
    """The synthetic ring with a full-resolution size, prompted and masked once."""
    ff = ingest.load_frames(proj)
    for f in ff.frames:
        f.decoded_size = FULL
    proj.frames_json.write_text(ff.model_dump_json())
    P.save(
        proj,
        P.RingPrompts(
            ring="A_mid",
            anchors=[
                P.FramePrompt(frame=0, pos=[(0.5, 0.4)]),
                P.FramePrompt(frame=6, pos=[(0.5, 0.4)]),
            ],
        ),
    )
    mask.run(proj, gpu=1)


def _final(proj, k: int) -> np.ndarray:
    return np.asarray(Image.open(mask.ring_dir(proj, "A_mid") / "final" / f"IMG_{k:04d}.png")) > 127


def _cut_poly(proj, k: int, frac: float = 0.5) -> list:
    """A box over the left `frac` of frame k's kept area, in full-resolution pixels."""
    m = _final(proj, k)
    ys, xs = np.nonzero(m)
    x0, x1 = xs.min(), xs.min() + (xs.max() - xs.min()) * frac
    y0, y1 = ys.min(), ys.max()
    s = FULL[0] / m.shape[1]
    return [[(x0 * s, y0 * s), (x1 * s, y0 * s), (x1 * s, y1 * s), (x0 * s, y1 * s)]]


def test_cut_applies_to_one_frame_without_sam2_and_undoes(mask_setup):  # noqa: F811
    proj, calls = mask_setup
    _ready(proj)
    n_sam = len(calls)
    before = [_final(proj, k) for k in range(12)]
    bytes5 = (mask.ring_dir(proj, "A_mid") / "final" / "IMG_0005.png").read_bytes()
    polys = _cut_poly(proj, 5)
    pv = FCut.stage_cut(proj, "A_mid", 5, polys)
    assert not pv.refused and pv.removed_px > 100
    assert [r["frame"] for r in pv.rows if r["changed_px"]] == [5]
    assert pv.sheet.exists() and len(calls) == n_sam  # no SAM 2 for a cut
    assert np.array_equal(_final(proj, 5), before[5])  # preview: nothing written yet
    res = FCut.commit_cut(proj, pv)
    after5 = _final(proj, 5)
    assert int((before[5] & ~after5).sum()) == pv.removed_px and not (after5 & ~before[5]).any()
    assert all(np.array_equal(_final(proj, k), before[k]) for k in range(12) if k != 5)
    rc = FC.load(proj, "A_mid")
    assert len(rc.cuts) == 1 and rc.cuts[0].full_size == FULL
    assert rc.cuts[0].polygons[0][1][0] > before[5].shape[1]  # stored in full-res pixels
    rows = list(csv.DictReader(open(mask.report_dir(proj, "A_mid") / "frame_cuts.csv")))
    assert [(r["frame"], r["status"]) for r in rows] == [("5", "applied")]
    assert res.save_id in [s["save_id"] for s in saves.list_saves(proj)]
    # undo: the frame and the cuts file come back exactly
    C.undo_save(proj)
    assert (mask.ring_dir(proj, "A_mid") / "final" / "IMG_0005.png").read_bytes() == bytes5
    assert FC.load(proj, "A_mid") is None


def test_cut_is_reapplied_after_a_remask_and_logged(mask_setup):  # noqa: F811
    proj, calls = mask_setup
    _ready(proj)
    FCut.commit_cut(proj, FCut.stage_cut(proj, "A_mid", 5, _cut_poly(proj, 5)))
    cut5 = _final(proj, 5)
    n_sam = len(calls)
    rp = P.load(proj, "A_mid")  # a prompt change: SAM 2 re-runs the ring
    rp.anchors[0].pos.append((0.45, 0.45))
    P.save(proj, rp)
    (res,) = mask.run(proj, gpu=1)
    assert len(calls) == n_sam + 1 and res.summary["frame_cuts_applied"] == 1
    assert np.array_equal(_final(proj, 5), cut5)
    rows = list(csv.DictReader(open(mask.report_dir(proj, "A_mid") / "frame_cuts.csv")))
    assert rows[0]["status"] == "applied" and int(rows[0]["removed_px"]) > 0


def test_cut_that_would_overreach_after_a_remask_is_flagged_not_applied(mask_setup, monkeypatch):  # noqa: F811
    proj, calls = mask_setup
    _ready(proj)
    polys = _cut_poly(proj, 5, frac=0.2)
    FCut.commit_cut(proj, FCut.stage_cut(proj, "A_mid", 5, polys))
    area = FC.rasterize(polys, FULL, _final(proj, 5).shape)
    fake = mask.run_gpu_task

    def grown(task, args, gpu):  # the next SAM 2 run keeps much more under the old cut
        out = fake(task, args, gpu)
        p = mask.ring_dir(proj, "A_mid") / "object" / "IMG_0005.png"
        obj = np.asarray(Image.open(p)) > 127
        Image.fromarray(((obj | area) * 255).astype(np.uint8)).save(p)
        return out

    monkeypatch.setattr(mask, "run_gpu_task", grown)
    monkeypatch.setattr(mask, "_load_masks", _fg_everywhere(mask._load_masks))
    rp = P.load(proj, "A_mid")
    rp.anchors[0].pos.append((0.45, 0.45))
    P.save(proj, rp)
    (res,) = mask.run(proj, gpu=1)
    assert res.summary["frame_cuts_flagged"] and res.summary["frame_cuts_applied"] == 0
    assert any("not applied" in w for w in res.warnings)
    assert (_final(proj, 5) & area).sum() > 0  # left as the re-mask made it, for review
    rows = list(csv.DictReader(open(mask.report_dir(proj, "A_mid") / "frame_cuts.csv")))
    assert rows[0]["status"] == "flagged" and int(rows[0]["removed_px"]) > int(rows[0]["limit_px"])


def _fg_everywhere(load):
    """The backdrop mask keeps everything, so a grown object really grows the final mask."""

    def wrapped(project, ring, fi):
        rgbs, fgs, objs = load(project, ring, fi)
        return rgbs, [np.ones_like(f) for f in fgs], objs

    return wrapped


def test_cut_save_never_runs_sam2(mask_setup):  # noqa: F811
    proj, _calls = mask_setup
    _ready(proj)
    rp = P.load(proj, "A_mid")
    rp.anchors[0].pos.append((0.45, 0.45))
    P.save(proj, rp)  # prompts changed: SAM 2 output is stale
    with pytest.raises(RuntimeError, match="SAM 2 output isn't current"):
        mask.run(proj, gpu=1, sam=False)


def test_overreach_limit_and_rasterize_scale():
    cut = FC.FrameCut(id="x", frame=0, stem="s", polygons=[], full_size=FULL, removed_frac=0.01)
    n = 1600 * 1069
    assert FC.limit_px(cut, n) == round(0.01 * n * 1.25 + 50)
    m = FC.rasterize([[(0, 0), (960, 0), (960, 1280), (0, 1280)]], FULL, (320, 480))
    assert m[:, :238].all() and not m[:, 242:].any()  # left half, scaled from full res


def test_split_change_tells_edge_jitter_from_region():
    a = np.zeros((60, 60), bool)
    a[10:50, 10:50] = True
    b = a.copy()
    b[10:50, 50] = True  # a 1-px edge shift: jitter
    b[20:30, 0:8] = True  # a new blob away from the edge: region
    sp = C.split_change(a, b)
    assert sp["jitter_px"] == 40 and sp["region_px"] == 80 and sp["gained_px"] == 120


def test_refused_preview_writes_its_change_maps(correction_project):  # noqa: F811
    proj = correction_project
    remask = _setup(proj, auto=(10,), leak={0: 40})
    pv = C.stage_edit(proj, "R", 5, remask, new=_cut_on(proj, 5))
    assert pv.refused and "change maps in" in pv.refused[0]
    rows = list(csv.DictReader(open(pv.change_maps / "changes.csv")))
    out0 = next(r for r in rows if r["frame"] == "0")
    assert out0["in_window"] == "False" and int(out0["gained_px"]) == 80
    assert (pv.change_maps / "f000_IMG_0000.png").exists()
    C.discard_staging(proj, pv)


def test_uncut_mask_is_kept_refreshed_by_a_remask_and_removed_by_undo(mask_setup, monkeypatch):  # noqa: F811,E501
    """R1 a2c option B: a frame with an applied cut keeps its uncut proxy mask, indexed with the
    sha256 of the COLMAP mask from the same run. A re-mask refreshes it from the new SAM 2 output
    (it equals that run's COLMAP mask without the cut); undo removes it with the cut."""
    import json

    from turntable2mesh.core.hashing import sha256_file

    proj, calls = mask_setup
    _ready(proj)
    pre = (mask.colmap_mask(proj, "IMG_0005")).read_bytes()
    FCut.commit_cut(proj, FCut.stage_cut(proj, "A_mid", 5, _cut_poly(proj, 5)))
    um, idx = mask.uncut_mask(proj, "IMG_0005"), mask.uncut_index(proj, "A_mid")
    assert um.read_bytes() == pre and not mask.uncut_mask(proj, "IMG_0004").exists()
    e = json.loads(idx.read_text())
    assert list(e) == ["IMG_0005"]
    assert e["IMG_0005"]["colmap_mask_sha256"] == sha256_file(mask.colmap_mask(proj, "IMG_0005"))
    assert e["IMG_0005"]["cuts"] == [FC.load(proj, "A_mid").cuts[0].id]
    old_uncut = um.read_bytes()
    # a prompt change: SAM 2 re-runs and keeps more on frame 5
    fake = mask.run_gpu_task

    def grown(task, args, gpu):
        out = fake(task, args, gpu)
        p = mask.ring_dir(proj, "A_mid") / "object" / "IMG_0005.png"
        obj = np.asarray(Image.open(p)).copy()
        obj[obj.shape[0] // 3 : obj.shape[0] // 2, -obj.shape[1] // 4 :] = 255  # right of the cut
        Image.fromarray(obj).save(p)
        return out

    monkeypatch.setattr(mask, "run_gpu_task", grown)
    monkeypatch.setattr(mask, "_load_masks", _fg_everywhere(mask._load_masks))
    rp = P.load(proj, "A_mid")
    rp.anchors[0].pos.append((0.45, 0.45))
    P.save(proj, rp)
    (res,) = mask.run(proj, gpu=1)
    assert res.summary["frame_cuts_applied"] == 1
    new_uncut = um.read_bytes()
    assert new_uncut != old_uncut
    e = json.loads(idx.read_text())
    assert e["IMG_0005"]["colmap_mask_sha256"] == sha256_file(mask.colmap_mask(proj, "IMG_0005"))
    # the same SAM 2 output with the cut removed gives exactly the stored uncut mask
    rc = FC.load(proj, "A_mid")
    FC.cuts_path(proj, "A_mid").unlink()
    mask.run(proj, gpu=1, sam=False)
    assert mask.colmap_mask(proj, "IMG_0005").read_bytes() == new_uncut
    assert not um.exists() and not idx.exists()  # no cut, no uncut copy
    FC.save(proj, rc)
    mask.run(proj, gpu=1, sam=False)
    assert um.read_bytes() == new_uncut


def test_undo_of_a_cut_removes_its_uncut_mask(mask_setup):  # noqa: F811
    proj, _calls = mask_setup
    _ready(proj)
    FCut.commit_cut(proj, FCut.stage_cut(proj, "A_mid", 5, _cut_poly(proj, 5)))
    assert mask.uncut_mask(proj, "IMG_0005").exists()
    C.undo_save(proj)
    assert not mask.uncut_mask(proj, "IMG_0005").exists()
    assert not mask.uncut_index(proj, "A_mid").exists()


def test_uncut_copies_are_not_mask_outputs(mask_setup):  # noqa: F811
    """The solve keys on the mask stage's outputs: the uncut copies (export-only, checked by
    sha256 there) stay out, so keeping them never re-solves a project."""
    from turntable2mesh.core.stage import load_manifest

    proj, _ = mask_setup
    _ready(proj)
    before = load_manifest(proj, mask.NAME, "A_mid").output_digest
    FCut.commit_cut(proj, FCut.stage_cut(proj, "A_mid", 5, _cut_poly(proj, 5)))
    m = load_manifest(proj, mask.NAME, "A_mid")
    assert mask.uncut_mask(proj, "IMG_0005").exists()
    assert not any("colmap_uncut" in k or k.endswith("uncut.json") for k in m.outputs)
    assert m.output_digest != before  # the cut itself changed the COLMAP mask
    # the uncut copies aren't tracked: removing them leaves the ring cached, same digest
    mask.uncut_mask(proj, "IMG_0005").unlink()
    mask.uncut_index(proj, "A_mid").unlink()
    (res,) = mask.run(proj, gpu=1, sam=False)
    assert res.status == "cached" and res.output_digest == m.output_digest
