"""The ray test behind flags v5 (qa/hull.py) on the synthetic sphere ring of test_audit, and the
flag list entries it produces (unconfirmed candidates listed as C, P information)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from test_audit import build, silhouettes, sphere_points

from turntable2mesh.qa import hull as H
from turntable2mesh.stages import flags


def _setup(cut=False, pocket=False):
    m = build(sphere_points(800))
    masks = silhouettes(m)
    f5 = masks["f05.jpg"].copy()
    ys, xs = np.nonzero(f5)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    if cut:  # a hole the mask lost: a disc inside the sphere's silhouette
        yy, xx = np.ogrid[: f5.shape[0], : f5.shape[1]]
        f5[(yy - cy) ** 2 + (xx - cx) ** 2 <= 20**2] = False
    if pocket:  # kept turntable: a block below the silhouette
        f5[ys.max() + 15 : ys.max() + 45, cx - 30 : cx + 30] = True
    masks["f05.jpg"] = f5
    hull = H.Hull(m, {n: ("R", (lambda v=v: v)) for n, v in masks.items()}, band_frac=0.01,
                  min_views=8)  # fmt: skip
    return m, masks, hull, (cx, cy), ys.max()


def _skip(k: int, w: int = 1) -> set[str]:
    return {f"f{(k + j) % 16:02d}.jpg" for j in range(-w, w + 1)}


def test_inside_shows_the_object_outside_does_not():
    _m, masks, hull, _c, _x = _setup()
    f5 = masks["f05.jpg"]
    din, dout = ndimage.distance_transform_edt(f5), ndimage.distance_transform_edt(~f5)
    inner = H.region_share(hull, "f05.jpg", din > 10, 150, _skip(5))
    outer = H.region_share(hull, "f05.jpg", (dout > 15) & (dout < 60), 150, _skip(5))
    assert inner["share"] == 1.0 and inner["undecided"] == 0
    assert outer["share"] == 0.0 and outer["undecided"] == 0
    # by default the frame's whole ring stays out of the vote: one ring, nobody votes
    assert H.region_share(hull, "f05.jpg", din > 10, 50)["undecided"] == 50


def test_a_lost_part_and_a_kept_pocket_are_told_apart():
    _m, masks, hull, (cx, cy), ymax = _setup(cut=True, pocket=True)
    f5 = masks["f05.jpg"]
    hole = np.zeros_like(f5)
    hole[cy - 12 : cy + 13, cx - 12 : cx + 13] = True
    assert not (hole & f5).any()  # the cut removed it from this frame's mask
    r = H.region_share(hull, "f05.jpg", hole, 100, _skip(5))
    assert r["share"] == 1.0  # the other frames' masks keep it: the object is there
    pocket = np.zeros_like(f5)
    pocket[ymax + 20 : ymax + 40, cx - 25 : cx + 25] = True
    assert (pocket <= f5).all()
    r = H.region_share(hull, "f05.jpg", pocket, 100, _skip(5), share=0.6)
    assert r["share"] == 0.0  # kept, but nothing is there: background kept


def _row(ring, frame, ids):
    clusters = [{"hits": len(ids), "bbox": [0, 0, 5, 5], "point_ids": ids}] if ids else []
    return {"ring": ring, "frame": frame, "stem": f"{ring}{frame}", "pose_unreliable": False,
            "clusters": clusters, "flag": bool(ids)}  # fmt: skip


def test_unconfirmed_candidates_stay_listed_as_information():
    rows = [_row("R", k, list(range(1, 9))) for k in range(3)]
    b = {"R0": {"points": 8, "run": 3, "bbox": [0, 0, 5, 5], "hull": {"share": 0.9}}}
    notes = {"R1": {"why": "hull", "B": {"points": 8, "run": 3, "bbox": [0, 0, 5, 5],
                                         "hull": {"share": 0.0}}}}  # fmt: skip
    pose = {"R2": {"misfit": 0.12}}
    out = {e["stem"]: e for e in flags.frame_entries(rows, {}, b, {}, None, notes, pose)}
    assert out["R0"]["flag_masks"] and flags.classes(out["R0"]) == "B"
    assert not out["R1"]["flag_masks"] and out["R1"]["C"]["unconfirmed"]["why"] == "hull"
    assert "not confirmed" in flags._reason(out["R1"])
    assert flags.classes(out["R2"]) == "CP" and not out["R2"]["flag_masks"]
    assert "pose disagrees" in flags._reason(out["R2"])


def test_b_region_drops_the_band_only_at_the_outline():
    final = np.zeros((200, 200), bool)
    final[40:160, 40:160] = True
    final[90:110, 90:110] = False  # a hole the mask encloses (20 x 20)
    fg = np.ones_like(final)
    # outside the outline: only beyond the 10 px band counts
    reg = flags.b_region(final, fg, [150, 60, 199, 140], band=10)
    assert reg[60:141, 170:200].all() and not reg[:, 160:170].any()
    # an enclosed hole counts whole, even when the points' box covers a corner of it
    reg = flags.b_region(final, fg, [95, 95, 99, 99], band=10)
    assert reg[90:110, 90:110].all() and not reg[final].any()
