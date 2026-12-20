"""Turntable fit, plausibility, cleanup and QA checks on synthetic rings."""

from __future__ import annotations

import numpy as np
from fixtures.synth import render_ring

from turntable2mesh.qa import checks, cleanup, turntable


def ring_masks(drop=None):
    r = render_ring(12, 1.8, (480, 320), drop=drop)
    fgs = [f.fg.astype(np.float32) for f in r.frames]
    objs = [f.obj.astype(np.float32) for f in r.frames]
    rgbs = [f.rgb for f in r.frames]
    return r, fgs, objs, rgbs


def test_fit_matches_synthetic_turntable_and_elevation():
    _, fgs, objs, rgbs = ring_masks()
    tt = turntable.fit(fgs, objs, rgbs)
    assert tt is not None
    disc = fgs[0] > 0.5
    region = tt.region(disc.shape)
    turn = np.mean([(fg > 0.5) & (o <= 0.5) for fg, o in zip(fgs, objs, strict=True)], 0) > 0.9
    assert (region & turn).sum() / turn.sum() > 0.9  # the static turntable is inside the region
    true_elev = np.degrees(np.arctan2(1.8, 5.0))
    ok, why = turntable.plausibility(tt, disc.shape, true_elev)
    assert ok, why
    ok, why = turntable.plausibility(tt, disc.shape, 2.0)  # an edge-on camera can't see this
    assert not ok and "elevation" in why
    big = turntable.Turntable(240, 160, 230, 150, 20)
    assert turntable.plausibility(big, disc.shape)[0] is False
    assert turntable.plausibility(None, disc.shape)[0] is False


def test_combine_erodes_only_along_the_contact_line():
    fg = np.zeros((100, 100), np.float32)
    fg[20:80, 20:80] = 1  # object + turntable
    obj = np.zeros_like(fg)
    obj[20:60, 20:80] = 1  # object sits on the turntable (rows 60-80)
    final = cleanup.combine(fg, obj, erode_px=2, reach_px=6, dilate_px=0)
    assert final[20, 50] and final[30, 20]  # top and side outline untouched
    assert not final[59, 50] and final[56, 50]  # trimmed 2 px only along the contact line


def test_specks_and_checks():
    region = np.zeros((200, 200), bool)
    region[120:200] = True
    final = np.zeros((200, 200), bool)
    final[20:100, 50:150] = True  # object
    final[150:155, 30:35] = True  # speck on the turntable
    final[10:14, 10:14] = True  # small piece outside the region: kept
    cleaned, n = cleanup.clean_specks(final, region)
    assert n == 25 and cleaned[12, 12] and not cleaned[152, 32]
    rows = checks.kept_jumps([100, 100, 100, 160, 100, 100, 60, 100], frame_px=1)
    flagged = {i: r["kind"] for i, r in enumerate(rows) if r["flag"]}
    assert flagged[3] == "jump" and flagged[6] == "dip"  # (neighbours of a jump may dip too)
    assert not rows[0]["flag"]


def test_dropped_part_found_outside_region():
    _, fgs, objs, rgbs = ring_masks(drop={3: 0.3})
    tt = turntable.fit(fgs, objs, rgbs)
    shape = fgs[0].shape
    finals = [cleanup.combine(fg, o) for fg, o in zip(fgs, objs, strict=True)]
    ref = checks.backdrop_reference(rgbs, fgs)
    sizes = [
        checks.dropped(fg, fin, tt.region(shape, grow=8), rgb, ref)[1]
        for fg, fin, rgb in zip(fgs, finals, rgbs, strict=True)
    ]
    biggest = [s[0][0] if s else 0 for s in sizes]
    assert int(np.argmax(biggest)) == 3 and biggest[3] > 300
    assert max(b for i, b in enumerate(biggest) if i != 3) < 300


def _lattice(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    lines = ((xx + yy) % 8 < 2) | ((xx - yy) % 8 < 2)
    return np.where(lines, 75, 28).astype(np.uint8)


def test_kept_turntable_inside_outline():
    """Check (d): a kept see-through gap is found; a turntable-looking part on the object's edge
    (not enclosed) and a smooth dark enclosed part (no lattice texture) are not."""
    h, w = 220, 220
    rgb = np.full((h, w, 3), 200, np.uint8)  # backdrop
    region = np.zeros((h, w), bool)
    region[110:200, 10:210] = True  # turntable region (top face, seen from above)
    rgb[region] = _lattice(h, w)[region][:, None]
    fg = region.copy()
    obj = np.zeros((h, w), bool)
    obj[30:185, 60:150] = True
    rng = np.random.default_rng(0)
    rgb[obj] = (np.array([190, 110, 70]) + rng.normal(0, 2, (obj.sum(), 3))).astype(np.uint8)
    fg |= obj
    final = obj.copy()
    rgb[130:150, 85:105] = _lattice(h, w)[130:150, 85:105, None]  # gap: turntable, kept
    rgb[125:175, 140:150] = _lattice(h, w)[125:175, 140:150, None]  # edge part like turntable
    rgb[155:175, 110:130] = 28  # smooth black part inside the outline
    reg_g = region  # no grow needed in the synthetic frame
    model = checks.appearance_model([rgb], [fg.astype(np.float32)], [final], region, reg_g)
    assert model is not None
    hits, blobs = checks.kept_turntable(final, reg_g, rgb, model)
    assert hits[140, 95] and not hits[150, 145] and not hits[165, 120]
    assert len(blobs) == 1 and blobs[0][5] >= 0.97
    px, x0, y0, x1, y1, _ = blobs[0]
    assert 300 <= px <= 400 and x0 >= 84 and x1 <= 106 and y0 >= 129 and y1 <= 151
    # nothing to compare against without removed turntable pixels
    assert checks.appearance_model([rgb], [fg.astype(np.float32)], [fg], region, reg_g) is None
