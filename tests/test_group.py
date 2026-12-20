"""Grouping: time cuts, backdrop merging, strays, overheads, grouping.toml round trip."""

from __future__ import annotations

import numpy as np
import pytest
from fixtures.synth import render_ring

from turntable2mesh.core.exif import ExifInfo
from turntable2mesh.stages import group
from turntable2mesh.stages.ingest import Frame


def mkframes(times: list[float], exif: dict[int, dict] | None = None) -> list[Frame]:
    exif = exif or {}
    base = {"exposure_program": "Manual", "iso": 100.0, "shutter_s": 0.25, "fnumber": 11.0}
    return [
        Frame(
            stem=f"IMG_{1000 + i}",
            kind="raw",
            exif=ExifInfo(time=t, **(base | exif.get(i, {}))),
        )
        for i, t in enumerate(times)
    ]


def sig_for(height: float, k: int = 0, n: int = 12) -> np.ndarray:
    """Backdrop signature of synthetic frame k of a ring at `height` (grey, 160x107)."""
    ring = render_ring(n, height, size=group.SIG_SIZE)
    return ring.frames[k % n].rgb.mean(-1).astype(np.float32) / 255


@pytest.fixture(scope="module")
def sigs():
    return {h: [sig_for(h, k) for k in range(12)] for h in (1.0, 1.8, 2.6)}


def test_time_groups():
    times = [0, 6, 12, 18, 100, 106, 112, 400]
    groups, cut = group.time_groups(times, 4.0, 20.0)
    assert cut == 24.0
    assert groups == [[0, 1, 2, 3], [4, 5, 6], [7]]


def test_backdrop_distance_separates_heights(sigs):
    same = group.backdrop_distance(sigs[1.0][0], sigs[1.0][6])
    other = group.backdrop_distance(sigs[1.0][0], sigs[1.8][0])
    assert same < 2.5 < other


def test_propose_paused_ring_stray_overhead_dark(sigs):
    # ring A (12 frames, paused after 8), a stray frame of ring B shot before B,
    # ring B (10), an overhead single, a black frame
    s, t = [], []
    clock = 0.0

    def add(sig, gap=6.0):
        nonlocal clock
        clock += gap
        s.append(sig)
        t.append(clock)

    for k in range(8):
        add(sigs[1.0][k])
    for k in range(8, 12):
        add(sigs[1.0][k], gap=60 if k == 8 else 6)  # paused ring
    add(sigs[1.8][11], gap=90)  # stray of the next ring, own time group
    for k in range(10):
        add(sigs[1.8][k], gap=80 if k == 0 else 6)
    rng = np.random.default_rng(3)  # overhead: a view whose backdrop matches no ring
    add((0.6 + 0.3 * rng.random(sigs[1.0][0].shape)).astype(np.float32), gap=120)
    add(sigs[1.8][0] * 0.1, gap=60)  # near-black frame
    frames = mkframes(t, {0: {"exposure_program": "Aperture-priority AE"}})
    prop = group.propose(frames, s, group.GroupParams(min_ring=7))
    video = [r for r in prop.rings if r.mode == "video"]
    image = [r for r in prop.rings if r.mode == "image"]
    assert [len(r.frames) for r in video] == [12, 11]  # paused ring merged; stray attached
    assert video[0].height != video[1].height
    assert len(image) == 1 and image[0].id == "O1"
    assert list(prop.excluded) == [len(s) - 1] and "too dark" in prop.excluded[len(s) - 1]
    assert any("settings differ" in n and "Aperture" in n for n in video[0].notes)


def test_height_repeat_after_complete_ring_starts_new_side(sigs):
    s = [x for h in (1.0, 1.8, 1.0) for x in sigs[h]]  # three complete rings
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    keep = group.GroupParams(height_change_keeps_side=True)
    prop = group.propose(mkframes(t), s, keep)
    # heights across the set, by where the camera was: 15° and 21° are both above board level
    assert [r.id for r in prop.rings] == ["A_mid", "A_high", "B_mid"]
    assert [r.height for r in prop.rings] == ["mid", "high", "mid"]
    assert [r.level_rank for r in prop.rings] == [1, 2, 1]
    assert any("used for a complete turn" in n for n in prop.rings[2].notes)
    assert all(r.solve for r in prop.rings)


def test_restart_after_incomplete_ring_same_side(sigs):
    # figure A_h1/A_h2: an incomplete ring (8 of 12 frames), restarted from the same camera
    # position (with different exposure and a light drift), then a higher ring
    n = 12
    low = [coded(1.0, k, n) for k in range(n)]
    drift = np.linspace(0.85, 1.0, low[0].shape[1])[None, :]
    s = [x * 0.7 * drift for x in low[:8]] + low + [coded(1.8, k, n) for k in range(n)]
    t = [i * 6.0 for i in range(8)] + [200 + i * 6.0 for i in range(12)]
    t += [400 + i * 6.0 for i in range(12)]
    prop = group.propose(mkframes(t), s, group.GroupParams())
    assert len(prop.rings) == 3
    assert prop.rings[0].height == prop.rings[1].height  # exposure doesn't split the height
    assert prop.rings[0].height != prop.rings[2].height
    assert [r.side for r in prop.rings] == ["A", "A", "B"]  # a restart keeps it, a height doesn't
    assert prop.rings[1].id == prop.rings[0].id + "_2"
    assert [r.solve for r in prop.rings] == [False, True, True]
    assert any("restart" in n for n in prop.rings[1].notes)
    # the incomplete ring is marked a part turn; the complete ones aren't (judged by an arc fit)
    assert [r.part for r in prop.rings] == [True, False, False]
    frames = mkframes(t)
    g = group.parse_grouping(group.render_toml(prop, frames, "now"), frames)
    assert [r.turn for r in g.rings] == ["part", "full", "full"]


def test_turn_mark_parses_and_is_no_input_upstream(sigs):
    n = 12
    t = [i * 6.0 for i in range(n)]
    frames = mkframes(t)
    prop = group.propose(frames, [coded(1.0, k, n) for k in range(n)], group.GroupParams())
    text = group.render_toml(prop, frames, "now")
    assert "turn =" not in text.split("confirmed")[1]  # a full turn carries no mark
    g = group.parse_grouping(text, frames)
    marked = text.replace("[[ring]]\n", '[[ring]]\nturn = "part"\n')
    g2 = group.parse_grouping(marked, frames)
    assert g2.rings[0].turn == "part"
    assert g2.digest == g.digest  # masks, previews, cull: nothing upstream re-runs
    with pytest.raises(group.GroupError, match="turn must be"):
        group.parse_grouping(text.replace("[[ring]]\n", '[[ring]]\nturn = "half"\n'), frames)


def test_position_distance_ignores_lighting(sigs):
    a = np.median(np.stack(sigs[1.0]), 0)
    lit = a * 0.6 * np.linspace(0.8, 1.1, a.shape[1])[None, :]  # exposure + a lamp drifting
    assert group.position_distance(a, lit) < 10
    assert group.position_distance(a, np.median(np.stack(sigs[1.8]), 0)) > 33
    # the plain backdrop distance is fooled by the same lighting change
    assert group.backdrop_distance(a, lit) > group.backdrop_distance(sigs[1.0][0], sigs[1.0][6])


def test_camera_elevation_synthetic():
    from fixtures.synth import render_ring

    est = []
    for h in (0.6, 1.8, 3.0):
        r = render_ring(12, h, (400, 267))
        est.append(group.camera_elevation([f.rgb.mean(-1) / 255 for f in r.frames]))
    true = [np.degrees(np.arctan2(h, 5.0)) for h in (0.6, 1.8, 3.0)]
    assert all(e is not None and abs(e - t) < 4 for e, t in zip(est, true, strict=True))
    near = render_ring(12, 1.8, (400, 267), distance=3.0)  # turntable runs off the frame
    assert group.camera_elevation([f.rgb.mean(-1) / 255 for f in near.frames]) is None


def test_toml_round_trip_and_validation(sigs):
    s = [x for h in (1.0, 1.8) for x in sigs[h][:8]]
    t = [i * 6.0 + (i // 8) * 100 for i in range(len(s))]
    frames = mkframes(t)
    prop = group.propose(frames, s, group.GroupParams())
    text = group.render_toml(prop, frames, "now")
    g = group.parse_grouping(text, frames)
    assert not g.confirmed
    assert [r.frames for r in g.rings] == [
        [f.stem for f in frames[:8]],
        [f.stem for f in frames[8:]],
    ]
    assert g.unassigned == [] and g.excluded == {}

    edited = text.replace('frames = ["IMG_1008-IMG_1015"]', 'frames = ["IMG_1008-IMG_1014"]')
    edited += '\n[[excluded]]\nframes = ["IMG_1015"]\nreason = "bumped"\n'
    g2 = group.parse_grouping(edited, frames)
    assert g2.excluded == {"IMG_1015": "bumped"} and g2.digest != g.digest

    bad = {
        "unknown frame": text.replace("IMG_1007", "IMG_9999"),
        "in both": text + '\n[[excluded]]\nframes = ["IMG_1003"]\n',
        "runs backwards": text.replace("IMG_1000-IMG_1007", "IMG_1007-IMG_1000"),
        "exactly one frame": text.replace('mode = "video"', 'mode = "image"', 1),
        "duplicate ring id": text.replace(
            f'id = "{prop.rings[1].id}"', f'id = "{prop.rings[0].id}"'
        ),
    }
    for msg, t2 in bad.items():
        with pytest.raises(group.GroupError, match=msg):
            group.parse_grouping(t2, frames)

    dropped = text.replace('frames = ["IMG_1008-IMG_1015"]', 'frames = ["IMG_1008-IMG_1013"]')
    assert group.parse_grouping(dropped, frames).unassigned == ["IMG_1014", "IMG_1015"]


def coded(height: float, k: int, n: int, side: int = 0) -> np.ndarray:
    """Signature with a real backdrop (from the synthetic booth at `height`) and an object
    region whose content encodes the turntable angle, periodic only over a full turn. A
    different `side` gives a different-looking object (flipped)."""
    base = sig_for(height, 0)
    obj = ~group._bright(sig_for(1.0, 0))  # same object outline at every height
    rng = np.random.default_rng(7 + side)
    phase = rng.uniform(0, 2 * np.pi, base.shape)
    out = base.copy()
    out[obj] = (0.3 + 0.25 * np.sin(2 * np.pi * k / n + phase))[obj]
    return out


def test_closure_splits_flip_but_merges_paused_ring():
    n = 16
    full = [coded(1.4, k, n) for k in range(n)]
    assert group.closure_steps(list(range(n)), full) < 1.75
    assert group.closure_steps(list(range(8)), full) > 1.75
    t = [i * 6.0 for i in range(n)]
    # one ring paused half way (two 8-frame time groups): merged
    t_paused = t[:8] + [x + 60 for x in t[8:]]
    prop = group.propose(mkframes(t_paused), full, group.GroupParams(min_ring=7))
    assert [len(r.frames) for r in prop.rings] == [16]
    # paused twice, with a 2-frame piece in the middle: all one ring
    n2 = 20
    ring = [coded(1.4, k, n2) for k in range(n2)]
    tt = [i * 6.0 + (60 if i >= 8 else 0) + (60 if i >= 10 else 0) for i in range(n2)]
    prop = group.propose(mkframes(tt), ring, group.GroupParams(min_ring=7))
    assert [len(r.frames) for r in prop.rings] == [20]
    # a complete ring, then the object flipped at the same camera height: kept apart
    flipped = [coded(1.4, k, n, side=1) for k in range(n)]
    t2 = t + [x + 200 for x in t]
    prop2 = group.propose(mkframes(t2), full + flipped, group.GroupParams(min_ring=7))
    assert [len(r.frames) for r in prop2.rings] == [16, 16]
    assert [r.side for r in prop2.rings] == ["A", "B"]
    assert any("closed its turn" in x for x in prop2.rings[1].notes)


def test_object_decides_when_both_backdrops_fit():
    # ring 1 (side A, camera at 1.0); the object is flipped and one frame shot before the
    # camera moves to 1.4 for ring 2 (side B): that frame belongs to ring 2 (GPU IMG_3717)
    n = 12
    r1 = [coded(1.0, k, n, side=0) for k in range(n)]
    stray = [coded(1.0, 0, n, side=1)]
    r2 = [coded(1.3, k, n, side=1) for k in range(1, n + 1)]
    sigs = r1 + stray + r2
    t = [i * 6.0 for i in range(n)] + [n * 6.0 + 300] + [n * 6.0 + 400 + 6 * i for i in range(n)]
    prop = group.propose(mkframes(t), sigs, group.GroupParams(min_ring=7, attach_max=10.0))
    assert [len(r.frames) for r in prop.rings] == [12, 13]
    assert prop.rings[1].frames[0] == n  # the stray joined ring 2
    assert any("the object matches this ring" in x for x in prop.rings[1].notes)
    assert [r.side for r in prop.rings] == ["A", "B"]  # the flip starts a new side


def _symmetric_ring(n: int = 28) -> list[np.ndarray]:
    """A flat object that looks almost the same after half a turn (R2's card): a two-fold
    pattern turning on a grey backdrop, plus a small one-fold mark."""
    h, w = 107, 160
    yy, xx = np.mgrid[0:h, 0:w]
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        u = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)
        img = np.full((h, w), 0.8, np.float32)
        obj = (np.abs(yy - h / 2) < 30) & (np.abs(xx - w / 2) < 50)
        img[obj] = 0.25 + 0.1 * np.cos(2 * u[obj] / 12)  # two-fold
        img[obj] += 0.05 * np.sin(u[obj] / 12)  # the halves differ a little (dip ~0.6 of peak)
        out.append(img)
    return out


def test_turn_closure_ignores_a_half_turn_look_alike():
    s = _symmetric_ring(28)
    full = group.turn_closure(list(range(28)), s)
    piece = group.turn_closure(list(range(20)), s)  # three quarters of the turn
    p = group.GroupParams()
    assert group.closed(full, p)
    assert not group.closed(piece, p)
    assert group.closure_steps(list(range(20)), s) < p.closure_steps  # the old test: "closed"


def test_clean_plate_between_rings_starts_a_new_side(sigs):
    # with the height rule off, two rings at different heights share a side; a plate splits them
    s = sigs[1.0] + sigs[1.8]
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    keep = group.GroupParams(height_change_keeps_side=True)
    prop = group.propose(mkframes(t), s, keep)
    assert [r.side for r in prop.rings] == ["A", "A"]
    prop = group.propose(mkframes(t), s, keep, barriers=[t[11] + 50])
    assert [r.side for r in prop.rings] == ["A", "B"]
    assert any("clean plate" in n for n in prop.rings[1].notes)


def test_height_change_alone_starts_a_new_side(sigs):
    # R2: the card slid when the camera moved, with no flip and no plate to show it
    s = sigs[1.0] + sigs[1.8]
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    prop = group.propose(mkframes(t), s, group.GroupParams())
    assert [r.side for r in prop.rings] == ["A", "B"]
    assert any("camera height changed" in n for n in prop.rings[1].notes)
    assert prop.rings[0].continues is None and prop.rings[1].continues is prop.rings[0]
    text = group.render_toml(prop, mkframes(t), "now")
    parsed = group.parse_grouping(text, mkframes(t))
    assert parsed.rings[1].continues == parsed.rings[0].id


def test_continues_is_a_hint_and_leaves_the_digest_alone():
    a = group.Grouping(confirmed=True, rings=[group.Ring(id="A", frames=["x"])], excluded={},
                       unassigned=[])  # fmt: skip
    b = a.model_copy(deep=True)
    b.rings[0].continues = "Z"
    assert a.digest == b.digest


def test_a_plate_or_a_flip_split_does_not_continue(sigs):
    s = sigs[1.0] + sigs[1.8]
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    prop = group.propose(mkframes(t), s, group.GroupParams(), barriers=[t[11] + 50])
    assert prop.rings[1].continues is None


def test_more_than_eight_sides_keep_their_own_letters(sigs):
    heights = [1.0, 1.8] * 5  # ten complete rings, the camera moving between each
    s = [x for h in heights for x in sigs[h]]
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    prop = group.propose(mkframes(t), s, group.GroupParams())
    assert [r.side for r in prop.rings] == list("ABCDEFGHIJ")


def test_disc_shape_tells_an_empty_turntable(tmp_path):
    from PIL import Image as PILImage

    w, h = 800, 533
    yy, xx = np.mgrid[0:h, 0:w]
    disc = ((xx - 400) / 300) ** 2 + ((yy - 330) / 120) ** 2 <= 1
    card = disc | ((np.abs(xx - 450) < 220) & (yy > 180) & (yy < 300))  # an object on it
    for name, m in (("plate", disc), ("object", card)):
        rgb = np.full((h, w, 3), 160, np.uint8)
        rgb[m] = 20
        PILImage.fromarray(rgb).save(tmp_path / f"{name}.jpg")
        PILImage.fromarray((m * 255).astype(np.uint8)).save(tmp_path / f"{name}.png")
    p = group.GroupParams()
    iou, sol = group.disc_shape(tmp_path / "plate.jpg", tmp_path / "plate.png")
    assert iou >= p.disc_iou and sol >= p.disc_solidity
    iou, sol = group.disc_shape(tmp_path / "object.jpg", tmp_path / "object.png")
    assert iou < p.disc_iou or sol < p.disc_solidity


def test_height_names_say_where_the_camera_was():
    hn = group.height_names
    # shot top-down (MSI order): position 0 is the highest, position 2 at board level
    names, rank, unm = hn({0: [41.0], 1: [24.0, 26.0], 2: [2.0]}, 5.0, 10.0)
    assert names == {0: "high", 1: "mid", 2: "level"} and unm == []
    assert rank[2] < rank[1] < rank[0]
    # one height above board level is "high"; three are mid1, mid2, high
    assert hn({0: [30.0]}, 5.0, 10.0)[0] == {0: "high"}
    n3 = hn({0: [15.0], 1: [22.0], 2: [35.0], 3: [3.0]}, 5.0, 10.0)[0]
    assert n3 == {0: "mid1", 1: "mid2", 2: "high", 3: "level"}
    # positions within the gap are one height
    assert hn({0: [36.0], 1: [38.5]}, 5.0, 10.0)[0] == {0: "high", 1: "high"}
    # looking up (negative elevation) is "low"
    assert hn({0: [-15.0], 1: [20.0]}, 5.0, 10.0)[0] == {0: "low", 1: "high"}


def test_unmeasured_height_never_borrows_low_or_high():
    # MSI, 2026-11-26: the first (top-down) position had no measurable rim; before, the whole
    # set fell back to shooting order and that ring was called "low", the board-level one "high"
    names, rank, unm = group.height_names({0: [], 1: [41.0], 2: [2.0]}, 5.0, 10.0)
    assert names == {0: "pos1", 1: "high", 2: "level"} and unm == [0]
    assert group.height_names({0: [], 1: []}, 5.0, 10.0)[0] == {0: "pos1", 1: "pos2"}


def test_propose_names_top_down_shoot_by_elevation(sigs, monkeypatch):
    # three complete rings shot from the top down; the first one's rim isn't measurable
    s = [x for h in (2.6, 1.8, 1.0) for x in sigs[h]]
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    real = group.camera_elevation
    calls = iter([None, None, None])

    def elev(ring_sigs):
        return (
            next(calls, None)
            if ring_sigs[0] is s[0] or any(x is s[0] for x in ring_sigs)
            else real(ring_sigs)
        )

    monkeypatch.setattr(group, "camera_elevation", elev)
    prop = group.propose(mkframes(t), s, group.GroupParams())
    heights = [r.height for r in prop.rings]
    assert heights[0] == "pos1"  # unmeasured: no up/down claim
    assert heights[1:] == ["high", "mid"]  # 21° above 15°, whatever the shooting order
    assert any("not measurable" in n for n in prop.rings[0].notes)
    assert not any("not measurable" in n for r in prop.rings[1:] for n in r.notes)


def test_burst_of_unlike_frames_becomes_singles(sigs):
    # a ring, then 9 handheld close-ups in quick succession (a time group of min_ring or more
    # frames, none like the group's median backdrop): singles, not an empty ring (HIS run 3)
    s = [sigs[1.0][k] for k in range(12)]
    t = [6.0 * k for k in range(12)]
    rng = np.random.default_rng(7)
    for k in range(9):
        s.append((rng.random(sigs[1.0][0].shape) ** (0.3 + 0.4 * k)).astype(np.float32))
        t.append(t[-1] + (300.0 if k == 0 else 2.0))
    prop = group.propose(mkframes(t), s, group.GroupParams(min_ring=7))
    video = [r for r in prop.rings if r.mode == "video"]
    image = [r for r in prop.rings if r.mode == "image"]
    assert [len(r.frames) for r in video] == [12]
    assert sorted(f for r in image for f in r.frames) == list(range(12, 21))
    assert not prop.excluded
