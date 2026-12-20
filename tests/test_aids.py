"""Capture aids (DESIGN.md §4.2): a synthetic shoot with markers on a plain cover, a clean
plate per ring and a chart frame goes through the aids, group and geometry stages.

Scene: two rings (camera heights 3.0 and 2.0) of 12 frames each at known, slightly uneven
turntable angles; ArUco markers (300 mm placeholder layout) on a mid-green cover; a clean plate
40 s before the first ring and one 6 s after the second (inside its time group); a chart frame
at the start. Required: classes recovered, angles within 0.5°, region
IoU >= 0.95.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fixtures.synth import paste_chart, render_ring
from PIL import Image

from turntable2mesh.aids import chart as C
from turntable2mesh.aids import markers as M
from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
from turntable2mesh.stages import aids, backdrop, geometry, group, ingest, mask

SIZE, ML = (1280, 854), (640, 427)
COVER = (0.25, 0.45, 0.28)
HEIGHTS = {"A": 3.0, "B": 2.0}
rng = np.random.default_rng(1)
ANGLES = {k: [30 * i + float(rng.uniform(-1.5, 1.5)) for i in range(12)] for k in HEIGHTS}
LAYOUT = M.make_layout(300.0)


@pytest.fixture(scope="module")
def shoot():
    """[(stem, time, rgb, fg, truth)] in capture order; truth: ('ring', key, k) etc."""
    out = []
    rings = {
        k: render_ring(
            height=h, distance=4.5, size=SIZE, angles_deg=ANGLES[k], markers=LAYOUT, cover=COVER
        )
        for k, h in HEIGHTS.items()
    }
    plates = {
        k: render_ring(
            height=h, distance=4.5, size=SIZE, angles_deg=[17.0], markers=LAYOUT, cover=COVER,
            objects=False,
        ).frames[0]
        for k, h in HEIGHTS.items()
    }  # fmt: skip
    f0 = rings["A"].frames[0]
    out.append(("IMG_0001", 0.0, paste_chart(f0.rgb, 380, 230, 72), f0.fg, ("chart",)))
    out.append(("IMG_0002", 60.0, plates["A"].rgb, plates["A"].fg, ("plate", "A")))
    t = 100.0
    n = 3
    for key in ("A", "B"):
        for k, fr in enumerate(rings[key].frames):
            out.append((f"IMG_{n:04d}", t, fr.rgb, fr.fg, ("ring", key, k)))
            n += 1
            t += 6.0
        t += 200.0
    t -= 200.0
    out.append((f"IMG_{n:04d}", t, plates["B"].rgb, plates["B"].fg, ("plate", "B")))
    return out


def _ml(a: np.ndarray, nearest: bool = False) -> np.ndarray:
    im = Image.fromarray(a if a.dtype == np.uint8 else a.astype(np.uint8) * 255)
    return np.asarray(im.resize(ML, Image.NEAREST if nearest else Image.LANCZOS))


@pytest.fixture
def aided(tmp_path, isolated_config, shoot):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    lay = tmp_path / "layout.json"
    lay.write_text(json.dumps(LAYOUT))
    proj.meta["aids"] = {"marker_layout": str(lay)}
    proj.save_meta()
    frames = []
    for stem, t, rgb, fg, _truth in shoot:
        px, ml = proj.proxy_dir / f"{stem}.jpg", proj.ml_dir / f"{stem}.jpg"
        ml.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(px, quality=95)
        Image.fromarray(_ml(rgb)).save(ml, quality=95)
        fgp = backdrop.fg_dir(proj) / f"{stem}.png"
        fgp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_ml(fg, nearest=True)).save(fgp)
        frames.append(
            ingest.Frame(
                stem=stem, kind="image", exif=ingest.ExifInfo(time=t), proxy=proj.rel(px),
                ml=proj.rel(ml), proxy_size=SIZE,
            )
        )  # fmt: skip
    ff = ingest.FramesFile(
        white_balance=[1, 1, 1, 1], white_balance_spread=0, exposure_scale=1, exposure_stat=0,
        lens_groups={}, warning_counts={}, frames=frames,
    )  # fmt: skip
    proj.frames_json.write_text(ff.model_dump_json())
    run_cached(proj, CacheSpec("ingest", 1, ingest.IngestParams(), {}, {}),
               lambda: UnitOutput([proj.frames_json]))  # fmt: skip
    run_cached(proj, CacheSpec("backdrop", 1, backdrop.BackdropParams(), {}, {}),
               lambda: UnitOutput([backdrop.fg_dir(proj)]))  # fmt: skip
    return proj


def _truth_stems(shoot, kind, key=None):
    return [s for s, *_x, tr in shoot if tr[0] == kind and (key is None or tr[1] == key)]


def test_aided_shoot_classes_angles_and_region(aided, shoot):
    res = aids.run(aided)
    assert res.summary["chart_frames"] == ["IMG_0001"]
    assert res.summary["frames_with_markers"] == len(shoot)  # every frame shows markers
    assert (aids.report_dir(aided) / "charts" / "IMG_0001.jpg").exists()

    # classes: the proposal keeps the chart and both plates out of the rings
    group.run(aided)
    assert group.install_proposal(aided) == "created"
    group.confirm(aided)
    g = group.load_grouping(aided)
    ring_of = {k: next(r for r in g.rings if set(_truth_stems(shoot, "ring", k)) == set(r.frames))
               for k in HEIGHTS}  # fmt: skip
    assert len(g.rings) == 2 and not g.unassigned and not g.excluded
    kinds = sorted((a.kind, tuple(a.frames), a.ring) for a in g.aids)
    assert kinds == sorted(
        [("chart", ("IMG_0001",), "")]
        + [("clean_plate", tuple(_truth_stems(shoot, "plate", k)), ring_of[k].id) for k in HEIGHTS]
    )
    text = aided.grouping_toml.read_text()
    assert "markers: angle on 12/12 frames" in text and "CHECK" not in text
    sheet = group.report_dir(aided) / "sheet.jpg"
    assert sheet.exists() and Image.open(sheet).height > 4 * 200  # 2 rings + 3 aid rows

    # angles and region per ring, from the geometry stage
    geo = geometry.run(aided)
    for key, ring in ring_of.items():
        s = geo[ring.id].summary
        assert s["region_source"] == "clean plate + markers" and s["closes"] and not s["uneven"]
        assert s["camera_moved"] == []
        detail = geometry.load_detail(aided, ring.id)
        got = [detail["angles"][st] for st in ring.frames]
        want = [a - ANGLES[key][0] for a in ANGLES[key]]
        assert np.max(np.abs(np.subtract(got, want))) <= 0.5
        plate_fg = next(fg for st, _t, _rgb, fg, tr in shoot if tr == ("plate", key))
        truth = _ml(plate_fg, nearest=True) > 127
        tt = geometry.region_from_dict(s["region"])
        assert geometry.iou(tt.region(truth.shape), truth) >= 0.95
        out = geometry.report_dir(aided, ring.id)
        for name in ("geometry.json", "angles.csv", "angle_curve.png", "region.jpg"):
            assert (out / name).exists(), name
        # the mask stage's cache key gains the plate region (and only then)
        P.save(
            aided, P.RingPrompts(ring=ring.id, anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)])])
        )
        rp = P.load(aided, ring.id)
        spec = mask.cache_spec(aided, ring, mask.MaskParams(), rp, geo[ring.id])
        assert "plate_region" in spec.inputs
        assert set(mask.cache_spec(aided, ring, mask.MaskParams(), rp).inputs) == {
            "backdrop", "ring", "prompts"
        }  # fmt: skip


def test_region_without_markers_and_rejected_plates(aided, shoot):
    """No layout: clean plates still give the region (foreground fit); the angles are gone."""
    aided.meta["aids"] = {}
    aided.save_meta()
    res = aids.run(aided)
    assert res.warnings and "no marker layout" in res.warnings[0]
    group.run(aided)
    group.install_proposal(aided)
    group.confirm(aided)
    g = group.load_grouping(aided)
    assert sum(a.kind == "clean_plate" for a in g.aids) == 2
    geo = geometry.run(aided)
    for key in HEIGHTS:
        plate = _truth_stems(shoot, "plate", key)[0]
        ring = next(r for r in g.rings if g.plates_for(r) and g.plates_for(r)[0].frames == [plate])
        s = geo[ring.id].summary
        assert s["region_source"].startswith("clean plate (foreground fit") and not s["markers"]
        truth = _ml(next(fg for st, _t, _r, fg, _tr in shoot if st == plate), nearest=True) > 127
        assert (
            geometry.iou(geometry.region_from_dict(s["region"]).region(truth.shape), truth) >= 0.95
        )


def test_chart_detector_and_verification(shoot):
    chart_rgb = _ml(shoot[0][2])
    res = C.detect(chart_rgb)
    assert res.found and len(res.swatches) == 24 and res.lightness_corr > 0.98
    assert np.abs(np.asarray(res.swatches) - C.reference_srgb()).mean() < 0.03
    assert not C.detect(_ml(shoot[3][2])).found  # an object frame
    # a grid of patches that isn't a chart (no neutral ramp) is refused
    ref = C.reference_srgb()
    ok, *_ = C.verify(ref[::-1].copy(), ref)
    assert ok is False
    scrambled = ref.copy()
    scrambled[18:24] = scrambled[[20, 18, 23, 19, 22, 21]]
    assert C.verify(scrambled, ref)[0] is False


def test_angle_report_uneven_steps_and_closure():
    keys = [f"f{k}" for k in range(12)]
    th = {k: np.radians(30.0 * i) for i, k in enumerate(keys)}
    rep = M.angle_report(keys, th)
    assert rep["closes"] and rep["uneven"] == [] and rep["median_step_deg"] == pytest.approx(30)
    th2 = dict(th)
    th2["f5"] = np.radians(30.0 * 5 + 14)  # a step of 44° then 16°
    rep2 = M.angle_report(keys, th2)
    assert [u["frame"] for u in rep2["uneven"]] == ["f5", "f6"]
    short = {k: np.radians(25.0 * i) for i, k in enumerate(keys)}  # 12 x 25° = 300°: no closure
    assert not M.angle_report(keys, short)["closes"]
    cw = {k: -v for k, v in th.items()}
    assert M.angle_report(keys, cw)["direction"] == "clockwise"
    assert M.angle_report(keys, {k: th[k] for k in keys[:2]})["frames_with_angle"] == 2


def test_layout_round_trip_and_errors(tmp_path):
    p = tmp_path / "lay.json"
    p.write_text(json.dumps(LAYOUT))
    lay = M.load_layout(p)
    assert lay.ids == LAYOUT["ids"] and lay.diameter_mm == 300.0
    bad = dict(LAYOUT, dictionary="DICT_NOPE")
    with pytest.raises(M.LayoutError, match="dictionary"):
        M.parse_layout(bad)
    with pytest.raises(M.LayoutError, match="not found"):
        M.load_layout(tmp_path / "missing.json")
    dup = dict(LAYOUT, markers=LAYOUT["markers"] + LAYOUT["markers"][:1])
    with pytest.raises(M.LayoutError, match="duplicate"):
        M.parse_layout(dup)


# --- grouping.toml: [[aid]] -------------------------------------------------------------


def _frames(n: int) -> list[ingest.Frame]:
    return [ingest.Frame(stem=f"IMG_{i:04d}", kind="raw", exif=ingest.ExifInfo(time=i * 6.0))
            for i in range(n)]  # fmt: skip


BASE = 'confirmed = true\n[[ring]]\nid = "A_low"\nheight = "h1"\nframes = ["IMG_0001-IMG_0008"]\n'


def test_aid_sections_parse_and_validate():
    fr = _frames(10)
    g = group.parse_grouping(
        BASE + '[[aid]]\nkind = "clean_plate"\nframes = ["IMG_0000"]\nring = "A_low"\n'
        '[[aid]]\nkind = "chart"\nframes = ["IMG_0009"]\n',
        fr,
    )
    assert [(a.kind, a.frames, a.ring) for a in g.aids] == [
        ("clean_plate", ["IMG_0000"], "A_low"),
        ("chart", ["IMG_0009"], ""),
    ]
    assert g.unassigned == [] and g.plates_for(g.rings[0])[0].frames == ["IMG_0000"]
    h = group.parse_grouping(
        BASE + '[[aid]]\nkind = "clean_plate"\nframes = ["IMG_0000"]\nheight = "h1"\n', fr
    )
    assert h.plates_for(h.rings[0])[0].height == "h1"
    for bad, msg in (
        ('kind = "plate"\nframes = ["IMG_0000"]\n', "kind must be"),
        ('kind = "clean_plate"\nframes = ["IMG_0000"]\n', "ring = or height ="),
        ('kind = "clean_plate"\nframes = ["IMG_0000"]\nring = "A_low"\nheight = "h1"\n', "one of"),
        ('kind = "clean_plate"\nframes = ["IMG_0000"]\nring = "B_low"\n', "unknown ring"),
        ('kind = "clean_plate"\nframes = ["IMG_0000"]\nheight = "h9"\n', "no ring has height"),
        ('kind = "chart"\nframes = ["IMG_0009"]\nring = "A_low"\n', "serves the session"),
        ('kind = "chart"\nframes = ["IMG_0005"]\n', "in both ring A_low and aid #1"),
    ):
        with pytest.raises(group.GroupError, match=msg):
            group.parse_grouping(BASE + "[[aid]]\n" + bad, fr)


def test_digest_without_aids_is_the_phase1_digest():
    """A grouping without [[aid]] keeps its Phase 1 digest, so previews and caches built on it
    stay valid (the fallback rule)."""
    g = group.parse_grouping(BASE, _frames(10))
    rings = [r.model_dump(exclude={"continues", "turn"}) for r in g.rings]
    phase1 = digest({"rings": rings, "excluded": g.excluded, "unassigned": g.unassigned})
    assert g.digest == phase1
    with_aid = group.parse_grouping(
        BASE + '[[aid]]\nkind = "chart"\nframes = ["IMG_0009"]\n', _frames(10)
    )
    assert with_aid.digest != g.digest


def test_propose_with_aids_without_inputs_is_propose():
    from test_group import mkframes, sig_for

    s = [sig_for(h, k) for h in (1.0, 1.8) for k in range(12)]
    t = [i * 6.0 + (i // 12) * 100 for i in range(len(s))]
    frames = mkframes(t)
    a = group.propose(frames, s, group.GroupParams())
    b = group.propose_with_aids(frames, s, group.GroupParams(), fgs=None, charts={})
    assert group.render_toml(a, frames, "x") == group.render_toml(b, frames, "x") and not b.aids


# --- plate safeguard (CP1 review): boundary + margin, doubtful frames stay in their ring ---


def _disc_scene(n: int = 12):
    """Foreground signatures of a ring: a turntable ellipse plus an object core (always
    foreground), and the plate's foreground (the ellipse alone)."""
    h, w = group.SIG_SIZE[1], group.SIG_SIZE[0]
    yy, xx = np.mgrid[0:h, 0:w]
    disc = ((xx - 80) / 50) ** 2 + ((yy - 80) / 15) ** 2 <= 1
    core = (abs(xx - 80) < 10) & (yy > 45) & (yy < 80)
    return disc, disc | core


def _plate_case(extra_frac: float, mid_ring: bool, with_plate: bool = False):
    from test_group import mkframes, sig_for

    disc, full = _disc_scene()
    sigs = [sig_for(1.0, k) for k in range(12)]
    fgs = [full.copy() for _ in range(12)]
    times = [k * 6.0 for k in range(12)]
    plate = disc.copy()
    if extra_frac:  # foreground outside the ring's always-foreground area (a near-limit case)
        nblob = int(round(extra_frac * full.sum()))
        ys, xs = np.nonzero(~np.pad(full, 3)[3:-3, 3:-3] & (np.arange(full.shape[0])[:, None] < 30))
        plate[ys[:nblob], xs[:nblob]] = True
    if mid_ring:
        fgs[6] = plate
    else:  # shot 6 s after the ring: the last frame of the ring's time group
        sigs.append(sig_for(1.0, 0))
        fgs.append(plate)
        times.append(times[-1] + 6.0)
    if with_plate:  # a clean plate at the end of the ring (the set has aids)
        sigs.append(sig_for(1.0, 0))
        fgs.append(disc.copy())
        times.append(times[-1] + 6.0)
    frames = mkframes(times)
    return frames, group.propose_with_aids(frames, sigs, group.GroupParams(), fgs=fgs), sigs


def test_boundary_plate_is_removed_with_its_margins():
    frames, prop, _ = _plate_case(0.0, mid_ring=False)
    [aid] = prop.aids
    assert aid.frames == [12] and len(prop.rings[0].frames) == 12 and not prop.suspects
    assert "margin" in aid.notes[0] and aid.evidence["margin_extra"] == pytest.approx(0.03)
    assert "pp" in group.render_toml(prop, frames, "x")


def test_mid_ring_low_foreground_frame_stays_in_its_ring():
    frames, prop, _ = _plate_case(0.0, mid_ring=True)  # a bare set: no note at all
    assert prop.aids == [] and prop.suspects == [] and len(prop.rings[0].frames) == 12
    assert not any("looks like a clean plate" in n for n in prop.rings[0].notes)
    frames, prop, _ = _plate_case(0.0, mid_ring=True, with_plate=True)  # an aided set
    [aid] = prop.aids
    assert aid.frames == [12] and len(prop.rings[0].frames) == 12  # frame 6 not removed
    [s] = prop.suspects
    assert s.frames == [6] and "mid-ring" in s.evidence["why_kept"]
    assert any("IMG_1006 looks like a clean plate" in n for n in prop.rings[0].notes)


def test_near_limit_boundary_frame_is_flagged_not_removed():
    frames, prop, _ = _plate_case(0.02, mid_ring=False)  # adds 2 %: 1 pp under the 3 % limit
    assert prop.aids == [] and len(prop.rings[0].frames) == 13
    [s] = prop.suspects
    assert s.frames == [12] and s.evidence["boundary"] and s.evidence["near_limit"]
    assert "within 1.5 pp" in s.evidence["why_kept"]
    text = group.render_toml(prop, frames, "x")
    assert "CHECK: IMG_1012 looks like a clean plate" in text and "\n[[aid]]" not in text


def _stable(summary: dict) -> str:
    """The summary without summary.resources (measured RAM and time differ run to run)."""
    return json.dumps({k: v for k, v in summary.items() if k != "resources"}, sort_keys=True)


def test_turntable_diameter_against_the_measured_edge(aided):
    """The plate's edge, measured through the marker plane, agrees with a correct diameter;
    the scale stage raises a CHECK note when the project's diameter is off by more than 3 %.
    Scale only (DESIGN.md §4.8): group and geometry neither read nor key on the diameter,
    so setting it re-runs neither and changes none of their outputs."""
    from turntable2mesh.stages import scale

    aids.run(aided)
    group.run(aided)
    group.install_proposal(aided)
    group.confirm(aided)
    geo = geometry.run(aided)
    before = {u: (r.key, r.output_digest, _stable(r.summary)) for u, r in geo.items()}
    gkey = group.cache_spec(aided, group.params_for(aided)).key
    for s in [r.summary for r in geo.values()]:
        assert s["edge_measured_mm"] == pytest.approx(300, rel=0.03)
        assert "turntable_diameter" not in s
    assert scale._diameter_checks(aided, None) == []
    aided.set_turntable_diameter("300 mm")  # the synthetic layout's turntable
    assert scale._diameter_checks(aided, aided.turntable_diameter()) == []
    aided.set_turntable_diameter("7.5 in")  # 190.5 mm: wrong for this turntable
    assert group.cache_spec(aided, group.params_for(aided)).key == gkey
    geo = geometry.run(aided)
    assert all(r.status == "cached" for r in geo.values())
    geo = geometry.run(aided, force=True)  # and a forced re-run writes the same outputs
    after = {u: (r.key, r.output_digest, _stable(r.summary)) for u, r in geo.items()}
    assert after == before
    notes = scale._diameter_checks(aided, aided.turntable_diameter())
    assert any("turntable edge measured on the clean plate" in n for n in notes)
    assert any("marker layout" in n and "300 mm turntable" in n for n in notes)
