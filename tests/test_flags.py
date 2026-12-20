"""Flag list (DESIGN.md §4.7): runs, class B with point IDs and ring coverage, the rim test (A1),
the audit's non-object observations (A3), and the focus-distance warning."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from test_audit import build, frames_for, silhouettes, sphere_points

from turntable2mesh.core import exif
from turntable2mesh.qa import checks
from turntable2mesh.stages import flags, ingest
from turntable2mesh.stages.audit import AuditParams, audit_model


def test_cyclic_runs_wrap_around_the_ring():
    h = np.array([1, 1, 0, 0, 1, 1, 1], bool)  # frames 4, 5, 6, 0, 1 are one run of 5
    assert flags.cyclic_runs(h).tolist() == [5, 5, 0, 0, 5, 5, 5]
    assert flags.cyclic_runs(np.zeros(4, bool)).tolist() == [0, 0, 0, 0]
    assert flags.cyclic_runs(np.ones(3, bool)).tolist() == [3, 3, 3]


def test_audit_keeps_point_ids_and_counts_non_object_observations():
    pts = sphere_points(800)
    plate = np.c_[np.random.default_rng(5).uniform(-1.5, 1.5, (60, 2)), np.zeros(60)][:, [0, 2, 1]]
    plate[:, 1] = -0.9  # turntable points, outside every silhouette
    m = build(np.r_[pts, plate], visible=lambda X, c: np.ones(len(X), bool))
    masks = silhouettes(m)
    cut = masks["f05.jpg"].copy()
    ys, xs = np.nonzero(cut)
    cut[ys.min() : int(np.median(ys)), int(np.median(xs)) : xs.max() + 1] = False
    masks["f05.jpg"] = cut
    rows, _ = audit_model(m, frames_for(masks), AuditParams(), ids=True)
    by = {r["stem"]: r for r in rows}
    cl = by["f05"]["clusters"][0]
    assert cl["point_ids"] and all(1 <= p <= 800 for p in cl["point_ids"])  # sphere points only
    # every frame observed the 60 turntable points that every mask removes
    assert all(r["nonobj_obs"] >= 55 for r in rows)
    assert len(by["f00"]["nonobj_points"]) == by["f00"]["nonobj_obs"]
    # without ids the audit output is as before
    plain, _ = audit_model(m, frames_for(masks), AuditParams())
    assert "point_ids" not in plain[5]["clusters"][0] and "nonobj_obs" not in plain[0]


def _row(ring, frame, ids):
    clusters = [{"hits": len(ids), "bbox": [0, 0, 5, 5], "point_ids": ids}] if ids else []
    return {"ring": ring, "frame": frame, "stem": f"{ring}{frame}", "pose_unreliable": False,
            "clusters": clusters, "flag": bool(ids)}  # fmt: skip


def test_class_b_needs_a_run_and_no_other_ring():
    p = flags.FlagsParams(n_consecutive=3)
    ids = list(range(1, 11))
    rows = [_row("R", k, ids if k in (5, 0, 1) else []) for k in range(6)]  # wraps 5 -> 0 -> 1
    b = flags.class_b(rows, {"R": 6}, {}, p, min_hits=5)
    assert sorted(b) == ["R0", "R1", "R5"] and b["R0"]["run"] == 3
    # the same points observed by another ring: covered, no hole
    seen = {i: {"R", "S"} for i in ids}
    assert flags.class_b(rows, {"R": 6}, seen, p, min_hits=5) == {}
    # observed only by the ring itself: still a hole
    assert len(flags.class_b(rows, {"R": 6}, {i: {"R"} for i in ids}, p, min_hits=5)) == 3
    # a run of two is not enough
    short = [_row("R", k, ids if k in (1, 2) else []) for k in range(6)]
    assert flags.class_b(short, {"R": 6}, {}, p, min_hits=5) == {}


def test_rim_run_follows_a_kept_pocket_not_a_crossing():
    h, w = 400, 600
    params = (300.0, 200.0, 200.0, 120.0, 0.0, 0.0)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - 300) / 200) ** 2 + ((yy - 200) / 120) ** 2)
    obj = (np.abs(xx - 300) < 60) & (yy > 40) & (yy < 330)  # a box crossing the rim
    crossing = checks.rim_run(obj, params)
    assert crossing["run_frac"] < 0.02
    pocket = obj | ((r <= 1) & (xx > 300) & (yy < 200))  # keeps the turntable up to its rim
    kept = checks.rim_run(pocket, params)
    assert kept["run_frac"] > 0.12  # about a quarter of the outline, minus the box's width
    x0, y0, x1, y1 = kept["bbox"]
    assert x0 >= 340 and y1 <= 205


def test_focus_from_sony_and_canon_tags():
    assert exif.focus({"FocusDistance2": 0.5467}) == (0.5467, "0.547 m")
    f, lab = exif.focus({"FocusDistanceUpper": 0.67, "FocusDistanceLower": 0.6})
    assert abs(f - 0.635) < 1e-9 and lab == "0.60-0.67 m"
    assert exif.focus({}) == (None, "")


def test_focus_warning_lists_the_frames_on_each_side():
    def fr(stem, lab, g="lg0"):
        return SimpleNamespace(stem=stem, lens_group=g, exif=SimpleNamespace(focus_label=lab))

    same = [fr(f"D{i}", "0.547 m") for i in range(3)]
    assert ingest.focus_warnings(same) == []
    mixed = same + [fr(f"D{i}", "0.433 m") for i in range(3, 6)] + [fr("D6", "0.547 m")]
    (w,) = ingest.focus_warnings(mixed)
    assert "2 distances, 3 runs" in w
    assert "0.547 m: D0-D2; 0.433 m: D3-D5; 0.547 m: D6" in w


def test_point_free_drops_run_by_touching_boxes():
    b = [10, 10, 30, 30]
    far = [300, 300, 320, 320]
    boxes = [b, [20, 15, 40, 35], [35, 20, 60, 40], None, far, None]
    assert flags.box_runs(boxes) == [3, 3, 3, 0, 1, 0]
    # the ring is closed: the last frame's box links to the first
    assert flags.box_runs([b, None, b]) == [2, 0, 2]


def test_class_c_is_information_only_for_every_output():
    rows = [_row("R", 0, list(range(1, 8))), _row("R", 1, list(range(20, 30))), _row("R", 2, [])]
    rows[2]["stem"] = "R2"
    b = {"R1": {"points": 10, "run": 3, "bbox": [0, 0, 5, 5]}}
    a = {"R2": {"a3": {"points": 40, "bbox": [1, 1, 4, 4]}, "untrusted": True}}
    out = {e["stem"]: e for e in flags.frame_entries(rows, a, b, {})}
    assert out["R0"]["C"]["hits"] == 7  # a one-frame drop: still listed, with its reason
    assert out["R0"]["flag_masks"] is False and out["R0"]["flag_rgba"] is False
    for stem in ("R1", "R2"):  # B and A flag both kinds of output
        assert out[stem]["flag_masks"] is True and out[stem]["flag_rgba"] is True
    ranked = [e["stem"] for e in flags.frame_entries(rows, a, b, {})]
    assert ranked == ["R2", "R1", "R0"]  # A, then B, then C


def test_confirm_skips_candidates_outside_the_model(monkeypatch):
    """Radeon, 2026-11-28: the rim test (A1) named frames the solve had left out, which have no
    audit row; confirm crashed with a KeyError. They are noted and skipped instead."""
    from turntable2mesh.qa import hull
    from turntable2mesh.stages import audit

    monkeypatch.setattr(flags, "load_grouping", lambda p: SimpleNamespace(rings=[]))
    monkeypatch.setattr(audit, "pose_disagrees", lambda rows, ap: {})
    monkeypatch.setattr(hull, "Hull", lambda *a, **k: None)
    rows = [_row("R", 0, [])]
    a = {"Rgone": {"a1": {"bbox": [0, 0, 5, 5], "run_frac": 0.5}, "ring": "R", "frame": 7}}
    b = {"Rgone2": {"points": 0, "run": 3, "bbox": [0, 0, 5, 5]}}
    a_ok, b_ok, notes, pose = flags.confirm(
        None, flags.FlagsParams(), None, {}, rows, a, b, AuditParams()
    )
    assert a_ok == b_ok == pose == {}
    assert notes == {"Rgone": {"why": "not in the model"}, "Rgone2": {"why": "not in the model"}}
    assert flags.frame_entries(rows, a_ok, b_ok, {}, notes=notes) == []


def test_cache_key_follows_the_fullres_masks(tmp_path, isolated_config, monkeypatch):
    """The zooms read 60_exports/fullres/masks: a re-export with other masks (e.g. switching
    [params.export] mask_upsample) must make the flags stale."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached

    photos = tmp_path / "photos"
    photos.mkdir()
    proj = Project.create(tmp_path / "proj", photos)
    monkeypatch.setattr(flags, "upstream_digest", lambda *a, **k: "x")
    monkeypatch.setattr(flags, "load_grouping", lambda p: SimpleNamespace(rings=[]))
    key = lambda: flags.cache_spec(proj, flags.FlagsParams()).key  # noqa: E731
    before = key()
    masks = proj.exports_dir / "fullres" / "masks"
    masks.mkdir(parents=True)
    keys = []
    for v in (255, 0):
        np.full((4, 4), v, np.uint8).tofile(masks / "IMG_0000.jpg.png")
        spec = CacheSpec("export", 2, flags.FlagsParams(), {}, {}, unit="fullres")
        run_cached(proj, spec, lambda: UnitOutput([masks]), force=True)
        keys.append(key())
    assert len({before, *keys}) == 3


def test_manifest_saves_before_the_first_fullres_export(tmp_path, isolated_config, monkeypatch):
    """R2: with no fullres export yet, the stage wrote its list and then crashed saving the
    manifest, because the fullres input was None."""
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.stage import UnitOutput, load_manifest, run_cached

    photos = tmp_path / "photos"
    photos.mkdir()
    proj = Project.create(tmp_path / "proj", photos)
    monkeypatch.setattr(flags, "upstream_digest", lambda *a, **k: "x")
    monkeypatch.setattr(flags, "load_grouping", lambda p: SimpleNamespace(rings=[]))
    out = proj.root / "flags.json"
    out.write_text("{}")

    run_cached(proj, flags.cache_spec(proj, flags.FlagsParams()), lambda: UnitOutput([out]))

    assert load_manifest(proj, flags.NAME).inputs["fullres"] == ""


def _ring_with_kept_turntable(n: int = 24, h: int = 260, w: int = 360):
    """A ring of synthetic masks: an object (a bar) turning on a turntable (an ellipse); returns
    (masks, region, turntable params)."""
    params = (180.0, 150.0, 150.0, 80.0, 0.0, 0.0)
    yy, xx = np.mgrid[0:h, 0:w]
    region = np.sqrt(((xx - 180) / 150) ** 2 + ((yy - 150) / 80) ** 2) <= 1
    masks = []
    for k in range(n):
        ang = 2 * np.pi * k / n
        gx, gz = xx - 180.0, (yy - 150.0) / 0.53  # the turntable's plane, seen at an angle
        along = gx * np.cos(ang) + gz * np.sin(ang)
        across = -gx * np.sin(ang) + gz * np.cos(ang)
        bar = (np.abs(along) < 70) & (np.abs(across) < 20)  # the object's foot
        masks.append(bar | ((np.abs(xx - 180) < 30) & (yy > 30) & (yy < 150)))  # and its body
    return np.stack(masks), region, params


def test_kept_unusual_sees_a_kept_turntable_off_the_rim():
    """A4 (2026-12-13): a whole turntable kept 20 px inside the rim, and a quarter of it, are
    seen on their own frame; the turning object is not (A1 saw neither: no edge on the rim)."""
    from scipy import ndimage

    masks, region, params = _ring_with_kept_turntable()
    inner = ndimage.distance_transform_edt(region) > 20
    yy, xx = np.mgrid[0 : region.shape[0], 0 : region.shape[1]]
    masks[5] = masks[5] | inner  # the whole turntable, edge 20 px inside the rim
    masks[15] = masks[15] | (inner & (xx > 180) & (yy > 150))  # a quarter of it
    assert checks.rim_run(masks[5], params)["run_frac"] < 0.05  # A1 is blind to it
    frac = flags.kept_unusual(masks, region, 0.2).sum((1, 2)) / region.sum()
    assert frac[5] > 0.3 and frac[15] > 0.1
    clean = [frac[k] for k in range(len(frac)) if k not in (5, 15)]
    assert max(clean) < 0.1


def test_kept_unusual_counts_the_neighbours_sam2_carried_it_to():
    """SAM 2 carries a kept turntable to a few neighbours: pixels kept by under a4_q of the
    other frames still count, so the planted frame stays a candidate."""
    masks, region, _ = _ring_with_kept_turntable()
    for k in (9, 10, 11):  # the fault on frame 10 and two neighbours
        masks[k] = masks[k] | region
    frac = flags.kept_unusual(masks, region, 0.2).sum((1, 2)) / region.sum()
    assert frac[10] > 0.4


def test_a4_evidence_is_listed_and_flags_both_outputs():
    rows = [_row("R", 0, []), _row("R", 1, [])]
    rows[1]["stem"] = "R1"
    a = {"R1": {"a4": {"frac": 0.31, "px": 4000, "bbox": [2, 2, 9, 9]},
                "_a4_mask": np.ones((2, 2), bool), "untrusted": True}}  # fmt: skip
    (e,) = flags.frame_entries(rows, a, {}, {})
    assert e["stem"] == "R1" and e["flag_masks"] and e["flag_rgba"]
    assert "_a4_mask" not in e["A"] and e["A"]["a4"]["frac"] == 0.31
    assert "31 % of the turntable" in flags._reason(e)
    from turntable2mesh.app import masks as AM
    from turntable2mesh.app.fixpage import short_reason

    plain = AM.plain_reason(e)
    assert plain[0][1] == "A4" and short_reason(plain[0][0]) == "kept background?"


def test_a4_candidate_outside_the_model_is_listed(monkeypatch):
    """binchoutan B_low 13 (2026-12-13): a planted whole turntable made the solve drop the frame.
    A4 reads masks only, so the frame is listed (untested); an A1-only one is still skipped."""
    from turntable2mesh.qa import hull
    from turntable2mesh.stages import audit

    monkeypatch.setattr(flags, "load_grouping", lambda p: SimpleNamespace(rings=[]))
    monkeypatch.setattr(audit, "pose_disagrees", lambda rows, ap: {})
    monkeypatch.setattr(hull, "Hull", lambda *a, **k: None)
    rows = [_row("R", 0, [])]
    a4 = {"frac": 0.5, "px": 9000, "bbox": [0, 0, 9, 9]}
    a1 = {"bbox": [0, 0, 5, 5], "run_frac": 0.5}
    a = {"Rgone": {"a4": a4, "_a4_mask": np.ones((2, 2), bool), "ring": "R", "frame": 7,
                   "untrusted": True},
         "Rgone2": {"a1": a1, "ring": "R", "frame": 9}}  # fmt: skip
    a_ok, b_ok, notes, pose = flags.confirm(
        None, flags.FlagsParams(), None, {}, rows, a, {}, AuditParams()
    )
    assert set(a_ok) == {"Rgone"} and notes == {"Rgone2": {"why": "not in the model"}}
    (e,) = flags.frame_entries(rows, a_ok, b_ok, {}, notes=notes)
    assert e["stem"] == "Rgone" and e["frame"] == 7 and e["flag_masks"]
    assert "_a4_mask" not in e["A"] and "left the frame out" in flags._reason(e)
