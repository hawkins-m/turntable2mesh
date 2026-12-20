"""mesh_scale (DESIGN.md §4.8): object dimensions, the rim measured in the solve, markers, the
source order with its check, and the scaled mesh in latest.json. Synthetic cameras and shapes
only."""

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_mesh import exported, openmvs  # noqa: F401 (fixtures)

from turntable2mesh.colmap import geometry as G
from turntable2mesh.colmap.model import Image as MImage
from turntable2mesh.core.project import Project
from turntable2mesh.stages import mesh, scale

CAM = ("PINHOLE", 2000, 1500, [1800.0, 1800.0, 1000.0, 750.0])


def _look_at(c: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = target - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ c


def _ring(n: int, radius: float, height: float, axis_c: np.ndarray, rid: int = 0) -> list:
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n
        c = axis_c + np.array([radius * math.cos(a), radius * math.sin(a), height])
        R, t = _look_at(c, axis_c)
        out.append(MImage(id=rid * 100 + k, name=f"r{rid}_{k}.jpg", camera=1, R=R, t=t, n_obs=0))
    return out


def _ellipse(im, centre: np.ndarray, r: float) -> tuple[float, ...]:
    """The turntable top as the mask stage would give it: an ellipse fitted to the projected
    circle, in ellipse_r's parameters."""
    phi = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    pts = centre + r * np.column_stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)])
    u, v, _ = G.project(CAM, im.R, im.t, pts)
    (cx, cy), (w, h), ang = cv2.fitEllipse(np.column_stack([u, v]).astype(np.float32))
    return (cx, cy, w / 2, h / 2, 0.0, math.radians(ang))


def test_rim_measured_in_the_solve_from_two_rings():
    centre = np.array([0.3, -0.2, 0.1])  # the turntable top's centre; axis = z
    rings = []
    for rid, (rad, hgt) in enumerate([(4.0, 2.5), (4.5, 1.0)]):
        ims = _ring(24, rad, hgt, centre, rid)
        rings.append({"id": f"R{rid}", "images": ims, "ellipse": _ellipse(ims[0], centre, 0.8)})
    r = scale.fit_rim(rings, {1: CAM}, scale.ScaleParams())
    assert r["diameter"] == pytest.approx(1.6, rel=0.005)
    assert r["resid_px"] < 1.0 and r["axis_spread_deg"] < 0.01
    assert all(v["diameter"] == pytest.approx(1.6, rel=0.01) for v in r["rings"].values())


def test_rim_needs_registered_frames_and_an_ellipse():
    ims = _ring(4, 4.0, 2.0, np.zeros(3))
    assert "error" in scale.fit_rim([{"id": "R", "images": ims, "ellipse": None}], {1: CAM},
                                    scale.ScaleParams())  # fmt: skip
    ims = _ring(12, 4.0, 2.0, np.zeros(3))
    assert "error" in scale.fit_rim([{"id": "R", "images": ims, "ellipse": None}], {1: CAM},
                                    scale.ScaleParams())  # fmt: skip


def test_marker_corners_give_the_scale():
    class Layout:
        marker_size_mm = 20.0
        corners = {
            i: np.array([[0, 0], [20, 0], [20, 20], [0, 20]], float)
            + 100 * np.array([math.cos(i), math.sin(i)])
            for i in range(6)
        }

    true = 250.0  # mm per solve unit
    ims = _ring(16, 4.0, 2.0, np.zeros(3))
    px = 2.0  # camera px per proxy px
    obs = {}
    for im in ims:
        o = {}
        for mid, c in Layout.corners.items():
            X = np.column_stack([c / true, np.zeros(4)])
            u, v, _ = G.project(CAM, im.R, im.t, X)
            o[mid] = (np.column_stack([u, v]) / px).tolist()
        obs[im.name[:-4]] = o
    images = {im.name[:-4]: im for im in ims}
    r = scale.marker_scale(obs, images, {1: CAM}, Layout, px)
    assert r["scale"] == pytest.approx(true, rel=1e-4) and r["corners"] == 24


def test_oriented_extents_of_a_turned_box():
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.5, 0.5, (5000, 3)) * [2.1, 1.3, 0.45]
    a, b = 0.7, 0.4
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    ext = scale.oriented_extents(p @ (Rz @ Rx).T + [5, -3, 2])
    assert ext == pytest.approx([0.45, 1.3, 2.1], rel=0.01)


def test_boxes_oriented_against_axis_aligned_on_a_turned_box():
    rng = np.random.default_rng(1)
    p = rng.uniform(-0.5, 0.5, (8000, 3)) * [0.4, 1.1, 2.0]
    a = math.radians(6.0)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # long axis along x, then turned 6 deg
    b = scale.mesh_boxes(p @ (Rz @ Ry).T + [3, 1, -2], scale=100.0)
    assert b["oriented"]["extents_solve"] == pytest.approx([0.4, 1.1, 2.0], rel=0.01)
    assert b["pca"]["extents_solve"] == pytest.approx([0.4, 1.1, 2.0], rel=0.02)
    assert b["oriented"]["extents_mm"] == pytest.approx([40.0, 110.0, 200.0], rel=0.01)
    # the axis-aligned box of the same points is wider: 1.1 cos 6 + 2.0 sin 6
    assert b["axis_aligned"]["extents_solve"][1] == pytest.approx(1.303, rel=0.01)
    assert b["turn_deg"] == pytest.approx(6.0, abs=0.3)
    long_axis = np.abs(b["oriented"]["axes"][-1])
    assert long_axis == pytest.approx([math.cos(a), math.sin(a), 0], abs=0.01)


def test_one_length_is_compared_with_the_longest_axis():
    r = scale.dimension_ratios([205.0], np.array([0.3, 0.8, 1.6]))
    assert len(r["axes"]) == 1 and r["spread_pct"] is None and r["out_of_line"] is None
    assert r["axes"][0]["mesh_solve"] == 1.6
    assert r["axes"][0]["factor"] == pytest.approx(205.0 / 1.6)


def test_three_lengths_name_the_axis_out_of_line():
    ext = np.array([0.4, 1.0, 2.0])  # true scale 100 mm per unit
    good = scale.dimension_ratios([200.0, 100.0, 40.0], ext)
    assert good["spread_pct"] == pytest.approx(0.0) and good["out_of_line"] is None
    bad = scale.dimension_ratios([200.0, 112.0, 40.0], ext)
    assert bad["spread_pct"] == pytest.approx(12.0) and bad["out_of_line"] == 112.0
    two = scale.dimension_ratios([200.0, 112.0], ext)  # two lengths can't say which is wrong
    assert two["spread_pct"] > 2.0 and two["out_of_line"] is None
    assert [a["mesh_solve"] for a in two["axes"]] == [2.0, 1.0]


def test_outline_found_full_partial_and_collapsed():
    el = (500.0, 400.0, 300.0, 120.0, 0.0, math.radians(10))
    phi = np.linspace(0, 2 * math.pi, 90, endpoint=False)
    c, s = math.cos(el[5]), math.sin(el[5])
    x, y = el[2] * np.cos(phi), el[3] * np.sin(phi)
    u, v = el[0] + x * c - y * s, el[1] + x * s + y * c
    z = np.ones_like(u)
    assert scale.outline_found(el, u, v, z, 3.0) == pytest.approx(1.0)
    assert scale.outline_found(el, u[:45], v[:45], z[:45], 3.0) == pytest.approx(0.5, abs=0.04)
    centre = np.full_like(u, el[0]), np.full_like(v, el[1])
    assert scale.outline_found(el, *centre, z, 3.0) == 0.0
    assert scale.outline_found(el, u, v, -z, 3.0) == 0.0  # behind the camera


def test_rim_limits():
    p = scale.ScaleParams()
    assert scale.rim_problem({"resid_frac": 0.015, "outline_frac": 0.6}, p) is None
    assert "residual" in scale.rim_problem({"resid_frac": 0.026, "outline_frac": 0.6}, p)
    assert "outline" in scale.rim_problem({"resid_frac": 0.015, "outline_frac": 0.4}, p)


def test_dimension_comparison_three_or_largest_only():
    three = scale.compare_dimensions([45.0, 210.0, 120.0], np.array([46.0, 121.0, 210.0]))
    assert [c["given_mm"] for c in three] == [210.0, 120.0, 45.0]
    assert three[2]["difference_pct"] == pytest.approx(2.22, abs=0.01)
    one = scale.compare_dimensions([210.0, 45.0], np.array([46.0, 121.0, 207.9]))
    assert len(one) == 1 and one[0]["difference_pct"] == pytest.approx(-1.0)


def test_object_dimensions_setting(tmp_path, isolated_config):
    (tmp_path / "ph").mkdir()
    proj = Project.create(tmp_path / "p", tmp_path / "ph")
    assert proj.object_dimensions() == []
    proj.meta["object"] = {"dimensions": ["21 cm"]}
    assert proj.object_dimensions() == [{"text": "21 cm", "mm": 210.0}]
    proj.meta["object"] = {"dimensions": "8.25 in"}
    assert proj.object_dimensions()[0]["mm"] == pytest.approx(209.55)
    for bad in (["21"], ["1 cm"] * 4, 21):
        proj.meta["object"] = {"dimensions": bad}
        with pytest.raises(ValueError):
            proj.object_dimensions()


def _set(proj: Project, **tables) -> Project:
    proj.meta |= tables
    proj.save_meta()
    return Project.open(proj.root)


def test_mesh_without_a_source_stays_in_solve_units(exported, openmvs):  # noqa: F811
    mesh.run(exported)
    latest = json.loads((mesh.root_dir(exported) / "latest.json").read_text())
    assert latest["units"] == "solve" and latest["scale_source"] == "none"
    rep = json.loads((mesh.out_dir(exported, "nearest") / "scale.json").read_text())
    assert rep["scale_factor"] is None and "error" in rep["rim"]
    assert not (mesh.out_dir(exported, "nearest") / scale.SCALED).exists()


def test_object_length_scales_the_mesh_and_reaches_latest(exported, openmvs):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]})
    res = mesh.run(proj)
    s = res[-1].summary
    assert res[-1].stage == "mesh_scale" and s["units"] == "mm" and s["scale_source"] == "object"
    od = mesh.out_dir(proj, "nearest")
    v = scale.obj_vertices(od / scale.SCALED)
    v0 = scale.obj_vertices(od / "textured.obj")
    assert np.allclose(v, v0 * s["scale_factor"], atol=1e-5)
    assert s["extents_mm"][-1] == pytest.approx(210.0)
    assert (od / scale.SCALED).read_text().startswith("mtllib textured.mtl")
    latest = json.loads((mesh.root_dir(proj) / "latest.json").read_text())
    assert latest["units"] == "mm" and latest["scale_source"] == "object"
    assert latest["mesh"].endswith(scale.SCALED) and latest["mesh_solve"].endswith("textured.obj")
    # changing only the dimensions re-runs only the scale stage
    proj = _set(proj, object={"dimensions": ["20 cm"]})
    res = mesh.run(proj)
    assert [r.status for r in res] == ["cached"] * 5 + [
        "done"
    ]  # import..texture (refine on), scale


def test_turntable_first_object_as_check_with_warning(exported, openmvs, monkeypatch):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]}, turntable={"diameter": "190.5 mm"})
    mesh.run(proj)
    v = scale.obj_vertices(mesh.out_dir(proj, "nearest") / "textured.obj")
    longest = scale.oriented_extents(v)[-1]
    # a rim that makes the turntable scale 5 % above the object's
    rim_d = 190.5 / (210.0 / longest * 1.05)
    monkeypatch.setattr(scale, "measure_rim", lambda *a, **k: {"diameter": rim_d, "sides": {}})
    r = scale.run(proj, force=True)
    s = r.summary
    assert s["scale_source"] == "turntable" and s["check_source"] == "object"
    assert s["check_difference_pct"] == pytest.approx(100 * (1 / 1.05 - 1), abs=0.01)
    assert any("differs from turntable" in w for w in r.warnings)
    assert s["rim_diameter_mm"] == pytest.approx(190.5, abs=0.1)


def _report(proj: Project) -> dict:
    return json.loads((mesh.out_dir(proj, "nearest") / "scale.json").read_text())


def test_a_crashing_source_still_writes_the_report(exported, openmvs, monkeypatch):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]}, turntable={"diameter": "19 cm"})
    mesh.run(proj)

    def boom(*a, **k):
        raise ZeroDivisionError("float division by zero")

    monkeypatch.setattr(scale, "measure_rim", boom)
    r = scale.run(proj, force=True)
    rep = _report(proj)
    assert r.summary["scale_source"] == "object" and rep["units"] == "mm"
    tt = rep["sources"]["turntable"]
    assert tt["status"] == "rejected" and "ZeroDivisionError" in tt["reason"]
    assert tt["factor"] is None
    assert rep["sources"]["object"]["status"] == "used"
    assert (mesh.out_dir(proj, "nearest") / scale.SCALED).exists()


def test_every_source_failing_writes_a_report_in_solve_units(exported, openmvs, monkeypatch):  # noqa: F811
    proj = _set(exported, turntable={"diameter": "19 cm"})
    mesh.run(proj)
    monkeypatch.setattr(scale, "measure_rim", lambda *a, **k: 1 / 0)
    r = scale.run(proj, force=True)
    rep = _report(proj)
    assert r.summary["units"] == "solve" and rep["scale_source"] == "none"
    assert rep["sources"]["turntable"]["status"] == "rejected"
    assert not (mesh.out_dir(proj, "nearest") / scale.SCALED).exists()


def test_bad_object_dimension_is_reported_not_raised(exported, openmvs):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21"]})
    mesh.run(proj)
    rep = _report(proj)
    assert rep["sources"]["object"]["status"] == "rejected" and rep["units"] == "solve"


def test_rejected_rim_falls_back_and_reports_its_factor(exported, openmvs, monkeypatch):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]}, turntable={"diameter": "19 cm"})
    mesh.run(proj)
    rim = {"error": "side B: median residual 2.6 % of the ellipse half-width (limit 2.0 %)",
           "sides": {}, "rejected_diameter": 1.6}  # fmt: skip
    monkeypatch.setattr(scale, "measure_rim", lambda *a, **k: rim)
    r = scale.run(proj, force=True)
    rep = _report(proj)
    assert r.summary["scale_source"] == "object" and r.summary["check_source"] is None
    tt = rep["sources"]["turntable"]
    assert tt["status"] == "rejected" and "residual" in tt["reason"]
    assert tt["factor"] == pytest.approx(190.0 / 1.6)
    assert tt["difference_pct"] == pytest.approx(
        100 * (tt["factor"] / rep["sources"]["object"]["factor"] - 1), abs=0.01
    )
    assert r.summary["source_status"] == {"turntable": "rejected", "object": "used"}
    assert any("turntable" in w and "residual" in w for w in r.warnings)


def test_summary_reports_both_boxes(exported, openmvs):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]})
    mesh.run(proj)
    s = json.loads((mesh.out_dir(proj, "nearest") / "summary.json").read_text())
    assert {"axis_aligned", "pca", "oriented", "turn_deg"} <= set(s["boxes"])
    assert s["boxes"]["oriented"]["extents_mm"][-1] == pytest.approx(210.0, abs=0.1)
