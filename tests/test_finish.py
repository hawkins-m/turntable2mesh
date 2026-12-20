"""Finishing stage (stages/finish.py): the TextureMesh RAM model and level choice, the working mesh,
the UV atlas, the colour bake, and the stage end to end with a fake OpenMVS and a fake Blender.

The geometry tests need the optional `finish` extra (Open3D, xatlas) and are skipped without it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_mesh import (  # noqa: F401 (fixtures)
    exported,
    fullres_project,  # noqa: F401 (fixture used by `exported`)
    openmvs,
)

from turntable2mesh.finish import objio
from turntable2mesh.stages import finish as FI
from turntable2mesh.stages import mesh

# --- synthetic meshes -------------------------------------------------------------------------


def icosphere(subdiv: int = 4, r: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    t = (1 + 5**0.5) / 2
    V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
         [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]  # fmt: skip
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
         [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
         [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]  # fmt: skip
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(subdiv):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int, cache: dict = cache) -> int:
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]

        nf = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        F = nf
    return np.array(V) * r, np.array(F, np.int64)


def box(ext=(4.0, 2.0, 1.0), n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """A closed box of the given extents, each side an n x n grid of quads (2 triangles each)."""
    Vs, Fs = [], []
    for axis in range(3):
        for sign in (-1, 1):
            u, v = [a for a in range(3) if a != axis]
            g = np.linspace(-0.5, 0.5, n + 1)
            uu, vv = np.meshgrid(g, g, indexing="ij")
            P = np.zeros((n + 1, n + 1, 3))
            P[..., axis] = 0.5 * sign
            P[..., u], P[..., v] = uu, vv
            base = sum(len(x) for x in Vs)
            Vs.append(P.reshape(-1, 3) * np.array(ext))
            idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1) + base
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            t1 = np.stack([a, b, c], -1).reshape(-1, 3)
            t2 = np.stack([a, c, d], -1).reshape(-1, 3)
            Fs.append(np.concatenate([t1, t2]))
    V = np.concatenate(Vs)
    F = np.concatenate(Fs)
    # weld duplicate corner/edge vertices
    key = np.round(V, 9)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V, F = V[first], inv.ravel()[F]
    # outward winding (the box is centred on the origin)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (n * V[F].mean(1)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


# --- the RAM model ------------------------------------------------------------------------------


def test_ram_model_matches_the_measured_peaks():
    wallet = [(9566, 6374)] * 583
    # level 1 measured 40.4 GiB (2026-12-09); level 0 stopped at 47.6 GiB, far short of its need
    assert FI.texture_ram_model(wallet, 1_327_285, 1, threads=32) == pytest.approx(40.4, abs=1.5)
    assert FI.texture_ram_model(wallet, 1_327_285, 0, threads=32) > 100
    # the figure at full size (267 views, 6000 x 4000, 0.37 M faces): 32.7 GiB measured
    fig = [(6000, 4000)] * 267
    assert FI.texture_ram_model(fig, 370_000, 0, threads=32) == pytest.approx(32.7, abs=1.5)
    # the old per-view model predicted 22.5 GiB for the wallet at level 1: the new one doesn't
    assert FI.texture_ram_model(wallet, 1_327_285, 1, threads=32) > 30


def test_level_size_halves_but_not_below_the_minimum():
    assert FI.level_size(9566, 6374, 0) == (9566, 6374)
    assert FI.level_size(9566, 6374, 1) == (4783, 3187)
    assert FI.level_size(1000, 800, 3) == (1000 // 1, 800)  # 500 < 640: no halving at all
    assert max(FI.level_size(2000, 1000, 5)) >= 640


def test_level_is_the_finest_that_fits_the_budget():
    wallet = [(9566, 6374)] * 583
    lv, rows = FI.choose_level(wallet, 1_327_285, budget_gib=60.6, threads=32)
    assert lv == 1 and rows[1]["predicted_gib"] * 1.1 <= 60.6 < rows[0]["predicted_gib"] * 1.1
    assert FI.choose_level(wallet, 1_327_285, budget_gib=25, threads=32)[0] == 2
    # a learned factor (a run that peaked above the model) pushes the choice coarser
    assert FI.choose_level(wallet, 1_327_285, budget_gib=60.6, threads=32, factor=1.4)[0] == 2
    small = [(6000, 4000)] * 267
    assert FI.choose_level(small, 370_000, budget_gib=60.6, threads=32)[0] == 0


def test_learned_factor_reads_only_finishing_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(mesh, "cache_root", lambda: tmp_path)
    assert FI.learned_factor() == 1.0
    rows = [{"stage": "mesh_texture", "peak_gib": 30, "size": 11.2},
            {"stage": "finish_texture", "model_gib": 40.0, "peak_gib": 44.0},
            {"stage": "finish_texture", "model_gib": 40.0, "peak_gib": 38.0}]  # fmt: skip
    (tmp_path / FI.RAM_LOG).write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    assert FI.learned_factor() == pytest.approx(1.1)


def test_on_demand_model_matches_the_loader_runs_and_picks_level_0():
    wallet = [(9566, 6374)] * 583
    # the all-views model is unchanged by the on-demand option being off
    assert FI.texture_ram_model(wallet, 1_327_285, 1, threads=32, on_demand=False) == (
        FI.texture_ram_model(wallet, 1_327_285, 1, threads=32)
    )
    # measured with the on-demand build (2026-12-09): the model is at or above each peak,
    # within 4 GiB
    for views, faces, lv, th, peak in (
        (wallet, 1_327_285, 1, 32, 18.2),
        (wallet, 1_327_285, 0, 8, 17.3),
        ([(6022, 4024)] * 267, 373_862, 0, 32, 19.1),
    ):
        m = FI.texture_ram_model(views, faces, lv, th, on_demand=True)
        assert peak <= m <= peak + 4, (lv, th, m)
    # the number of views no longer matters, only the largest view
    od0 = FI.texture_ram_model(wallet, 1_327_285, 0, 32, True)
    assert FI.texture_ram_model(wallet[:50], 1_327_285, 0, 32, True) == pytest.approx(od0)
    assert od0 < FI.texture_ram_model(wallet, 1_327_285, 0, threads=32) / 2
    # on this machine (60.6 GiB) the wallet goes to level 0 with the new build, with fewer threads
    # (its output does not depend on them); level 1 at all threads without it
    lv, rows = FI.choose_level(wallet, 1_327_285, budget_gib=60.6, threads=32, on_demand=True)
    assert lv == 0 and 4 <= rows[0]["threads"] < 32
    assert rows[0]["predicted_gib"] * 1.1 <= 60.6 and rows[1]["threads"] == 32
    assert FI.choose_level(wallet, 1_327_285, budget_gib=60.6, threads=32)[0] == 1
    assert "threads" not in FI.choose_level(wallet, 1_327_285, budget_gib=60.6, threads=32)[1][0]
    # too little memory even at the fewest threads: a coarser level
    lv, rows = FI.choose_level(wallet, 1_327_285, budget_gib=10, threads=32, on_demand=True)
    assert lv >= 1 and rows[0]["threads"] == FI.MIN_ON_DEMAND_THREADS


def test_on_demand_runs_learn_their_own_factor(tmp_path, monkeypatch):
    monkeypatch.setattr(mesh, "cache_root", lambda: tmp_path)
    od = {"stage": "finish_texture", "loader": "on-demand", "model_gib": 20.0, "peak_gib": 26.0}
    rows = [{"stage": "finish_texture", "model_gib": 40.0, "peak_gib": 44.0}, od]
    (tmp_path / FI.RAM_LOG).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert FI.learned_factor() == pytest.approx(1.1)
    assert FI.learned_factor("on-demand") == pytest.approx(1.3)


def test_on_demand_build_is_detected_from_its_help(tmp_path):
    for listed in (False, True):
        d = tmp_path / str(listed)
        d.mkdir()
        t = d / "TextureMesh"
        flag = "  --on-demand-images arg (=0)  load each image only while needed" if listed else ""
        t.write_text(f"#!/bin/sh\necho 'OpenMVS x64 v2.4.0'\necho '{flag}'\n")
        t.chmod(0o755)
        assert FI.texture_on_demand(d) is listed
    assert FI.texture_on_demand(tmp_path / "missing") is False


def test_texture_args_never_use_virtual_faces():
    a = FI.texture_args(1, Path("/x/refined.ply"), True, 0)
    assert a[a.index("--virtual-face-images") + 1] == "0"
    assert a[a.index("--resolution-level") + 1] == "1"
    assert "--global-seam-leveling" in a and a[a.index("-i") + 1] == "dense.mvs"
    assert FI.ON_DEMAND_FLAG not in a  # only with a build that has it
    b = FI.texture_args(0, Path("/x/refined.ply"), True, 0, on_demand=True)
    assert b[b.index(FI.ON_DEMAND_FLAG) + 1] == "1"
    assert b[: len(a)] == FI.texture_args(0, Path("/x/refined.ply"), True, 0)


# --- geometry (the finish extra) --------------------------------------------------------------


def test_ply_and_obj_round_trip(tmp_path):
    V, F = icosphere(2)
    objio.save_ply(tmp_path / "s.ply", V, F)
    m = objio.load_ply(tmp_path / "s.ply")
    assert np.allclose(m.V, V, atol=1e-6) and np.array_equal(m.F, F)
    VT = np.random.default_rng(0).random((len(V), 2))
    objio.save_obj(tmp_path / "s.obj", V, F, VT, F, "colour.png", "normal.png")
    o = objio.load_obj(tmp_path / "s.obj")
    assert o.has_uvs and np.allclose(o.VT, VT, atol=1e-6) and np.array_equal(o.FT, F)
    assert o.textures == [tmp_path / "colour.png"]
    assert "norm normal.png" in (tmp_path / "s.mtl").read_text()


def test_obj_with_several_textures_keeps_each_faces_material(tmp_path):
    (tmp_path / "t.mtl").write_text("newmtl a\nmap_Kd a.png\nnewmtl b\nmap_Kd b.png\n")
    (tmp_path / "t.obj").write_text(
        "mtllib t.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\n"
        "usemtl a\nf 1/1 2/2 3/3\nusemtl b\nf 2/2 4/4 3/3\n"
    )
    m = objio.load_obj(tmp_path / "t.obj")
    assert list(m.face_mat) == [0, 1] and [t.name for t in m.textures] == ["a.png", "b.png"]


def test_working_mesh_decimates_drops_small_pieces_and_keeps_holes():
    pytest.importorskip("open3d")
    from turntable2mesh.finish import workmesh

    V, F = icosphere(5)  # 20,480 faces
    keep = V[F].mean(1)[:, 2] < 0.9  # cut a cap off: a hole
    F = F[keep]
    v2, f2 = icosphere(2, r=0.05)  # 320-face loose piece
    V = np.vstack([V, v2 + [3, 0, 0]])
    F = np.vstack([F, f2 + len(V) - len(v2)])
    Vw, Fw, st = workmesh.make_working_mesh(V, F, target_faces=3000, min_piece_faces=1000)
    assert 2500 <= len(Fw) <= 3000
    assert st["pieces_removed"] == [320] or st["faces_removed_in_pieces"] > 0
    assert np.all(Vw[:, 0] < 2)  # the loose piece is gone
    assert st["boundary_edges"] > 0  # the hole is still there
    assert st["distance_to_full"]["max"] < 0.05


def test_unwrap_one_atlas_axis_aligned_islands():
    pytest.importorskip("xatlas")
    pytest.importorskip("open3d")
    from turntable2mesh.finish import uvs

    V, F = box((4.0, 2.0, 1.0), n=6)
    Vo, Fo, VT, s, meta = uvs.unwrap(V, F, size=512, padding=4)
    assert len(Fo) == len(F) and np.allclose(Vo[Fo], V[F])  # same faces, same order
    assert VT.min() >= 0 and VT.max() <= 1
    assert s["islands"] >= 6 and s["fill"] > 0.3
    assert np.all(meta["face_class"] == 0)  # every face of a box is outer
    # each side is one island with the long axis (x, or y on the x ends) along +U
    assert s["axis_rule_max_deg_largest_islands"] < 1.0
    # texels are square-ish and alike on every outer face
    assert s["texel_outer_p95"] < 1.2 * s["texel_outer"]


def test_unwrap_puts_interior_surfaces_at_lower_density():
    pytest.importorskip("xatlas")
    from turntable2mesh.finish import uvs

    Vo_, Fo_ = box((4.0, 4.0, 4.0), n=6)
    Vi, Fi = box((2.0, 2.0, 2.0), n=6)  # a box inside a box, facing outward: fully enclosed
    V = np.vstack([Vo_, Vi])
    F = np.vstack([Fo_, Fi + len(Vo_)])
    _, _, _, s, meta = uvs.unwrap(V, F, size=512, padding=4, interior_scale=0.5)
    assert set(np.unique(meta["face_class"])) == {0, 1}
    assert s["texel_interior"] == pytest.approx(2 * s["texel_outer"], rel=0.15)


def grid(nx: int, ny: int, w: float = 1.0, h: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """A flat nx x ny quad grid in z = 0, two triangles per quad, counter-clockwise."""
    x, y = np.meshgrid(np.linspace(0, w, nx + 1), np.linspace(0, h, ny + 1))
    V = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    i = np.arange(nx * ny)
    a = (i // nx) * (nx + 1) + i % nx
    F = np.concatenate(
        [np.stack([a, a + 1, a + nx + 2], 1), np.stack([a, a + nx + 2, a + nx + 1], 1)]
    )
    return V, F


def test_lscm_with_pins_reproduces_a_flat_patch():
    pytest.importorskip("scipy")
    from turntable2mesh.finish import uvtidy

    V, F = grid(6, 4, 3.0, 2.0)
    uv = uvtidy.lscm(V, F, {0: V[0, :2], len(V) - 1: V[-1, :2]})
    assert np.allclose(uv, V[:, :2], atol=1e-6)


def test_sliver_joins_its_neighbour_without_moving_it():
    pytest.importorskip("scipy")
    from turntable2mesh.finish import uvtidy
    from turntable2mesh.finish.workmesh import face_components

    V, F = grid(20, 20, 1.0, 1.0)
    # split off the top row as its own chart (thin sliver), placed elsewhere in UV
    top = V[F].mean(1)[:, 1] > 0.95
    vmap = np.arange(len(V))
    Fo = F.copy()
    sv = np.unique(F[top])
    new = {v: len(vmap) + i for i, v in enumerate(sv)}
    vmap = np.concatenate([vmap, sv])
    Fo[top] = np.vectorize(new.get)(F[top])
    UV = V[vmap, :2].copy()
    UV[len(V) :] = UV[len(V) :] * [1, -1] + [5.0, 0]  # the sliver mirrored and moved away
    assert face_components(Fo, len(vmap)).max() == 1
    big_before = UV[np.unique(Fo[~top])].copy()
    vm2, F2, UV2, c = uvtidy.merge_slivers(
        V, vmap, Fo, UV, np.ones(len(F)), thin_ratio=0.2, thin_frac=0.1
    )
    assert c["merged"] == 1 and face_components(F2, len(vm2)).max() == 0
    assert np.all(vm2[F2] == F)  # same faces, same order
    assert np.allclose(UV2[F2], V[F][:, :, :2], atol=1e-6)  # the sliver now continues the plane
    assert np.allclose(np.sort(UV2[np.unique(F2[~top])], axis=0), np.sort(big_before, axis=0))


def test_curved_strip_is_laid_straight():
    pytest.importorskip("scipy")
    from turntable2mesh.finish import uvtidy

    # a flat half ring (radius 1 to 1.06): conformal UVs follow the arc
    na, nr = 120, 3
    t, r = np.meshgrid(np.linspace(0, np.pi, na + 1), np.linspace(1.0, 1.06, nr + 1))
    V = np.stack(
        [r.ravel() * np.cos(t.ravel()), r.ravel() * np.sin(t.ravel()), np.zeros(t.size)], 1
    )
    _, F = grid(na, nr)
    UV = V[:, :2].copy()
    UV2, mask, c = uvtidy.straighten_strips(V, F, UV)
    assert c["straightened"] == 1 and mask.all()
    # the strip now spans its arc length along U and its width along V
    span = UV2.max(0) - UV2.min(0)
    assert abs(span[0] - np.pi * 1.03) < 0.05 * np.pi and span[1] < 0.1
    a0 = uvtidy._signed_area(UV, F)
    a1 = uvtidy._signed_area(UV2, F)
    assert np.all(np.sign(a1) == np.sign(a0))


def test_unwrap_with_tidy_keeps_faces_and_never_adds_islands():
    pytest.importorskip("xatlas")
    pytest.importorskip("open3d")
    from turntable2mesh.finish import uvs

    V, F = icosphere(4)
    _, _, _, s0, _ = uvs.unwrap(V, F, size=512, padding=4)
    Vo, Fo, VT, s1, _ = uvs.unwrap(V, F, size=512, padding=4, tidy_uvs=True)
    assert len(Fo) == len(F) and np.allclose(Vo[Fo], V[F])
    assert s1["islands"] <= s0["islands"] and s1["tidy"]["islands_after"] == s1["islands"]
    assert VT.min() >= 0 and VT.max() <= 1


def test_bake_transfers_the_source_colours():
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from turntable2mesh.finish import bake, uvs

    V, F = box((2.0, 2.0, 2.0), n=4)
    n, _ = uvs.face_normals_areas(V, F)
    side = np.argmax(np.abs(n), 1) * 2 + (n[np.arange(len(F)), np.argmax(np.abs(n), 1)] > 0)
    cols = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255],
                     [255, 0, 255]], np.uint8)  # fmt: skip
    # source: a 6 x 1 strip texture, each side's faces mapped inside its own cell
    import tempfile

    d = Path(tempfile.mkdtemp())
    strip = np.repeat(np.repeat(cols[None], 64, 0), 64, 1)  # 64 x 384
    Image.fromarray(strip).save(d / "src.png")
    VT = np.zeros((len(F) * 3, 2))
    for f in range(len(F)):
        c = (side[f] + 0.5) / 6
        VT[3 * f : 3 * f + 3] = [[c - 0.02, 0.4], [c + 0.02, 0.4], [c, 0.6]]
    src = objio.Mesh(V, F, VT, np.arange(len(F) * 3).reshape(-1, 3), np.zeros(len(F), np.int64),
                     [d / "src.png"])  # fmt: skip
    Vo, Fo, VTw, _, _ = uvs.unwrap(V, F, size=256, padding=4)
    work = objio.Mesh(Vo, Fo, VTw, Fo)
    info = bake.bake_colour(src, work, 256, d / "out.png")
    out = np.asarray(Image.open(d / "out.png"))
    assert info["distance_to_source"]["max"] < 1e-4
    rr, cc, ft, _ = bake.rasterise(VTw, Fo, 256)
    got = out[rr, cc].astype(int)
    want = cols[side[ft]].astype(int)
    assert np.mean(np.abs(got - want).max(1) < 8) > 0.97


def test_bake_never_samples_unseen_faces():
    """OpenMVS maps faces no photo saw to one point of empty colour; a nearer unseen layer must not
    colour the working atlas (the orange speck on the wallet's rounded end)."""
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    import tempfile

    from turntable2mesh.finish import bake, uvs

    V, F = box((2.0, 2.0, 2.0), n=4)
    d = Path(tempfile.mkdtemp())
    strip = np.zeros((64, 128, 3), np.uint8)
    strip[:, :64] = [40, 120, 200]  # the textured surface
    strip[:, 64:] = [255, 127, 39]  # OpenMVS's empty colour
    Image.fromarray(strip).save(d / "src.png")
    top = np.nonzero(V[F].mean(1)[:, 2] > 0.99)[0]
    Vu = V * 1.0005  # an unseen layer just outside the textured surface, on the top side only
    Fu = F[top] + len(V)
    VT = np.vstack([np.tile([[0.2, 0.4], [0.3, 0.4], [0.25, 0.6]], (len(F), 1)), [[0.75, 0.5]]])
    FT = np.vstack([np.arange(len(F) * 3).reshape(-1, 3), np.full((len(Fu), 3), len(F) * 3)])
    src = objio.Mesh(np.vstack([V, Vu]), np.vstack([F, Fu]), VT, FT,
                     np.zeros(len(F) + len(Fu), np.int64), [d / "src.png"])  # fmt: skip
    Vo, Fo, VTw, _, _ = uvs.unwrap(V * 1.001, F, size=256, padding=4)  # working mesh outside both
    info = bake.bake_colour(src, objio.Mesh(Vo, Fo, VTw, Fo), 256, d / "out.png")
    assert info["untextured_source_faces"] == len(Fu)
    out = np.asarray(Image.open(d / "out.png")).astype(int)
    rr, cc, ft, _ = bake.rasterise(VTw, Fo, 256)
    got = out[rr, cc]
    assert np.mean(np.abs(got - [40, 120, 200]).max(1) < 8) > 0.97
    assert not np.any(np.abs(got - [255, 127, 39]).max(1) < 60)


# --- the stage, end to end -------------------------------------------------------------------

FAKE_TEXTUREMESH = r"""#!{py}
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, {src!r})
from turntable2mesh.finish import objio
from PIL import Image
print("OpenMVS x64 v2.4.0")
a = sys.argv[1:]
if "--help" in a:
    print({help!r})
    sys.exit(0)
opt = lambda k: a[a.index(k) + 1] if k in a else None
w = Path(opt("-w"))
(w / "args.TextureMesh.txt").write_text(" ".join(a))
m = objio.load_ply(Path(opt("-m")))
# planar projection along z: u, v from x, y; colour = a smooth gradient
lo, hi = m.V.min(0), m.V.max(0)
VT = (m.V[:, :2] - lo[:2]) / (hi[:2] - lo[:2])
objio.save_obj(w / "textured.obj", m.V, m.F, VT, m.F, "textured_material_00_map_Kd.png")
n = 128 >> int(opt("--resolution-level"))  # a coarser level: a smaller atlas
yy, xx = np.mgrid[0:n, 0:n] * (128 // n)
Image.fromarray(np.stack([xx * 2, yy * 2, xx + yy], -1).astype(np.uint8)).save(
    w / "textured_material_00_map_Kd.png")
"""

FAKE_BLENDER = r"""#!{py}
import sys
from PIL import Image
a = sys.argv
if "--version" in a:
    print("Blender 5.3.1"); sys.exit(0)
r = a[a.index("--") + 1:]
Image.new("RGB", (int(r[3]), int(r[3])), (128, 128, 255)).save(r[2])
"""


@pytest.fixture
def finished_inputs(exported, openmvs, tmp_path, monkeypatch):  # noqa: F811
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    mesh.run(exported)
    od = mesh.out_dir(exported, "nearest")
    V, F = icosphere(4, r=1.0)
    objio.save_ply(od / "refined.ply", V, F)  # a real full mesh in place of the fake one
    tm = openmvs / "TextureMesh"
    src = str(Path(FI.__file__).parents[2])
    tm.write_text(FAKE_TEXTUREMESH.format(py=sys.executable, src=src, help=""))
    bl = tmp_path / "blender"
    bl.write_text(FAKE_BLENDER.format(py=sys.executable))
    bl.chmod(0o755)
    exported.config.setdefault("binaries", {})["blender"] = str(bl)
    monkeypatch.setenv("T2M_FAKE_TOTAL_RAM_GB", "64")
    monkeypatch.setenv("T2M_FAKE_FREE_RAM_GB", "60")
    return exported


def _hashes(d):
    return {p.relative_to(d): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_stage_writes_its_own_export_and_leaves_the_mesh_export(finished_inputs):
    proj = finished_inputs
    before = _hashes(mesh.root_dir(proj))
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4)
    res = FI.run(proj, p)
    assert [r.stage for r in res] == list(FI.STAGES) and all(r.status == "done" for r in res)
    assert _hashes(mesh.root_dir(proj)) == before  # the mesh export is untouched
    od = FI.out_dir(proj, "nearest")
    for f in ("work.ply", "asset.obj", "asset.mtl", "colour.png", "normal.png", "uv_layout.png",
              "summary.json", "openmvs/textured.obj"):  # fmt: skip
        assert (od / f).exists(), f
    s = json.loads((od / "summary.json").read_text())
    assert set(s["files"]) >= {"mesh", "colour", "normal", "uv_layout", "openmvs_texture"}
    assert s["working_mesh"]["faces"] <= 1500 and s["uv"]["islands"] >= 1
    assert s["texture"]["level"] == 0 and s["texture"]["chosen"] == "RAM model"
    assert set(s["steps"]) == set(FI.STAGES)
    args = (od / "openmvs" / "args.TextureMesh.txt").read_text().split()
    assert args[args.index("--virtual-face-images") + 1] == "0"
    assert args[args.index("--resolution-level") + 1] == "0"
    assert Image.open(od / "colour.png").size == (256, 256)
    # the measured peak is recorded for the learned factor
    rec = (mesh.cache_root() / FI.RAM_LOG).read_text().splitlines()
    assert json.loads(rec[-1])["stage"] == "finish_texture"
    # a second run is all cached
    assert all(r.status == "cached" for r in FI.run(proj, p))
    # the mesh stage's own status still reads (finish manifests beside it)
    from turntable2mesh.core import status

    status.unit_states(proj)


def test_on_demand_build_gets_the_flag_and_its_own_key(finished_inputs, openmvs):  # noqa: F811
    proj = finished_inputs
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4)
    FI.run(proj, p)
    od = FI.out_dir(proj, "nearest")
    args = (od / "openmvs" / "args.TextureMesh.txt").read_text().split()
    assert FI.ON_DEMAND_FLAG not in args
    old = json.loads((od / "summary.json").read_text())["texture"]
    assert old.get("loader", "all-views") == "all-views"
    # the same project with a TextureMesh that lists the option: the texture is made again, with it
    tm = openmvs / "TextureMesh"
    src = str(Path(FI.__file__).parents[2])
    help_text = "  --on-demand-images arg (=0)  load each image"
    tm.write_text(FAKE_TEXTUREMESH.format(py=sys.executable, src=src, help=help_text))
    res = {r.stage: r.status for r in FI.run(proj, p)}
    assert res["finish_mesh"] == res["finish_uv"] == "cached" and res["finish_texture"] == "done"
    args = (od / "openmvs" / "args.TextureMesh.txt").read_text().split()
    assert args[args.index(FI.ON_DEMAND_FLAG) + 1] == "1"
    s = json.loads((od / "summary.json").read_text())["texture"]
    assert s["loader"] == "on-demand" and FI.ON_DEMAND_FLAG in s["args"]
    rec = json.loads((mesh.cache_root() / FI.RAM_LOG).read_text().splitlines()[-1])
    assert rec["loader"] == "on-demand"


def test_set_level_is_used_and_changes_only_the_texture_onward(finished_inputs):
    proj = finished_inputs
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4)
    FI.run(proj, p)
    res = FI.run(proj, p.model_copy(update={"texture_level": 2}))
    st = {r.stage: r.status for r in res}
    assert st["finish_mesh"] == st["finish_uv"] == "cached"
    assert st["finish_texture"] == st["finish_bake"] == "done"
    args = (FI.out_dir(proj, "nearest") / "openmvs" / "args.TextureMesh.txt").read_text().split()
    assert args[args.index("--resolution-level") + 1] == "2"


def test_supplied_mesh_keeps_its_uvs(finished_inputs, tmp_path):
    proj = finished_inputs
    V, F = icosphere(3, r=1.0)
    VT = np.stack([np.arctan2(V[:, 1], V[:, 0]) / (2 * np.pi) + 0.5, V[:, 2] * 0.5 + 0.5], 1)
    objio.save_obj(tmp_path / "mine.obj", V, F, VT, F, "x.png")
    p = FI.FinishParams(supplied_mesh=str(tmp_path / "mine.obj"), atlas_size=256)
    FI.run(proj, p)
    a = objio.load_obj(FI.out_dir(proj, "nearest") / "asset.obj")
    assert np.allclose(a.V, V, atol=1e-6) and np.array_equal(a.F, F)
    assert np.allclose(a.VT, VT, atol=1e-6) and np.array_equal(a.FT, F)
    s = json.loads((FI.out_dir(proj, "nearest") / "summary.json").read_text())
    assert s["uv"]["supplied"] is True and s["working_mesh"]["supplied_uvs"] is True


def test_needs_the_mesh_stage_first(fullres_project):  # noqa: F811
    with pytest.raises(FI.NeedsInput, match="mesh"):
        FI.run(fullres_project)


def test_on_demand_threads_stay_under_the_ram_target(monkeypatch):
    wallet = [(9504, 6336)] * 583
    full = FI.choose_level(wallet, 1_327_285, budget_gib=60.6, threads=32, on_demand=True)[1]
    lv, rows = FI.choose_level(
        wallet, 1_327_285, budget_gib=60.6, threads=32, on_demand=True, target_gib=30.3
    )
    assert lv == 0 and rows[0]["predicted_gib"] <= 30.3 < full[0]["predicted_gib"]
    assert rows[0]["threads"] < full[0]["threads"]
    # one more thread would pass the target
    assert FI.texture_ram_model(wallet, 1_327_285, 0, rows[0]["threads"] + 1, True) > 30.3
    # a target even the fewest threads can't meet at level 0: a coarser level
    assert FI.choose_level(wallet, 1_327_285, 60.6, 32, on_demand=True, target_gib=10)[0] >= 1
    # the all-views loader has no threads to trade: the target doesn't apply to it
    assert FI.choose_level(wallet, 1_327_285, 60.6, 32, target_gib=10)[0] == 1
    # the default: half the RAM, or the setting
    monkeypatch.setenv("T2M_FAKE_TOTAL_RAM_GB", "64")
    assert FI.ram_target(FI.FinishParams()) == 32
    assert FI.ram_target(FI.FinishParams(ram_target_gib=20)) == 20
    assert "ram_target_gib" not in FI.FinishParams(ram_target_gib=20).model_dump()
