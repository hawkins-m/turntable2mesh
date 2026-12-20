"""The finishing stage's watertight option (finish/holefill.py and its use in the UVs, the bake, the
normal map and the stage): every hole closed with a smooth patch, original vertices unmoved, patch
faces in islands of their own, coloured from their surroundings, flat in the normal map; and with
the option off, nothing changes.

The hole filling needs only numpy and scipy; the UV, bake and stage tests need the optional
`finish` extra (Open3D, xatlas) and are skipped without it."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_finish import (  # noqa: F401 (fixtures)
    box,
    exported,
    finished_inputs,
    fullres_project,
    icosphere,
    openmvs,
)

from turntable2mesh.finish import holefill, objio
from turntable2mesh.stages import finish as FI
from turntable2mesh.stages import mesh


def holed_sphere(caps=((0, 0, 1, 0.45), (1, 0, 0, 0.25))) -> tuple[np.ndarray, np.ndarray, int]:
    """(V, F, faces removed): an icosphere with a cap of faces cut away around each (x, y, z, r)."""
    V, F = icosphere(4, r=1.0)
    cen = V[F].mean(1)
    cut = np.zeros(len(F), bool)
    for x, y, z, r in caps:
        cut |= np.linalg.norm(cen - np.array([x, y, z], float), axis=1) < r
    keep = F[~cut]
    used = np.unique(keep)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    return V[used], remap[keep], int(cut.sum())


# --- hole filling --------------------------------------------------------------------------------


def test_fill_closes_every_hole_and_never_moves_the_original_surface():
    V, F, _ = holed_sphere()
    before = holefill.topology(V, F)
    assert before["boundary_edges"] > 0 and not before["closed_manifold"]
    assert len(holefill.boundary_loops(F)) == 2
    V2, F2, filled, st = holefill.fill_holes(V, F)
    after = holefill.topology(V2, F2)
    assert after["closed_manifold"] and after["pieces"] == 1 and after["boundary_edges"] == 0
    assert np.array_equal(V2[: len(V)], V) and np.array_equal(F2[: len(F)], F)
    assert filled.sum() == len(F2) - len(F) and not filled[: len(F)].any()
    assert st["loops_filled"] == 2 and st["vertices_added"] > 0
    # the patches follow the sphere: new vertices stay close to radius 1 (a flat fill of the larger
    # cap would sit about 0.1 inside)
    r = np.linalg.norm(V2[len(V) :], axis=1)
    assert np.abs(r - 1).max() < 0.03
    # no fold: every patch face points outward like the sphere around it
    P = V2[F2[filled]]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    assert ((n * P.mean(1)).sum(1) > 0).all()


def test_fill_on_a_closed_mesh_changes_nothing():
    V, F = icosphere(2)
    V2, F2, filled, st = holefill.fill_holes(V, F)
    assert np.array_equal(V2, V) and np.array_equal(F2, F)
    assert not filled.any() and st["loops_filled"] == 0


def test_holes_that_touch_at_a_vertex_are_two_loops_and_both_close():
    V, F = box((2.0, 2.0, 2.0), n=4)
    # two faces of the top side that meet at one corner only
    top = np.nonzero(V[F].mean(1)[:, 2] > 0.99)[0]
    c = V[F[top]].mean(1)
    a = top[np.argmin(np.linalg.norm(c[:, :2] - [-0.3, -0.3], axis=1))]
    shared = set(F[a])
    b = next(f for f in top if f != a and len(shared & set(F[f])) == 1)
    Fh = np.delete(F, [a, b], axis=0)
    loops = holefill.boundary_loops(Fh)
    assert len(loops) == 2 and all(len(lp) == 3 for lp in loops)
    assert holefill.topology(V, Fh)["nonmanifold_vertices"] == 1
    V2, F2, _, _ = holefill.fill_holes(V, Fh)
    assert holefill.topology(V2, F2)["closed_manifold"]


def test_topology_finds_open_non_manifold_and_flipped_meshes():
    V, F = icosphere(1)
    assert holefill.topology(V, F)["closed_manifold"]
    flipped = F.copy()
    flipped[0] = flipped[0][::-1]
    t = holefill.topology(V, flipped)
    assert t["misoriented_edges"] == 3 and not t["closed_manifold"]
    # a fin: a third face on an edge
    Vf = np.vstack([V, [[3.0, 3.0, 3.0]]])
    Ff = np.vstack([F, [[F[0, 0], F[0, 1], len(V)]]])
    t = holefill.topology(Vf, Ff)
    assert t["nonmanifold_edges"] == 1 and not t["closed_manifold"]
    # two pieces
    t = holefill.topology(np.vstack([V, V + 5]), np.vstack([F, F + len(V)]))
    assert t["pieces"] == 2 and t["closed_manifold"]


def test_least_area_triangulation_avoids_existing_edges():
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    free = holefill.triangulate_loop(P)
    assert len(free) == 2
    # forbid the diagonal 0-2: the other one (1-3) is used
    tris = holefill.triangulate_loop(P, {(0, 2)})
    used = {tuple(sorted(e)) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}
    assert (1, 3) in used and (0, 2) not in used


# --- UVs, bake and normal map with patch faces ----------------------------------------------------


def _filled_sphere():
    V, F, _ = holed_sphere()
    V2, F2, filled, _ = holefill.fill_holes(V, F)
    return V2, F2, filled


def test_patch_faces_get_islands_of_their_own_at_low_density():
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from turntable2mesh.finish import uvs

    V, F, filled = _filled_sphere()
    Vo, Fo, VT, summary, meta = uvs.unwrap(V, F, size=512, padding=4, filled=filled)
    cls, isl = meta["face_class"], meta["face_island"]
    assert np.array_equal(cls == 2, filled)  # every patch face, and only those, in class 2
    for k in np.unique(isl[filled]):
        assert filled[isl == k].all()  # no island mixes patch and surface faces
    assert summary["filled_islands"] == 2  # one island per patch
    assert summary["texel_filled"] == pytest.approx(4 * summary["texel_outer"], rel=0.35)
    src = meta["vertex_source"]
    assert np.allclose(Vo, V[src])  # each output vertex is one of the mesh's own
    # the default call (no patch faces) is unchanged by the option's existence
    Vo0, _, VT0, s0, m0 = uvs.unwrap(V, F, size=512, padding=4)
    _, _, VT1, s1, m1 = uvs.unwrap(V, F, size=512, padding=4, filled=np.zeros(len(F), bool))
    assert np.array_equal(VT0, VT1) and s0 == s1 and set(m0) == set(m1)
    assert "filled_islands" not in s0
    # vertex_source is always given now (finish welds the mesh with it), and it is the same
    assert np.array_equal(m0["vertex_source"], m1["vertex_source"])
    assert np.allclose(Vo0, V[m0["vertex_source"]])


def test_patches_are_coloured_from_their_surroundings_never_from_the_source():
    """No photo saw a patch: even when a source surface lies just under the hole (here a red layer,
    standing in for the leaf behind a pocket's opening, or OpenMVS's empty colour), nearer to the
    patch than any other, the patch takes the colour of the surface around it."""
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from turntable2mesh.finish import bake, uvs

    V, F, filled = _filled_sphere()
    d = Path(tempfile.mkdtemp())
    strip = np.zeros((64, 128, 3), np.uint8)
    strip[:, :64] = [40, 120, 200]
    strip[:, 64:] = [255, 0, 0]
    Image.fromarray(strip).save(d / "src.png")
    # source: the holed sphere in blue, plus a red copy of the patch faces 5 % inside it
    nf = int((~filled).sum())
    Vs = np.vstack([V, V * 0.95])
    Fs = np.vstack([F[~filled], F[filled] + len(V)])
    VTs = np.array([[0.2, 0.4], [0.3, 0.4], [0.25, 0.6], [0.7, 0.4], [0.8, 0.4], [0.75, 0.6]])
    FTs = np.vstack([np.tile([0, 1, 2], (nf, 1)), np.tile([3, 4, 5], (int(filled.sum()), 1))])
    src = objio.Mesh(Vs, Fs, VTs, FTs, np.zeros(len(Fs), np.int64), [d / "src.png"])
    Vo, Fo, VTw, _, meta = uvs.unwrap(V, F, size=256, padding=4, filled=filled)
    work = objio.Mesh(V, F, VTw, Fo)  # closed: the mesh's own vertices, UVs per corner
    info = bake.bake_colour(src, work, 256, d / "out.png", filled=filled)
    assert info["filled"]["filled_faces"] == int(filled.sum())
    out = np.asarray(Image.open(d / "out.png")).astype(int)
    rr, cc, ft, _ = bake.rasterise(VTw, Fo, 256)
    on_patch = filled[ft]
    got = out[rr[on_patch], cc[on_patch]]
    assert np.abs(got - [40, 120, 200]).max() < 6
    # and the rest is the source's surface colour as before
    rest = out[rr[~on_patch], cc[~on_patch]]
    assert np.mean(np.abs(rest - [40, 120, 200]).max(1) < 8) > 0.97


def test_normal_map_is_flat_on_patches_and_untouched_elsewhere():
    pytest.importorskip("open3d")
    pytest.importorskip("xatlas")
    from turntable2mesh.finish import bake, uvs

    V, F, filled = _filled_sphere()
    _, Fo, VT, _, _ = uvs.unwrap(V, F, size=256, padding=4, filled=filled)
    work = objio.Mesh(V, F, VT, Fo)
    d = Path(tempfile.mkdtemp())
    Image.new("RGB", (256, 256), (200, 30, 90)).save(d / "n.png")
    st = bake.flatten_normals(d / "n.png", work, filled, 256, 2)
    img = np.asarray(Image.open(d / "n.png")).astype(int)
    rr, cc, ft, _ = bake.rasterise(VT, Fo, 256)
    assert (img[rr[filled[ft]], cc[filled[ft]]] == [128, 128, 255]).all()
    assert (img[rr[~filled[ft]], cc[~filled[ft]]] == [200, 30, 90]).all()
    assert st["texels_flat"] >= st["filled_texels"] > 0


# --- the stage -----------------------------------------------------------------------------------


def _hole_in_full_mesh(proj):
    od = mesh.out_dir(proj, "nearest")
    V, F, _ = holed_sphere()
    objio.save_ply(od / "refined.ply", V, F)


def test_watertight_stage_makes_one_closed_asset(finished_inputs):  # noqa: F811
    proj = finished_inputs
    _hole_in_full_mesh(proj)
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4, watertight=True)
    res = FI.run(proj, p)
    assert all(r.status == "done" for r in res)
    od = FI.out_dir(proj, "nearest")
    a = objio.load_obj(od / "asset.obj")
    t = holefill.topology(a.V, a.F)  # by index, as Blender reads it: no weld needed
    assert t["closed_manifold"] and t["pieces"] == 1
    s = json.loads((od / "summary.json").read_text())
    w = s["working_mesh"]["watertight"]
    assert w["loops_filled"] == 2 and w["after"]["closed_manifold"]
    assert s["working_mesh"]["boundary_edges"] == 0
    assert s["uv"]["filled_islands"] == 2
    filled = np.load(od / FI.FILLED)["filled"]
    assert filled.sum() == w["faces_added"] and len(filled) == len(a.F)
    meta = np.load(od / "uv_meta.npz")
    assert np.array_equal(meta["face_class"] == 2, filled)
    # the normal map is flat on the patches (the fake Blender paints all flat; here: recorded)
    nm = json.loads((proj.root / "manifests" / "finish_normal.nearest.json").read_text())
    assert nm["summary"]["flat_on_patches"]["filled_texels"] > 0
    # the original surface of the working mesh is the default run's, unmoved
    default = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4)
    FI.run(proj, default)
    w0 = objio.load_ply(od / "work.ply")
    assert not (od / FI.FILLED).exists()
    V1 = a.V[: len(w0.V)]
    assert np.allclose(V1, w0.V, atol=1e-6) and np.array_equal(a.F[: len(w0.F)], w0.F)


def test_watertight_off_keeps_the_default_keys(finished_inputs):  # noqa: F811
    proj = finished_inputs
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4)
    FI.run(proj, p)
    plan = FI.texture_plan(proj, p, "nearest")
    sp = FI.specs(proj, p, "nearest", plan, {})
    for unit in ("finish_mesh", "finish_uv"):
        key = sp[unit]().params.model_dump()
        assert "watertight" not in key and "filled_scale" not in key
    on = FI.specs(proj, p.model_copy(update={"watertight": True}), "nearest", plan, {})
    assert on["finish_mesh"]().params.model_dump()["watertight"] is True
    assert on["finish_uv"]().params.model_dump()["filled_scale"] == 0.25


def test_watertight_refuses_a_supplied_mesh_with_uvs(finished_inputs, tmp_path):  # noqa: F811
    proj = finished_inputs
    V, F = icosphere(2)
    objio.save_obj(tmp_path / "mine.obj", V, F, np.zeros((len(V), 2)), F, "x.png")
    p = FI.FinishParams(supplied_mesh=str(tmp_path / "mine.obj"), watertight=True)
    with pytest.raises(FI.NeedsInput, match="watertight"):
        FI.run(proj, p)
