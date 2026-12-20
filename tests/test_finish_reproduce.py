"""finish: smooth vertex normals, fold repair, the normal-map wedge scan, the frame subset, the
sharpening setting and summary.json's list of every file (synthetic meshes and images only)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image
from test_finish import finished_inputs, icosphere  # noqa: F401 (fixture)
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_mesh import exported, openmvs  # noqa: F401 (fixtures)

from turntable2mesh.finish import holefill, objio, repair, shading, wedges
from turntable2mesh.stages import finish as FI
from turntable2mesh.stages import mesh


def cube() -> tuple[np.ndarray, np.ndarray]:
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = []
    for a, b, c, d in q:
        F += [(a, b, c), (a, c, d)]
    return V, np.array(F)


def grid(n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """A flat n x n square in z = 0, two triangles per cell, normals +z."""
    xs = np.linspace(0, 1, n + 1)
    V = np.array([[x, y, 0.0] for y in xs for x in xs])
    F = []
    for j in range(n):
        for i in range(n):
            a, b = j * (n + 1) + i, j * (n + 1) + i + 1
            c, d = a + n + 1, b + n + 1
            F += [(a, b, d), (a, d, c)]
    return V, np.array(F)


# --- shading ----------------------------------------------------------------------------------


def test_cube_corners_take_their_face_normal_at_30_degrees():
    V, F = cube()
    CN, sharp = shading.smooth_corner_normals(V, F, 30)
    Nf, _ = shading.face_normals(V, F)
    assert np.allclose(CN, Nf[:, None, :], atol=1e-9)
    assert sharp == 12  # the cube's edges; the diagonals inside each square are smooth


def test_sphere_corners_point_outward_when_smooth():
    V, F = icosphere(3, r=1.0)
    CN, sharp = shading.smooth_corner_normals(V, F, 30)
    assert sharp == 0
    # every corner of a vertex gets one normal, close to the radial direction
    radial = V[F] / np.linalg.norm(V[F], axis=2, keepdims=True)
    assert np.min((CN * radial).sum(2)) > 0.999


def test_obj_round_trips_vertex_normals(tmp_path):
    V, F = cube()
    VT = V[:, :2]
    CN, _ = shading.smooth_corner_normals(V, F, 30)
    VN, FN = shading.vn_table(CN)
    objio.save_obj(tmp_path / "a.obj", V, F, VT, F, "c.png", "n.png", VN, FN)
    text = (tmp_path / "a.obj").read_text()
    assert text.count("\nvn ") == 6 and all(
        len(w.split("/")) == 3
        for ln in text.splitlines()
        if ln.startswith("f ")
        for w in ln.split()[1:]
    )
    m = objio.load_obj(tmp_path / "a.obj")
    assert np.array_equal(m.F, F) and np.array_equal(m.FT, F)


# --- repair -------------------------------------------------------------------------------------


def _folded_grid():
    """A closed box made of a grid top: the top's vertex 40 (an inner one) pushed across its
    neighbour 41's far side so two small triangles fold back (a fold from simplification)."""
    V, F = grid(8)
    V = V.copy()
    # a cap: vertex 40 sits just past the segment 39-41 and a hair above it: the triangles on
    # one side of it are tiny and face down
    V[40] = (V[39] + V[41]) / 2 + [0, 0.002, 0.0005]
    return V, F


def test_repair_collapses_a_fold_and_leaves_a_clean_surface_alone():
    V, F = icosphere(3, r=1.0)
    V2, F2, keep, rep = repair.repair(V, F)
    assert rep["collapses"] == 0 and keep.all() and np.array_equal(F2, F)
    # fold: on the sphere, drag one vertex through its neighbour so a small triangle flips
    V = V.copy()
    a, b = F[0, 0], F[0, 1]
    V[a] = V[b] + (V[b] - V[a]) * 0.05  # a just past b: the faces between them fold over
    bad, counts = repair.defects(V, F)
    assert bad.any()
    V2, F2, keep, rep = repair.repair(V, F)
    assert rep["collapses"] >= 1 and rep["left_unrepaired"] == 0
    assert rep["after"]["folded"] == 0 and rep["after"]["degenerate"] == 0
    Vc, Fc, _ = repair.compact(V2, F2)
    t = holefill.topology(Vc, Fc)
    assert t["closed_manifold"] and t["pieces"] == 1
    # the surface barely moves
    assert rep["largest_surface_change"] < 0.1 * rep["median_edge"] + 1e-12


def test_repair_leaves_a_knife_edge_alone():
    """A lens: top and bottom bulge away from a shared rim, so along the rim well-shaped faces
    meet back to back (dihedral near 180 degrees, like a thin leaf's edge). That is a real shape:
    a collapse can't remove the fold, so nothing is collapsed."""
    n = 6
    V, _ = grid(n)
    k = n + 1
    F = []
    for j in range(n):
        for i in range(n):
            a, b = j * k + i, j * k + i + 1
            c, d = a + k, b + k
            if (i, j) in ((n - 1, 0), (0, n - 1)):  # the other diagonal: no face all on the rim
                F += [(a, b, c), (b, d, c)]
            else:
                F += [(a, b, d), (a, d, c)]
    F = np.array(F)
    ij = np.array([(i, j) for j in range(k) for i in range(k)])
    rim = (ij == 0).any(1) | (ij == n).any(1)
    c = V[:, :2] - 0.5
    bulge = 0.15 * (1 - 4 * (c**2).sum(1)).clip(0)
    Vt = V.copy()
    Vt[:, 2] = np.where(rim, 0, bulge)
    inner = np.nonzero(~rim)[0]
    Vb = Vt[inner].copy()
    Vb[:, 2] = -Vb[:, 2]
    remap = np.arange(len(V))
    remap[inner] = len(V) + np.arange(len(inner))
    VV = np.vstack([Vt, Vb])
    FF = np.vstack([F, remap[F][:, ::-1]])
    t = holefill.topology(VV, FF)
    assert t["closed_manifold"], t
    Nf, _ = shading.face_normals(VV, FF)
    fa, _, _, fb, _, _ = shading.edge_pairs(FF)
    dih = np.degrees(np.arccos(np.clip((Nf[fa] * Nf[fb]).sum(1), -1, 1)))
    assert (dih > repair.FOLD_DEG).sum() >= 4 * n  # the rim: faces back to back
    bad, counts = repair.defects(VV, FF)
    assert not bad.any()  # well-shaped faces: a knife edge, not a defect
    _, _, keep, rep = repair.repair(VV, FF)
    assert rep["faces_removed"] == 0 and keep.all()


def test_repair_never_breaks_a_closed_mesh():
    rng = np.random.default_rng(3)
    V, F = icosphere(3, r=1.0)
    V = V + rng.normal(0, 0.02, V.shape)  # rough, with some folds
    V2, F2, _, rep = repair.repair(V, F)
    Vc, Fc, _ = repair.compact(V2, F2)
    t = holefill.topology(Vc, Fc)
    assert t["closed_manifold"] and t["pieces"] == 1
    assert rep["after"]["folded"] <= rep["before"]["folded"]


# --- wedge scan ---------------------------------------------------------------------------------


def _one_chart(size: int):
    """One square UV chart covering most of the atlas (two triangles)."""
    m = 8 / size
    VT = np.array([[m, m], [1 - m, m], [1 - m, 1 - m], [m, 1 - m]])
    FT = np.array([[0, 1, 2], [0, 2, 3]])
    return VT, FT


def test_wedge_scan_finds_a_sharp_spot_and_ignores_a_gentle_bump(tmp_path):
    size = 512
    VT, FT = _one_chart(size)
    img = np.full((size, size, 3), (255, 128, 128), np.uint8)  # BGR flat
    yy, xx = np.mgrid[0:size, 0:size]
    # a gentle bump: at most 30 levels off
    bump = (30 * np.exp(-((xx - 150) ** 2 + (yy - 300) ** 2) / 400)).astype(np.uint8)
    img[:, :, 2] = (128 + bump).astype(np.uint8)
    # a sharp wedge: a small triangle 90 levels off
    tri = (xx > 300) & (xx < 312) & (yy > 200) & (yy < 200 + (xx - 300))
    img[tri, 1] = 220
    import cv2

    cv2.imwrite(str(tmp_path / "n.png"), img)
    r = wedges.scan(tmp_path / "n.png", VT, FT, np.zeros(2, int), size)
    assert r["wedges"] == 1
    w = r["found"][0]
    assert 300 <= w["x"] <= 312 and 200 <= w["y"] <= 212 and w["peak"] >= 80


def test_wedge_scan_ignores_chart_borders_and_hole_fill(tmp_path):
    size = 512
    VT, FT = _one_chart(size)
    img = np.full((size, size, 3), (255, 128, 128), np.uint8)
    img[20:26, 20:26, 1] = 230  # 12 texels from the chart edge
    import cv2

    cv2.imwrite(str(tmp_path / "n.png"), img)
    assert wedges.scan(tmp_path / "n.png", VT, FT, np.zeros(2, int), size)["wedges"] == 0
    img[250:256, 250:256, 1] = 230
    cv2.imwrite(str(tmp_path / "n.png"), img)
    assert wedges.scan(tmp_path / "n.png", VT, FT, np.zeros(2, int), size)["wedges"] == 1
    # the same spot on hole-fill faces: not counted
    assert wedges.scan(tmp_path / "n.png", VT, FT, np.full(2, 2), size)["wedges"] == 0


def _grid_chart(size: int, V: np.ndarray):
    m = 8 / size
    return m + V[:, :2] * (1 - 2 * m)


def test_wedge_scan_tells_a_fold_wedge_from_a_spot_in_the_scan(tmp_path):
    """A spot next to a folded face is a wedge; the same spot on a clean surface, or far from the
    only fold, is listed as in the scan and not counted."""
    import cv2

    size = 512
    V, F = grid(8)
    VT = _grid_chart(size, V)
    img = np.full((size, size, 3), (255, 128, 128), np.uint8)
    img[250:256, 250:256, 1] = 230  # at the grid's centre, vertex 40
    cv2.imwrite(str(tmp_path / "n.png"), img)
    cls = np.zeros(len(F), int)
    clean = wedges.scan(tmp_path / "n.png", VT, F, cls, size, V, F)
    assert clean["wedges"] == 0 and clean["in_scan"] == 1 and clean["flagged"] == 1
    assert clean["in_scan_found"][0]["kind"] == "in the scan"
    Vf = V.copy()
    Vf[40] = V[41] + (V[41] - V[40]) * 0.05  # vertex 40 dragged just past 41: faces fold over
    assert repair.defects(Vf, F)[0].any()
    folded = wedges.scan(tmp_path / "n.png", VT, F, cls, size, Vf, F)
    assert folded["wedges"] == 1 and folded["found"][0]["kind"] == "fold"
    # a fold far from the spot (vertex 10, near a corner): the spot is still in the scan
    Vfar = V.copy()
    Vfar[10] = V[11] + (V[11] - V[10]) * 0.05
    assert repair.defects(Vfar, F)[0].any()
    far = wedges.scan(tmp_path / "n.png", VT, F, cls, size, Vfar, F)
    assert far["wedges"] == 0 and far["in_scan"] == 1
    # without the mesh every spot counts, as before
    assert wedges.scan(tmp_path / "n.png", VT, F, cls, size)["wedges"] == 1


def test_repair_sites_have_an_atlas_place_even_when_the_defect_face_has_none():
    """The unwrap puts some tiny faces at one atlas point; a site is placed by the faces around
    it."""
    V, F = icosphere(3, r=1.0)
    V = V.copy()
    a, b = F[0, 0], F[0, 1]
    V[a] = V[b] + (V[b] - V[a]) * 0.05
    VT = np.zeros((3 * len(F), 2))
    c = V[F].reshape(-1, 3)
    VT[:, 0] = 0.5 + 0.4 * np.arctan2(c[:, 1], c[:, 0]) / np.pi / 2 + 0.05
    VT[:, 1] = 0.5 + 0.4 * c[:, 2]
    FT = np.arange(3 * len(F)).reshape(-1, 3)
    bad, _ = repair.defects(V, F)
    VT[FT[bad]] = 0.0  # the defect faces: no atlas area, at the origin
    meta = {"face_class": np.zeros(len(F), np.int64)}
    V3, F3, FT2, meta2, rep = FI._repair(V, F, VT, FT, meta, None, 512)
    assert rep["collapses"] >= 1
    for st in rep["sites"]:
        assert st["atlas"] is not None and st["atlas"] != [0, 512] and st["atlas"] != [0, 0]
    k = len(meta2["repair_removed"])
    assert meta2["removed_xyz"].shape == (k, 3, 3) and meta2["removed_uv"].shape == (k, 3, 2)
    assert len(meta2["removed_class"]) == k and len(meta2["face_class"]) == len(F3)
    # removed corners point at the same position in the delivered mesh, or are marked lost
    rv = meta2["removed_vertex"]
    assert rv.shape == (k, 3) and (rv >= -1).all() and (rv == -1).any()
    assert np.allclose(V3[rv[rv >= 0]], meta2["removed_xyz"][rv >= 0])


def test_colour_bake_puts_the_removed_faces_back_in_their_places(tmp_path):
    V, F = grid(4)
    VT = V[:, :2].copy()
    FT = F.copy()
    removed = np.array([3, 7])
    keep = np.ones(len(F), bool)
    keep[removed] = False
    cls = np.zeros(len(F), np.int64)
    cls[7] = 2  # a removed patch face: back as a patch face
    vid = F[removed].copy()
    vid[1, 2] = -1  # a vertex the repair took away (here: as if no kept face used it)
    np.savez(
        tmp_path / "uv_meta.npz",
        face_class=cls[keep],
        repair_removed=removed,
        removed_xyz=V[F[removed]],
        removed_uv=VT[FT[removed]],
        removed_class=cls[removed],
        removed_vertex=vid,
        removed_vertex_before=F[removed],
    )
    work = objio.Mesh(V=V, F=F[keep], VT=VT, FT=FT[keep])
    filled = np.zeros(keep.sum(), bool)
    filled[0] = True
    out, fl, n = FI._with_removed_faces(tmp_path, work, filled)
    assert n == 2 and len(out.F) == len(F)
    # every face where it was, as it was; kept corners shared, the lost one a new vertex
    assert np.allclose(out.V[out.F], V[F]) and np.allclose(out.VT[out.FT], VT[FT])
    assert np.array_equal(out.F[3], F[3]) and out.F[7, 2] == len(V)
    assert np.array_equal(np.nonzero(fl)[0], [0, 7])
    # no repair recorded: the mesh comes back as it is
    np.savez(tmp_path / "uv_meta.npz", face_class=cls)
    w2, f2, n2 = FI._with_removed_faces(tmp_path, objio.Mesh(V=V, F=F, VT=VT, FT=FT), None)
    assert n2 == 0 and w2.F is F


# --- frames and sharpening ------------------------------------------------------------------------


def test_frames_file_keeps_order_drops_repeats_and_reads_how(tmp_path):
    f = tmp_path / "frames.txt"
    f.write_text("# six rings, spread evenly\n# none held out\nA_1\nA_2 A_3\n\nA_2\n")
    names, how = FI.read_frames(f)
    assert names == ["A_1", "A_2", "A_3"]
    assert how == "six rings, spread evenly\nnone held out"


def test_sharpness_joins_the_args_only_when_set():
    a = FI.texture_args(0, FI.Path("m.ply"), True, 8)
    assert "--sharpness-weight" not in a
    a = FI.texture_args(0, FI.Path("m.ply"), True, 8, False, 0.0)
    assert a[a.index("--sharpness-weight") + 1] == "0"
    a = FI.texture_args(0, FI.Path("m.ply"), True, 8, False, 0.25)
    assert a[a.index("--sharpness-weight") + 1] == "0.25"


def test_folder_contents_lists_every_file_but_the_summary(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"\0\1")
    (tmp_path / "summary.json").write_text("{}")
    (tmp_path / "ln").symlink_to("a.txt")
    c = FI.folder_contents(tmp_path)
    assert set(c) == {"a.txt", "sub/b.bin", "ln"}
    assert c["ln"] == {"link": "a.txt"} and c["a.txt"]["bytes"] == 1


# --- the stage, end to end ------------------------------------------------------------------------


def _scene_stems(proj):
    rows = FI._scene_rows(proj, "nearest")
    return [FI.Path(r[0].split()[9]).stem for r in rows]


def test_stage_textures_from_the_listed_frames_and_records_them(finished_inputs):  # noqa: F811
    proj = finished_inputs
    stems = _scene_stems(proj)
    assert len(stems) >= 2
    pick = stems[1:]
    f = proj.root / "frames.txt"
    f.write_text("# all but the first (test)\n" + "\n".join(reversed(pick)) + "\n")
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4, texture_frames=str(f),
                        sharpness_weight=0)  # fmt: skip
    res = {r.stage: r.status for r in FI.run(proj, p)}
    assert all(v == "done" for v in res.values())
    od = FI.out_dir(proj, "nearest")
    w = od / "openmvs"
    args = (w / "args.TextureMesh.txt").read_text().split()
    assert args[args.index("--sharpness-weight") + 1] == "0"
    # the scene TextureMesh read is gone afterwards; only what it made stays
    assert not any((w / n).exists() or (w / n).is_symlink() for n in FI.WORK_INPUTS)
    s = json.loads((od / "summary.json").read_text())
    assert s["frames"]["frames"] == pick  # the scene's order
    assert s["frames"]["count"] == len(pick) and s["frames"]["of"] == len(stems)
    assert s["frames"]["how_chosen"] == "all but the first (test)"
    assert s["sharpening"] == {"sharpness_weight": 0.0, "set": True}
    assert s["texture"]["views"] == len(pick)
    assert s["shading"]["angle_deg"] == 30 and s["repair"] is not None
    assert s["normal"]["baked_for"] == "the OBJ's vertex normals"
    assert s["normal"]["wedge_scan"]["wedges"] == 0
    # every file in the folder is listed, with its checksum
    from turntable2mesh.core.hashing import sha256_file

    listed = s["contents"]
    on_disk = {q.relative_to(od).as_posix() for q in od.rglob("*") if q.is_file()} - {
        "summary.json"
    }
    assert set(listed) == on_disk
    assert all(listed[k]["sha256"] == sha256_file(od / k) for k in listed)
    # both OBJs carry normals
    for name in ("asset.obj",) + (("asset_mm.obj",) if (od / "asset_mm.obj").exists() else ()):
        assert "\nvn " in (od / name).read_text()
    # the frame list is in the texture's key: another list makes the texture again
    f.write_text(stems[0] + "\n")
    res = {r.stage: r.status for r in FI.run(proj, p)}
    assert res["finish_uv"] == "cached" and res["finish_texture"] == "done"


def test_unknown_frames_are_refused(finished_inputs):  # noqa: F811
    proj = finished_inputs
    f = proj.root / "frames.txt"
    f.write_text("NOT_A_FRAME\n")
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4, texture_frames=str(f))
    with pytest.raises(FI.NeedsInput, match="NOT_A_FRAME"):
        FI.run(proj, p)


def test_default_run_has_no_frame_or_sharpness_in_its_texture_key(finished_inputs):  # noqa: F811
    proj = finished_inputs
    p = FI.FinishParams(target_faces=1500, atlas_size=256, padding=4)
    FI.run(proj, p)
    od = FI.out_dir(proj, "nearest")
    args = (od / "openmvs" / "args.TextureMesh.txt").read_text().split()
    assert "--sharpness-weight" not in args
    m = FI.load_manifest(proj, "finish_texture", "nearest")
    assert "frames" not in m.params and "sharpness_weight" not in m.params
    s = json.loads((od / "summary.json").read_text())
    assert s["frames"]["chosen"] == "every frame of the mesh's scene"
    assert s["sharpening"]["set"] is False
    assert Image.open(od / "normal.png").size == (256, 256)
    assert mesh.out_dir(proj, "nearest").exists()


def test_older_scans_read_in_the_scan_in_summary_and_log():
    """ui3-3 (b): a scan written by older code ("relief") reads "in the scan" wherever the user
    reads it: summary.json's normal entry and the finish log line."""
    from turntable2mesh.stages import finish as FS

    spots = [{"x": 1, "y": 2, "kind": "relief"}, {"x": 3, "y": 4, "kind": "relief"}]
    old = {"wedges": 0, "found": [], "relief": 2, "flagged": 2, "relief_found": spots}
    new = wedges.plain(old)
    assert new["in_scan"] == 2 and [w["kind"] for w in new["in_scan_found"]] == ["in the scan"] * 2
    assert "relief" not in json.dumps(new)
    assert wedges.plain(new) == new and wedges.plain(None) is None
    line = [ln for ln in FS.summary_text(_text_summary(old)) if "wedge scan" in ln]
    assert line == ["normal map wedge scan: none at folds; 2 spot(s) in the scan, not at a fold"]
    from turntable2mesh.core.stage import StageResult

    cached = StageResult(stage="finish_normal", status="cached", key="k", output_digest="d",
                         summary={"wedge_scan": old, "wall_s": 1.0})  # fmt: skip
    printed = FS.in_todays_words(cached).summary  # what "finish_normal: up to date" prints
    assert printed["wedge_scan"]["in_scan"] == 2 and "relief" not in json.dumps(printed)


def _text_summary(scan):
    """The least of a summary.json summary_text reads, with this wedge scan."""
    return {
        "working_mesh": {"faces": 1, "vertices": 1},
        "normal": {"wedge_scan": scan},
        "uv": {"islands": 1, "fill": 0.5, "texel_outer": 0.1, "units": "mm"},
        "texture": {"level": 0, "chosen": "set", "peak_rss_gb": 1.0},
    }
