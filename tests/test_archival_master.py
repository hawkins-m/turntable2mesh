"""The archival master: master_scaled.ply from the full-size reconstruct
mesh, and the master / raw_geometry blocks in summary.json and latest.json, with every old field
unchanged. Fake OpenMVS (test_mesh), synthetic shapes only."""

from __future__ import annotations

import json
import struct
import sys

import numpy as np
import pytest
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_mesh import exported, openmvs  # noqa: F401 (fixtures)

from turntable2mesh.core.hashing import sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.stages import mesh, scale

NEW_KEYS = ("master", "raw_geometry")
VERTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)
FACES = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 4]], np.uint32)


def write_ply(path, verts=VERTS, faces=FACES, extra_vertex_prop=False):
    head = "ply\nformat binary_little_endian 1.0\ncomment fake OpenMVS\n"
    head += f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
    if extra_vertex_prop:
        head += "property uchar quality\n"
    head += f"element face {len(faces)}\nproperty list uchar uint vertex_indices\nend_header\n"
    body = b"".join(v.astype("<f4").tobytes() + (b"\x07" if extra_vertex_prop else b"")
                    for v in verts)  # fmt: skip
    body += b"".join(b"\x03" + f.astype("<u4").tobytes() for f in faces)
    path.write_bytes(head.encode() + body)


REAL_RECONSTRUCT = """#!{py}
import sys
from pathlib import Path
a = sys.argv[1:]
w = Path(a[a.index("-w") + 1])
(w / "args.ReconstructMesh.txt").write_text(" ".join(a))
sys.path.insert(0, {tests!r})
from test_archival_master import write_ply
write_ply(w / "mesh.ply")
"""


@pytest.fixture
def real_mesh_ply(openmvs):  # noqa: F811
    from pathlib import Path

    f = openmvs / "ReconstructMesh"
    f.write_text(REAL_RECONSTRUCT.format(py=sys.executable, tests=str(Path(__file__).parent)))
    return openmvs


def _set(proj: Project, **tables) -> Project:
    proj.meta |= tables
    proj.save_meta()
    return Project.open(proj.root)


def _set_mesh(proj: Project, **params) -> Project:
    p = proj.meta.setdefault("params", {}).setdefault("mesh", {})
    p.update(params)
    proj.save_meta()
    return Project.open(proj.root)


def test_scaled_ply_scales_vertices_and_copies_faces(tmp_path):
    src, dst = tmp_path / "m.ply", tmp_path / "s.ply"
    write_ply(src, extra_vertex_prop=True)
    assert scale.write_scaled_ply(src, dst, 125.5) == {"vertices": 5, "faces": 3}
    a, b = src.read_bytes(), dst.read_bytes()
    end = a.index(b"end_header\n") + 11
    assert b[:end] == a[:end]  # header unchanged
    stride = 13
    vb = np.frombuffer(b, np.uint8, 5 * stride, end).reshape(5, stride)
    xyz = vb[:, :12].copy().view("<f4").reshape(5, 3)
    assert np.allclose(xyz, VERTS * 125.5)
    assert (vb[:, 12] == 7).all()  # other vertex properties kept
    assert b[end + 5 * stride :] == a[end + 5 * stride :]  # faces byte for byte


def test_scaled_ply_refuses_other_layouts(tmp_path):
    p = tmp_path / "a.ply"
    p.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
    with pytest.raises(ValueError, match="binary"):
        scale.write_scaled_ply(p, tmp_path / "o.ply", 2.0)
    p.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\n"
                  b"end_header\n" + struct.pack("<f", 1.0))  # fmt: skip
    with pytest.raises(ValueError, match="x, y, z"):
        scale.write_scaled_ply(p, tmp_path / "o.ply", 2.0)


def _summaries(proj):
    od = mesh.out_dir(proj, "nearest")
    return ((mesh.root_dir(proj) / "latest.json").read_text(), (od / "summary.json").read_text())


def test_master_and_raw_geometry_blocks(exported, real_mesh_ply):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]})
    res = mesh.run(proj)
    s = res[-1].summary
    od = mesh.out_dir(proj, "nearest")
    master = od / mesh.MASTER
    assert master.exists() and s["master_file"] == proj.rel(master)
    f = s["scale_factor"]
    raw = master.read_bytes()
    end = raw.index(b"end_header\n") + 11
    xyz = np.frombuffer(raw, "<f4", 15, end).reshape(5, 3)
    assert np.allclose(xyz, VERTS * f, rtol=1e-6)
    for text in _summaries(proj):
        d = json.loads(text)
        m, g = d["master"], d["raw_geometry"]
        assert list(m) == ["mesh", "mesh_unscaled", "units", "vertices", "faces", "sha256",
                           "sha256_unscaled", "textured", "source", "refined", "decimated",
                           "made_by", "is_default"]  # fmt: skip
        assert m["mesh"] == proj.rel(master) and m["mesh_unscaled"] == proj.rel(od / "mesh.ply")
        assert m["units"] == "mm" and (m["vertices"], m["faces"]) == (5, 3)
        assert m["sha256"] == sha256_file(master)
        assert m["sha256_unscaled"] == sha256_file(od / "mesh.ply")
        assert (m["textured"], m["source"], m["refined"], m["decimated"], m["is_default"]) == (
            False, "reconstruct", False, False, False)  # fmt: skip
        assert m["made_by"]["tool"] == "ReconstructMesh"
        assert m["made_by"]["args"] == ["-i", "dense.mvs", "-o", "mesh.mvs", "--max-threads", "0"]
        assert list(m["made_by"]) == ["tool", "openmvs_version", "openmvs_commit",
                                      "openmvs_patches", "openmvs_patches_sha256",
                                      "openmvs_source", "args", "notes"]  # fmt: skip
        assert list(g["made_by"]) == ["tool", "openmvs_version", "openmvs_commit",
                                      "openmvs_patches", "openmvs_patches_sha256",
                                      "openmvs_source"]  # fmt: skip
        # the fake OpenMVS has no source checkout: never guessed
        assert m["made_by"]["openmvs_commit"] is None
        assert m["made_by"]["openmvs_source"].startswith("unknown")
        assert list(g) == ["point_cloud", "points", "sha256", "units", "scale_factor", "made_by"]
        assert g["point_cloud"] == proj.rel(od / "dense.ply") and g["units"] == "solve"
        assert g["sha256"] == sha256_file(od / "dense.ply") and g["scale_factor"] == f
        # the existing fields still describe the default (decimated, textured) mesh
        assert d["mesh"].endswith(scale.SCALED) and d["mesh_solve"].endswith("textured.obj")
        # every path field: the existing `mesh` convention (POSIX, relative to the project root,
        # not to the folder holding latest.json / summary.json)
        for path in (d["mesh"], m["mesh"], m["mesh_unscaled"], g["point_cloud"]):
            assert not path.startswith("/") and "\\" not in path and path.startswith("60_exports/")
            assert (proj.root / path).is_file()


def test_old_fields_unchanged_byte_for_byte(exported, real_mesh_ply):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]})
    proj = _set_mesh(proj, keep_master=False)
    mesh.run(proj)
    old = _summaries(proj)
    od = mesh.out_dir(proj, "nearest")
    assert not (od / mesh.MASTER).exists()
    assert all(not set(NEW_KEYS) & set(json.loads(t)) for t in old)
    proj = _set_mesh(proj, keep_master=True)
    res = mesh.run(proj)
    # only the scale stage re-runs (its key gains the reconstruct output)
    assert [r.status for r in res] == ["cached"] * 5 + ["done"]
    for before, after in zip(old, _summaries(proj), strict=True):
        d = json.loads(after)
        assert set(d) - set(json.loads(before)) == set(NEW_KEYS)
        for k in NEW_KEYS:
            del d[k]
        assert (json.dumps(d, indent=1, default=str) + "\n").encode() == before.encode()


def test_master_off_keeps_the_scale_key(exported, real_mesh_ply):  # noqa: F811
    proj = _set(exported, object={"dimensions": ["21 cm"]})
    proj = _set_mesh(proj, keep_master=False)
    mesh.run(proj)
    spec = scale.cache_spec(proj, "nearest", scale.params_for(proj))
    assert "master" not in spec.inputs
    on = _set_mesh(proj, keep_master=True)
    assert scale.cache_spec(on, "nearest", scale.params_for(on)).inputs["master"]


def test_without_a_scale_source_the_master_is_mesh_ply_in_solve_units(exported, real_mesh_ply):  # noqa: F811
    mesh.run(exported)
    od = mesh.out_dir(exported, "nearest")
    assert not (od / mesh.MASTER).exists()
    d = json.loads((od / "summary.json").read_text())
    assert d["master"]["mesh"] == d["master"]["mesh_unscaled"] == exported.rel(od / "mesh.ply")
    assert d["master"]["units"] == "solve" and d["raw_geometry"]["scale_factor"] is None


def test_unscalable_mesh_ply_leaves_a_note_not_a_failure(exported, openmvs):  # noqa: F811
    # test_mesh's fake mesh.ply has only an x property: no mm copy, the scale stage still passes
    proj = _set(exported, object={"dimensions": ["21 cm"]})
    res = mesh.run(proj)
    assert res[-1].stage == "mesh_scale" and res[-1].summary["units"] == "mm"
    assert any(w.startswith("master:") for w in res[-1].warnings)
    d = json.loads((mesh.out_dir(proj, "nearest") / "summary.json").read_text())
    assert d["master"]["units"] == "solve"


def _git(cwd, *args):
    import subprocess

    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
                        "PATH": "/usr/bin:/bin", "HOME": str(cwd)})  # fmt: skip


def _build(tmp_path):
    """An "upstream" repo, a clone with one local commit and one uncommitted edit, a CMake
    build pointing at it, and fake installed programs."""
    up = tmp_path / "upstream"
    up.mkdir()
    _git(up, "init", "-q", "-b", "develop")
    (up / "Sampler.inl").write_text("v1\n")
    _git(up, "add", ".")
    _git(up, "commit", "-q", "-m", "v2.4.0")
    src = tmp_path / "omvs" / "src"
    _git(tmp_path, "clone", "-q", str(up), str(src))
    (src / "Sampler.inl").write_text("v0\n")
    _git(src, "commit", "-q", "-am", "Revert sampler change")
    (src / "CMakeLists.txt").write_text("edited\n")
    _git(src, "add", "CMakeLists.txt")  # staged, not committed: "uncommitted"
    bin_ = tmp_path / "omvs" / "install" / "bin" / "OpenMVS"
    bin_.mkdir(parents=True)
    for t in mesh.TOOLS:
        (bin_ / t).write_text(f"#!/bin/sh\n# {t}\n")
    build = tmp_path / "omvs" / "build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_INSTALL_PREFIX:PATH={tmp_path / 'omvs' / 'install'}\n"
        f"OpenMVS_SOURCE_DIR:STATIC={src}\n")  # fmt: skip
    recorded = {t: sha256_file(bin_ / t)[:16] for t in mesh.TOOLS}
    return up, src, bin_, recorded


def test_openmvs_commit_and_patches_from_the_build_checkout(tmp_path):
    import hashlib
    import subprocess

    up, src, bin_, recorded = _build(tmp_path)
    cfg = {"binaries": {"openmvs_dir": str(bin_)}}
    got = mesh.openmvs_source(cfg, recorded)
    upstream_head = subprocess.run(["git", "-C", str(up), "rev-parse", "HEAD"], text=True,
                                   capture_output=True).stdout.strip()  # fmt: skip
    assert got["openmvs_commit"] == upstream_head  # the newest commit that exists upstream
    assert len(got["openmvs_patches"]) == 2
    assert got["openmvs_patches"][0].endswith(" Revert sampler change")
    assert got["openmvs_patches"][1] == "uncommitted: CMakeLists.txt"
    diff = subprocess.run(["git", "-C", str(src), "diff", "--binary", upstream_head],
                          capture_output=True).stdout  # fmt: skip
    assert got["openmvs_patches_sha256"] == hashlib.sha256(diff).hexdigest()
    assert got["openmvs_source"] == "the build's source checkout"
    # programs rebuilt since the mesh was made: unknown, with the reason
    (bin_ / "RefineMesh").write_text("rebuilt\n")
    got = mesh.openmvs_source(cfg, recorded)
    assert got["openmvs_commit"] is None and "changed since" in got["openmvs_source"]
    assert "RefineMesh" in got["openmvs_source"]


def test_openmvs_commit_from_the_config_or_unknown(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for t in mesh.TOOLS:
        (bin_ / t).write_text(t)
    rec = {t: sha256_file(bin_ / t)[:16] for t in mesh.TOOLS}
    got = mesh.openmvs_source({"binaries": {"openmvs_dir": str(bin_)}}, rec)
    assert got["openmvs_commit"] is None and got["openmvs_source"].startswith("unknown: no source")
    cfg = {"binaries": {"openmvs_dir": str(bin_), "openmvs_commit": "abc123",
                        "openmvs_patches": ["revert b9f03be"]}}  # fmt: skip
    got = mesh.openmvs_source(cfg, rec)
    assert got["openmvs_commit"] == "abc123" and got["openmvs_patches"] == ["revert b9f03be"]
    assert got["openmvs_source"].startswith("the config")
    assert mesh.openmvs_source({}, rec)["openmvs_source"].startswith("unknown: the OpenMVS folder")
