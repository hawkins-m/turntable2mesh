"""Triangle meshes: OBJ (with UVs and one or more textures) and binary/ascii PLY (geometry)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Mesh:
    V: np.ndarray  # (n, 3) float64
    F: np.ndarray  # (m, 3) int64
    VT: np.ndarray | None = None  # (k, 2) float64, OBJ convention (v up)
    FT: np.ndarray | None = None  # (m, 3) int64
    face_mat: np.ndarray | None = None  # (m,) int64 index into textures
    textures: list[Path] = field(default_factory=list)  # one per material (map_Kd), may be absent

    @property
    def has_uvs(self) -> bool:
        return self.VT is not None and self.FT is not None and len(self.FT) == len(self.F)


def _mtl_textures(mtl: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    cur = None
    if not mtl.exists():
        return out
    for ln in mtl.read_text(errors="replace").splitlines():
        w = ln.split(None, 1)
        if not w:
            continue
        if w[0] == "newmtl" and len(w) > 1:
            cur = w[1].strip()
        elif w[0] == "map_Kd" and len(w) > 1 and cur is not None:
            out[cur] = mtl.parent / w[1].strip()
    return out


def load_obj(path: Path) -> Mesh:
    """Triangles only (polygons are fanned). Faces keep their material (usemtl) so a mesh textured
    over several atlases (TextureMesh splits at --max-texture-size) samples the right one."""
    path = Path(path)
    V: list[list[str]] = []
    VT: list[list[str]] = []
    F: list[list[int]] = []
    FT: list[list[int]] = []
    FM: list[int] = []
    mats: dict[str, Path] = {}
    names: list[str] = []
    cur = -1
    with open(path, errors="replace") as fh:
        for ln in fh:
            if ln.startswith("v "):
                V.append(ln.split()[1:4])
            elif ln.startswith("vt "):
                VT.append(ln.split()[1:3])
            elif ln.startswith("f "):
                q = [w.split("/") for w in ln.split()[1:]]
                vi = [int(a[0]) for a in q]
                ti = [int(a[1]) if len(a) > 1 and a[1] else 0 for a in q]
                for k in range(1, len(q) - 1):
                    F.append([vi[0], vi[k], vi[k + 1]])
                    FT.append([ti[0], ti[k], ti[k + 1]])
                    FM.append(cur)
            elif ln.startswith("usemtl"):
                name = ln.split(None, 1)[1].strip() if len(ln.split()) > 1 else ""
                if name not in names:
                    names.append(name)
                cur = names.index(name)
            elif ln.startswith("mtllib"):
                mats |= _mtl_textures(path.parent / ln.split(None, 1)[1].strip())
    Va = np.array(V, np.float64).reshape(-1, 3)
    Fa = np.array(F, np.int64).reshape(-1, 3)
    Fa = np.where(Fa < 0, Fa + len(Va), Fa - 1)  # OBJ indices: 1-based, negative = relative
    m = Mesh(Va, Fa)
    if VT and FT and all(min(t) != 0 for t in FT):
        VTa = np.array(VT, np.float64).reshape(-1, 2)
        FTa = np.array(FT, np.int64).reshape(-1, 3)
        m.VT, m.FT = VTa, np.where(FTa < 0, FTa + len(VTa), FTa - 1)
    if names:
        fm = np.array(FM, np.int64)
        fm[fm < 0] = 0
        m.face_mat = fm
        m.textures = [mats.get(n, Path()) for n in names]
    elif len(mats) == 1:
        m.face_mat = np.zeros(len(Fa), np.int64)
        m.textures = list(mats.values())
    return m


def save_obj(
    path: Path,
    V: np.ndarray,
    F: np.ndarray,
    VT: np.ndarray,
    FT: np.ndarray,
    texture: str,
    normal_map: str | None = None,
    VN: np.ndarray | None = None,
    FN: np.ndarray | None = None,
) -> None:
    """One material: the colour atlas (map_Kd) and, when given, the normal map (norm/bump lines are
    not read alike by every program; Blender's loader is told about it directly). With VN and FN
    (vertex normals and each face corner's index into them), `vn` lines and v/vt/vn faces."""
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    lines = [
        "newmtl material_00",
        "Ka 1 1 1",
        "Kd 1 1 1",
        "Ks 0 0 0",
        "illum 1",
        f"map_Kd {texture}",
    ]
    if normal_map:
        lines.append(f"norm {normal_map}")
    mtl.write_text("\n".join(lines) + "\n")
    with open(path, "w") as fh:
        fh.write(f"mtllib {mtl.name}\n")
        np.savetxt(fh, V, fmt="v %.7f %.7f %.7f")
        np.savetxt(fh, VT, fmt="vt %.7f %.7f")
        if VN is not None and FN is not None:
            np.savetxt(fh, VN, fmt="vn %.6f %.6f %.6f")
            fh.write("usemtl material_00\n")
            idx = np.stack([F + 1, FT + 1, FN + 1], 2).reshape(len(F), 9)
            np.savetxt(fh, idx, fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
            return
        fh.write("usemtl material_00\n")
        idx = np.hstack(
            [
                F[:, :1] + 1,
                FT[:, :1] + 1,
                F[:, 1:2] + 1,
                FT[:, 1:2] + 1,
                F[:, 2:] + 1,
                FT[:, 2:] + 1,
            ]
        )
        np.savetxt(fh, idx, fmt="f %d/%d %d/%d %d/%d")


def load_ply(path: Path) -> Mesh:
    """Vertices and triangle faces of a PLY (binary little-endian or ascii), as OpenMVS writes."""
    path = Path(path)
    data = path.read_bytes()
    end = data.index(b"\n", data.index(b"end_header")) + 1
    head = data[:end].decode("ascii", "replace").splitlines()
    fmt = next(ln.split()[1] for ln in head if ln.startswith("format"))
    types = {
        "char": "i1",
        "uchar": "u1",
        "int8": "i1",
        "uint8": "u1",
        "short": "i2",
        "ushort": "u2",
        "int16": "i2",
        "uint16": "u2",
        "int": "i4",
        "uint": "u4",
        "int32": "i4",
        "uint32": "u4",
        "float": "f4",
        "float32": "f4",
        "double": "f8",
        "float64": "f8",
    }
    elems: list[dict] = []
    for ln in head:
        w = ln.split()
        if w and w[0] == "element":
            elems.append({"name": w[1], "n": int(w[2]), "props": []})
        elif w and w[0] == "property":
            elems[-1]["props"].append(w[1:])
    V = F = None
    if fmt == "ascii":
        rows = data[end:].decode().split("\n")
        i = 0
        for e in elems:
            block = rows[i : i + e["n"]]
            i += e["n"]
            if e["name"] == "vertex":
                V = np.array([r.split()[:3] for r in block], np.float64)
            elif e["name"] == "face":
                F = np.array([r.split()[1:4] for r in block], np.int64)
        return Mesh(V, F)
    if fmt != "binary_little_endian":
        raise ValueError(f"{path}: PLY format {fmt} not supported")
    off = end
    for e in elems:
        props = e["props"]
        if any(p[0] == "list" for p in props):
            if e["name"] != "face" or len(props) != 1:
                raise ValueError(f"{path}: unsupported list element {e['name']}")
            ct, it = types[props[0][1]], types[props[0][2]]
            cs, isz = np.dtype(ct).itemsize, np.dtype(it).itemsize
            # fast path: every face a triangle
            rec = np.dtype([("c", "<" + ct), ("i", "<" + it, (3,))])
            arr = np.frombuffer(data, rec, count=e["n"], offset=off)
            if np.all(arr["c"] == 3):
                F = arr["i"].astype(np.int64)
                off += e["n"] * (cs + 3 * isz)
            else:  # general polygons, fanned
                out, p = [], off
                for _ in range(e["n"]):
                    c = int(np.frombuffer(data, "<" + ct, 1, p)[0])
                    p += cs
                    ids = np.frombuffer(data, "<" + it, c, p).astype(np.int64)
                    p += c * isz
                    out += [[ids[0], ids[k], ids[k + 1]] for k in range(1, c - 1)]
                F, off = np.array(out, np.int64), p
        else:
            dt = np.dtype([(p[1], "<" + types[p[0]]) for p in props])
            arr = np.frombuffer(data, dt, count=e["n"], offset=off)
            off += e["n"] * dt.itemsize
            if e["name"] == "vertex":
                V = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    if V is None or F is None:
        raise ValueError(f"{path}: no vertices or faces")
    return Mesh(V, F)


def load_mesh(path: Path) -> Mesh:
    return load_obj(path) if Path(path).suffix.lower() == ".obj" else load_ply(path)


def save_ply(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    head = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    rec = np.zeros(len(F), np.dtype([("c", "u1"), ("i", "<i4", (3,))]))
    rec["c"], rec["i"] = 3, F
    with open(path, "wb") as fh:
        fh.write(head.encode())
        fh.write(np.ascontiguousarray(V, "<f4").tobytes())
        fh.write(rec.tobytes())
