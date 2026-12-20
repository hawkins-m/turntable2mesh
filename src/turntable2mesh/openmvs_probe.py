"""Does this OpenMVS's TextureMesh level seams correctly? A three-second synthetic test.

OpenMVS v2.4.0 as released contains upstream commit b9f03be, whose image sampler reads 8-bit
pixels as floats when seam levelling samples a view: the texture comes out black for most faces
(docs/INSTALL.md 3b). The fix is upstream (eeedab7, after v2.4.0) and in tools/openmvs_build.sh
(the revert). A version string can't tell the builds apart, so this textures a small scene with
known colours: a plane seen by four views at different gains (so the faces split into patches and
seam levelling runs), and compares the texture with the views. Measured 2026-12-10: the stock
v2.4.0 build gives 77 % near-black texels (mean 35), the patched builds 6 % (mean 127).
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SIZE, FOCAL = 320, 300.0
GAINS = (0.85, 0.95, 1.05, 1.15)
ANGLES = (-35, -15, 15, 35)
EMPTY = (255, 127, 39)  # TextureMesh's default empty colour
MAX_DARK_SHARE = 0.3  # near-black share of the used texels above which the build is broken


def _quat(R: np.ndarray) -> tuple[float, float, float, float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
            (R[1, 0] - R[0, 1]) / (4 * w))  # fmt: skip


def write_scene(w: Path) -> float:
    """COLMAP text model, four rendered views and a plane mesh in `w`; returns the mean grey of
    the plane in the views (what a correct texture averages to)."""
    (w / "sparse").mkdir(parents=True, exist_ok=True)
    (w / "images").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    base = (rng.random((40, 40)) * 60 + 100).astype(np.uint8)
    tex = np.asarray(Image.fromarray(base).resize((SIZE, SIZE), Image.BILINEAR)).astype(float)
    lines, seen = [], []
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    rays = np.stack([(u - SIZE / 2) / FOCAL, (v - SIZE / 2) / FOCAL, np.ones(u.shape)], -1)
    for i, (ang, gain) in enumerate(zip(ANGLES, GAINS, strict=True)):
        a = math.radians(ang)
        C = np.array([2.5 * math.sin(a), 0.0, -2.5 * math.cos(a)])  # looking at the origin
        z = -C / np.linalg.norm(C)
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])  # world -> camera
        t = -R @ C
        d = rays @ R
        P = C + d * (-C[2] / d[..., 2])[..., None]
        inside = (np.abs(P[..., 0]) <= 1) & (np.abs(P[..., 1]) <= 1)
        tu = ((P[..., 0] + 1) / 2 * (SIZE - 1)).clip(0, SIZE - 1).astype(int)
        tv = ((P[..., 1] + 1) / 2 * (SIZE - 1)).clip(0, SIZE - 1).astype(int)
        img = np.zeros((SIZE, SIZE))
        img[inside] = tex[tv[inside], tu[inside]] * gain
        seen.append(img[inside].mean())
        g = img.clip(0, 255).astype(np.uint8)
        Image.fromarray(np.dstack([g, g, g])).save(w / "images" / f"v{i}.png")
        q = _quat(R)
        lines.append(f"{i + 1} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} 1 v{i}.png\n\n")
    half = SIZE / 2
    cam = f"1 PINHOLE {SIZE} {SIZE} {FOCAL} {FOCAL} {half} {half}\n"
    (w / "sparse" / "cameras.txt").write_text(cam)
    (w / "sparse" / "images.txt").write_text("".join(lines))
    (w / "sparse" / "points3D.txt").write_text("")
    n = 16
    vs = [(-1 + 2 * i / n, -1 + 2 * j / n, 0.0) for j in range(n + 1) for i in range(n + 1)]
    fs = []
    for j in range(n):
        for i in range(n):
            a0 = j * (n + 1) + i
            fs += [(a0, a0 + n + 2, a0 + 1), (a0, a0 + n + 1, a0 + n + 2)]  # normals to the views
    head = ["ply", "format ascii 1.0", f"element vertex {len(vs)}", "property float x",
            "property float y", "property float z", f"element face {len(fs)}",
            "property list uchar int vertex_indices", "end_header"]  # fmt: skip
    body = [f"{x} {y} {z}" for x, y, z in vs] + [f"3 {a} {b} {c}" for a, b, c in fs]
    (w / "plane.ply").write_text("\n".join(head + body) + "\n")
    return float(np.mean(seen))


def probe(d: Path, timeout: float = 120) -> dict[str, Any]:
    """{"ok": True | False | None, "detail": ..., numbers}. None: the test couldn't run."""
    with tempfile.TemporaryDirectory(prefix="t2m-openmvs-probe-") as tmp:
        w = Path(tmp)
        expected = write_scene(w)
        for cmd in (
            [str(d / "InterfaceCOLMAP"), "-i", ".", "-o", "scene.mvs", "--image-folder", "images",
             "-w", str(w)],
            [str(d / "TextureMesh"), "-i", "scene.mvs", "-m", "plane.ply", "-o", "tex.mvs",
             "--export-type", "obj", "--global-seam-leveling", "1", "--local-seam-leveling", "1",
             "--resolution-level", "0", "--max-threads", "1", "-w", str(w)],
        ):  # fmt: skip
            try:
                r = subprocess.run(cmd, cwd=w, capture_output=True, text=True, timeout=timeout)
            except (OSError, subprocess.SubprocessError) as e:
                return {"ok": None, "detail": f"{Path(cmd[0]).name} didn't run: {e}"}
            if r.returncode != 0:
                return {"ok": None, "detail": f"{Path(cmd[0]).name} exit {r.returncode}"}
        maps = sorted(w.glob("tex*_map_Kd.*"))
        if not maps:
            return {"ok": None, "detail": "TextureMesh wrote no texture"}
        a = np.asarray(Image.open(maps[0]).convert("RGB")).astype(int)
        used = a[np.abs(a - EMPTY).sum(-1) >= 30]
        if len(used) == 0:
            return {"ok": None, "detail": "the texture has no textured faces"}
        grey = float(used.mean())
        dark = float((used.sum(-1) < 30).mean())
        ok = dark <= MAX_DARK_SHARE and grey >= 0.6 * expected
        return {"ok": ok, "mean": round(grey, 1), "expected": round(expected, 1),
                "dark_share": round(dark, 3),
                "detail": f"test texture mean {grey:.0f} (views {expected:.0f}), "
                          f"{dark:.0%} near-black"}  # fmt: skip
