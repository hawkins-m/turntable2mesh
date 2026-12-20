"""A small 3D Gaussian splat renderer (torch) for review views: the side-by-side turntable views
of the Brush variants (DESIGN.md §4.9) and, later, the archive pack's preview.

Standard 3DGS formulation, as Brush and gsplat use it: each splat's 3D covariance R S S^T R^T
is projected with the camera's Jacobian, a 0.3 px² low-pass is added, colour comes from
spherical harmonics (degree <= 3) evaluated for the viewing direction plus 0.5, and splats are
alpha-composited front to back per 16 px tile (alpha capped at 0.99, below 1/255 skipped).
Cameras are COLMAP's (world -> camera R, t; PINHOLE fx, fy, cx, cy; pixel centres at +0.5).
It is checked against Brush's own renders of held-out views (tests and the splat report).

Runs on whatever torch device it is given; the pipeline calls it in a GPU worker subprocess
(project rule: GPU work runs in a subprocess). Per-splat matrix products are written out
elementwise (`_bmm`), not as
batched matmul: torch 2.9.1 on ROCm 7.2.1 (gfx1201) returns wrong batched-matmul results for
every batch index from 65,536 on, which put a 94k-splat render 7 dB off Brush on the GPU while
the same code on CPU matched Brush's render. Its 2-D
GEMM is also wrong past 524,288 rows, so the per-splat transform and the per-tile colour sum are
elementwise too: the renderer uses no BLAS on the GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792,
         0.5462742152960396]  # fmt: skip
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435]  # fmt: skip

_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "int": "i4"}


@dataclass
class Splats:
    means: np.ndarray  # (N, 3)
    log_scales: np.ndarray  # (N, 3)
    quats: np.ndarray  # (N, 4) w x y z
    opacity_logit: np.ndarray  # (N,)
    sh: np.ndarray  # (N, 3, K) K = (degree + 1)^2, [..., 0] = DC

    @property
    def degree(self) -> int:
        return int(round(math.sqrt(self.sh.shape[2]))) - 1


def read_ply(path: Path) -> Splats:
    """A binary little-endian 3DGS PLY (Brush's export; properties in any order)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: not a binary little-endian PLY")
    n, props = 0, []
    for ln in header:
        p = ln.split()
        if p[:2] == ["element", "vertex"]:
            n = int(p[2])
        elif p and p[0] == "property":
            props.append((p[2], "<" + _PLY_TYPES[p[1]]))
    arr = np.frombuffer(data, dtype=np.dtype(props), count=n, offset=end)

    def col(name: str) -> np.ndarray:
        return arr[name].astype(np.float32)

    rest = sorted((p for p, _ in props if p.startswith("f_rest_")), key=lambda s: int(s[7:]))
    k = len(rest) // 3 + 1
    sh = np.zeros((n, 3, k), np.float32)
    for c in range(3):
        sh[:, c, 0] = col(f"f_dc_{c}")
        for j in range(1, k):  # INRIA layout: f_rest index = channel * (K - 1) + (j - 1)
            sh[:, c, j] = col(f"f_rest_{c * (k - 1) + j - 1}")
    return Splats(
        means=np.stack([col("x"), col("y"), col("z")], 1),
        log_scales=np.stack([col(f"scale_{i}") for i in range(3)], 1),
        quats=np.stack([col(f"rot_{i}") for i in range(4)], 1),
        opacity_logit=col("opacity"),
        sh=sh,
    )


def _bmm(a, b):
    """Batched (..., i, j) x (..., j, k) as an elementwise product and sum: no BLAS batched
    matmul, which ROCm gets wrong past batch index 65,535 (see the module docstring)."""
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def _transform(points, R, t):
    """points @ R^T + t, elementwise: ROCm's 2-D GEMM is wrong past 524,288 rows (module
    docstring), and a splat can have more splats than that."""
    return (points[:, None, :] * R[None, :, :]).sum(-1) + t


def _sh_color(torch, sh, dirs, degree: int):
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    c = SH_C0 * sh[:, :, 0]
    if degree >= 1:
        c = c - SH_C1 * y * sh[:, :, 1] + SH_C1 * z * sh[:, :, 2] - SH_C1 * x * sh[:, :, 3]
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        c = (c + SH_C2[0] * xy * sh[:, :, 4] + SH_C2[1] * yz * sh[:, :, 5]
             + SH_C2[2] * (2 * zz - xx - yy) * sh[:, :, 6] + SH_C2[3] * xz * sh[:, :, 7]
             + SH_C2[4] * (xx - yy) * sh[:, :, 8])  # fmt: skip
    if degree >= 3:
        c = (c + SH_C3[0] * y * (3 * xx - yy) * sh[:, :, 9] + SH_C3[1] * xy * z * sh[:, :, 10]
             + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, :, 11]
             + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, :, 12]
             + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, :, 13]
             + SH_C3[5] * z * (xx - yy) * sh[:, :, 14]
             + SH_C3[6] * x * (xx - 3 * yy) * sh[:, :, 15])  # fmt: skip
    return torch.clamp(c + 0.5, min=0.0)


class Renderer:
    def __init__(self, splats: Splats, device: str = "cpu", tile: int = 16) -> None:
        import torch

        self.torch = torch
        self.dev = torch.device(device)
        t = lambda a: torch.as_tensor(a, device=self.dev)  # noqa: E731
        self.means = t(splats.means)
        q = t(splats.quats)
        q = q / q.norm(dim=1, keepdim=True)
        w, x, y, z = q.unbind(1)
        self.rot = torch.stack(
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
             2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
             2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1
        ).reshape(-1, 3, 3)  # fmt: skip
        s = torch.exp(t(splats.log_scales))
        m = self.rot * s[:, None, :]
        self.cov3 = _bmm(m, m.transpose(1, 2))
        self.opacity = torch.sigmoid(t(splats.opacity_logit))
        self.sh = t(splats.sh)
        self.degree = splats.degree
        self.tile = tile

    def render(self, R, tvec, fx, fy, cx, cy, w: int, h: int, background=(0.0, 0.0, 0.0)):
        """HxWx3 float image in [0, 1] (numpy) and the HxW alpha."""
        torch = self.torch
        R = torch.as_tensor(np.asarray(R, np.float32), device=self.dev)
        tv = torch.as_tensor(np.asarray(tvec, np.float32), device=self.dev)
        pc = _transform(self.means, R, tv)
        z = pc[:, 2]
        keep = z > 0.01
        idx = torch.nonzero(keep).squeeze(1)
        pc, z = pc[idx], z[idx]
        xz, yz = pc[:, 0] / z, pc[:, 1] / z
        u, v = fx * xz + cx, fy * yz + cy
        # Jacobian of the projection (clamped like 3DGS, to tame splats far off screen)
        lim_x, lim_y = 1.3 * (w / 2) / fx, 1.3 * (h / 2) / fy
        txc = torch.clamp(xz, -lim_x, lim_x) * z
        tyc = torch.clamp(yz, -lim_y, lim_y) * z
        J = torch.zeros(len(idx), 2, 3, device=self.dev)
        J[:, 0, 0] = fx / z
        J[:, 0, 2] = -fx * txc / (z * z)
        J[:, 1, 1] = fy / z
        J[:, 1, 2] = -fy * tyc / (z * z)
        T = _bmm(J, R.expand(len(idx), 3, 3))
        cov = _bmm(_bmm(T, self.cov3[idx]), T.transpose(1, 2))
        a = cov[:, 0, 0] + 0.3
        b = cov[:, 0, 1]
        c = cov[:, 1, 1] + 0.3
        det = a * c - b * b
        ok = det > 1e-12
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
        rad = torch.ceil(3 * torch.sqrt(lam))
        on = ok & (u + rad > 0) & (u - rad < w) & (v + rad > 0) & (v - rad < h)
        sel = torch.nonzero(on).squeeze(1)
        u, v, rad, z = u[sel], v[sel], rad[sel], z[sel]
        inv = torch.stack([c[sel], -b[sel], a[sel]], 1) / det[sel, None]  # conic (A, B, C)
        gidx = idx[sel]
        op = self.opacity[gidx]
        campos = -(R * tv[:, None]).sum(0)  # -R^T t
        dirs = self.means[gidx] - campos
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        col = _sh_color(torch, self.sh[gidx], dirs, self.degree)
        # tile binning, sorted by (tile, depth)
        ts = self.tile
        ntx, nty = (w + ts - 1) // ts, (h + ts - 1) // ts
        x0 = torch.clamp(((u - rad) / ts).floor().long(), 0, ntx - 1)
        x1 = torch.clamp(((u + rad) / ts).floor().long(), 0, ntx - 1)
        y0 = torch.clamp(((v - rad) / ts).floor().long(), 0, nty - 1)
        y1 = torch.clamp(((v + rad) / ts).floor().long(), 0, nty - 1)
        nx, ny = x1 - x0 + 1, y1 - y0 + 1
        cnt = nx * ny
        sp = torch.repeat_interleave(torch.arange(len(sel), device=self.dev), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        k = torch.arange(len(sp), device=self.dev) - start[sp]
        tx = x0[sp] + k % nx[sp]
        ty = y0[sp] + k // nx[sp]
        tid = ty * ntx + tx
        order = torch.argsort(z[sp])  # depth first, then a stable sort by tile
        sp, tid = sp[order], tid[order]
        o2 = torch.argsort(tid, stable=True)
        sp, tid = sp[o2], tid[o2]
        bounds = torch.searchsorted(tid, torch.arange(ntx * nty + 1, device=self.dev))
        img = torch.zeros(h, w, 3, device=self.dev)
        alpha_img = torch.zeros(h, w, device=self.dev)
        oy, ox = torch.meshgrid(
            torch.arange(ts, device=self.dev, dtype=torch.float32),
            torch.arange(ts, device=self.dev, dtype=torch.float32),
            indexing="ij",
        )
        bounds_c = bounds.cpu().numpy()
        for t_ in range(ntx * nty):
            lo, hi = int(bounds_c[t_]), int(bounds_c[t_ + 1])
            if lo == hi:
                continue
            gy, gx = divmod(t_, ntx)
            px = (gx * ts + ox).reshape(-1) + 0.5
            py = (gy * ts + oy).reshape(-1) + 0.5
            s_ = sp[lo:hi]
            dx = px[None, :] - u[s_, None]
            dy = py[None, :] - v[s_, None]
            q = inv[s_]
            power = -0.5 * (q[:, 0:1] * dx * dx + q[:, 2:3] * dy * dy) - q[:, 1:2] * dx * dy
            al = torch.clamp(op[s_, None] * torch.exp(torch.clamp(power, max=0.0)), max=0.99)
            al = torch.where(al < 1 / 255, torch.zeros_like(al), al)
            trans = torch.cumprod(torch.cat([torch.ones_like(al[:1]), 1 - al[:-1]], 0), 0)
            wgt = al * trans
            rgb = (wgt[:, :, None] * col[s_][:, None, :]).sum(0)  # wgt^T @ col, no BLAS
            acc = wgt.sum(0)
            ye, xe = min(ts, h - gy * ts), min(ts, w - gx * ts)
            img[gy * ts : gy * ts + ye, gx * ts : gx * ts + xe] = rgb.reshape(ts, ts, 3)[:ye, :xe]
            alpha_img[gy * ts : gy * ts + ye, gx * ts : gx * ts + xe] = acc.reshape(ts, ts)[
                :ye, :xe
            ]
        bg = torch.as_tensor(background, device=self.dev, dtype=torch.float32)
        img = img + (1 - alpha_img[..., None]) * bg
        return img.clamp(0, 1).cpu().numpy(), alpha_img.cpu().numpy()


def slerp_pose(R0, t0, R1, t1, f: float):
    """A camera between two COLMAP poses: rotation slerped, centre interpolated."""
    from scipy.spatial.transform import Rotation, Slerp

    rots = Rotation.from_matrix(np.stack([R0, R1]))
    R = Slerp([0, 1], rots)([f]).as_matrix()[0]
    c0, c1 = -R0.T @ t0, -R1.T @ t1
    c = (1 - f) * c0 + f * c1
    return R, -R @ c
