"""Synthetic turntable captures, generated in code (project rule: no real data in git).

A numpy ray-caster renders a textured box standing on a dark turntable disc (with a lighter
triangle pattern, like the real one) in front of a light grey backdrop. The camera is fixed per
ring; the box and disc rotate by 360°/n per frame. Camera height changes the backdrop seen
behind the object, as in a real booth. Ground truth comes with every frame: object mask, fg
mask (object + turntable) and the camera pose in the object's frame (COLMAP convention:
x_cam = R @ X + t).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

BOX_HALF = np.array([0.30, 0.35, 0.20])  # half sizes (x, y, z)
BOX_CENTER = np.array([0.0, 0.35, 0.0])  # stands on the disc top (y = 0)
ARM_HALF = np.array([0.18, 0.12, 0.12])
ARM_CENTER = np.array([0.46, 0.12, 0.05])  # a smaller block against one side
BOXES = [(BOX_CENTER, BOX_HALF), (ARM_CENTER, ARM_HALF)]
DISC_R, DISC_T = 1.0, 0.08


@dataclass
class Frame:
    rgb: np.ndarray  # HxWx3 uint8
    obj: np.ndarray  # HxW bool, object only
    fg: np.ndarray  # HxW bool, object + turntable
    R: np.ndarray  # world(object frame) -> camera
    t: np.ndarray


@dataclass
class Ring:
    height: float
    frames: list[Frame] = field(default_factory=list)
    focal_px: float = 0.0


def _texture(seed: int, n: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.random((n, n, 3))
    # a few smooth blobs on top of the noise, so features exist at several scales
    yy, xx = np.mgrid[0:n, 0:n] / n
    for _ in range(6):
        cx, cy, r = rng.random(3) * [1, 1, 0.3] + [0, 0, 0.05]
        base += 0.6 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / r**2)[..., None] * rng.random(3)
    base -= base.min()
    return (base / base.max() * 0.8 + 0.1).astype(np.float32)


_TEX = {k: _texture(k) for k in range(6)}
_TEX_COARSE = {k: _texture(k, 32) for k in range(6)}  # SfM tests: ~600 SIFT keypoints per frame


def _sample(tex: np.ndarray, uv: np.ndarray, bilinear: bool) -> np.ndarray:
    n = tex.shape[0]
    if not bilinear:
        ij = np.clip((uv * (n - 1)).round().astype(int), 0, n - 1)
        return tex[ij[:, 1], ij[:, 0]]
    f = np.clip(uv * (n - 1), 0, n - 1.000001)
    i0 = f.astype(int)
    w = (f - i0)[..., None]
    x0, y0, x1, y1 = i0[:, 0], i0[:, 1], i0[:, 0] + 1, i0[:, 1] + 1
    top = tex[y0, x0] * (1 - w[:, 0]) + tex[y0, x1] * w[:, 0]
    bot = tex[y1, x0] * (1 - w[:, 0]) + tex[y1, x1] * w[:, 0]
    return top * (1 - w[:, 1]) + bot * w[:, 1]


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World->camera rotation (camera looks along +z, y down, x right)."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def marker_texture(layout: dict, ppm: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """(alpha, value) textures of a marker layout seen from above, at ppm px/mm over the
    turntable's square: alpha = printed paper (each marker on a white square with a one-module
    quiet zone), value = paper white or cell black. Row 0 = +y (far side)."""
    import cv2

    from turntable2mesh.aids.markers import cell_polys

    r = layout["turntable_diameter_mm"] / 2
    n = int(np.ceil(2 * r * ppm))
    alpha = np.zeros((n, n), np.float32)
    value = np.full((n, n), 0.92, np.float32)

    def px(p):
        q = np.column_stack([(p[:, 0] + r) * ppm, (r - p[:, 1]) * ppm]) * 16
        return np.round(q).astype(np.int32)

    mod = layout["module_mm"]
    for mk in layout["markers"]:
        c = np.array(mk["corners_mm"], float)
        ctr = c.mean(0)
        grown = ctr + (c - ctr) * (1 + 2 * mod / layout["marker_size_mm"])
        cv2.fillConvexPoly(alpha, px(grown), 1.0, cv2.LINE_AA, shift=4)
    for poly in cell_polys(layout):
        cv2.fillConvexPoly(value, px(poly), 0.05, cv2.LINE_AA, shift=4)
    return alpha, value


def paste_chart(rgb: np.ndarray, x0: int, y0: int, sw: int) -> np.ndarray:
    """A 24-patch colour chart (reference sRGB values) on a black card, pasted at (x0, y0)."""
    from turntable2mesh.aids.chart import reference_srgb

    out = rgb.copy()
    gap = max(2, sw // 6)
    w, h = 6 * sw + 7 * gap, 4 * sw + 5 * gap
    out[y0 : y0 + h, x0 : x0 + w] = 20
    for k, c in enumerate(reference_srgb()):
        r, q = divmod(k, 6)
        ys, xs = y0 + gap + r * (sw + gap), x0 + gap + q * (sw + gap)
        out[ys : ys + sw, xs : xs + sw] = (np.asarray(c) * 255 + 0.5).astype(np.uint8)
    return out


def render_ring(
    n_frames: int = 24,
    height: float = 1.2,
    size: tuple[int, int] = (320, 240),
    distance: float = 5.0,
    fov_deg: float = 30.0,
    drop: dict[int, float] | None = None,
    coarse_texture: bool = False,
    angles_deg: list[float] | None = None,
    markers: dict | None = None,
    cover: tuple[float, float, float] | None = None,
    objects: bool = True,
) -> Ring:
    """Render one ring. `drop` = {frame: fraction}: that frame's object mask loses its top
    `fraction` (a stand-in for a mask failure; the pixels still show the object).
    Phase 2 aids: `angles_deg` = the turntable angle of each frame (counter-clockwise seen from
    above; default 360 k / n); `markers` = a marker layout (aids.markers.make_layout) printed
    on the disc top (its diameter = the disc); `cover` = a plain disc colour instead of the
    dark lattice; objects=False renders a clean plate (empty turntable)."""
    if angles_deg is not None:
        n_frames = len(angles_deg)
    mtex = marker_texture(markers) if markers is not None else None
    w, h = size
    f = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
    eye = np.array([0.0, height, distance])
    target = np.array([0.0, 0.3, 0.0])
    Rc = _look_at(eye, target)  # world -> cam for the static (turntable-at-0°) world
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dirs_cam = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1)
    dirs_w = dirs_cam @ Rc  # cam -> world (Rc is orthonormal)
    dirs_w /= np.linalg.norm(dirs_w, axis=-1, keepdims=True)
    # backdrop: fixed per ring, depends on the ray's world direction (so on camera height)
    elev = dirs_w[..., 1]
    azim = np.arctan2(dirs_w[..., 0], -dirs_w[..., 2])
    back = 0.78 + 0.12 * elev + 0.03 * np.sin(3 * azim) + 0.02 * np.cos(9 * elev)
    # booth structure that moves with camera height: the cove seam where the sweep meets the
    # back wall, and the darker side panels
    back += 0.08 * np.tanh((elev + 0.12) * 25) - 0.10 * (np.abs(azim) > 0.32)
    back = np.repeat(back[..., None], 3, -1) * np.array([1.0, 0.99, 0.97])

    ring = Ring(height=height, focal_px=float(f))
    for k in range(n_frames):
        a = np.radians(angles_deg[k]) if angles_deg is not None else 2 * np.pi * k / n_frames
        Ro = _rot_y(-a)  # world -> object frame (the object turned by +a)
        o = Ro @ eye
        d = dirs_w @ Ro.T
        rgb = back.copy()
        depth = np.full((h, w), np.inf)
        obj = np.zeros((h, w), bool)
        fg = np.zeros((h, w), bool)

        # boxes (slab test): the main block plus a smaller "arm" on one side, so the object
        # has no rotational symmetry (half a turn must not look like the start)
        for bc, bh in BOXES if objects else []:
            lo, hi = bc - bh, bc + bh
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo - o) / d, (hi - o) / d
            tmin = np.nanmax(np.minimum(t1, t2), -1)
            tmax = np.nanmin(np.maximum(t1, t2), -1)
            hit = (tmax >= tmin) & (tmin > 0) & (tmin < depth)
            p = o + d * tmin[..., None]
            q = (p - bc) / bh  # -1..1 on the box
            axis = np.argmax(np.abs(q), -1)
            col = np.zeros((h, w, 3), np.float32)
            for ax in range(3):
                for sign in (-1, 1):
                    face = hit & (axis == ax) & (np.sign(q[..., ax]) == sign)
                    if not face.any():
                        continue
                    uv = np.delete(q[face], ax, -1) * 0.5 + 0.5
                    texs = _TEX_COARSE if coarse_texture else _TEX
                    tex = texs[ax * 2 + (sign > 0)]
                    shade = 0.75 + 0.25 * (ax == 1)
                    col[face] = _sample(tex, uv, coarse_texture) * shade
            rgb[hit] = col[hit]
            depth[hit] = tmin[hit]
            obj |= hit
            fg |= hit

        # disc top (y = 0) and side (cylinder r = DISC_R, -DISC_T < y < 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = -o[1] / d[..., 1]
        pt = o + d * tt[..., None]
        top = (tt > 0) & (np.hypot(pt[..., 0], pt[..., 2]) <= DISC_R) & (tt < depth)
        ang = np.arctan2(pt[..., 2], pt[..., 0])
        rad = np.hypot(pt[..., 0], pt[..., 2])
        tri = (np.mod(ang * 12 / np.pi + rad * 6, 2.0) < 0.6) & (rad > 0.15)
        disc_col = np.where(tri[..., None], 0.28, 0.08) * np.ones(3)
        if cover is not None:
            disc_col = np.broadcast_to(np.asarray(cover, float), disc_col.shape).copy()
        if mtex is not None and top.any():
            # layout frame seen from above: x right, y = -z (away from the camera at +z)
            mm = markers["turntable_diameter_mm"] / 2 / DISC_R
            r_mm = markers["turntable_diameter_mm"] / 2
            uv = np.column_stack(
                [(pt[top][:, 0] * mm + r_mm) / (2 * r_mm), (r_mm + pt[top][:, 2] * mm) / (2 * r_mm)]
            )
            al = _sample(mtex[0][..., None], uv, True)[:, 0]
            va = _sample(mtex[1][..., None], uv, True)[:, 0]
            disc_col[top] = disc_col[top] * (1 - al[:, None]) + (al * va)[:, None]
        rgb[top] = disc_col[top]
        depth[top] = tt[top]
        fg |= top
        a2 = d[..., 0] ** 2 + d[..., 2] ** 2
        b2 = 2 * (o[0] * d[..., 0] + o[2] * d[..., 2])
        c2 = o[0] ** 2 + o[2] ** 2 - DISC_R**2
        disc_ = b2**2 - 4 * a2 * c2
        with np.errstate(invalid="ignore", divide="ignore"):
            ts = (-b2 - np.sqrt(np.maximum(disc_, 0))) / (2 * a2)
        ys = o[1] + d[..., 1] * ts
        side = (disc_ >= 0) & (ts > 0) & (ys < 0) & (ys > -DISC_T) & (ts < depth)
        rgb[side] = 0.06
        fg |= side

        obj_mask = obj.copy()
        if drop and k in drop:
            ys_, _ = np.nonzero(obj_mask)
            if len(ys_):
                cut = ys_.min() + drop[k] * (ys_.max() - ys_.min())
                obj_mask[: int(cut), :] = False

        # pose of the camera in the object frame: x_cam = Rc @ (Ro^T X - eye)
        R = Rc @ Ro.T
        t = -Rc @ eye
        img = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        ring.frames.append(Frame(rgb=img, obj=obj_mask, fg=fg, R=R, t=t))
    return ring


def write_photo_folder(
    folder: Path,
    heights: tuple[float, ...] = (1.2, 2.0),
    n_frames: int = 12,
    size: tuple[int, int] = (320, 240),
    start: datetime = datetime(2026, 1, 2, 10, 0, 0),
    frame_gap_s: float = 6.0,
    ring_gap_s: float = 90.0,
    first_number: int = 1000,
) -> list[Ring]:
    """Write rings as camera JPEGs with EXIF (fake camera; timestamps with gaps between
    rings). Returns the rings (ground truth)."""
    folder.mkdir(parents=True, exist_ok=True)
    rings = []
    t = start
    num = first_number
    sensor_w_mm = 36.0
    for hgt in heights:
        ring = render_ring(n_frames, hgt, size)
        rings.append(ring)
        focal_mm = ring.focal_px * sensor_w_mm / size[0]
        for fr in ring.frames:
            im = Image.fromarray(fr.rgb)
            exif = Image.Exif()
            exif[0x010F] = "Synth"
            exif[0x0110] = "SynthCam"
            exif[0x0112] = 1
            ifd = exif.get_ifd(0x8769)
            ifd[0x9003] = t.strftime("%Y:%m:%d %H:%M:%S")
            ifd[0x9291] = f"{t.microsecond // 10000:02d}"
            ifd[0x920A] = round(focal_mm, 3)
            ifd[0xA20E] = size[0] / (sensor_w_mm / 25.4)  # px per inch
            ifd[0xA210] = 2
            ifd[0xA002] = size[0]
            ifd[0xA003] = size[1]
            ifd[0x8822] = 1  # Manual
            im.save(folder / f"IMG_{num:04d}.JPG", exif=exif, quality=95)
            num += 1
            t += timedelta(seconds=frame_gap_s)
        t += timedelta(seconds=ring_gap_s)
    return rings
