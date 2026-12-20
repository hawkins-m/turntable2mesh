"""Read COLMAP TXT models, `model_analyzer` output and keypoint counts from database.db."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass
class Image:
    id: int
    name: str
    camera: int
    R: np.ndarray  # world -> camera
    t: np.ndarray
    n_obs: int  # 2D points with a 3D point
    xy: np.ndarray | None = field(default=None, repr=False)  # (K, 2) 2D points, solve px
    p3d: np.ndarray | None = field(default=None, repr=False)  # (K,) POINT3D_ID or -1

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t


@dataclass
class Model:
    cameras: dict[int, tuple[str, int, int, list[float]]]
    images: dict[int, Image]
    xyz: np.ndarray  # (N, 3)
    error: np.ndarray  # (N,)
    track: np.ndarray  # (N,) track length
    point_ids: np.ndarray | None = field(default=None, repr=False)  # (N,) POINT3D_ID

    def mean_reproj(self) -> float:
        """Mean reprojection error over observations: the points' errors weighted by track
        length. Not model_analyzer's number (COLMAP 4.1 reports the plain mean over points,
        mean_point_error); long tracks have larger errors, so this reads higher (MSI seed 1:
        0.6045 against 0.4461 px, the same model). Used for the multi-start start scores."""
        if len(self.error) == 0:
            return float("nan")
        return float(np.average(self.error, weights=self.track))

    def mean_point_error(self) -> float:
        """Plain mean of the points' reprojection errors: model_analyzer's "Mean reprojection
        error" on COLMAP 4.1, the gate's measure."""
        if len(self.error) == 0:
            return float("nan")
        return float(np.mean(self.error))

    def by_name(self) -> dict[str, Image]:
        return {im.name: im for im in self.images.values()}


def _lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.strip() and ln[0] != "#"]


def read_txt(folder: Path) -> Model:
    cams = {}
    for ln in _lines(folder / "cameras.txt"):
        p = ln.split()
        cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), [float(v) for v in p[4:]])
    imgs = {}
    # images.txt: two lines per image; the second (2D points) may be empty, so don't drop it
    raw = [ln for ln in (folder / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    for head, pts in zip(raw[0::2], raw[1::2], strict=False):
        if not head.strip():
            continue
        p = head.split()
        obs = np.array(pts.split(), float).reshape(-1, 3)  # X Y POINT3D_ID per 2D point
        p3d = obs[:, 2].astype(np.int64)
        imgs[int(p[0])] = Image(
            id=int(p[0]),
            R=quat_to_rot(*map(float, p[1:5])),
            t=np.array([float(v) for v in p[5:8]]),
            camera=int(p[8]),
            name=p[9],
            n_obs=int((p3d != -1).sum()),
            xy=obs[:, :2],
            p3d=p3d,
        )
    xyz, err, track, ids = [], [], [], []
    for ln in _lines(folder / "points3D.txt"):
        p = ln.split()
        ids.append(int(p[0]))
        xyz.append([float(v) for v in p[1:4]])
        err.append(float(p[7]))
        track.append((len(p) - 8) // 2)
    return Model(
        cams,
        imgs,
        np.array(xyz, float).reshape(-1, 3),
        np.array(err, float),
        np.array(track, int),
        np.array(ids, np.int64),
    )


_ANALYZER = {
    "cameras": r"Cameras: (\d+)",
    "images": r"Registered images: (\d+)",
    "points": r"Points: (\d+)",
    "observations": r"Observations: (\d+)",
    "mean_track_length": r"Mean track length: ([\d.]+)",
    "mean_obs_per_image": r"Mean observations per image: ([\d.]+)",
    "mean_reproj_error_px": r"Mean reprojection error: ([\d.]+)",
}


def parse_analyzer(text: str) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, pat in _ANALYZER.items():
        m = re.search(pat, text)
        out[key] = float(m.group(1)) if m else None
    return out


def keypoint_counts(database: Path) -> dict[str, int]:
    """{image name: number of keypoints} from database.db."""
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT images.name, keypoints.rows FROM images "
            "LEFT JOIN keypoints ON images.image_id = keypoints.image_id"
        ).fetchall()
    finally:
        con.close()
    return {name: int(n or 0) for name, n in rows}


# --- exact poses and cameras from a binary model (photos added: "old poses unchanged") ---------

# camera model id -> number of parameters (COLMAP's models.h)
_CAM_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12, 11: 4}


def read_poses_bin(folder: Path) -> dict[str, tuple[tuple[float, ...], tuple[float, ...], int]]:
    """{image name: (qvec wxyz, tvec, camera id)} read bit-exactly from images.bin."""
    import struct

    b = (Path(folder) / "images.bin").read_bytes()
    (n,) = struct.unpack_from("<Q", b, 0)
    o, out = 8, {}
    for _ in range(n):
        o += 4  # image id
        q = struct.unpack_from("<4d", b, o)
        t = struct.unpack_from("<3d", b, o + 32)
        (cam,) = struct.unpack_from("<I", b, o + 56)
        o += 60
        e = b.index(b"\0", o)
        name = b[o:e].decode()
        o = e + 1
        (m,) = struct.unpack_from("<Q", b, o)
        o += 8 + 24 * m
        out[name] = (q, t, cam)
    return out


def read_cameras_bin(folder: Path) -> dict[int, tuple[int, int, int, tuple[float, ...]]]:
    """{camera id: (model id, width, height, params)} read bit-exactly from cameras.bin."""
    import struct

    b = (Path(folder) / "cameras.bin").read_bytes()
    (n,) = struct.unpack_from("<Q", b, 0)
    o, out = 8, {}
    for _ in range(n):
        cid, model, w, h = struct.unpack_from("<IiQQ", b, o)
        o += 24
        k = _CAM_NPARAMS[model]
        out[cid] = (model, w, h, struct.unpack_from(f"<{k}d", b, o))
        o += 8 * k
    return out
