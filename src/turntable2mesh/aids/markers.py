"""ArUco markers on the turntable top (DESIGN.md §4.2).

The layout file (JSON, made by `tools/aruco_sheet.py` with `make_layout`) gives the
dictionary, the marker IDs and every marker's corners in mm in the turntable frame: origin at
the turntable centre, x right, y up, seen from above as printed. Its path comes from the user
config (`[aids] marker_layout`), overridable per project (`[aids] marker_layout` in
project.toml). A detected marker whose ID isn't in the file, or markers that don't fit the
file's geometry, are reported, never guessed around.

Geometry. The markers lie on the turntable top, which turns about its centre while the camera
stays put, so every frame of a ring obeys  p = G · R(θ_frame) · X : X the layout corners (mm),
R a rotation about the turntable centre, G one plane-to-image homography for the ring. One
joint least-squares fit gives G and each frame's θ (so a frame with a single visible marker
still gets an angle). G maps the turntable circle to the top-face ellipse; a frame whose
corners don't fit G is a camera that moved (or a misdetection), reported per frame.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LAYOUT_FORMAT = 1
DEFAULT_DICT = "DICT_4X4_50"


class LayoutError(ValueError):
    """The marker layout file is missing or invalid; the message says what to fix."""


# --- layout -----------------------------------------------------------------------------


def dictionary(name: str):
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise LayoutError(f"unknown ArUco dictionary {name!r}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def marker_bits(d, mid: int) -> np.ndarray:
    """Marker grid including its black border, 1 = black."""
    n = d.markerSize + 2
    return (cv2.aruco.generateImageMarker(d, mid, n, borderBits=1) < 128).astype(np.uint8)


def make_layout(diameter: float, frac: float = 0.065, dict_name: str = DEFAULT_DICT) -> dict:
    """Markers around the outer ring, each turned so its top edge faces the rim, leaving the
    centre clear for the object. Marker side = frac x diameter (rounded to 0.5 mm); gaps
    between markers and to the rim are at least one module (one cell of the marker grid)."""
    d = dictionary(dict_name)
    cells = d.markerSize + 2
    m = round(frac * diameter * 2) / 2
    module = m / cells
    edge = max(module, 2.0)  # quiet zone to the rim; at least 2 mm for cutting
    rc = diameter / 2 - edge - m / 2  # marker centre radius
    r_in = rc - m / 2
    n = int(2 * math.pi * r_in // (m + 2 * module))  # >= 2 modules gap at the inner edge
    n = min(n, d.bytesList.shape[0])
    if n < 4:
        raise LayoutError(f"only {n} markers fit; lower the marker fraction")
    markers = []
    for i in range(n):
        ang = 2 * math.pi * i / n  # 0 = +x, counter-clockwise seen from above
        cx, cy = rc * math.cos(ang), rc * math.sin(ang)
        out = np.array([math.cos(ang), math.sin(ang)])  # marker "up" = towards the rim
        right = np.array([math.sin(ang), -math.cos(ang)])  # marker "right", clockwise
        c = np.array([cx, cy])
        h = m / 2
        corners = [c - right * h + out * h, c + right * h + out * h,
                   c + right * h - out * h, c - right * h - out * h]  # fmt: skip
        markers.append(
            {"id": i, "angle_deg": round(math.degrees(ang), 3),
             "centre_mm": [round(cx, 3), round(cy, 3)],
             "corners_mm": [[round(float(v), 3) for v in p] for p in corners]}
        )  # fmt: skip
    return {
        "format": LAYOUT_FORMAT,
        "dictionary": dict_name,
        "marker_bits": d.markerSize,
        "border_bits": 1,
        "turntable_diameter_mm": diameter,
        "marker_size_mm": m,
        "module_mm": round(module, 3),
        "marker_frac_of_diameter": round(m / diameter, 4),
        "centre_radius_mm": round(rc, 3),
        "clear_centre_diameter_mm": round(2 * (r_in - module), 1),
        "frame": "origin at the turntable centre, x right, y up, seen from above as printed; "
        "corners TL, TR, BR, BL of the marker image (OpenCV order); marker top edge faces "
        "the rim; marker i at angle 360*i/n counter-clockwise from +x",
        "ids": [mk["id"] for mk in markers],
        "markers": markers,
    }


def cell_polys(lay: dict) -> list[np.ndarray]:
    """Black cells of every marker as quads in mm."""
    d = dictionary(lay["dictionary"])
    cells = d.markerSize + 2
    polys = []
    for mk in lay["markers"]:
        tl, tr, _br, bl = (np.array(p, float) for p in mk["corners_mm"])
        ex, ey = (tr - tl) / cells, (bl - tl) / cells
        bits = marker_bits(d, mk["id"])
        for r in range(cells):
            for c in range(cells):
                if bits[r, c]:
                    o = tl + ex * c + ey * r
                    polys.append(np.array([o, o + ex, o + ex + ey, o + ey]))
    return polys


@dataclass
class Layout:
    dictionary: str
    diameter_mm: float
    marker_size_mm: float
    corners: dict[int, np.ndarray]  # id -> (4, 2) mm
    digest: str
    name: str = ""
    placeholder: bool = False
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def ids(self) -> list[int]:
        return sorted(self.corners)


def parse_layout(data: dict, name: str = "", digest_: str | None = None) -> Layout:
    if data.get("format") != LAYOUT_FORMAT:
        raise LayoutError(f"{name or 'layout'}: format {data.get('format')!r}, expected 1")
    try:
        dict_name = str(data["dictionary"])
        dia = float(data["turntable_diameter_mm"])
        size = float(data["marker_size_mm"])
        markers = data["markers"]
    except (KeyError, TypeError, ValueError) as e:
        raise LayoutError(f"{name or 'layout'}: missing or invalid field {e}") from e
    dictionary(dict_name)
    corners: dict[int, np.ndarray] = {}
    for mk in markers:
        c = np.asarray(mk.get("corners_mm"), float)
        mid = int(mk.get("id", -1))
        if c.shape != (4, 2) or mid < 0:
            raise LayoutError(f"{name or 'layout'}: marker {mk.get('id')!r} needs 4 corners")
        if mid in corners:
            raise LayoutError(f"{name or 'layout'}: duplicate marker id {mid}")
        corners[mid] = c
    if not corners:
        raise LayoutError(f"{name or 'layout'}: no markers")
    if digest_ is None:
        digest_ = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return Layout(
        dictionary=dict_name,
        diameter_mm=dia,
        marker_size_mm=size,
        corners=corners,
        digest=digest_,
        name=name,
        placeholder=bool(data.get("placeholder", False)),
        raw=data,
    )


def load_layout(path: Path) -> Layout:
    path = Path(path).expanduser()
    if not path.is_file():
        raise LayoutError(f"marker layout file not found: {path}")
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise LayoutError(f"{path.name}: not valid JSON: {e}") from e
    return parse_layout(data, path.name, hashlib.sha256(raw).hexdigest())


def layout_setting(project) -> str | None:
    """The layout path: project.toml [aids] marker_layout, else the user config's."""
    p = project.meta.get("aids", {}).get("marker_layout")
    return p or project.config.get("aids", {}).get("marker_layout") or None


def project_layout(project) -> Layout | None:
    """The project's marker layout, or None when none is configured. Raises LayoutError when
    one is configured but unreadable."""
    p = layout_setting(project)
    return load_layout(Path(p)) if p else None


# --- detection --------------------------------------------------------------------------


def detector(dict_name: str = DEFAULT_DICT):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary(dict_name), params)


def detect(gray: np.ndarray, det) -> dict[int, list[list[float]]]:
    """Marker id -> 4 corners (px, OpenCV order TL, TR, BR, BL). An ID seen twice is dropped
    (it can't be told which copy is the layout's)."""
    corners, ids, _rej = det.detectMarkers(gray)
    out: dict[int, list[list[float]]] = {}
    seen: set[int] = set()
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel(), strict=True):
        i = int(i)
        if i in seen:
            out.pop(i, None)
            continue
        seen.add(i)
        out[i] = [[round(float(x), 2), round(float(y), 2)] for x, y in c.reshape(4, 2)]
    return out


# --- ring geometry ----------------------------------------------------------------------


def rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.c_[pts, np.ones(len(pts))] @ h.T
    return q[:, :2] / q[:, 2:3]


def _pairs(obs: dict[int, Any], layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """(layout mm (N, 2), image px (N, 2)) for the markers of one frame that the layout has."""
    xs, ps = [], []
    for mid, c in obs.items():
        mid = int(mid)
        if mid in layout.corners:
            xs.append(layout.corners[mid])
            ps.append(np.asarray(c, float).reshape(4, 2))
    if not xs:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(xs), np.concatenate(ps)


def _procrustes_angle(x: np.ndarray, y: np.ndarray) -> float:
    """Rotation about the origin taking x onto y (least squares)."""
    cross = float(np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]))
    dot = float(np.sum(x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1]))
    return math.atan2(cross, dot)


@dataclass
class RingFit:
    G: np.ndarray  # turntable plane (mm, at the reference frame's rotation) -> image px
    theta: dict[str, float]  # frame key -> rotation (radians, counter-clockwise from above)
    resid_px: dict[str, float]  # frame key -> median reprojection error
    n_markers: dict[str, int]
    reference: str
    median_resid_px: float
    unknown_ids: list[int] = field(default_factory=list)

    def ellipse_points(self, radius_mm: float, n: int = 360) -> np.ndarray:
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return apply_h(self.G, radius_mm * np.c_[np.cos(a), np.sin(a)])


def fit_ring(
    obs: dict[str, dict[int, Any]], layout: Layout, min_markers: int = 1
) -> RingFit | None:
    """Joint fit of G and every frame's angle. `obs`: frame key -> {marker id: corners px}.
    Frames with fewer than `min_markers` layout markers get no angle. None when no frame has
    two markers (a homography needs more than one marker to start from reliably)."""
    from scipy.optimize import least_squares

    unknown = sorted({int(m) for o in obs.values() for m in o} - set(layout.corners))
    pairs = {k: _pairs(o, layout) for k, o in obs.items()}
    pairs = {k: v for k, v in pairs.items() if len(v[0]) >= 4 * min_markers}
    if not pairs:
        return None
    ref = max(pairs, key=lambda k: len(pairs[k][0]))
    if len(pairs[ref][0]) < 8:
        return None
    x_ref, p_ref = pairs[ref]
    g0, _ = cv2.findHomography(x_ref, p_ref, 0)
    if g0 is None:
        return None
    g0 = g0 / g0[2, 2]
    keys = [k for k in pairs if k != ref]
    gi = np.linalg.inv(g0)
    th0 = [_procrustes_angle(pairs[k][0], apply_h(gi, pairs[k][1])) for k in keys]

    def unpack(q):
        g = np.append(q[:8], 1.0).reshape(3, 3)
        return g, dict(zip(keys, q[8:], strict=True))

    def res(q):
        g, th = unpack(q)
        out = [(apply_h(g, x_ref) - p_ref).ravel()]
        for k in keys:
            x, p = pairs[k]
            out.append((apply_h(g @ rot(th[k]), x) - p).ravel())
        return np.concatenate(out)

    q0 = np.r_[g0.ravel()[:8], th0]
    sol = least_squares(res, q0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=200)
    g, th = unpack(sol.x)
    th[ref] = 0.0
    resid, nmk = {}, {}
    for k, (x, p) in pairs.items():
        e = np.linalg.norm(apply_h(g @ rot(th[k]), x) - p, axis=1)
        resid[k] = float(np.median(e))
        nmk[k] = len(x) // 4
    return RingFit(
        G=g,
        theta=th,
        resid_px=resid,
        n_markers=nmk,
        reference=ref,
        median_resid_px=float(np.median(list(resid.values()))),
        unknown_ids=unknown,
    )


def top_ellipse(points: np.ndarray) -> tuple[float, float, float, float, float]:
    """(cx, cy, a, b, roll) of the ellipse through `points` (the projected turntable rim):
    a = half width along the roll axis, as in qa.turntable.Turntable."""
    from scipy.optimize import least_squares

    from turntable2mesh.qa.turntable import ellipse_r

    x, y = points[:, 0], points[:, 1]
    p0 = [x.mean(), y.mean(), (x.max() - x.min()) / 2, max((y.max() - y.min()) / 2, 1.0), 0.0]

    def res(q):
        cx, cy, a, b, th = q
        return (ellipse_r((cx, cy, a, b, 0.0, th), x, y) - 1) * b

    lim = math.radians(30)
    lb = [-np.inf, -np.inf, 1.0, 0.5, -lim]
    ub = [np.inf, np.inf, np.inf, np.inf, lim]
    sol = least_squares(res, p0, bounds=(lb, ub))
    cx, cy, a, b, th = (float(v) for v in sol.x)
    return cx, cy, a, b, th


def lower_arc(top: tuple[float, ...], xs: np.ndarray) -> np.ndarray:
    """y of the top ellipse's lower arc at columns xs (NaN outside it)."""
    cx, cy, a, b, th = top
    phi = np.linspace(0, np.pi, 721)
    u, v = a * np.cos(phi), b * np.sin(phi)  # v > 0: lower half (image y down)
    c, s = math.cos(th), math.sin(th)
    px, py = cx + u * c - v * s, cy + u * s + v * c
    o = np.argsort(px)
    return np.interp(xs, px[o], py[o], left=np.nan, right=np.nan)


def sweep_from_fg(top: tuple[float, ...], fg: np.ndarray, max_frac: float = 0.3) -> float | None:
    """The turntable's side band (px): how far the plate's foreground reaches below the top
    ellipse's lower arc, median over the central columns. None when it can't be measured."""
    cx, _cy, a, _b, _th = top
    h, w = fg.shape
    xs = np.arange(max(0, int(cx - 0.7 * a)), min(w, int(cx + 0.7 * a) + 1))
    if len(xs) < 10:
        return None
    arc = lower_arc(top, xs.astype(float))
    gaps = []
    for x, ya in zip(xs, arc, strict=True):
        if not np.isfinite(ya):
            continue
        col = np.nonzero(fg[:, x])[0]
        col = col[col >= ya - 3]
        if len(col) == 0:
            continue
        # the run of foreground that starts at the arc: the turntable's side band
        run = col[0]
        for yy in col[1:]:
            if yy != run + 1:
                break
            run = yy
        if run + 1 >= h:  # runs off the frame: not measurable
            continue
        gaps.append(run - ya)
    if len(gaps) < 0.3 * len(xs):
        return None
    t = float(np.median(gaps))
    return float(np.clip(t, 0.0, max_frac * a))


def region_params(top: tuple[float, ...], t: float):
    """qa.turntable.Turntable for a top-face ellipse swept down by t px (the model's centre is
    the middle of the sweep)."""
    from turntable2mesh.qa.turntable import Turntable

    cx, cy, a, b, th = top
    return Turntable(cx - t / 2 * math.sin(th), cy + t / 2 * math.cos(th), a, b, t, th)


def angle_report(
    keys: list[str], theta: dict[str, float], step_tol_deg: float = 1.0, step_tol_rel: float = 0.25
) -> dict:
    """Angles in capture order relative to the first frame with one, in the direction of the
    turn; steps per frame; uneven steps; closure (the gap from the last frame back to the
    first, in steps)."""
    idx = [i for i, k in enumerate(keys) if k in theta]
    out: dict[str, Any] = {"frames_with_angle": len(idx), "frames": len(keys), "angles": {}}
    if len(idx) < 3:
        out["note"] = "fewer than 3 frames with an angle"
        return out
    raw = np.unwrap([theta[keys[i]] for i in idx])
    raw = np.degrees(raw - raw[0])
    steps = np.diff(raw) / np.diff(idx)
    sign = 1.0 if np.median(steps) >= 0 else -1.0
    ang = raw * sign
    steps = steps * sign
    med = float(np.median(steps))
    out["direction"] = "counter-clockwise" if sign > 0 else "clockwise"
    out["median_step_deg"] = round(med, 3)
    out["angles"] = {keys[i]: round(float(a), 3) for i, a in zip(idx, ang, strict=True)}
    tol = max(step_tol_deg, step_tol_rel * abs(med))
    out["uneven"] = [
        {"frame": keys[idx[j + 1]], "index": idx[j + 1], "step_deg": round(float(s), 2)}
        for j, s in enumerate(steps)
        if abs(s - med) > tol
    ]
    span = float(ang[-1])
    n_after = len(keys) - 1 - idx[-1] + idx[0]  # frames from the last angle back to the first
    gap = 360.0 - span
    out["span_deg"] = round(span, 2)
    out["closing_gap_deg"] = round(gap, 2)
    out["closing_gap_steps"] = round(gap / med, 2) if med > 0 else None
    out["closes"] = bool(med > 0 and abs(gap / med - (n_after + 1)) <= 0.5)
    return out
