#!/usr/bin/env python3
"""Printable ArUco sheet for the turntable top, plus a layout JSON and a
synthetic detection check.

    python tools/aruco_sheet.py OUT_DIR --diameter MM [--placeholder] [--frac 0.065]
        [--dict DICT_4X4_50] [--tile letter|a4|none] [--check]

Layout: markers around the outer ring, each turned so its top edge faces the rim, leaving the
centre clear for the object. Marker side = FRAC x diameter (rounded to 0.5 mm), so a marker's
size in pixels depends only on how big the turntable looks in the frame, not on its diameter.
Gaps between markers and to the rim are at least one module (one cell of the marker grid).

Outputs in OUT_DIR (name stem aruco_D<mm>mm[_PLACEHOLDER]):
  <stem>.pdf               one page at 1:1 (page = turntable + margins), 100 mm ruler;
  <stem>_tiled_<paper>.pdf the same drawing tiled on home-printer pages with 15 mm overlap,
                           a 100 mm ruler on every page;
  <stem>.json              dictionary, IDs, marker size, centres and corners in mm (turntable
                           frame: origin at the centre, x right, y up as printed and seen from
                           above; corners in OpenCV order TL, TR, BR, BL of the marker image);
  detection_check.json/.md with --check: the sheet rendered through a pinhole camera matched to
                           typical turntable rings (a 24 MP body, 50 mm, 3200 px proxies),
                           blurred, noised and JPEG-compressed, then detected with OpenCV's
                           default parameters.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from turntable2mesh.aids.markers import cell_polys, dictionary, make_layout

PAPER = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}
MARGIN, BOTTOM = 12.0, 30.0  # mm around the turntable; bottom margin holds the ruler

# Turntable fits measured on real rings (ML size 1600 px, mask manifests), mapped to 3200 px
# proxies:
# horizontal span of the turntable and ellipse ratio b/a per camera height (both sets).
SCENES = {
    "high": {"span_px": 2 * 2 * 319, "ratio": 0.67},  # smallest high-ring fit (GPU B_high)
    "mid": {"span_px": 2 * 2 * 443, "ratio": 0.42},  # figure A_mid
    "low": {"span_px": 2 * 2 * 520, "ratio": 0.14},  # GPU B_low
}
F_PX, W_IMG, H_IMG = 50 / 36 * 3200, 3200, 2138  # Canon R8 + 50 mm at the 3200 px proxy


# The layout itself lives in the package (the detector reads the same JSON):
# turntable2mesh.aids.markers.make_layout / cell_polys.
layout = make_layout


# ---------- PDF ----------


def draw(ax, lay: dict, placeholder: bool) -> None:
    from matplotlib.patches import Circle, Polygon

    r = lay["turntable_diameter_mm"] / 2
    ax.add_patch(Circle((0, 0), r, fill=False, lw=0.4, color="0.4"))
    ax.add_patch(Circle((0, 0), lay["clear_centre_diameter_mm"] / 2, fill=False, lw=0.3,
                        ls=(0, (2, 3)), color="0.6"))  # fmt: skip
    ax.plot([-6, 6], [0, 0], lw=0.3, color="0.4")
    ax.plot([0, 0], [-6, 6], lw=0.3, color="0.4")
    for p in cell_polys(lay):
        ax.add_patch(Polygon(p, closed=True, fc="black", ec="black", lw=0.05, antialiased=False))
    m, mod = lay["marker_size_mm"], lay["module_mm"]
    rl = lay["centre_radius_mm"] - m / 2 - mod - 2.5
    for mk in lay["markers"]:
        a = math.radians(mk["angle_deg"])
        ax.text(rl * math.cos(a), rl * math.sin(a), str(mk["id"]), fontsize=4.5, color="0.45",
                ha="center", va="center", rotation=mk["angle_deg"] - 90)  # fmt: skip
    ax.text(0, -lay["clear_centre_diameter_mm"] / 2 + 4, "object area", fontsize=5,
            color="0.6", ha="center")  # fmt: skip
    if placeholder:
        ax.text(0, 12, "PLACEHOLDER DIAMETER\nnot for use: regenerate with the measured "
                "turntable", fontsize=9, color="#b85a18", ha="center", va="center")  # fmt: skip


def ruler(ax, x0: float, y0: float) -> None:
    ax.plot([x0, x0 + 100], [y0, y0], lw=0.5, color="black")
    for k in range(101):
        h = 5 if k % 10 == 0 else (3.5 if k % 5 == 0 else 2)
        ax.plot([x0 + k, x0 + k], [y0, y0 + h], lw=0.25, color="black")
        if k % 10 == 0:
            ax.text(x0 + k, y0 + 6, str(k), fontsize=4.5, ha="center", va="bottom")
    ax.text(x0 + 102, y0, "mm: this ruler must measure 100 mm; if not, reprint at 100 % "
            "(actual size, no fit-to-page)", fontsize=4.5, va="center")  # fmt: skip


def caption(lay: dict) -> str:
    return (f"ArUco turntable sheet · {lay['dictionary']} · IDs 0–{len(lay['ids']) - 1} · "
            f"turntable Ø {lay['turntable_diameter_mm']:g} mm · marker {lay['marker_size_mm']:g}"
            f" mm · clear centre Ø {lay['clear_centre_diameter_mm']:g} mm")  # fmt: skip


def new_page(w: float, h: float):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def pdf_full(lay: dict, path: Path, placeholder: bool) -> None:
    r = lay["turntable_diameter_mm"] / 2
    w, h = 2 * r + 2 * MARGIN, 2 * r + MARGIN + BOTTOM
    fig, ax = new_page(w, h)
    ax.set_xlim(-r - MARGIN, r + MARGIN)
    ax.set_ylim(-r - BOTTOM, r + MARGIN)
    draw(ax, lay, placeholder)
    ruler(ax, -r, -r - BOTTOM + 8)
    ax.text(-r, -r - BOTTOM + 21, caption(lay), fontsize=5)
    fig.savefig(path)


def pdf_tiled(lay: dict, path: Path, paper: str, placeholder: bool) -> int:
    from matplotlib.backends.backend_pdf import PdfPages

    pw, ph = PAPER[paper]
    edge, overlap, foot = 8.0, 15.0, 22.0  # printer margin, tile overlap, ruler strip
    cw, ch = pw - 2 * edge, ph - 2 * edge - foot  # drawing window per page
    r = lay["turntable_diameter_mm"] / 2 + 2
    nx = max(1, math.ceil((2 * r - overlap) / (cw - overlap)))
    ny = max(1, math.ceil((2 * r - overlap) / (ch - overlap)))
    x0 = -(nx * (cw - overlap) + overlap) / 2
    y1 = (ny * (ch - overlap) + overlap) / 2
    with PdfPages(path) as pdf:
        for j in range(ny):
            for i in range(nx):
                fig, ax = new_page(pw, ph)
                wx, wy = x0 + i * (cw - overlap), y1 - j * (ch - overlap) - ch
                # page coords: drawing window placed at (edge, edge + foot)
                ax.set_xlim(wx - edge, wx - edge + pw)
                ax.set_ylim(wy - edge - foot, wy - edge - foot + ph)
                draw(ax, lay, placeholder)
                from matplotlib.patches import Rectangle

                clip = Rectangle((wx, wy), cw, ch, transform=ax.transData)
                for art in [*ax.patches, *ax.lines, *ax.texts]:
                    art.set_clip_path(clip)
                    art.set_clip_on(True)
                ax.plot([wx, wx + cw, wx + cw, wx, wx], [wy, wy, wy + ch, wy + ch, wy],
                        lw=0.3, color="0.5", ls=(0, (1, 2)))  # fmt: skip
                ruler(ax, wx, wy - foot + 3)
                ax.text(wx, wy - foot + 14, f"tile row {j + 1}/{ny}, column {i + 1}/{nx}; "
                        f"neighbouring tiles overlap by {overlap:g} mm (align the markers)",
                        fontsize=5)  # fmt: skip
                pdf.savefig(fig)
                import matplotlib.pyplot as plt

                plt.close(fig)
    return nx * ny


# ---------- synthetic detection check ----------


def camera_h(diameter: float, span_px: float, ratio: float, rot_deg: float) -> np.ndarray:
    """Homography turntable-plane mm -> image px for a camera at elevation asin(ratio) whose
    view of the turntable spans span_px horizontally."""
    e = math.asin(ratio)
    dist = F_PX * diameter / span_px
    cpos = np.array([0, -dist * math.cos(e), dist * math.sin(e)])
    z = -cpos / np.linalg.norm(cpos)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rmat = np.stack([x, y, z])
    t = -rmat @ cpos
    k = np.array([[F_PX, 0, W_IMG / 2], [0, F_PX, H_IMG / 2], [0, 0, 1]])
    a = math.radians(rot_deg)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return k @ np.column_stack([rmat[:, 0], rmat[:, 1], t]) @ rz


def render(lay: dict, hmm: np.ndarray, blur: float, rng) -> np.ndarray:
    ppm = 8.0
    r = lay["turntable_diameter_mm"] / 2
    n = int(math.ceil(2 * r * ppm))
    tex = np.full((n, n), 60, np.uint8)  # dark cover outside the sheet
    cv2.circle(tex, (n // 2, n // 2), int(r * ppm), 235, -1, cv2.LINE_AA)
    for p in cell_polys(lay):
        q = np.round(np.column_stack([p[:, 0] * ppm + n / 2, n / 2 - p[:, 1] * ppm]) * 16)
        cv2.fillConvexPoly(tex, q.astype(np.int32), 20, cv2.LINE_AA, shift=4)
    t = np.array([[1 / ppm, 0, -n / 2 / ppm], [0, -1 / ppm, n / 2 / ppm], [0, 0, 1]])
    img = cv2.warpPerspective(tex, hmm @ t, (W_IMG, H_IMG), flags=cv2.INTER_AREA,
                              borderValue=150)  # fmt: skip
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def min_module_px(lay: dict, hmm: np.ndarray) -> float:
    cells = lay["marker_bits"] + 2
    best = 1e9
    for mk in lay["markers"]:
        c = np.array(mk["corners_mm"] + [mk["corners_mm"][0]], np.float64)
        p = cv2.perspectiveTransform(c[None], hmm)[0]
        best = min(best, float(np.min(np.linalg.norm(np.diff(p, axis=0), axis=1))) / cells)
    return best


def check(diameter: float, out: Path, dict_name: str, frac: float) -> None:
    rng = np.random.default_rng(0)
    rows = []
    variants = [(dict_name, frac)] + [
        (dn, frac) for dn in ("DICT_5X5_50", "DICT_6X6_50", "DICT_APRILTAG_36h11")
        if dn != dict_name
    ] + [(dict_name, f) for f in (0.045, 0.055, 0.08) if f != frac]  # fmt: skip
    for dn, fr in variants:
        lay = layout(diameter, fr, dn)
        det = cv2.aruco.ArucoDetector(dictionary(dn), cv2.aruco.DetectorParameters())
        for scene, sp in SCENES.items():
            for blur in (1.0, 2.0):
                found, wrong, total, mods = 0, 0, 0, []
                for rot in (0, 7, 19, 31):
                    hmm = camera_h(diameter, sp["span_px"], sp["ratio"], rot)
                    img = render(lay, hmm, blur, rng)
                    _c, ids, _rej = det.detectMarkers(img)
                    got = set() if ids is None else set(int(i) for i in ids.ravel())
                    found += len(got & set(lay["ids"]))
                    wrong += len(got - set(lay["ids"]))
                    total += len(lay["ids"])
                    mods.append(min_module_px(lay, hmm))
                    if dn == dict_name and fr == frac and rot == 7 and blur == 1.0:
                        cv2.imwrite(str(out / f"check_{scene}.jpg"), img)
                rows.append(
                    {"dictionary": dn, "frac": fr, "marker_mm": lay["marker_size_mm"],
                     "markers": len(lay["ids"]), "scene": scene, "blur_sigma_px": blur,
                     "min_module_px": round(min(mods), 1), "detected": found, "of": total,
                     "rate": round(found / total, 3), "false_ids": wrong}
                )  # fmt: skip
                print(f"{dn:20s} frac {fr:.3f} {scene:4s} blur {blur}: {found}/{total} "
                      f"(min module {min(mods):.1f} px, false {wrong})")  # fmt: skip
    (out / "detection_check.json").write_text(json.dumps(rows, indent=1))
    lines = ["| Dictionary | Marker (frac of Ø) | Markers | Ring | Blur σ | Min module px | "
             "Detected | False IDs |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(f"| {r['dictionary']} | {r['frac']:.3f} | {r['markers']} | {r['scene']} | "
                     f"{r['blur_sigma_px']} | {r['min_module_px']} | {r['detected']}/{r['of']} "
                     f"({r['rate']:.0%}) | {r['false_ids']} |")  # fmt: skip
    (out / "detection_check.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--diameter", type=float, required=True, help="turntable diameter, mm")
    ap.add_argument("--placeholder", action="store_true", help="mark the sheet as not for use")
    ap.add_argument("--frac", type=float, default=0.065, help="marker side / diameter")
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--tile", choices=[*PAPER, "none"], default="letter")
    ap.add_argument("--check", action="store_true", help="run the synthetic detection check")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    out = a.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    lay = layout(a.diameter, a.frac, a.dict)
    lay["placeholder"] = a.placeholder
    stem = f"aruco_D{a.diameter:g}mm" + ("_PLACEHOLDER" if a.placeholder else "")
    (out / f"{stem}.json").write_text(json.dumps(lay, indent=1))
    pdf_full(lay, out / f"{stem}.pdf", a.placeholder)
    pages = 0
    if a.tile != "none":
        pages = pdf_tiled(lay, out / f"{stem}_tiled_{a.tile}.pdf", a.tile, a.placeholder)
    print(f"{stem}: {len(lay['ids'])} markers {lay['dictionary']}, {lay['marker_size_mm']} mm, "
          f"clear centre {lay['clear_centre_diameter_mm']} mm; tiled pages: {pages}")  # fmt: skip
    if a.check:
        check(a.diameter, out, a.dict, a.frac)
    return 0


if __name__ == "__main__":
    sys.exit(main())
