"""Geometry (DESIGN.md §4.2): per ring, what the capture aids say about the turntable.

Per ring (cache unit = ring):
  - markers (needs a layout and the aids stage): one joint fit of the turntable plane and every
    frame's rotation (`aids.markers.fit_ring`, clean plates included in the fit); angles per
    frame in the direction of the turn, uneven steps, turn closure; frames whose markers don't
    fit the ring's plane (camera moved, or a misdetection);
  - clean-plate region: from the ring's plate (or one at its camera position, accepted only
    when its markers prove the camera didn't move). With markers, the top-face ellipse is the
    turntable circle mapped through the plane, and the side band is measured on the plate's
    foreground; without markers, the region is fitted to the plate's foreground alone (the
    plate shows the whole rim, so the ring-wide fit's occlusion problem is gone).
    The mask stage uses this region instead of the ring-wide fit for QA and the rim band.

Outputs in 50_reports/aids/rings/<ring>/: geometry.json; angles.csv and angle_curve.png when
frames have angles; region.jpg (marker overlay and region on the plate, or on the frame with
the most markers).
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from turntable2mesh.aids import markers as M
from turntable2mesh.core.hashing import atomic_write_json, digest
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    StageResult,
    UnitOutput,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.qa import turntable
from turntable2mesh.stages import aids, backdrop
from turntable2mesh.stages.group import Aid, Ring, load_grouping
from turntable2mesh.stages.ingest import load_frames

log = logging.getLogger(__name__)

NAME = "geometry"
VERSION = 1


class GeometryParams(BaseModel):
    max_resid_px: float = 2.5  # per-frame marker fit at 3200 px; above: camera moved?
    step_tol_deg: float = 1.0  # a step this far from the ring's median step is uneven ...
    step_tol_rel: float = 0.25  # ... and this far relative to it
    max_area_frac: float = 0.35  # a plate region covering more of the frame is implausible


def report_dir(project: Project, ring: str) -> Path:
    return aids.report_dir(project) / "rings" / ring


def params_for(project: Project, **overrides) -> GeometryParams:
    return GeometryParams(**(project.params(NAME) | overrides))


# --- angles -----------------------------------------------------------------------------


def ring_angles(
    layout: M.Layout,
    obs: dict[str, dict],
    stems: list[str],
    p: GeometryParams | None = None,
    proxy_width: int = 3200,
) -> dict:
    """Joint marker fit over `obs` (ring frames, plus any plates) and the angle report for
    `stems` (the ring's frames in capture order)."""
    p = p or GeometryParams()
    fit = M.fit_ring({k: v for k, v in obs.items() if v}, layout)
    if fit is None:
        n = sum(bool(obs.get(s)) for s in stems)
        return {"fit": None, "note": f"markers on {n}/{len(stems)} frames: too few to fit"}
    tol = p.max_resid_px * proxy_width / 3200
    moved = [k for k, e in fit.resid_px.items() if e > tol]
    good = {k: v for k, v in fit.theta.items() if k not in moved}
    rep = M.angle_report(stems, good, p.step_tol_deg, p.step_tol_rel)
    return {
        "fit": fit,
        "report": rep,
        "moved": moved,
        "tol_px": round(tol, 2),
        "median_resid_px": round(fit.median_resid_px, 3),
        "unknown_ids": fit.unknown_ids,
    }


def angle_notes(res: dict) -> list[str]:
    """grouping.toml notes for a ring's marker angles (CHECK when something's off)."""
    if res.get("fit") is None:
        return [f"markers: {res['note']}"] if "note" in res else []
    rep = res["report"]
    out = []
    if res["median_resid_px"] > res["tol_px"]:
        return [
            f"CHECK: markers don't fit the layout file (median error {res['median_resid_px']} px):"
            " a different sheet, or the wrong layout file?"
        ]
    if rep.get("median_step_deg") is None:
        return [f"markers: {rep.get('note', 'no angles')}"]
    out.append(
        f"markers: angle on {rep['frames_with_angle']}/{rep['frames']} frames, median step "
        f"{rep['median_step_deg']:.2f}° ({rep['direction']} seen from above), span "
        f"{rep['span_deg']:.1f}°, closing gap {rep['closing_gap_deg']:.1f}°"
    )
    if not rep["closes"]:
        out.append(
            f"CHECK: markers: the turn doesn't close (gap back to the first frame "
            f"{rep['closing_gap_deg']:.1f}° = {rep['closing_gap_steps']} steps): an incomplete "
            "or overlapping ring?"
        )
    if rep["uneven"]:
        out.append(
            "CHECK: markers: uneven steps at "
            + ", ".join(f"{u['frame']} ({u['step_deg']:.1f}°)" for u in rep["uneven"][:6])
            + (" …" if len(rep["uneven"]) > 6 else "")
        )
    if res["moved"]:
        out.append(
            "CHECK: markers: frames that don't fit the ring's turntable plane (camera moved?): "
            + ", ".join(res["moved"][:6])
            + (" …" if len(res["moved"]) > 6 else "")
        )
    return out


# --- clean-plate region -----------------------------------------------------------------


def _fg(project: Project, stem: str) -> np.ndarray:
    return np.asarray(Image.open(backdrop.fg_dir(project) / f"{stem}.png").convert("L")) > 127


def plate_region(
    fg: np.ndarray,
    rgb: np.ndarray | None,
    top: tuple[float, ...] | None,
) -> tuple[turntable.Turntable | None, str]:
    """(region, how) from a plate's foreground, with the top-face ellipse from the markers
    when there is one (ML px)."""
    if top is not None:
        t = M.sweep_from_fg(top, fg)
        if t is not None:
            return M.region_params(top, t), "clean plate + markers"
        how = "clean plate + markers (side band not measurable on the plate: 0)"
        return M.region_params(top, 0.0), how
    tt = turntable.fit([fg], [np.zeros(fg.shape, np.float32)], [rgb] if rgb is not None else None)
    return tt, "clean plate (foreground fit, no markers)"


def edge_diameter_mm(fit: M.RingFit, plate_fg: np.ndarray, s: float) -> float | None:
    """The turntable's diameter in mm as measured on a clean plate: the top-face ellipse of
    the region fitted to the plate's foreground (ML px; s = ML px per proxy px), mapped back
    to the turntable plane through the marker fit."""
    import math

    tt = turntable.fit([plate_fg], [np.zeros(plate_fg.shape, np.float32)], None)
    if tt is None:
        return None
    cx, cy, a, b, t, th = tt.as_params()
    c, sn = math.cos(th), math.sin(th)
    tcx, tcy = cx + t / 2 * sn, cy - t / 2 * c  # top face: the sweep's upper end
    phi = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    u, v = a * np.cos(phi), b * np.sin(phi)
    pts = np.column_stack([tcx + u * c - v * sn, tcy + u * sn + v * c]) / s
    mm = M.apply_h(np.linalg.inv(fit.G), pts)
    return round(float(2 * np.hypot(mm[:, 0], mm[:, 1]).mean()), 1)


def diameter_notes(
    measured_mm: float | None,
    layout: M.Layout | None,
    setting: dict | None,
    tol: float = 0.03,
) -> list[str]:
    """CHECK notes when the measured edge, or the marker layout, disagrees with the project's
    turntable diameter by more than tol. Reported by the scale stage (stages/scale.py)."""
    if not setting:
        return []
    out = []
    want = setting["mm"]
    if measured_mm is not None and abs(measured_mm / want - 1) > tol:
        out.append(
            f"CHECK: turntable edge measured on the clean plate: {measured_mm:.0f} mm; the "
            f"project says {setting['text']} ({want:g} mm), {measured_mm / want - 1:+.0%}"
        )
    if layout is not None and abs(layout.diameter_mm / want - 1) > tol:
        out.append(
            f"CHECK: the marker layout {layout.name} is for a {layout.diameter_mm:g} mm turntable;"
            f" the project says {setting['text']} ({want:g} mm)"
        )
    return out


def project_diameter(project: Project) -> tuple[dict | None, str]:
    """(diameter, problem): the project's turntable diameter, or None with why."""
    try:
        d = project.turntable_diameter()
    except ValueError as e:
        return None, str(e)
    return d, "" if d else "turntable diameter not set (no scale reference; no-aids path)"


def region_dict(tt: turntable.Turntable) -> dict:
    return {
        k: round(float(v), 3)
        for k, v in zip(("cx", "cy", "a", "b", "t", "theta"), tt.as_params(), strict=True)
    }


def region_from_dict(d: dict) -> turntable.Turntable:
    return turntable.Turntable(d["cx"], d["cy"], d["a"], d["b"], d["t"], d["theta"])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


# --- review images ----------------------------------------------------------------------


def _edge(region: np.ndarray, width: int = 2) -> np.ndarray:
    from scipy import ndimage

    return region & ~ndimage.binary_erosion(region, iterations=width)


def region_image(
    rgb: np.ndarray,
    s: float,
    obs: dict,
    fit: M.RingFit | None,
    theta: float | None,
    layout: M.Layout | None,
    tt: turntable.Turntable | None,
    title: str,
) -> Image.Image:
    """Marker overlay and region on one frame (ML size): detected markers green with IDs, the
    layout's markers through the fitted plane orange, the top-face ellipse cyan, the region's
    outline yellow."""
    arr = np.array(rgb[..., :3], np.uint8)
    if tt is not None:
        arr[_edge(tt.region((rgb.shape[0], rgb.shape[1])))] = (255, 255, 0)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    for mid, c in obs.items():
        q = [(x * s, y * s) for x, y in c]
        d.line(q + [q[0]], fill=(0, 255, 0), width=2)
        d.text(q[0], str(mid), fill=(0, 255, 0), font_size=14)
    if fit is not None and layout is not None:
        g = fit.G @ M.rot(theta or 0.0)
        for c in layout.corners.values():
            q = [(x * s, y * s) for x, y in M.apply_h(g, c)]
            d.line(q + [q[0]], fill=(255, 140, 0), width=1)
        pts = fit.ellipse_points(layout.diameter_mm / 2) * s
        d.line([tuple(p) for p in pts] + [tuple(pts[0])], fill=(0, 220, 255), width=2)
    d.rectangle((0, 0, im.width, 26), fill=(0, 0, 0))
    d.text((6, 4), title, fill="yellow", font_size=16)
    return im


def angle_curve(rep: dict, stems: list[str], ring: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ang = rep["angles"]
    idx = [i for i, s in enumerate(stems) if s in ang]
    vals = [ang[stems[i]] for i in idx]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.plot(idx, vals, "o-", ms=3)
    med = rep["median_step_deg"]
    a1.plot([0, len(stems) - 1], [0, med * (len(stems) - 1)], ":", color="0.5", label="even steps")
    a1.set_ylabel("turntable angle (°)")
    a1.set_title(
        f"{ring}: {rep['frames_with_angle']}/{rep['frames']} frames with an angle, median step "
        f"{med:.2f}°, closing gap {rep['closing_gap_deg']:.1f}°"
    )
    a1.legend(loc="upper left")
    steps = np.diff(vals) / np.diff(idx)
    a2.bar(
        idx[1:],
        steps,
        color=["#b85a18" if abs(x - med) > max(1, 0.25 * med) else "#3d7ab0" for x in steps],
    )
    a2.axhline(med, color="0.4", lw=0.8)
    a2.set_ylabel("step (°/frame)")
    a2.set_xlabel("frame index in the ring")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# --- stage ------------------------------------------------------------------------------


def _geometry(
    project: Project,
    ring: Ring,
    plates: list[Aid],
    layout: M.Layout | None,
    data: dict | None,
    p: GeometryParams,
) -> UnitOutput:
    fi = {f.stem: f for f in load_frames(project).frames}
    out = report_dir(project, ring.id)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        old.unlink()
    stems = list(ring.frames)
    plate_stems = [s for a in plates for s in a.frames]
    f0 = fi[stems[0]]
    proxy_w = f0.proxy_size[0]
    ml = np.asarray(Image.open(project.root / f0.ml).convert("RGB"))
    s = ml.shape[1] / proxy_w  # proxy px -> ML px
    obs = {k: aids.marker_obs(data, k) for k in stems + plate_stems}
    res: dict[str, Any] = {"fit": None}
    notes: list[str] = []
    if layout is not None and data is not None:
        res = ring_angles(layout, obs, stems, p, proxy_w)
        notes += angle_notes(res)
    fit: M.RingFit | None = res.get("fit")
    tt, how, plate_used = None, "", None
    for a in plates:
        for ps in a.frames:
            usable_markers = fit is not None and ps in fit.theta and ps not in res["moved"]
            if a.height and not a.ring and not usable_markers:
                notes.append(
                    f"plate {ps} serves height {a.height}: not used (no markers prove the camera "
                    "is where it was for this ring)"
                )
                continue
            if not (backdrop.fg_dir(project) / f"{ps}.png").exists():
                notes.append(f"plate {ps}: no backdrop mask yet")
                continue
            top = None
            if usable_markers and layout is not None:
                top = M.top_ellipse(fit.ellipse_points(layout.diameter_mm / 2) * s)
            prgb = np.asarray(Image.open(project.root / fi[ps].ml).convert("RGB"))
            tt, how = plate_region(_fg(project, ps), prgb, top)
            if tt is not None:
                area = float(tt.region(ml.shape[:2]).mean())
                if area > p.max_area_frac:
                    notes.append(f"plate {ps}: region covers {area:.0%} of the frame; not used")
                    tt = None
                    continue
                plate_used = ps
                break
        if tt is not None:
            break
    if plates and tt is None:
        notes.append("no usable clean plate: the mask stage keeps the ring-wide turntable fit")
    # the edge is measured here; the scale stage compares it with [turntable] diameter, which
    # is not a geometry input (DESIGN.md §4.8)
    measured = None
    if fit is not None and plate_used is not None and plate_used in fit.theta:
        measured = edge_diameter_mm(fit, _fg(project, plate_used), s)
    paths = [out / "geometry.json"]
    rep = res.get("report") or {}
    if rep.get("angles"):
        with open(out / "angles.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "stem", "angle_deg", "markers", "resid_px", "fits_plane"])
            for i, st in enumerate(stems):
                w.writerow(
                    [
                        i,
                        st,
                        rep["angles"].get(st, ""),
                        fit.n_markers.get(st, 0) if fit else 0,
                        round(fit.resid_px[st], 3) if fit and st in fit.resid_px else "",
                        "" if not fit or st not in fit.resid_px else st not in res["moved"],
                    ]
                )
        paths.append(out / "angles.csv")
        if rep.get("median_step_deg") is not None:
            angle_curve(rep, stems, ring.id, out / "angle_curve.png")
            paths.append(out / "angle_curve.png")
    show = plate_used or (
        max(stems, key=lambda k: len(obs.get(k) or {})) if any(obs.values()) else None
    )
    if show is not None and (tt is not None or obs.get(show)):
        rgb = np.asarray(Image.open(project.root / fi[show].ml).convert("RGB"))
        theta = fit.theta.get(show) if fit else None
        what = "clean plate" if show == plate_used else "frame with the most markers"
        title = f"{ring.id}: {show} ({what}); region: {how or 'none from aids'}"
        region_image(rgb, s, obs.get(show) or {}, fit, theta, layout, tt, title).save(
            out / "region.jpg", quality=90
        )
        paths.append(out / "region.jpg")
    summary: dict[str, Any] = {
        "frames": len(stems),
        "plates": plate_stems,
        "plate_used": plate_used,
        "region": region_dict(tt) if tt is not None else None,
        "region_source": how if tt is not None else "",
        "markers": layout is not None and fit is not None,
        "frames_with_markers": sum(bool(obs.get(k)) for k in stems),
        "edge_measured_mm": measured,
        "notes": notes,
    }
    if fit is not None:
        summary |= {
            "frames_with_angle": rep.get("frames_with_angle", 0),
            "median_step_deg": rep.get("median_step_deg"),
            "closes": rep.get("closes"),
            "closing_gap_deg": rep.get("closing_gap_deg"),
            "uneven": [u["frame"] for u in rep.get("uneven", [])],
            "camera_moved": res["moved"],
            "median_resid_px": res["median_resid_px"],
            "unknown_ids": res["unknown_ids"],
        }
    detail = dict(summary)
    if fit is not None:
        detail["G"] = fit.G.round(6).tolist()
        detail["reference"] = fit.reference
        detail["angles"] = rep.get("angles", {})
        detail["resid_px"] = {k: round(v, 3) for k, v in fit.resid_px.items()}
    atomic_write_json(out / "geometry.json", detail)
    warnings = [n.removeprefix("CHECK: ") for n in notes if n.startswith("CHECK")]
    return UnitOutput(paths=paths, warnings=[f"{ring.id}: {w}" for w in warnings], summary=summary)


def cache_spec(
    project: Project, ring: Ring, plates: list[Aid], layout: M.Layout | None, p: GeometryParams
) -> CacheSpec:
    inputs = {
        "ring": digest(ring.model_dump(include={"frames"})),
        "plates": digest([a.model_dump() for a in plates]),
        "layout": layout.digest if layout else "none",
    }
    for stage in (aids.NAME, backdrop.NAME):  # local: the ring's own frames only
        if load_manifest(project, stage) is not None:
            inputs[stage] = upstream_digest(project, stage, local=True)
    return CacheSpec(stage=NAME, version=VERSION, unit=ring.id, params=p, inputs=inputs, tools={})


def run(
    project: Project,
    rings: list[Ring] | None = None,
    params: GeometryParams | None = None,
    force: bool = False,
) -> dict[str, StageResult]:
    """Geometry for the video rings (all, or `rings`); image rings have nothing to fit."""
    p = params or params_for(project)
    g = load_grouping(project)
    todo = [r for r in (rings or g.rings) if r.mode == "video"]
    try:
        layout = M.project_layout(project)
    except M.LayoutError as e:
        log.warning("marker layout: %s (markers ignored)", e)
        layout = None
    data = aids.load(project)
    out = {}
    for r in todo:
        plates = g.plates_for(r)
        out[r.id] = run_cached(
            project,
            cache_spec(project, r, plates, layout, p),
            lambda r=r, plates=plates: _geometry(project, r, plates, layout, data, p),
            force=force,
        )
    return out


def mask_region(res: StageResult | None) -> tuple[turntable.Turntable | None, str]:
    """The clean-plate region (ML px) a geometry result gives the mask stage, if any."""
    if res is None or not res.summary.get("region"):
        return None, ""
    return region_from_dict(res.summary["region"]), res.summary.get("region_source", "")


def load_detail(project: Project, ring: str) -> dict | None:
    p = report_dir(project, ring) / "geometry.json"
    return json.loads(p.read_text()) if p.exists() else None
