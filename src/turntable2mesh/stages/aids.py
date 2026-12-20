"""Aids (DESIGN.md §4.2): per-frame detection of capture aids, independent of the
grouping, so `group` can classify frames and `geometry` can fit each ring.

Per frame:
  - colour chart: `aids.chart.detect` on the 1600 px ML copy (verified: a neutral bottom row
    and patch lightness that follows the chart);
  - ArUco markers: `aids.markers.detect` on the proxy (3200 px), with the layout file's
    dictionary. With no layout configured, markers of the default dictionary are still looked
    for, so a set shot with markers but no layout says so instead of silently ignoring them.

Outputs in 50_reports/aids/: frames.json (per frame: chart result, marker corners in proxy px)
and charts/<stem>.jpg for every chart found (the frame with the detected outline and its
patches next to the chart's reference values).
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from turntable2mesh.aids import chart as C
from turntable2mesh.aids import markers as M
from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import (
    CacheSpec,
    Extends,
    StageResult,
    UnitOutput,
    extended_from,
    extends_for,
    load_manifest,
    run_cached,
    upstream_digest,
)
from turntable2mesh.stages.ingest import load_frames

log = logging.getLogger(__name__)

NAME = "aids"
VERSION = 1


class AidsParams(BaseModel):
    charts: bool = True
    markers: bool = True
    threads: int = 8


def report_dir(project: Project) -> Path:
    return project.reports_dir / "aids"


def frames_path(project: Project) -> Path:
    return report_dir(project) / "frames.json"


def params_for(project: Project, **overrides) -> AidsParams:
    return AidsParams(**(project.params(NAME) | overrides))


def load(project: Project) -> dict | None:
    """frames.json of the last aids run, or None (never run: a Phase 1 project)."""
    if load_manifest(project, NAME) is None or not frames_path(project).exists():
        return None
    return json.loads(frames_path(project).read_text())


def chart_frames(data: dict | None) -> list[str]:
    if not data:
        return []
    return [s for s, f in data["frames"].items() if (f.get("chart") or {}).get("found")]


def marker_obs(data: dict | None, stem: str) -> dict[int, list]:
    if not data:
        return {}
    return {int(k): v for k, v in data["frames"].get(stem, {}).get("markers", {}).items()}


def _chart_sheet(rgb: np.ndarray, res: C.ChartResult, title: str) -> Image.Image:
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    q = [tuple(p) for p in res.quad]
    if q:
        d.line(q + [q[0]], fill=(255, 160, 0), width=4)
    im.thumbnail((1200, 1200))
    ref = C.reference_srgb()
    sw = np.asarray(res.swatches)
    cell = 40
    strip = Image.new("RGB", (6 * cell * 2 + 20, 4 * cell + 30), (24, 24, 24))
    ds = ImageDraw.Draw(strip)
    ds.text((4, 2), "found", fill="white", font_size=16)
    ds.text((6 * cell + 24, 2), "chart reference (sRGB)", fill="white", font_size=16)
    for k in range(24):
        r, c = divmod(k, 6)
        for off, val in ((0, sw[k]), (6 * cell + 20, ref[k])):
            col = tuple(int(v * 255 + 0.5) for v in val)
            x, y = off + c * cell, 24 + r * cell
            ds.rectangle((x, y, x + cell - 3, y + cell - 3), fill=col)
    out = Image.new("RGB", (max(im.width, strip.width), im.height + strip.height + 30), (24,) * 3)
    out.paste(im, (0, 30))
    out.paste(strip, (0, im.height + 30))
    ImageDraw.Draw(out).text((6, 6), title, fill="yellow", font_size=18)
    return out


def _detect_frame(project: Project, f, layout: M.Layout | None, p: AidsParams, det_dict: str):
    out: dict = {}
    if p.charts:
        rgb = np.asarray(Image.open(project.root / f.ml).convert("RGB"))
        res = C.detect(rgb)
        out["chart"] = res.as_dict() if res.found else {"found": False}
        out["_chart"] = (rgb, res) if res.found else None
    if p.markers:
        gray = np.asarray(Image.open(project.root / f.proxy).convert("L"))
        out["markers"] = {str(k): v for k, v in M.detect(gray, M.detector(det_dict)).items()}
    return out


def _aids(project: Project, p: AidsParams, layout: M.Layout | None,
          ext: Extends | None = None) -> UnitOutput:  # fmt: skip
    frames = load_frames(project).frames
    det_dict = layout.dictionary if layout else M.DEFAULT_DICT
    out = report_dir(project)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    before: dict = {}
    if ext is not None:  # photos added: earlier frames' results kept, only new frames detected
        before = json.loads(frames_path(project).read_text())["frames"]
    else:
        for old in (out / "charts").glob("*.jpg"):
            old.unlink()
    todo = [f for f in frames if f.stem not in before]
    threads = max(1, min(p.threads, os.cpu_count() or 1))
    with ThreadPoolExecutor(threads) as ex:
        found = list(ex.map(lambda f: _detect_frame(project, f, layout, p, det_dict), todo))
    data: dict = {
        "format": 1,
        "layout": None
        if layout is None
        else {
            "name": layout.name,
            "digest": layout.digest,
            "dictionary": layout.dictionary,
            "diameter_mm": layout.diameter_mm,
            "ids": layout.ids,
        },
        "marker_dictionary": det_dict,
        "frames": {},
    }
    paths: list[Path] = []
    charts = [s for s, r in before.items() if (r.get("chart") or {}).get("found")]
    data["frames"] = dict(before)
    for f, r in zip(todo, found, strict=True):
        ch = r.pop("_chart", None)
        data["frames"][f.stem] = r
        if ch is not None:
            charts.append(f.stem)
            sheet = _chart_sheet(ch[0], ch[1], f"{f.stem}: chart found")
            sheet.save(out / "charts" / f"{f.stem}.jpg", quality=90)
    data["frames"] = {f.stem: data["frames"][f.stem] for f in frames}  # capture order
    atomic_write_json(frames_path(project), data)
    paths.append(frames_path(project))
    if charts:
        paths.append(out / "charts")
    with_markers = [s for s, r in data["frames"].items() if r.get("markers")]
    seen = sorted({int(k) for r in data["frames"].values() for k in r.get("markers", {})})
    warnings = []
    if layout is None and with_markers:
        warnings.append(
            f"ArUco markers ({det_dict}) on {len(with_markers)} frames but no marker layout "
            "configured ([aids] marker_layout): markers ignored"
        )
    if layout is not None:
        unknown = sorted(set(seen) - set(layout.ids))
        if unknown:
            warnings.append(
                f"markers with IDs not in {layout.name}: {unknown} (a different sheet?); "
                "they are ignored"
            )
        if layout.placeholder:
            warnings.append(f"{layout.name} is a PLACEHOLDER layout, not the printed sheet")
    summary = {
        "frames": len(frames),
        "chart_frames": charts,
        "frames_with_markers": len(with_markers),
        "marker_ids_seen": seen,
        "layout": layout.name if layout else None,
    }
    if ext is not None:
        summary["added_frames"] = len(todo)
    return UnitOutput(paths=paths, warnings=warnings, summary=summary, extends=ext)


def cache_spec(project: Project, params: AidsParams, layout: M.Layout | None) -> CacheSpec:
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        inputs={
            "ingest": upstream_digest(project, "ingest"),
            "layout": layout.digest if layout else "none",
        },
        tools={"colour_checker_detection": _ccd_version(), "opencv": _cv_version()},
    )


def _ccd_version() -> str:
    import colour_checker_detection

    return colour_checker_detection.__version__


def _cv_version() -> str:
    import cv2

    return cv2.__version__


def run(project: Project, params: AidsParams | None = None, force: bool = False) -> StageResult:
    params = params or params_for(project)
    layout = M.project_layout(project)
    spec = cache_spec(project, params, layout)
    prev = load_manifest(project, NAME)
    ext = None
    if not force and extended_from(project, spec, prev):  # photos added: only the new frames
        ext = extends_for(project, prev, (project.rel(frames_path(project)),))
    return run_cached(project, spec, lambda: _aids(project, params, layout, ext), force=force)
