"""Mask-changes report: what a run changed in the final masks.

`turntable2mesh run` snapshots every ring's final masks (20_masks/<ring>/final, ML size) when it
starts: that is the previous run's result plus any picker saves since. When the run ends,
each frame's final mask is compared with its snapshot: pixels gained and lost per ring and
frame, and a sheet of every frame that changed by more than 500 px (cyan = gained, red =
lost), the full frame next to a zoom on the change. Before this report, a scratch version of
this sheet was the only thing that surfaced the figure's C_low turntable fringe.

Outputs in 50_reports/mask_changes/: changes.csv (every frame), summary.json, sheet.jpg
(or sheet_01.jpg, ...), and baseline/ (the snapshot the run was compared with). A first run
(no final masks before it) says so instead of comparing.
"""

from __future__ import annotations

import csv
import logging
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from turntable2mesh.core.hashing import atomic_write_json
from turntable2mesh.core.project import Project
from turntable2mesh.qa import overlay

log = logging.getLogger(__name__)

THRESHOLD_PX = 500


def report_dir(project: Project) -> Path:
    return project.reports_dir / "mask_changes"


def baseline_dir(project: Project) -> Path:
    return report_dir(project) / "baseline"


def _finals(project: Project, rings) -> dict[str, tuple[str, int, Path]]:
    """stem -> (ring, frame index, final mask path) for the masks that exist."""
    out = {}
    for r in rings:
        d = project.masks_dir / r.id / "final"
        for k, s in enumerate(r.frames):
            p = d / f"{s}.png"
            if p.exists():
                out[s] = (r.id, k, p)
    return out


def snapshot(project: Project, rings) -> int:
    """Copy the current final masks to baseline/ (replacing the last one). Returns the number
    of masks copied; 0 = a first run."""
    b = baseline_dir(project)
    if b.exists():
        shutil.rmtree(b)
    b.mkdir(parents=True)
    finals = _finals(project, rings)
    for s, (_ring, _k, p) in finals.items():
        shutil.copy2(p, b / f"{s}.png")
    atomic_write_json(
        b / "baseline.json",
        {"time": datetime.now().isoformat(timespec="seconds"), "masks": len(finals)},
    )
    return len(finals)


def _load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p)) > 127


def compare_masks(before: np.ndarray | None, after: np.ndarray) -> dict:
    if before is None:
        return {"gained_px": "", "lost_px": "", "changed_px": "", "status": "new"}
    if before.shape != after.shape:
        return {"gained_px": "", "lost_px": "", "changed_px": "", "status": "size changed"}
    g, lo = int((after & ~before).sum()), int((before & ~after).sum())
    return {"gained_px": g, "lost_px": lo, "changed_px": g + lo, "status": ""}


def tile(rgb: np.ndarray, before: np.ndarray, after: np.ndarray, title: str) -> Image.Image:
    """The frame (dimmed, current mask lightly green) with gained pixels cyan and lost red,
    at 640 px wide, next to a 640 px zoom on the change's bounding box."""
    gained, lost = after & ~before, before & ~after
    ov = rgb.astype(np.float32) * 0.55
    ov[after] = ov[after] * 0.8 + np.array([0, 160, 0]) * 0.2
    ov[gained] = (0, 255, 255)
    ov[lost] = (255, 40, 40)
    im = Image.fromarray(ov.clip(0, 255).astype(np.uint8))
    full = im.copy()
    full.thumbnail((640, 640))
    ys, xs = np.nonzero(gained | lost)
    pad = 24
    x0, x1 = max(0, xs.min() - pad), min(rgb.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(rgb.shape[0], ys.max() + pad + 1)
    zoom = im.crop((x0, y0, x1, y1))
    s = min(640 / zoom.width, full.height / zoom.height, 4.0)
    zoom = zoom.resize((max(1, int(zoom.width * s)), max(1, int(zoom.height * s))), Image.NEAREST)
    out = Image.new("RGB", (640 + 8 + 640, max(full.height, zoom.height)), (20, 20, 20))
    out.paste(full, (0, 0))
    out.paste(zoom, (648, 0))
    return overlay.label(out, title, size=18)


def baseline_masks(folder: Path) -> dict[str, Path]:
    """stem -> mask in a baseline folder: flat <stem>.png files (a run's baseline/), or a
    project / masks folder with <ring>/final/<stem>.png (e.g. a backup's 20_masks)."""
    if (folder / "20_masks").is_dir():
        folder = folder / "20_masks"
    nested = {p.stem: p for p in folder.glob("*/final/*.png")}
    return nested or {p.stem: p for p in folder.glob("*.png")}


def report(
    project: Project,
    rings,
    frame_paths: dict[str, Path],
    threshold: int = THRESHOLD_PX,
    against: Path | None = None,
) -> dict:
    """Compare the current final masks with baseline/ (or the masks in `against`) and write
    the report. `frame_paths`: stem -> ML image (for the sheet)."""
    out = report_dir(project)
    out.mkdir(parents=True, exist_ok=True)
    base = baseline_masks(against or baseline_dir(project))
    base_n = len(base)
    finals = _finals(project, rings)
    rows = []
    tiles = []
    if base_n == 0:
        summary = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "first_run": True,
            "note": "first run: no final masks before this run, nothing to compare",
            "frames": len(finals),
            "threshold_px": threshold,
            "over_threshold": [],
        }
    else:
        for s, (ring, k, p) in finals.items():
            bp = base.get(s)
            after = _load(p)
            before = _load(bp) if bp is not None else None
            row = {"ring": ring, "frame": k, "stem": s} | compare_masks(before, after)
            rows.append(row)
            if row["status"] == "" and row["changed_px"] > threshold:
                rgb = np.asarray(Image.open(frame_paths[s]).convert("RGB"))
                title = f"{ring} f{k} {s}: +{row['gained_px']} / -{row['lost_px']} px"
                tiles.append(tile(rgb, before, after, title))
        changed = [r for r in rows if r["status"] == "" and r["changed_px"]]
        over = [r for r in changed if r["changed_px"] > threshold]
        by_ring: dict[str, dict] = {}
        for r in rows:
            d = by_ring.setdefault(
                r["ring"], {"frames": 0, "changed": 0, "over": 0, "gained_px": 0, "lost_px": 0}
            )
            d["frames"] += 1
            if r["status"] == "" and r["changed_px"]:
                d["changed"] += 1
                d["gained_px"] += r["gained_px"]
                d["lost_px"] += r["lost_px"]
                d["over"] += r["changed_px"] > threshold
        summary = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "first_run": False,
            "baseline": str(against)
            if against
            else "final masks at the start of this run (the previous run plus any picker "
            "saves since)",
            "frames": len(rows),
            "changed": len(changed),
            "threshold_px": threshold,
            "over_threshold": [f"{r['ring']}:{r['frame']}" for r in over],
            "new_frames": [r["stem"] for r in rows if r["status"] == "new"],
            "rings": by_ring,
        }
    with open(out / "changes.csv", "w", newline="") as fh:
        cols = ["ring", "frame", "stem", "gained_px", "lost_px", "changed_px", "status"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    pages = overlay.sheets(tiles, out / "sheet.jpg", cols=1, per_page=20)
    summary["sheets"] = [project.rel(p) for p in pages]
    atomic_write_json(out / "summary.json", summary)
    return summary


def describe(summary: dict) -> str:
    if summary.get("first_run"):
        return summary["note"]
    n = len(summary["over_threshold"])
    return (
        f"{summary['changed']} of {summary['frames']} frames changed, {n} by more than "
        f"{summary['threshold_px']} px"
        + (f": {', '.join(summary['over_threshold'][:12])}" + (" …" if n > 12 else "") if n else "")
    )
