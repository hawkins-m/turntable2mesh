"""New project from a photo folder (slice S3). No Qt here.

`scan()` looks at a folder before anything is written: how many photos of which kind, RAW + camera
image pairs, and the EXIF of a spread sample (one ExifTool call) summed up as warnings in the
words ingest uses: in-camera settings that make frames disagree, no focal prior, several cameras,
lenses or focal lengths, focus that moves. Ingest checks every frame again; the scan is the early
warning. `plan()` suggests the project folder and checks it; `prepare_command()` is the CLI call
the app runs as a job (`turntable2mesh prepare …`).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from turntable2mesh.core.sources import IMG_EXT, RAW_EXT, SUPPORTED

log = logging.getLogger(__name__)
SAMPLE = 24  # EXIF read on at most this many frames, spread over the folder
NO_ROOT = "Choose a project folder."  # plan(): no folder given and no projects_root to suggest


@dataclass
class FolderScan:
    folder: Path
    files: int = 0
    raw: int = 0
    images: int = 0
    pairs: int = 0  # RAW + camera image with the same name: the RAW is used
    kinds: dict[str, int] = field(default_factory=dict)  # ".cr3": 213
    sampled: int = 0
    cameras: dict[str, int] = field(default_factory=dict)
    lenses: dict[str, int] = field(default_factory=dict)
    focals: dict[str, int] = field(default_factory=dict)  # "50 mm": 24
    warnings: list[str] = field(default_factory=list)  # attention: shown in the warning colour
    notes: list[str] = field(default_factory=list)  # plain facts
    error: str = ""  # the folder can't be used (no photos, not a folder)

    @property
    def ok(self) -> bool:
        return not self.error and self.files > 0


def _spread(items: list[Path], n: int) -> list[Path]:
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def _fmt_focal(mm: float | None) -> str:
    return "unknown" if not mm else f"{mm:g} mm"


def scan(folder: Path, exiftool: str = "exiftool", sample: int = SAMPLE) -> FolderScan:
    """Count the photos in `folder` (not its sub-folders, as ingest) and read the EXIF of a
    sample. Never writes anything."""
    from turntable2mesh.core.exif import read_tags, to_info

    folder = folder.expanduser().resolve()
    sc = FolderScan(folder)
    if not folder.is_dir():
        sc.error = "Not a folder."
        return sc
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    subs = [
        d.name
        for d in sorted(folder.iterdir())
        if d.is_dir() and any(f.suffix.lower() in SUPPORTED for f in d.rglob("*") if f.is_file())
    ]
    if subs:
        sc.notes.append(f"Subfolders ignored: {', '.join(subs[:5])}")
    if not files:
        log.info("no supported photos in %s (%s)", folder, ", ".join(sorted(SUPPORTED)))
        sc.error = "No photos found."
        return sc
    sc.kinds = dict(Counter(p.suffix.lower() for p in files))
    raws = [p for p in files if p.suffix.lower() in RAW_EXT]
    imgs = [p for p in files if p.suffix.lower() in IMG_EXT]
    raw_stems = {p.stem for p in raws}
    sc.pairs = sum(1 for p in imgs if p.stem in raw_stems)
    sc.raw, sc.images = len(raws), len(imgs)
    frames = raws + [p for p in imgs if p.stem not in raw_stems]  # what ingest will use
    sc.files = len(frames)
    if not raws:
        sc.warnings.append("No RAWs. Preview quality.")
    elif len(frames) > len(raws):
        sc.warnings.append(f"{len(frames) - len(raws)} without RAW. Preview quality.")
    if sc.pairs:
        sc.notes.append(f"{sc.pairs} RAW pairs. RAW used.")
    try:
        picked = _spread(sorted(frames, key=lambda p: p.name), sample)
        infos = [to_info(t) for t in read_tags(picked, exiftool)]
    except Exception as e:  # noqa: BLE001 - no ExifTool, unreadable files: say so, don't stop
        log.warning("EXIF not read (%s: %s); ingest will read it", type(e).__name__, e)
        sc.warnings.append("EXIF unread. Prepare reads it.")
        return sc
    sc.sampled = len(infos)
    sc.cameras = dict(Counter(i.camera or "unknown" for i in infos))
    sc.lenses = dict(Counter(i.lens or "unknown" for i in infos))
    sc.focals = dict(Counter(_fmt_focal(i.focal_mm) for i in infos))
    n = len(infos)
    for w, k in Counter(w for i in infos for w in i.warnings()).most_common():
        sc.warnings.append(f"{w}: {k}/{n} sampled")
    no_prior = sum(1 for i in infos if not (i.focal_mm and i.sensor_long_mm and i.exif_long_px))
    if no_prior:
        sc.warnings.append(f"No focal length in EXIF: {no_prior}/{n} sampled")
    for what, d in (("cameras", sc.cameras), ("lenses", sc.lenses), ("focal lengths", sc.focals)):
        if len(d) > 1:
            sc.warnings.append(
                f"{len(d)} {what} in sample: "
                + ", ".join(f"{k} ({v})" for k, v in sorted(d.items()))
            )
    focus = Counter(i.focus_label for i in infos if i.focus_label)
    if len(focus) > 1:
        sc.warnings.append(f"Focus varies ({len(focus)} distances). Keep one focus.")
    return sc


@dataclass
class Plan:
    folder: Path
    root: Path | None  # the project folder, None when it can't be suggested
    existing: bool = False  # root is already this folder's project: prepare continues it
    removable: bool = False  # the photos are on removable media: copying is suggested
    recorded_copy: bool | None = None  # an existing project: what it recorded ([source] copy)
    error: str = ""


def suggested_root(folder: Path, config: dict | None = None) -> Path | None:
    """projects_root/<folder name> from the user config (as `prepare` without --project)."""
    if config is None:
        from turntable2mesh.core.config import load_config

        config = load_config()
    base = config.get("paths", {}).get("projects_root")
    return (Path(base).expanduser() / folder.resolve().name).resolve() if base else None


def plan(folder: Path, root: Path | None = None, config: dict | None = None) -> Plan:
    from turntable2mesh.core.project import Project
    from turntable2mesh.core.sources import is_removable

    folder = folder.expanduser().resolve()
    root = root.expanduser().resolve() if root else suggested_root(folder, config)
    p = Plan(folder, root)
    try:
        p.removable = is_removable(folder)
    except OSError:
        pass
    if root is None:
        p.error = NO_ROOT
    elif root == folder or folder in root.parents:
        p.error = "Project can't be inside photos."
    elif Project.is_project(root):
        try:
            existing = Project.open(root)
            src = existing.source_folder
        except Exception as e:  # noqa: BLE001
            log.warning("%s holds an unreadable project: %s", root, e)
            p.error = "Project unreadable. See log."
        else:
            if src != folder:
                log.info("%s is the project of another photo folder: %s", root, src)
                p.error = "Folder belongs to another project."
            else:
                p.existing = True
                p.recorded_copy = bool(existing.meta.get("source", {}).get("copy", False))
    elif root.exists() and any(root.iterdir()):
        p.error = "Folder not empty. Choose another."
    return p


def prepare_command(p: Plan, copy: bool, diameter: str = "") -> list[str]:
    """`prepare FOLDER --project ROOT [--copy] [--turntable-diameter D]` (the GPU is added by
    the job runner)."""
    cmd = ["prepare", str(p.folder), "--project", str(p.root)]
    if copy:
        cmd.append("--copy")
    if diameter.strip():
        cmd += ["--turntable-diameter", diameter.strip()]
    return cmd


def check_diameter(text: str) -> str:
    """'' when empty or valid, else why not (the same parser as `set turntable.diameter`)."""
    if not text.strip():
        return ""
    from turntable2mesh.core.units import parse_length

    try:
        parse_length(text, "turntable diameter")
    except ValueError as e:
        return str(e)
    return ""


UNITS = ("in", "cm", "mm", "m")  # the unit dropdowns; cm by default (owner, 2026-11-20)
DEFAULT_UNIT = "cm"


def length_text(number: str, unit: str, what: str = "length") -> tuple[str | None, str]:
    """("19 cm", "") from a number field and a unit; (None, "") when the field is empty;
    (None, why) for anything that isn't a number above 0. Checked with the same parser as
    `set`, which stores it as written."""
    n = number.strip().replace(",", ".") if number else ""
    if not n:
        return None, ""
    try:
        v = float(n)
    except ValueError:
        return None, f"{what.capitalize()}: not a number"
    if not v > 0 or v != v:
        return None, f"{what.capitalize()}: must be over 0"
    text = f"{n} {unit}"
    from turntable2mesh.core.units import parse_length

    try:
        parse_length(text, what)
    except ValueError as e:
        return None, str(e)
    return text, ""


def split_length(text: str) -> tuple[str, str]:
    """("7.5", "in") from a stored length, for filling the fields; ("", default) if unreadable."""
    import re

    m = re.match(r'^\s*(\d+(?:\.\d+)?|\.\d+)\s*(mm|cm|m|inches|inch|in|"|″)\s*$', str(text), re.I)
    if not m:
        return "", DEFAULT_UNIT
    unit = m.group(2).lower()
    return m.group(1), "in" if unit in ("inch", "inches", '"', "″") else unit
