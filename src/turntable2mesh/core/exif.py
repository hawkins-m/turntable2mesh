"""ExifTool access (DESIGN.md §4.1): batched metadata reads and EXIF copies into proxies."""

from __future__ import annotations

import hashlib
import logging
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

log = logging.getLogger(__name__)

# '#' = numeric value; the rest are read as ExifTool prints them ("Manual", "Strong", ...).
TAGS = [
    "Make",
    "Model",
    "SerialNumber",
    "LensModel",
    "FocalLength#",
    "FocalPlaneXResolution#",
    "FocalPlaneResolutionUnit#",
    "ScaleFactor35efl#",
    "ExifImageWidth#",
    "ExifImageHeight#",
    "ImageWidth#",
    "ImageHeight#",
    "Orientation#",
    "DateTimeOriginal",
    "SubSecTimeOriginal",
    "SubSecDateTimeOriginal",
    "ExposureProgram",
    "ISO#",
    "ExposureTime#",
    "FNumber#",
    "WhiteBalance",
    "ColorTemperature#",
    # focus distance: Sony (composite), generic, Canon (a distance band)
    "FocusDistance2#",
    "FocusDistance#",
    "FocusDistanceUpper#",
    "FocusDistanceLower#",
    # in-camera processing that acts on each frame's content (DESIGN.md §3, recommended capture)
    "AutoLightingOptimizer",
    "HighlightTonePriority",
    "PictureStyle",
    "DynamicRangeOptimizer",
    "CreativeStyle",
]

_UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}  # FocalPlaneResolutionUnit -> mm per unit


class ExifInfo(BaseModel):
    camera: str = ""
    serial_hash: str = ""  # first 12 hex of sha256(serial): groups bodies without storing serials
    lens: str = ""
    focal_mm: float | None = None
    sensor_long_mm: float | None = None  # sensor long side covered by exif_long_px
    exif_long_px: int | None = None
    orientation: int = 1
    time: float | None = None  # seconds since the epoch (naive local time if no offset)
    time_str: str = ""
    exposure_program: str = ""
    iso: float | None = None
    shutter_s: float | None = None
    fnumber: float | None = None
    white_balance: str = ""
    color_temperature: float | None = None
    processing: dict[str, str] = {}  # ALO, HTP, picture style, DRO, creative style
    focus_m: float | None = None  # focus distance (Canon: middle of the band it reports)
    focus_label: str = ""  # as the camera reports it ("0.547 m", Canon "0.60-0.67 m")

    def focal_px(self, decoded_long_px: int, out_long_px: int) -> float | None:
        """Focal length in pixels of an image `out_long_px` long, made from a decode that is
        `decoded_long_px` long (a RAW decode can include a few margin pixels the EXIF size
        leaves out; the pixel pitch is the same)."""
        if not (self.focal_mm and self.sensor_long_mm and self.exif_long_px):
            return None
        pitch = self.sensor_long_mm / self.exif_long_px
        return self.focal_mm / pitch * out_long_px / decoded_long_px

    def warnings(self) -> list[str]:
        """In-camera settings that make frames disagree (DESIGN.md §3, §4.1)."""
        w = []
        if self.exposure_program and self.exposure_program != "Manual":
            w.append(f"exposure program {self.exposure_program} (not Manual)")
        if self.white_balance.lower().startswith("auto"):
            w.append(f"white balance {self.white_balance}")
        p = self.processing
        if p.get("AutoLightingOptimizer", "Off") not in ("Off", "Disable"):
            w.append(f"Auto Lighting Optimizer {p['AutoLightingOptimizer']}")
        if p.get("HighlightTonePriority", "Off") not in ("Off", "Disable"):
            w.append(f"Highlight Tone Priority {p['HighlightTonePriority']}")
        if p.get("PictureStyle", "") == "Auto":
            w.append("Picture Style Auto")
        if p.get("DynamicRangeOptimizer", "Off") not in ("Off",):
            w.append(f"DRO {p['DynamicRangeOptimizer']}")
        return w


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_time(tags: dict[str, Any]) -> tuple[float | None, str]:
    s = str(tags.get("SubSecDateTimeOriginal") or "")
    if not s:
        base = str(tags.get("DateTimeOriginal") or "")
        if not base:
            return None, ""
        sub = str(tags.get("SubSecTimeOriginal") or "")
        s = f"{base}.{sub}" if sub else base
    for fmt in (
        "%Y:%m:%d %H:%M:%S.%f%z",
        "%Y:%m:%d %H:%M:%S%z",
        "%Y:%m:%d %H:%M:%S.%f",
        "%Y:%m:%d %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s, fmt)
        except ValueError:
            continue
        # Only differences between frames matter (grouping); naive times are read as UTC so
        # the value doesn't depend on the machine's time zone.
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp(), s
    return None, s


def sensor_long_mm(tags: dict[str, Any]) -> float | None:
    """Long side of the sensor in mm, from the focal-plane resolution (preferred) or the 35 mm
    scale factor."""
    w = _num(tags.get("ExifImageWidth")) or _num(tags.get("ImageWidth"))
    h = _num(tags.get("ExifImageHeight")) or _num(tags.get("ImageHeight"))
    res = _num(tags.get("FocalPlaneXResolution"))
    unit = _UNIT_MM.get(int(_num(tags.get("FocalPlaneResolutionUnit")) or 0))
    if w and h and res and unit:
        # FocalPlaneXResolution is along the image width; scale the long side by it.
        return max(w, h) / res * unit
    scale = _num(tags.get("ScaleFactor35efl"))
    if scale and w and h:
        diag = 43.2666 / scale
        long_px, short_px = max(w, h), min(w, h)
        return diag * long_px / math.hypot(long_px, short_px)
    return None


def camera_name(tags: dict[str, Any]) -> str:
    make, model = str(tags.get("Make") or "").strip(), str(tags.get("Model") or "").strip()
    if model.lower().startswith(make.lower()):
        return model
    return f"{make} {model}".strip()


def _long_px(tags: dict[str, Any]) -> int | None:
    w = _num(tags.get("ExifImageWidth")) or _num(tags.get("ImageWidth"))
    h = _num(tags.get("ExifImageHeight")) or _num(tags.get("ImageHeight"))
    return int(max(w, h)) if w and h else None


def focus(tags: dict[str, Any]) -> tuple[float | None, str]:
    """Focus distance in m and a label, from whichever tag the camera writes. Lenses that
    breathe change focal length with focus, so a set refocused between positions has more
    than one effective camera."""
    for k in ("FocusDistance2", "FocusDistance"):
        v = _num(tags.get(k))
        if v is not None and 0 < v < 1e4:
            return v, f"{v:.3g} m"
    up, lo = _num(tags.get("FocusDistanceUpper")), _num(tags.get("FocusDistanceLower"))
    if up is not None and lo is not None and up > 0 and lo > 0:
        a, b = sorted((up, lo))
        return (a + b) / 2, f"{a:.2f}-{b:.2f} m"
    return None, ""


def to_info(tags: dict[str, Any]) -> ExifInfo:
    t, ts = parse_time(tags)
    serial = str(tags.get("SerialNumber") or "")
    fm, fl = focus(tags)
    return ExifInfo(
        focus_m=fm,
        focus_label=fl,
        camera=camera_name(tags),
        serial_hash=hashlib.sha256(serial.encode()).hexdigest()[:12] if serial else "",
        lens=str(tags.get("LensModel") or ""),
        focal_mm=_num(tags.get("FocalLength")),
        sensor_long_mm=sensor_long_mm(tags),
        exif_long_px=_long_px(tags),
        orientation=int(_num(tags.get("Orientation")) or 1),
        time=t,
        time_str=ts,
        exposure_program=str(tags.get("ExposureProgram") or ""),
        iso=_num(tags.get("ISO")),
        shutter_s=_num(tags.get("ExposureTime")),
        fnumber=_num(tags.get("FNumber")),
        white_balance=str(tags.get("WhiteBalance") or ""),
        color_temperature=_num(tags.get("ColorTemperature")),
        processing={
            k: str(tags[k])
            for k in (
                "AutoLightingOptimizer",
                "HighlightTonePriority",
                "PictureStyle",
                "DynamicRangeOptimizer",
                "CreativeStyle",
            )
            if tags.get(k) not in (None, "")
        },
    )


def read_tags(paths: list[Path], exiftool: str = "exiftool") -> list[dict[str, Any]]:
    """One batched ExifTool call (persistent process). Keys are tag names without groups."""
    import exiftool as pyexiftool

    with pyexiftool.ExifToolHelper(executable=exiftool, common_args=[]) as et:
        rows = et.get_tags([str(p) for p in paths], tags=TAGS)
    out = []
    for r in rows:
        out.append({k.split(":")[-1]: v for k, v in r.items()})
    return out


def exiftool_version(exiftool: str = "exiftool") -> str:
    try:
        r = subprocess.run([exiftool, "-ver"], capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return "missing"
    return r.stdout.strip()


def copy_exif(pairs: list[tuple[Path, Path, tuple[int, int]]], exiftool: str = "exiftool") -> None:
    """Copy EXIF from each source to its proxy (source is only read). The proxy keeps focal
    length, body, lens and exposure tags; orientation is set to 1 (pixels are already upright),
    the image size to the proxy's, and the embedded thumbnail (IFD1) is left out."""
    import exiftool as pyexiftool

    with pyexiftool.ExifTool(executable=exiftool, common_args=[]) as et:
        for src, dst, (w, h) in pairs:
            et.execute(
                "-q",
                "-overwrite_original",
                "-TagsFromFile",
                str(src),
                "-EXIF:all",
                "--IFD1:all",
                "-Orientation#=1",
                f"-ExifImageWidth#={w}",
                f"-ExifImageHeight#={h}",
                str(dst),
            )
            if et.last_status != 0:
                raise RuntimeError(f"exiftool failed on {dst.name}: {et.last_stderr.strip()}")
