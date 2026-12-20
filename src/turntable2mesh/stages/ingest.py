"""Ingest (DESIGN.md §4.1): originals → one proxy per frame, plus frames.json.

- RAW+JPEG with the same basename are one frame; the RAW is the source and the camera JPEG
  is a preview only. A frame without a RAW is rendered from its JPEG/PNG/TIFF, with a warning.
- RAW decode with fixed scaling: `no_auto_bright=True`, `adjust_maximum_thr=0.0`, linear
  16-bit, orientation applied. **One white balance and one exposure scale for the whole set**
  (until the color stage exists, DESIGN.md §4.3); nothing is measured per frame.
- Proxies: long edge 3200 (sRGB JPEG, EXIF copied from the source, orientation 1) and 1600 px
  copies in 10_proxy/ml/ for BiRefNet / SAM 2. Downscaling happens in linear light.
- frames.json: one row per frame (sources, EXIF summary, lens group, focal prior in proxy
  pixels, warnings), ordered by capture time.
- Photos added later (`turntable2mesh add`, sources.json `added`): the frozen decode. The set-wide
  WB and exposure scale stay the original set's (from the last ingest, or computed from the
  original folder alone, which gives the same numbers); every earlier proxy and frames.json row
  is kept as it is; an added group shot at its own exposure gets a gain measured on the backdrop
  against the original set's common group (rule 5), recorded like any other gain. Added frames
  must belong to a lens group the set already has.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel

from turntable2mesh.core.config import binary
from turntable2mesh.core.exif import ExifInfo, copy_exif, exiftool_version, read_tags
from turntable2mesh.core.exif import to_info as exif_info
from turntable2mesh.core.hashing import atomic_write_text, temp_path
from turntable2mesh.core.project import Project
from turntable2mesh.core.sources import RAW_EXT, Sources, load_sources
from turntable2mesh.core.stage import (
    CacheSpec,
    Extends,
    StageError,
    StageResult,
    UnitOutput,
    extends_for,
    load_manifest,
    outputs_unchanged,
    run_cached,
)

log = logging.getLogger(__name__)

NAME = "ingest"
VERSION = 6  # 5: per-frame exposure gain from EXIF (rings shot at a different exposure);
# 6: image-mode frames of the original set shot at another exposure take the EXIF gain too


class IngestParams(BaseModel):
    long_edge: int = 3200
    ml_long_edge: int = 1600
    jpeg_quality: int = 95
    # Set-wide exposure, one number for the whole set: for a sample of frames take this
    # percentile of each pixel's brightest channel (linear); the median over the sample is
    # mapped to `exposure_target`. A high percentile protects highlights: the camera rarely
    # saturates, so clipping would come from this scale, not the sensor.
    exposure_percentile: float = 99.99
    exposure_target: float = 0.95
    exposure_sample: int = 16
    clip_warn_frac: float = 0.005  # warn for frames with more clipped pixels than this
    # Rings shot at a different exposure (shutter, ISO, f-number) than the set's most common one.
    # "backdrop": frames are grouped by their EXIF exposure, and each group's linear brightness
    # on the frame border (backdrop) is measured against the common group's; a group that
    # differs by more than exposure_match_min_stops decodes with that gain, one value for the
    # whole group (project rule: no content-driven per-frame adjustments). "exif": the gain is
    # the EXIF ratio itself (wrong when the light was changed with the exposure, as on
    # RadeonHD3870 F/G). "off": as before. Frames at the common exposure, and sets shot at one
    # exposure, decode exactly as before.
    exposure_match: Literal["off", "exif", "backdrop"] = "backdrop"
    exposure_match_min_stops: float = 0.25
    exposure_border: float = 0.06  # border band (share of the short side) read as backdrop
    # Fixed tone curve, identical for every frame: linear below the knee, a
    # soft exponential shoulder above it that approaches 1 instead of clipping. "flat" = the
    # old hard clip (kept for comparison).
    tone_curve: Literal["shoulder", "flat"] = "shoulder"
    shoulder_knee: float = 0.8


class Frame(BaseModel):
    stem: str
    raw: str | None = None  # file name in the photo folder
    image: str | None = None  # camera JPEG/PNG/TIFF (a preview when a RAW exists)
    kind: Literal["raw", "image"]
    exif: ExifInfo
    lens_group: str = ""
    proxy: str = ""  # project-relative
    ml: str = ""
    proxy_size: tuple[int, int] = (0, 0)
    decoded_size: tuple[int, int] = (0, 0)
    focal_px: float | None = None  # focal length prior in proxy pixels
    clipped_frac: float = 0.0  # pixels >= 1.0 after the set exposure, before the tone curve
    proxy_clipped_frac: float = 0.0  # proxy pixels at 8-bit white (any channel >= 254)
    sensor_saturated_frac: float | None = None  # raw values >= the camera's white level
    raw_max_frac: float | None = None  # brightest raw value / camera white level (black-sub)
    warnings: list[str] = []


class LensGroup(BaseModel):
    camera: str
    serial_hash: str
    lens: str
    focal_mm: float | None
    frames: int


class FramesFile(BaseModel):
    format: int = 1
    white_balance: list[float]  # rawpy user_wb [R, G, B, G2], G = 1
    white_balance_spread: float  # max relative deviation of any frame's as-shot WB
    exposure_scale: float
    exposure_stat: float
    lens_groups: dict[str, LensGroup]
    warning_counts: dict[str, int]
    frames: list[Frame]
    # stem -> decode gain for frames shot at a different exposure; written only when there are any
    exposure_gains: dict[str, float] = {}
    # frames whose gain was taken from EXIF (free shots in image-mode rings: added ones, and the
    # original set's shot at another exposure); written only when there are any
    exif_gain_frames: list[str] = []


# --- pairing ---------------------------------------------------------------------------


def pair_files(names: list[str]) -> list[tuple[str, str | None, str | None]]:
    """[(stem, raw, image)] by case-insensitive basename. Two RAWs or two images with the
    same basename are an error (the frame would be ambiguous)."""
    groups: dict[str, dict[str, list[str]]] = {}
    for n in names:
        p = Path(n)
        g = groups.setdefault(p.stem.lower(), {"raw": [], "image": [], "stem": [p.stem]})
        g["raw" if p.suffix.lower() in RAW_EXT else "image"].append(n)
    out = []
    for g in groups.values():
        for k in ("raw", "image"):
            if len(g[k]) > 1:
                raise ValueError(f"several {k} files for one frame: {', '.join(g[k])}")
        out.append((g["stem"][0], (g["raw"] or [None])[0], (g["image"] or [None])[0]))
    return sorted(out)


# --- pixel work (runs in worker processes) ---------------------------------------------


def srgb_encode(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def srgb_decode(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def fit_size(size: tuple[int, int], long_edge: int) -> tuple[int, int]:
    w, h = size
    s = min(1.0, long_edge / max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def resize_linear(lin: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Lanczos resize of a float HxWx3 image, per channel (PIL mode F)."""
    if (lin.shape[1], lin.shape[0]) == size:
        return lin
    chans = [
        np.asarray(
            Image.fromarray(np.ascontiguousarray(lin[..., c]), mode="F").resize(
                size, Image.LANCZOS, reducing_gap=3.0
            )
        )
        for c in range(3)
    ]
    return np.stack(chans, -1)


def tone(lin: np.ndarray, curve: str = "shoulder", knee: float = 0.8) -> np.ndarray:
    """Fixed tone curve in linear light, per channel, the same for every frame of a set.
    shoulder: y = x below `knee`; above it y = knee + (1-knee)(1 - exp(-(x-knee)/(1-knee))),
    which meets the line with slope 1 at the knee and approaches 1 without clipping."""
    if curve == "flat":
        return np.clip(lin, 0.0, 1.0)
    lin = np.maximum(lin, 0.0)
    w = 1.0 - knee
    over = np.maximum(lin - knee, 0.0)
    return np.where(lin <= knee, lin, knee + w * (1.0 - np.exp(-over / w)))


def _to_jpeg(lin: np.ndarray, path: Path, quality: int) -> float:
    """Encode and save; returns the fraction of pixels at 8-bit white in any channel."""
    rgb = (srgb_encode(lin) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(rgb).save(path, quality=quality)
    return float((rgb.max(-1) >= 254).mean())


RAWPY_ARGS = {
    "use_camera_wb": False,
    "use_auto_wb": False,
    "no_auto_bright": True,
    "adjust_maximum_thr": 0.0,  # rawpy's default rescales each frame by its own max
    "bright": 1.0,
    "gamma": (1, 1),
    "output_bps": 16,
}


def sensor_stats(raw) -> dict:
    """Saturation on the sensor itself, judged against the camera's white level (Canon:
    SpecularWhiteLevel, e.g. 14008), not LibRaw's format maximum (16383)."""
    a = raw.raw_image_visible
    levels = getattr(raw, "camera_white_level_per_channel", None)
    white = float(min(levels)) if levels and min(levels) > 0 else float(raw.white_level)
    black = float(np.mean(raw.black_level_per_channel))
    return {
        "sensor_saturated_frac": float((a >= white).mean()),
        "raw_max_frac": float((a.max() - black) / (white - black)),
    }


def decode_raw(
    path: str, wb: list[float], half: bool = False, stats: dict | None = None
) -> np.ndarray:
    """Linear float32 sRGB-primaries image in [0, 1+] with the given set-wide WB. If `stats`
    is given, it is filled with sensor saturation numbers."""
    import rawpy

    with rawpy.imread(path) as raw:
        if stats is not None:
            stats.update(sensor_stats(raw))
        rgb = raw.postprocess(
            user_wb=list(wb),
            output_color=rawpy.ColorSpace.sRGB,
            half_size=half,
            **RAWPY_ARGS,
        )
    return rgb.astype(np.float32) / 65535.0


def as_shot_wb(path: str) -> list[float]:
    import rawpy

    with rawpy.imread(path) as raw:
        r, g, b, g2 = (float(x) for x in raw.camera_whitebalance)
    g2 = g2 or g
    return [r / g, 1.0, b / g, g2 / g]


def exposure_gains(frames: list[Frame]) -> dict[str, float]:
    """stem -> decode gain for RAW frames shot at a different exposure than the set's most common
    one: light per pixel is proportional to shutter × ISO / f-number², so the gain is the common
    value over the frame's. Frames at the common exposure, and frames without the three EXIF
    values, get none (they decode exactly as before)."""
    from collections import Counter

    light = {}
    for f in frames:
        e = f.exif
        if f.kind == "raw" and e.shutter_s and e.iso and e.fnumber:
            light[f.stem] = e.shutter_s * e.iso / e.fnumber**2
    if not light:
        return {}
    ref = Counter(round(v, 12) for v in light.values()).most_common(1)[0][0]
    return {s: ref / v for s, v in light.items() if abs(v / ref - 1) > 0.01}


def exposure_group_key(f: Frame) -> float | None:
    e = f.exif
    if f.kind == "raw" and e.shutter_s and e.iso and e.fnumber:
        return round(e.shutter_s * e.iso / e.fnumber**2, 12)
    return None


def border_stat(path: str, wb: list[float], band: float) -> float:
    """Median linear brightness of the frame's border band (the backdrop in a turntable set)."""
    lin = decode_raw(path, wb, half=True).mean(-1)
    b = max(1, int(band * min(lin.shape)))
    ring = np.concatenate([lin[:b].ravel(), lin[-b:].ravel(), lin[b:-b, :b].ravel(),
                           lin[b:-b, -b:].ravel()])  # fmt: skip
    return float(np.median(ring))


def backdrop_gains(
    frames: list[Frame],
    paths: dict[str, str],
    wb: list[float],
    params: IngestParams,
    ex,
    exif_stems: frozenset[str] = frozenset(),
) -> tuple[dict[str, float], list[dict]]:
    """Per EXIF exposure group: the backdrop brightness against the common group's. Returns
    (stem -> gain for groups beyond the threshold, one record per group for the summary).
    Frames in `exif_stems` shot at another exposure (free shots: see original_exif_stems) are
    left out of their group's backdrop reading and take the EXIF ratio, applied beyond 1 %."""
    import math

    exif = exposure_gains(frames)
    if not exif:
        return {}, []
    groups: dict[float, list[Frame]] = {}
    free: dict[float, list[Frame]] = {}
    for f in frames:
        k = exposure_group_key(f)
        if k is not None:
            into = free if f.stem in exif_stems and f.stem in exif else groups
            into.setdefault(k, []).append(f)
    ref_key = next(k for k, fs in groups.items() if fs[0].stem not in exif)
    n = params.exposure_sample
    stat = {}
    for k, fs in groups.items():
        pick = [
            fs[i]
            for i in np.unique(np.linspace(0, len(fs) - 1, min(n, len(fs))).round().astype(int))
        ]
        vals = list(ex.map(border_stat, [paths[f.stem] for f in pick], [wb] * len(pick),
                           [params.exposure_border] * len(pick)))  # fmt: skip
        stat[k] = float(np.median(vals))
    gains, records = {}, []
    for k, fs in sorted(free.items()):
        g = ref_key / k
        gains.update({f.stem: g for f in fs})  # in `exif`: more than 1 % off by construction
        records.append({"frames": len(fs), "first": fs[0].stem, "gain_from": "exif",
                        "exif_stops": round(math.log2(k / ref_key), 2), "gain": round(g, 4),
                        "applied": True})  # fmt: skip
        log.info("free shots %s (%d frame(s), image-mode ring): EXIF %+.2f stops -> gain %.3f "
                 "from EXIF", fs[0].stem, len(fs), math.log2(k / ref_key), g)  # fmt: skip
    for k, fs in sorted(groups.items()):
        g = stat[ref_key] / stat[k] if stat[k] > 0 else 1.0
        used = k != ref_key and abs(math.log2(g)) > params.exposure_match_min_stops
        if used:
            gains.update({f.stem: g for f in fs})
        exif_stops, measured = math.log2(k / ref_key), -math.log2(g)
        records.append({"frames": len(fs), "first": fs[0].stem, "exif_stops": round(exif_stops, 2),
                        "backdrop_stops": round(measured, 2), "applied": used})  # fmt: skip
        log.info("exposure group %s (%d frames): EXIF %+.2f stops, backdrop %+.2f stops%s",
                 fs[0].stem, len(fs), exif_stops, measured, " -> gain" if used else "")  # fmt: skip
    return gains, records


def highlight_stat(path: str, wb: list[float], pct: float) -> float:
    lin = decode_raw(path, wb, half=True)
    return float(np.percentile(lin.max(-1), pct))


def render(job: dict) -> dict:
    """Decode one frame, write the proxy and the ML copy to temp names; return sizes."""
    sensor: dict = {}
    if job["kind"] == "raw":
        lin = decode_raw(job["src"], job["wb"], stats=sensor) * job["scale"]
    else:
        im = ImageOps.exif_transpose(Image.open(job["src"])).convert("RGB")
        lin = srgb_decode(np.asarray(im, np.float32) / 255.0)
    decoded = (lin.shape[1], lin.shape[0])
    big = resize_linear(lin, fit_size(decoded, job["long_edge"]))
    small = resize_linear(big, fit_size(decoded, job["ml_long_edge"]))
    curve, knee = job.get("tone_curve", "shoulder"), job.get("shoulder_knee", 0.8)
    proxy_clipped = _to_jpeg(tone(big, curve, knee), Path(job["proxy_tmp"]), job["quality"])
    _to_jpeg(tone(small, curve, knee), Path(job["ml_tmp"]), job["quality"])
    clipped = float((lin.max(-1) >= 1.0).mean())
    return {
        "decoded": decoded,
        "proxy": (big.shape[1], big.shape[0]),
        "clipped_frac": clipped,
        "proxy_clipped_frac": proxy_clipped,
        **sensor,
    }


class _InProcess:
    """Executor stand-in for workers=0: runs everything in this process (tests, debugging)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    @staticmethod
    def map(fn, *iterables):
        return map(fn, *iterables)


def _limit_threads(n: int) -> None:
    # LibRaw (OpenMP) would start one thread per core in every worker; set before rawpy loads.
    os.environ["OMP_NUM_THREADS"] = str(n)


def _pool(workers: int):
    if workers <= 0:
        return _InProcess()
    per = max(1, (os.cpu_count() or 2) // workers)
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_limit_threads,
        initargs=(per,),
    )


def default_workers() -> int:
    return max(1, min(12, (os.cpu_count() or 2) // 2))


# --- stage -----------------------------------------------------------------------------


def tool_versions(project: Project) -> dict[str, str]:
    import PIL
    import rawpy

    return {
        "rawpy": rawpy.__version__,
        "libraw": ".".join(map(str, rawpy.libraw_version)),
        "exiftool": exiftool_version(binary(project.config, "exiftool")),
        "pillow": PIL.__version__,
        "numpy": np.__version__,
    }


def params_for(project: Project, **overrides) -> IngestParams:
    cfg = project.config.get("proxy", {})
    base = {
        "long_edge": cfg.get("long_edge", 3200),
        "jpeg_quality": cfg.get("jpeg_quality", 95),
        "ml_long_edge": project.config.get("masking", {}).get("ml_long_edge", 1600),
    }
    return IngestParams(**(base | project.params(NAME) | overrides))


def cache_spec(
    project: Project,
    params: IngestParams,
    sources: Sources | None = None,
    pending: Path | None = None,
    original_rule: bool | None = None,
) -> CacheSpec:
    """`original_rule`: key the original set's free shots (see original_exif_stems). By default
    only once this project's ingest was made by version 6 or later (or not made yet): an older
    ingest then reads as a version bump, declared may_when, not as changed inputs that would
    re-decode it unasked. `run` passes True."""
    sources = sources or load_sources(project)
    free = exif_gain_stems(project, sources, pending)
    if original_rule is None:
        prev = load_manifest(project, NAME)
        original_rule = prev is None or prev.stage_version >= 6
    orig = original_exif_stems(project, sources) if original_rule else []
    return CacheSpec(
        stage=NAME,
        version=VERSION,
        params=params,
        # the free shots only when there are any: every other project keeps its key
        inputs={"sources": sources.digest}
        | ({"exif_gain": ",".join(free)} if free else {})
        | ({"exif_gain_original": ",".join(orig)} if orig else {}),
        tools=tool_versions(project),
    )


def image_ring_stems(text: str, stems: set[str]) -> set[str]:
    """The frames of a grouping file's image-mode rings that are in `stems`, read without the
    project's frame list (an image-mode ring has one frame: "X", or the range "X-X")."""
    import tomllib

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return set()
    out = set()
    for rd in data.get("ring", []):
        if not isinstance(rd, dict) or rd.get("mode") != "image":
            continue
        for it in rd.get("frames", []):
            if not isinstance(it, str):
                continue
            a, _, b = it.partition("-")
            s = it if it in stems else (a if b == a else "")
            if s in stems:
                out.add(s)
    return out


def exif_gain_stems(project: Project, sources: Sources, pending: Path | None = None) -> list[str]:
    """Added frames whose exposure gain comes from EXIF instead of the frame border: those in an
    image-mode ring of grouping.toml, or (during an add, before its rings are appended) of the
    grouping file the rings come from (`pending`: a project folder or a grouping file). A free
    shot (straight down, handheld) has the turntable or the object at its border, not the
    backdrop, so a border reading would correct the wrong thing."""
    if not sources.added:
        return []
    added_rels = sources.added_rels()
    added = {stem for stem, raw, image in pair_files([f.rel for f in sources.all_files()])
             if (raw or image) in added_rels}  # fmt: skip
    files = [project.grouping_toml]
    if pending is not None:
        files.append(pending / "grouping.toml" if pending.is_dir() else pending)
    out: set[str] = set()
    for f in files:
        if f.is_file():
            out |= image_ring_stems(f.read_text(), added)
    return sorted(out)


def original_exif_stems(project: Project, sources: Sources) -> list[str]:
    """Frames of the original set (no photos added) in an image-mode ring of grouping.toml and
    shot at another exposure than the set's most common one (EXIF, frames.json): free shots
    whose border is the turntable or the object, so they take their gain from EXIF like added
    ones. A set with photos added keeps its earlier
    decode (frozen), so this is empty there; so it is before the first ingest and grouping."""
    if sources.added or not project.grouping_toml.is_file() or not project.frames_json.exists():
        return []
    frames = load_frames(project).frames
    other = set(exposure_gains(frames))
    if not other:
        return []
    return sorted(image_ring_stems(project.grouping_toml.read_text(), other))


def focus_runs(stems: list[str], labels: list[str]) -> list[tuple[str, str, str]]:
    """Consecutive frames (capture order) at the same focus: [(label, first, last)]."""
    runs: list[tuple[str, str, str]] = []
    for s, lab in zip(stems, labels, strict=True):
        if runs and runs[-1][0] == lab:
            runs[-1] = (lab, runs[-1][1], s)
        else:
            runs.append((lab, s, s))
    return runs


def focus_warnings(frames: list[Frame]) -> list[str]:
    """One warning per lens group whose EXIF focus distance varies (frames in capture order).
    A lens that breathes changes focal length with focus, so the frames on each side of a
    change really have different intrinsics. Cameras are not split here (yet)."""
    out = []
    by_group: dict[str, list[Frame]] = {}
    for f in frames:
        if f.exif.focus_label:
            by_group.setdefault(f.lens_group, []).append(f)
    for g, ff in sorted(by_group.items()):
        labels = [f.exif.focus_label for f in ff]
        if len(set(labels)) < 2:
            continue
        runs = focus_runs([f.stem for f in ff], labels)
        parts = [f"{lab}: {a}" + (f"-{b}" if b != a else "") for lab, a, b in runs]
        out.append(
            f"focus distance varies within lens group {g} ({len(set(labels))} distances, "
            f"{len(runs)} runs): "
            + "; ".join(parts)
            + ". Keep one focus for the whole session (focal length changes with focus)"
        )
    return out


def lens_groups(frames: list[Frame]) -> dict[str, LensGroup]:
    keys: dict[tuple, str] = {}
    groups: dict[str, LensGroup] = {}
    for f in frames:
        k = (f.exif.camera, f.exif.serial_hash, f.exif.lens, f.exif.focal_mm)
        if k not in keys:
            keys[k] = f"lg{len(keys)}"
            groups[keys[k]] = LensGroup(
                camera=k[0], serial_hash=k[1], lens=k[2], focal_mm=k[3], frames=0
            )
        f.lens_group = keys[k]
        groups[keys[k]].frames += 1
    return groups


def _read_frames(project: Project, sources: Sources, pairs: list) -> list[Frame]:
    exif_src = [sources.path(project, raw or img) for _, raw, img in pairs]
    tags = read_tags(exif_src, binary(project.config, "exiftool")) if pairs else []
    frames = []
    for (stem, raw, img), t in zip(pairs, tags, strict=True):
        info = exif_info(t)
        fr = Frame(stem=stem, raw=raw, image=img, kind="raw" if raw else "image", exif=info)
        fr.warnings = info.warnings()
        if not raw:
            fr.warnings.append("no RAW: rendered from the camera image (preview quality)")
        frames.append(fr)
    return frames


def _time_order(frames: list[Frame]) -> None:
    frames.sort(key=lambda f: (f.exif.time if f.exif.time is not None else float("inf"), f.stem))


SetWide = tuple[list[float], float, float, float, dict[str, float], list[dict]]


def _set_wide(project: Project, params: IngestParams, sources: Sources, frames: list[Frame],
              ex, exif_stems: frozenset[str] = frozenset()) -> SetWide:  # fmt: skip
    """The set-wide decode of `frames`: (WB, as-shot spread, exposure scale, exposure stat,
    stem -> gain, exposure-group records). Frames in `exif_stems` take the EXIF ratio in
    "backdrop" mode (see backdrop_gains)."""
    raws = [f for f in frames if f.kind == "raw"]
    gains = exposure_gains(frames) if params.exposure_match == "exif" else {}
    exposure_groups: list[dict] = []
    wb, spread, scale, stat = [1.0, 1.0, 1.0, 1.0], 0.0, 1.0, 0.0
    if raws:
        paths = [str(sources.path(project, f.raw)) for f in raws]
        shots = np.array(list(ex.map(as_shot_wb, paths)))
        wb = [float(x) for x in np.median(shots, 0)]
        spread = float(np.max(np.abs(shots[:, [0, 2]] / np.array(wb)[[0, 2]] - 1)))
        if params.exposure_match == "backdrop":
            by_stem = {f.stem: p for f, p in zip(raws, paths, strict=True)}
            gains, exposure_groups = backdrop_gains(raws, by_stem, wb, params, ex, exif_stems)
        if gains:
            import math

            stops = sorted({round(math.log2(g), 2) for g in gains.values()})
            log.info("%d frames shot at a different exposure: decoded %s stops (%s)",
                     len(gains), ", ".join(f"{s:+.2f}" for s in stops),
                     params.exposure_match)  # fmt: skip
        k = min(params.exposure_sample, len(paths))
        sample = [paths[i] for i in np.linspace(0, len(paths) - 1, k).round().astype(int)]
        stats = list(ex.map(highlight_stat, sample, [wb] * k, [params.exposure_percentile] * k))
        # the set-wide scale is computed as before (frames as shot), so every frame without a
        # gain decodes byte for byte as it did; gained frames are scaled relative to it
        stat = float(np.median(stats))
        scale = params.exposure_target / stat if stat > 0 else 1.0
        log.info(
            "set-wide WB R %.3f B %.3f (as-shot spread %.1f %%); exposure scale %.3f",
            wb[0],
            wb[2],
            spread * 100,
            scale,
        )
    return wb, spread, scale, stat, gains, exposure_groups


def added_gains(
    project: Project,
    params: IngestParams,
    sources: Sources,
    base: list[Frame],
    added: list[Frame],
    wb: list[float],
    ex,
    exif_stems: frozenset[str] = frozenset(),
) -> tuple[dict[str, float], list[dict]]:
    """Gains for added frames, one per EXIF exposure group of the added frames, against the
    original set's most common exposure (its reference group): measured on the backdrop
    ("backdrop", applied beyond exposure_match_min_stops, as in a normal ingest), the EXIF ratio
    ("exif") or none ("off"). An added group is measured even at the reference's EXIF exposure:
    another day's light can differ (the gain then corrects the backdrop, never the object).
    Frames in `exif_stems` (free shots: see exif_gain_stems) take the EXIF ratio in "backdrop"
    mode too, applied beyond 1 %, as in "exif" mode."""
    import math

    if params.exposure_match == "off":
        return {}, []
    ref_key = _common_key(base)
    groups: dict[float, list[Frame]] = {}
    free: dict[float, list[Frame]] = {}
    for f in added:
        k = exposure_group_key(f)
        if k is not None:
            (free if f.stem in exif_stems else groups).setdefault(k, []).append(f)
    if ref_key is None or not (groups or free):
        return {}, []
    if params.exposure_match == "exif":
        gains = {f.stem: ref_key / k for g in (groups, free) for k, fs in g.items() for f in fs
                 if abs(k / ref_key - 1) > 0.01}  # fmt: skip
        return gains, []
    gains, records = {}, []
    for k, fs in sorted(free.items()):
        g = ref_key / k
        used = abs(g - 1) > 0.01
        if used:
            gains.update({f.stem: g for f in fs})
        records.append({"frames": len(fs), "first": fs[0].stem, "added": True,
                        "gain_from": "exif", "exif_stops": round(math.log2(k / ref_key), 2),
                        "gain": round(g, 4), "applied": used})  # fmt: skip
        log.info("added free shots %s (%d frame(s), image-mode ring): EXIF %+.2f stops -> "
                 "gain %.3f from EXIF", fs[0].stem, len(fs), math.log2(k / ref_key), g)  # fmt: skip
    if not groups:
        return gains, records
    n = params.exposure_sample

    def stat_of(fs: list[Frame]) -> float:
        pick = [
            fs[i]
            for i in np.unique(np.linspace(0, len(fs) - 1, min(n, len(fs))).round().astype(int))
        ]
        vals = list(ex.map(border_stat, [str(sources.path(project, f.raw)) for f in pick],
                           [wb] * len(pick), [params.exposure_border] * len(pick)))  # fmt: skip
        return float(np.median(vals))

    ref = stat_of([f for f in base if exposure_group_key(f) == ref_key])
    for k, fs in sorted(groups.items()):
        st = stat_of(fs)
        g = ref / st if st > 0 else 1.0
        used = abs(math.log2(g)) > params.exposure_match_min_stops
        if used:
            gains.update({f.stem: g for f in fs})
        records.append({"frames": len(fs), "first": fs[0].stem, "added": True,
                        "exif_stops": round(math.log2(k / ref_key), 2),
                        "backdrop_stops": round(-math.log2(g), 2), "applied": used})  # fmt: skip
        log.info("added exposure group %s (%d frames): EXIF %+.2f stops, backdrop %+.2f stops%s",
                 fs[0].stem, len(fs), math.log2(k / ref_key), -math.log2(g),
                 " -> gain" if used else "")  # fmt: skip
    return gains, records


def _common_key(frames: list[Frame]) -> float | None:
    keys = [k for k in (exposure_group_key(f) for f in frames) if k is not None]
    return Counter(keys).most_common(1)[0][0] if keys else None


def _ingest(project: Project, params: IngestParams, sources: Sources, workers: int,
            ext: Extends | None = None,
            exif_stems: frozenset[str] = frozenset()) -> UnitOutput:  # fmt: skip
    pairs = pair_files([f.rel for f in sources.all_files()])
    added_rels = sources.added_rels()
    kept: dict[str, Frame] = {}  # photos added: earlier rows kept exactly (frozen decode)
    prev_ff: FramesFile | None = None
    redo: set[str] = set()  # added frames whose gain source changed (became, or left, a free shot)
    if ext is not None:
        prev_ff = load_frames(project)
        was = set(prev_ff.exif_gain_frames)
        redo = {f.stem for f in prev_ff.frames if (f.raw or f.image) in added_rels
                and (f.stem in exif_stems) != (f.stem in was)}  # fmt: skip
        kept = {f.stem: f for f in prev_ff.frames if f.stem not in redo}
        if redo:
            log.info("re-decoding %d added frame(s) whose gain source changed: %s", len(redo),
                     ", ".join(sorted(redo)))  # fmt: skip
    frames = list(kept.values()) + _read_frames(
        project, sources, [p for p in pairs if p[0] not in kept]
    )
    stems_now = {p[0] for p in pairs}
    gone = sorted(set(kept) - stems_now)
    if gone:
        raise StageError(f"frames.json lists {len(gone)} frame(s) no longer in the sources "
                         f"(e.g. {gone[0]}); run `turntable2mesh ingest --force`")  # fmt: skip
    _time_order(frames)
    is_added = {f.stem for f in frames if (f.raw or f.image) in added_rels}
    base = [f for f in frames if f.stem not in is_added]
    added = [f for f in frames if f.stem in is_added]
    added_records: list[dict] = []

    with _pool(workers) as ex:
        if not sources.added:
            groups = lens_groups(frames)
            wb, spread, scale, stat, gains, exposure_groups = _set_wide(
                project, params, sources, frames, ex, exif_stems
            )
        else:
            if prev_ff is not None:
                wb, spread = prev_ff.white_balance, prev_ff.white_balance_spread
                scale, stat = prev_ff.exposure_scale, prev_ff.exposure_stat
                gains = {s: g for s, g in prev_ff.exposure_gains.items() if s not in redo}
                groups = {k: v.model_copy() for k, v in prev_ff.lens_groups.items()}
                exposure_groups = [g for g in ext.prev.summary.get("exposure_groups", [])
                                   if not g.get("added")]  # fmt: skip
            else:  # no usable earlier ingest: the original folder alone gives the set-wide decode
                groups = lens_groups(base)
                wb, spread, scale, stat, gains, exposure_groups = _set_wide(
                    project, params, sources, base, ex
                )
            todo_added = [f for f in added if f.stem not in kept]
            _assign_lens_groups(todo_added, groups)
            if todo_added:
                g_add, added_records = added_gains(
                    project, params, sources, base, todo_added, wb, ex, exif_stems
                )
                gains.update(g_add)
            for g in groups.values():
                g.frames = 0
            for f in frames:
                groups[f.lens_group].frames += 1

        raws = [f for f in frames if f.kind == "raw"]
        project.ml_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        render_frames = [f for f in frames if f.stem not in kept]
        for f in render_frames:
            proxy = project.proxy_dir / f"{f.stem}.jpg"
            ml = project.ml_dir / f"{f.stem}.jpg"
            jobs.append(
                {
                    "kind": f.kind,
                    "src": str(sources.path(project, f.raw or f.image)),
                    "wb": wb,
                    "scale": scale * gains[f.stem] if f.stem in gains else scale,
                    "long_edge": params.long_edge,
                    "ml_long_edge": params.ml_long_edge,
                    "quality": params.jpeg_quality,
                    "tone_curve": params.tone_curve,
                    "shoulder_knee": params.shoulder_knee,
                    "proxy_tmp": str(temp_path(proxy)),
                    "ml_tmp": str(temp_path(ml)),
                    "proxy": str(proxy),
                    "ml": str(ml),
                }
            )
        log.info("rendering %d proxies with %d workers", len(jobs), max(workers, 1))
        results = []
        for i, r in enumerate(ex.map(render, jobs), 1):
            results.append(r)
            if i % 25 == 0 or i == len(jobs):
                log.info("  %d / %d", i, len(jobs))

    if jobs:
        copy_exif(
            [
                (Path(j["src"]), Path(j["proxy_tmp"]), tuple(r["proxy"]))
                for j, r in zip(jobs, results, strict=True)
            ],
            binary(project.config, "exiftool"),
        )
    for f, j, r in zip(render_frames, jobs, results, strict=True):
        os.replace(j["proxy_tmp"], j["proxy"])
        os.replace(j["ml_tmp"], j["ml"])
        f.proxy, f.ml = project.rel(Path(j["proxy"])), project.rel(Path(j["ml"]))
        f.proxy_size, f.decoded_size = tuple(r["proxy"]), tuple(r["decoded"])
        f.focal_px = f.exif.focal_px(max(r["decoded"]), max(r["proxy"]))
        if f.focal_px is None:
            f.warnings.append("no focal length / sensor size in EXIF: no focal prior")
        f.clipped_frac = round(r["clipped_frac"], 5)
        f.proxy_clipped_frac = round(r["proxy_clipped_frac"], 5)
        if "sensor_saturated_frac" in r:
            f.sensor_saturated_frac = r["sensor_saturated_frac"]
            f.raw_max_frac = round(r["raw_max_frac"], 4)
        if f.sensor_saturated_frac is not None and f.sensor_saturated_frac > 1e-4:
            f.warnings.append("sensor saturated on more than 0.01 % of pixels")
        if f.proxy_clipped_frac > params.clip_warn_frac:
            f.warnings.append(
                f"more than {params.clip_warn_frac:.1%} of proxy pixels at 8-bit white"
            )

    keep = {f"{f.stem}.jpg" for f in frames}
    for d in (project.proxy_dir, project.ml_dir):
        for p in d.glob("*.jpg"):
            if p.name not in keep:
                p.unlink()

    counts = Counter(w for f in frames for w in f.warnings)
    set_warnings = [f"{w}: {n}/{len(frames)} frames" for w, n in counts.most_common()]
    if frames:
        worst = max(frames, key=lambda f: f.clipped_frac)
        log.info(
            "most over-range frame: %s (%.2f %% of pixels >= 1.0 before the tone curve; "
            "%.3f %% at 8-bit white in the proxy; sensor saturated %.1e)",
            worst.stem,
            worst.clipped_frac * 100,
            worst.proxy_clipped_frac * 100,
            worst.sensor_saturated_frac or 0.0,
        )
    set_warnings += focus_warnings(frames)
    if spread > 0.02:
        set_warnings.append(
            f"as-shot white balance varies by up to {spread:.1%} between frames "
            "(set WB = median; use a fixed Kelvin WB when shooting)"
        )
    ff = FramesFile(
        white_balance=wb,
        white_balance_spread=spread,
        exposure_scale=scale,
        exposure_stat=stat,
        lens_groups=groups,
        warning_counts=dict(counts),
        frames=frames,
        exposure_gains={s: round(g, 6) for s, g in gains.items()},
        exif_gain_frames=sorted(
            exif_stems & ({f.stem for f in added} if sources.added else set(gains))
        ),
    )
    if prev_ff is not None:  # photos added: every earlier row and set-wide value kept
        old = {f.stem: f for f in load_frames(project).frames}  # as on disk
        changed = [f.stem for f in frames
                   if f.stem in old and f.stem not in redo and f != old[f.stem]]  # fmt: skip
        same_set = (ff.white_balance, ff.exposure_scale) == (
            prev_ff.white_balance, prev_ff.exposure_scale)  # fmt: skip
        lost = [s for s, g in prev_ff.exposure_gains.items()
                if s not in redo and ff.exposure_gains.get(s) != g]  # fmt: skip
        if changed or not same_set or lost:
            raise StageError(
                "ingest: adding photos would change earlier frames' decode "
                f"({(changed or lost or ['set-wide values'])[0]}); nothing written"
            )
    # exposure_gains only when there are any, so sets shot at one exposure keep frames.json as is
    skip = {k for k in ("exposure_gains", "exif_gain_frames") if not getattr(ff, k)} or None
    atomic_write_text(project.frames_json, ff.model_dump_json(indent=1, exclude=skip) + "\n")
    for w in set_warnings:
        log.warning(w)
    if sources.added:  # the original set's groups, then each add's
        prev_added = ([g for g in ext.prev.summary.get("exposure_groups", [])
                       if g.get("added") and g.get("first") not in redo]
                      if ext is not None else [])  # fmt: skip
        exposure_groups = [*exposure_groups, *prev_added, *added_records]
    if ext is not None and redo:
        import dataclasses

        ext = dataclasses.replace(
            ext,
            redone=frozenset(
                project.rel(d / f"{s}.jpg")
                for s in redo
                for d in (project.proxy_dir, project.ml_dir)
            ),
        )
    return UnitOutput(
        paths=[project.proxy_dir, project.frames_json],
        extends=ext,
        warnings=set_warnings,
        summary={
            "frames": len(frames),
            "raw_frames": len(raws),
            "image_only_frames": len(frames) - len(raws),
            "lens_groups": len(groups),
            "white_balance": [round(x, 4) for x in wb],
            "exposure_scale": round(scale, 4),
            "tone_curve": params.tone_curve,
            "max_over_range_frac": max((f.clipped_frac for f in frames), default=0.0),
            "max_proxy_clipped_frac": max((f.proxy_clipped_frac for f in frames), default=0.0),
            "max_sensor_saturated_frac": max(
                (f.sensor_saturated_frac or 0.0 for f in frames), default=0.0
            ),
            "proxy_size": list(frames[0].proxy_size) if frames else None,
        }
        | (
            {
                "exposure_match": params.exposure_match,
                "exposure_groups": exposure_groups,
                "exposure_gain_frames": len(gains),
                "exposure_gain_range": [
                    round(min(gains.values(), default=1.0), 4),
                    round(max(gains.values(), default=1.0), 4),
                ],
            }
            if gains or exposure_groups
            else {}
        )  # fmt: skip
        | (
            {
                "added_frames": len(added),
                "rendered": len(jobs),
                "added_gain_range": [
                    round(min((gains[f.stem] for f in added if f.stem in gains), default=1.0), 4),
                    round(max((gains[f.stem] for f in added if f.stem in gains), default=1.0), 4),
                ],
            }
            if sources.added
            else {}
        ),  # fmt: skip
    )


def _assign_lens_groups(frames: list[Frame], groups: dict[str, LensGroup]) -> None:
    """Added frames join the original set's lens groups (same camera, body, lens and focal
    length); one that matches none is refused (a new lens group would need its own camera with
    free intrinsics in the frozen model)."""
    by_key = {(g.camera, g.serial_hash, g.lens, g.focal_mm): k for k, g in groups.items()}
    for f in frames:
        k = by_key.get((f.exif.camera, f.exif.serial_hash, f.exif.lens, f.exif.focal_mm))
        if k is None:
            raise StageError(
                f"added photo {f.stem} was taken with a camera, lens or focal length the project "
                f"doesn't have ({f.exif.camera}, {f.exif.lens}, {f.exif.focal_mm} mm); photos "
                "from a new lens group can't be added to a solved project yet"
            )
        f.lens_group = k


def load_frames(project: Project) -> FramesFile:
    return FramesFile.model_validate_json(project.frames_json.read_text())


def run(
    project: Project,
    params: IngestParams | None = None,
    force: bool = False,
    verify: bool = False,
    workers: int | None = None,
    pending: Path | None = None,
) -> StageResult:
    """`pending`: during an add, the grouping file (or project folder) its rings come from, so
    free shots there decode with their EXIF gain before the rings are appended."""
    params = params or params_for(project)
    sources = load_sources(project)
    spec = cache_spec(project, params, sources, pending, original_rule=True)
    free = frozenset(x for k in ("exif_gain", "exif_gain_original")
                     for x in spec.inputs.get(k, "").split(",") if x)  # fmt: skip
    n = default_workers() if workers is None else workers
    ext = None
    if sources.added:  # photos added: keep the earlier decode (frozen) when it is intact
        prev = load_manifest(project, NAME)
        if prev is not None and outputs_unchanged(project, prev) and project.frames_json.exists():
            if prev.params != params.model_dump(mode="json"):
                raise StageError(
                    "ingest: the decode settings changed since the photos were ingested; added "
                    "photos must decode like the rest. Restore [params.ingest], or run "
                    "`turntable2mesh ingest --force` to re-decode every frame"
                )
            ext = extends_for(project, prev, (project.rel(project.frames_json),))
    return run_cached(
        project,
        spec,
        lambda: _ingest(project, params, sources, n, ext, free),
        force=force,
        verify=verify,
    )
