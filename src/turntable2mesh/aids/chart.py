"""Colour chart frames (DESIGN.md §4.2): find a 24-patch ColorChecker in a frame with
`colour-checker-detection` (BSD-3) and check that what it found really is one.

This only detects and reports (swatch values and positions); the colour correction from the
chart is not built yet (DESIGN.md §4.3). Detection runs on a small copy of every frame, so a
chart frame anywhere in the set is found. The segmentation detector proposes any grid of
rectangles it finds; a proposal counts as a chart only when its bottom row is a neutral ramp
(white to black, low chroma) and its 24 lightness values follow the chart's reference values.
That keeps PCBs, keyboards and tiled backgrounds out.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

CHART = "ColorChecker24 - After November 2014"
WORKING_WIDTH = 1440  # colour-checker-detection's default working width


def reference_srgb() -> np.ndarray:
    """The chart's 24 patches as sRGB (0-1, display-encoded), row by row from dark skin."""
    import colour

    cc = colour.CCS_COLOURCHECKERS[CHART]
    xyz = colour.xyY_to_XYZ(np.array(list(cc.data.values())))
    return np.clip(colour.XYZ_to_sRGB(xyz, cc.illuminant), 0, 1)


def _lightness(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


@dataclass
class ChartResult:
    found: bool
    swatches: list[list[float]] = field(default_factory=list)  # 24 x RGB, 0-1 sRGB
    quad: list[list[float]] = field(default_factory=list)  # 4 corners, px of the input image
    lightness_corr: float = 0.0
    neutral_ok: bool = False
    candidates: int = 0
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "found": self.found,
            "swatches": self.swatches,
            "quad": self.quad,
            "lightness_corr": round(self.lightness_corr, 4),
            "neutral_ok": self.neutral_ok,
            "candidates": self.candidates,
            "reason": self.reason,
        }


def verify(sw: np.ndarray, ref: np.ndarray, min_corr: float = 0.9) -> tuple[bool, float, str]:
    """(is a chart, lightness correlation, reason)."""
    if sw.shape != (24, 3) or not np.all(np.isfinite(sw)):
        return False, 0.0, "not 24 swatches"
    neutral = sw[18:24]
    lum = _lightness(neutral)
    chroma = (neutral.max(1) - neutral.min(1)) / np.maximum(neutral.max(1), 1e-3)
    if not np.all(np.diff(lum) < 0):
        return False, 0.0, "bottom row isn't a ramp from white to black"
    if lum[0] < 2.5 * max(lum[-1], 1e-3):
        return False, 0.0, f"neutral ramp too flat (white/black {lum[0] / max(lum[-1], 1e-3):.1f})"
    if np.median(chroma) > 0.2:
        return False, 0.0, f"bottom row isn't neutral (median chroma {np.median(chroma):.2f})"
    corr = float(np.corrcoef(_lightness(sw), _lightness(ref))[0, 1])
    if not corr >= min_corr:
        return False, corr, f"patch lightness doesn't follow the chart (r = {corr:.2f})"
    return True, corr, ""


def detect(rgb: np.ndarray) -> ChartResult:
    """rgb: HxWx3 uint8 (a small copy of the frame). The best verified candidate, if any."""
    import colour_checker_detection as ccd

    img = rgb.astype(np.float32) / 255
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            found = ccd.detect_colour_checkers_segmentation(img, additional_data=True)
        except Exception as e:  # the detector raises on degenerate contours
            log.debug("chart detector failed: %s", e)
            return ChartResult(False, reason=f"detector error: {e}")
    ref = reference_srgb()
    best: ChartResult | None = None
    why = "no candidate"
    s = rgb.shape[1] / WORKING_WIDTH
    for d in found:
        sw = np.asarray(d.swatch_colours, float)
        for cand in (sw, sw[::-1]):  # the detector may return the chart upside down
            ok, corr, reason = verify(cand, ref)
            if not ok:
                why = reason
                continue
            if best is None or corr > best.lightness_corr:
                quad = (np.asarray(d.quadrilateral, float) * s).round(1).tolist()
                best = ChartResult(
                    True,
                    swatches=cand.round(4).tolist(),
                    quad=quad,
                    lightness_corr=corr,
                    neutral_ok=True,
                )
    if best is None:
        return ChartResult(False, candidates=len(found), reason=why if found else "no candidate")
    best.candidates = len(found)
    return best
