"""Lengths as people type them ("7.5 in", "190.5mm", '7.5"'), normalised to mm."""

from __future__ import annotations

import re

MM_PER = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    '"': 25.4,
    "″": 25.4,
}
ACCEPTED = 'mm, cm, m or in (also inch, inches or "), e.g. "190.5 mm" or "7.5 in"'
_RX = re.compile(r'^\s*(\d+(?:\.\d+)?|\.\d+)\s*(mm|cm|m|inches|inch|in|"|″)\s*$', re.IGNORECASE)


def parse_length(text: str, what: str = "length") -> float:
    """mm from a number with a unit. Raises ValueError (saying what's accepted) for a missing
    or unknown unit, or a value that isn't a positive number."""
    m = _RX.match(str(text))
    if not m:
        raise ValueError(f"{what} {text!r}: give a number with a unit: {ACCEPTED}")
    value, unit = float(m.group(1)), m.group(2).lower()
    if value <= 0:
        raise ValueError(f"{what} {text!r}: must be more than 0 ({ACCEPTED})")
    return round(value * MM_PER[unit], 3)
