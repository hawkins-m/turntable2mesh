"""How a person reads a duration: one formatter for the app, the CLI and the logs.

Under a minute, whole seconds ("42 s"); under an hour, minutes and seconds ("2 m 24 s"); an hour
or more, hours and minutes ("1 h 11 m"). Never decimal minutes. JSON, manifests and events keep
raw seconds as numbers.
"""

from __future__ import annotations


def fmt_duration(seconds: float | None) -> str:
    """'42 s', '2 m 24 s', '1 h 11 m'; '' for None or a negative value."""
    if seconds is None or seconds != seconds or seconds < 0:  # None, NaN, negative
        return ""
    s = round(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} m {s % 60} s"
    h, m = divmod(round(s / 60), 60)
    return f"{h} h {m} m"
