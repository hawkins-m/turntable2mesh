"""Comment-preserving edits of project.toml for `turntable2mesh set`: one key in one table at a
time. Every other line (comments, blank lines, other tables, a replaced line's trailing comment)
stays as it was. The result is re-parsed and checked before it is returned, so a failed edit
never reaches the file."""

from __future__ import annotations

import re
import tomllib
from typing import Any

import tomli_w

_HEADER = re.compile(r"^\s*\[([^\[\]]+)\]\s*(#.*)?$")


def _value_text(value: Any) -> str:
    """One-line TOML text of a scalar or a flat list of scalars (right of the '=')."""
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_value_text(v) for v in value) + "]"
    line = tomli_w.dumps({"k": value}).strip()
    if not line.startswith("k = ") or "\n" in line:
        raise ValueError(f"can't write {value!r} as a single TOML value")
    return line[4:]


def _value_end(lines: list[str], i: int, rest: str) -> int:
    """Index of the last line of the value starting on line i (a multi-line array runs on
    until its brackets balance)."""
    depth, j, text = 0, i, rest
    while True:
        in_str, quote = False, ""
        for ch in text:
            if in_str:
                in_str = ch != quote
            elif ch in "\"'":
                in_str, quote = True, ch
            elif ch == "#":
                break
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
        if depth <= 0 or j + 1 >= len(lines):
            return j
        j += 1
        text = lines[j]


def _trailing_comment(rest: str) -> str:
    """The '# ...' part after a simple value on a line (none inside strings or arrays)."""
    in_str, quote = False, ""
    for i, ch in enumerate(rest):
        if in_str:
            if ch == quote:
                in_str = False
        elif ch in "\"'":
            in_str, quote = True, ch
        elif ch == "#":
            return "  " + rest[i:].rstrip()
    return ""


def _get(doc: dict, table: str) -> dict:
    d: Any = doc
    for part in table.split("."):
        d = d.get(part, {}) if isinstance(d, dict) else {}
    return d if isinstance(d, dict) else {}


def set_key(text: str, table: str, key: str, value: Any | None) -> str:
    """`text` with [table] key = value (None removes the key). The table is created at the end
    when missing. Only plain tables ([a] or [a.b]) and bare keys; raises ValueError otherwise."""
    if not re.fullmatch(r"[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*", table) or not re.fullmatch(
        r"[A-Za-z0-9_]+", key
    ):
        raise ValueError(f"unsupported table or key: [{table}] {key}")
    lines = text.splitlines()
    start = end = None
    for i, ln in enumerate(lines):
        m = _HEADER.match(ln)
        if m and start is None and m.group(1).strip() == table:
            start = i
        elif (m or ln.lstrip().startswith("[[")) and start is not None and end is None:
            end = i
    if start is not None and end is None:
        end = len(lines)
    keyrx = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(.*)$")
    new = list(lines)
    if start is not None:
        hit = next((i for i in range(start + 1, end) if keyrx.match(lines[i])), None)
        if hit is not None:
            rest = keyrx.match(lines[hit]).group(1)
            last = _value_end(lines, hit, rest)
            if value is None:
                del new[hit : last + 1]
            else:
                tail = _trailing_comment(rest) if last == hit else ""
                new[hit : last + 1] = [f"{key} = {_value_text(value)}{tail}"]
        elif value is not None:
            at = end
            while at > start + 1 and not new[at - 1].strip():  # before the table's blank tail
                at -= 1
            new.insert(at, f"{key} = {_value_text(value)}")
    elif value is not None:
        if new and new[-1].strip():
            new.append("")
        new += [f"[{table}]", f"{key} = {_value_text(value)}"]
    out = "\n".join(new) + "\n"
    want = tomllib.loads(text)
    got = tomllib.loads(out)  # raises on a broken edit
    t_want = dict(_get(want, table))
    if value is None:
        t_want.pop(key, None)
    else:
        t_want[key] = value
    if _get(got, table) != t_want:
        raise ValueError(f"edit of [{table}] {key} didn't round-trip")
    return out
