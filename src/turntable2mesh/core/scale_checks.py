"""The user's ruler measurements as `[[scale.check]]` entries in project.toml. Stored and
listed only: nothing measures them on the mesh yet, and a check never changes the scale.

    [[scale.check]]
    name = "base bottom diameter"
    length = "11.1 cm"
    kind = "diameter"      # diameter | height | length
    part = "base"
    reliable = true

Edits append or drop whole `[[scale.check]]` blocks as text, so every other line of project.toml
(comments included) stays as it was; the result is re-parsed and checked before it is returned.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import asdict, dataclass
from typing import Any

from turntable2mesh.core.tomledit import _value_text
from turntable2mesh.core.units import parse_length

KINDS = ("diameter", "height", "length")
_HEADER = re.compile(r"^\s*\[\[?\s*([^\[\]]+?)\s*\]\]?\s*(#.*)?$")


@dataclass(frozen=True)
class ScaleCheck:
    name: str
    length: str  # as written, with its unit ("11.1 cm")
    kind: str = "length"  # diameter | height (along the turntable axis) | length
    part: str | None = None
    reliable: bool = False

    @property
    def mm(self) -> float:
        return parse_length(self.length, f"scale check {self.name!r}")

    def validate(self) -> None:
        if not self.name.strip() or "\n" in self.name or len(self.name) > 100:
            raise ValueError("scale check name: one line, 1-100 characters")
        if self.kind not in KINDS:
            raise ValueError(f"scale check {self.name!r}: kind must be one of {', '.join(KINDS)}")
        if self.mm <= 0:
            raise ValueError(f"scale check {self.name!r}: length must be positive")

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, False)}


def load_checks(meta: dict) -> list[ScaleCheck]:
    """The `[[scale.check]]` entries of a parsed project.toml, in file order."""
    raw = (meta.get("scale") or {}).get("check") or []
    if not isinstance(raw, list):
        raise ValueError("[scale] check must be an array of tables ([[scale.check]])")
    out = []
    for r in raw:
        if not isinstance(r, dict) or "name" not in r or "length" not in r:
            raise ValueError("each [[scale.check]] needs name and length")
        c = ScaleCheck(
            name=str(r["name"]),
            length=str(r["length"]),
            kind=str(r.get("kind", "length")),
            part=None if r.get("part") is None else str(r["part"]),
            reliable=bool(r.get("reliable", False)),
        )
        c.validate()
        out.append(c)
    return out


def _without_checks(meta: dict) -> dict:
    meta = dict(meta)
    scale = {k: v for k, v in (meta.pop("scale", None) or {}).items() if k != "check"}
    if scale:
        meta["scale"] = scale
    return meta


def add_check(text: str, check: ScaleCheck) -> str:
    """project.toml `text` with `check` appended as a `[[scale.check]]` block. Raises
    ValueError for an invalid check or a name already used."""
    check.validate()
    if any(c.name == check.name for c in load_checks(tomllib.loads(text))):
        raise ValueError(f"a scale check named {check.name!r} exists (remove it first)")
    block = ["[[scale.check]]"] + [f"{k} = {_value_text(v)}" for k, v in check.as_dict().items()]
    body = text.rstrip("\n")
    new = (body + "\n\n" if body else "") + "\n".join(block) + "\n"
    if load_checks(tomllib.loads(new))[-1] != check or _without_checks(
        tomllib.loads(new)
    ) != _without_checks(tomllib.loads(text)):
        raise ValueError("appending the scale check didn't parse back as expected")
    return new


def remove_check(text: str, name: str) -> str:
    """project.toml `text` without the `[[scale.check]]` block named `name` (its lines up to the
    next table header)."""
    lines = text.splitlines(keepends=True)
    blocks: list[tuple[int, int]] = []
    for i, ln in enumerate(lines):
        m = _HEADER.match(ln)
        if m and ln.lstrip().startswith("[[") and m.group(1) == "scale.check":
            j = i + 1
            while j < len(lines) and not _HEADER.match(lines[j]):
                j += 1
            blocks.append((i, j))
    for i, j in blocks:
        part = tomllib.loads("[[scale.check]]\n" + "".join(lines[i + 1 : j]))
        if part["scale"]["check"][0].get("name") == name:
            new = "".join(lines[:i] + lines[j:])
            if _without_checks(tomllib.loads(new)) != _without_checks(tomllib.loads(text)):
                raise ValueError("removing the scale check changed other settings")
            before = [c.name for c in load_checks(tomllib.loads(text))]
            if [c.name for c in load_checks(tomllib.loads(new))] != [
                n for n in before if n != name
            ]:
                raise ValueError("removing the scale check changed other entries")
            return new
    raise KeyError(f"no scale check named {name!r}")
