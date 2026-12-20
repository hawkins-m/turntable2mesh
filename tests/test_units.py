"""Turntable diameter input (CP1 review item 3): mm, cm, in, with or without a space."""

from __future__ import annotations

import pytest

from turntable2mesh.core.project import Project
from turntable2mesh.core.units import parse_length


@pytest.mark.parametrize(
    "text, mm",
    [
        ("7.5 in", 190.5), ("7.5in", 190.5), ("7.5 inch", 190.5), ("7.5 inches", 190.5),
        ('7.5"', 190.5), ('7.5 "', 190.5), ("7.5 IN", 190.5), ("190.5 mm", 190.5),
        ("190.5mm", 190.5), ("19.05 cm", 190.5), ("19cm", 190.0), (" 300 mm ", 300.0),
        (".5 in", 12.7), ("1.2 m", 1200.0), ("0.19 m", 190.0),
    ],
)  # fmt: skip
def test_parse_length_units(text, mm):
    assert parse_length(text) == pytest.approx(mm)


@pytest.mark.parametrize("text", ["7.5", "190", "7.5 ft", "7.5 km", "seven in", "", "in", "-3 in",
                                  "0 mm", "7,5 in", "7.5 in 2"])  # fmt: skip
def test_parse_length_rejects_bad_input(text):
    with pytest.raises(ValueError, match="mm, cm, m or in"):
        parse_length(text)


def test_project_setting_round_trip(tmp_path, isolated_config):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    assert proj.turntable_diameter() is None
    assert proj.set_turntable_diameter(" 7.5 in") == {"text": "7.5 in", "mm": 190.5}
    again = Project.open(proj.root)
    assert again.turntable_diameter() == {"text": "7.5 in", "mm": 190.5}
    assert 'diameter = "7.5 in"' in proj.project_toml.read_text()
    with pytest.raises(ValueError, match="give a number with a unit"):
        proj.set_turntable_diameter("7.5")
    assert Project.open(proj.root).turntable_diameter()["mm"] == 190.5  # unchanged
