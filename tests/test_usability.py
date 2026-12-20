"""Owner's usability findings, 2026-11-20: quiet Qt Wayland lines, and the picker saying which
rings still need anchors when it closes."""

from __future__ import annotations

from turntable2mesh.core import prompts as P
from turntable2mesh.core.logs import quiet_qt_logs


def test_quiet_qt_logs_adds_the_rule_and_keeps_the_users():
    env: dict[str, str] = {}
    quiet_qt_logs(env)
    assert env["QT_LOGGING_RULES"] == "qt.qpa.wayland.textinput=false"
    quiet_qt_logs(env)  # idempotent
    assert env["QT_LOGGING_RULES"] == "qt.qpa.wayland.textinput=false"
    env = {"QT_LOGGING_RULES": "qt.foo=true"}
    quiet_qt_logs(env)
    assert env["QT_LOGGING_RULES"] == "qt.qpa.wayland.textinput=false;qt.foo=true"
    env = {"QT_LOGGING_RULES": "qt.qpa.wayland.textinput=true"}  # the user wants them: theirs
    quiet_qt_logs(env)
    assert env["QT_LOGGING_RULES"] == "qt.qpa.wayland.textinput=true"


def test_remaining_text(monkeypatch, tmp_path):
    class Proj:
        root = tmp_path

    monkeypatch.setattr(P, "missing", lambda proj, ids: [r for r in ids if r != "A_mid3"])
    t = P.remaining_text(Proj(), ["A_mid3", "B_mid2", "C_mid1"])
    assert t.startswith("2 of 3 rings still need anchors: B_mid2, C_mid1.")
    assert t.endswith(f"next: turntable2mesh prompt {tmp_path} --ring B_mid2")
    monkeypatch.setattr(P, "missing", lambda proj, ids: [])
    assert P.remaining_text(Proj(), ["A_mid3"]).startswith("all 1 rings have anchors")
