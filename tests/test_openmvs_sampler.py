"""The v2.4.0 image-sampler bug (upstream b9f03be): a build that writes black textures with seam
levelling is detected by a small synthetic test, and texturing then runs with seam levelling off
and says why (mark B3 a). Builds without the bug keep seam levelling (mark B3 b)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_fullres import project as fullres_project  # noqa: F401 (fixture)
from test_mesh import exported, openmvs  # noqa: F401 (fixtures)

from turntable2mesh import openmvs_probe
from turntable2mesh.stages import mesh


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(mesh, "_SAMPLER", {})
    monkeypatch.setenv("T2M_CACHE_DIR", str(tmp_path / "cache"))


def broken(d):
    return {"ok": False, "detail": "77 % near-black"}


def test_seam_leveling_kept_when_the_build_is_good_or_untested(monkeypatch, tmp_path):
    for ok in (True, None):
        monkeypatch.setattr(mesh, "sampler_check", lambda d, ok=ok: {"ok": ok, "detail": "x"})
        assert mesh.seam_leveling_for(tmp_path, True) == (True, None)
    monkeypatch.setattr(mesh, "sampler_check", lambda d: pytest.fail("tested when not wanted"))
    assert mesh.seam_leveling_for(tmp_path, False) == (False, None)


def test_seam_leveling_off_with_the_cause_when_the_build_is_broken(monkeypatch, tmp_path):
    monkeypatch.setattr(mesh, "sampler_check", broken)
    sl, note = mesh.seam_leveling_for(tmp_path, True)
    assert sl is False and "b9f03be" in note and "77 % near-black" in note
    assert "tools/openmvs_build.sh" in note


def test_the_test_runs_once_per_program_file(monkeypatch, tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    (d / "TextureMesh").write_text("x")
    calls = []

    def probe(dd):
        calls.append(dd)
        return {"ok": False, "detail": "dark"}

    monkeypatch.setattr(openmvs_probe, "probe", probe)
    assert mesh.sampler_check(d)["ok"] is False
    monkeypatch.setattr(mesh, "_SAMPLER", {})  # a new process: read from the user cache
    assert mesh.sampler_check(d)["ok"] is False and len(calls) == 1
    log = json.loads((mesh.cache_root() / mesh.PROBE_LOG).read_text())
    assert list(log.values()) == [{"ok": False, "detail": "dark"}]
    (d / "TextureMesh").write_text("rebuilt")  # a new build is tested again
    os.utime(d / "TextureMesh", (1, 1))
    mesh.sampler_check(d)
    assert len(calls) == 2


def test_a_test_that_cant_run_is_not_remembered(monkeypatch, tmp_path):
    assert mesh.sampler_check(tmp_path / "nowhere")["ok"] is None
    d = tmp_path / "bin"
    d.mkdir()
    (d / "TextureMesh").write_text("x")
    r = openmvs_probe.probe(d)  # not a program: the test can't run, no verdict
    assert r["ok"] is None
    assert not (mesh.cache_root() / mesh.PROBE_LOG).exists() or mesh.sampler_check(d)["ok"] is None


def test_mesh_texture_falls_back_and_says_why(exported, openmvs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mesh, "sampler_check", broken)
    p = mesh.params_for(exported, seam_leveling=True)
    res = mesh.run(exported, p)
    tex = next(r for r in res if r.stage == "mesh_texture")
    args = (mesh.out_dir(exported, "nearest") / "texture" / "args.TextureMesh.txt").read_text()
    assert "--global-seam-leveling 0 --local-seam-leveling 0" in args
    assert "b9f03be" in tex.summary["seam_leveling_off"]
    assert any("b9f03be" in w for w in tex.warnings)


def test_mesh_texture_unchanged_on_a_good_build(exported, openmvs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mesh, "sampler_check", lambda d: {"ok": True, "detail": "fine"})
    res = mesh.run(exported, mesh.params_for(exported, seam_leveling=True))
    tex = next(r for r in res if r.stage == "mesh_texture")
    args = (mesh.out_dir(exported, "nearest") / "texture" / "args.TextureMesh.txt").read_text()
    assert "--global-seam-leveling 1 --local-seam-leveling 1" in args
    assert "seam_leveling_off" not in tex.summary and not tex.warnings


REAL = os.environ.get("T2M_TEST_OPENMVS_STOCK")


@pytest.mark.skipif(not REAL, reason="set T2M_TEST_OPENMVS_STOCK to a stock v2.4.0 bin folder")
def test_probe_flags_a_real_stock_build():
    assert openmvs_probe.probe(Path(REAL))["ok"] is False


def test_finish_texture_uses_the_same_fallback(exported, openmvs, monkeypatch):  # noqa: F811
    from turntable2mesh.stages import finish

    monkeypatch.setattr(mesh, "sampler_check", broken)
    sl, note = finish.seam_leveling(exported, "nearest")
    assert sl is False and "b9f03be" in note
    monkeypatch.setattr(mesh, "sampler_check", lambda d: {"ok": True, "detail": "fine"})
    assert finish.seam_leveling(exported, "nearest") == (True, None)
