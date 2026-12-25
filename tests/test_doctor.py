"""`turntable2mesh doctor` with every external call mocked (no COLMAP, GPU or torch needed)."""

import json

from typer.testing import CliRunner

from turntable2mesh import doctor
from turntable2mesh.cli import app

CFG = {
    "binaries": {"colmap": "colmap", "exiftool": "exiftool"},
    "masking": {"sam2_model": "sam2.1_hiera_large"},
}

AMD_SMI = json.dumps(
    {
        "gpu_data": [
            {
                "gpu": i,
                "mem_usage": {
                    "free_vram": {"value": f, "unit": "MB"},
                    "total_vram": {"value": 32624, "unit": "MB"},
                },
            }
            for i, f in enumerate((30752, 32567))
        ]
    }
)

PROBE_OK = "PROBE" + json.dumps(
    {
        "torch": "2.9.1+rocm7.2.1",
        "hip": "7.2.1",
        "available": True,
        "devices": ["AMD Radeon AI PRO R9700", "AMD Radeon AI PRO R9700"],
        "sam2": True,
        "weights": True,
    }
)


def healthy(cmd):
    if cmd[:2] == ["colmap", "help"]:
        return 0, "COLMAP 4.1.1 (Commit a0d785f on 2026-07-17 without CUDA)\nUsage: ..."
    if cmd[:2] == ["colmap", "feature_extractor"]:
        return 0, "  --FeatureExtraction.type arg (=SIFT)\n  --AlikedExtraction.max_num_features"
    if cmd[0] == "exiftool":
        return 0, "13.50\n"
    if cmd[0] == "amd-smi":
        return 0, AMD_SMI
    if "-c" in cmd:
        return 0, "some warning\n" + PROBE_OK
    raise AssertionError(f"unexpected command {cmd}")


def broken(cmd):
    if cmd[0] in ("colmap", "exiftool", "amd-smi"):
        return None, ""  # not installed
    return 0, "PROBE" + json.dumps(
        {
            "torch": "2.9.1+cpu",
            "hip": None,
            "available": False,
            "devices": [],
            "sam2_error": "ModuleNotFoundError('sam2')",
            "weights": False,
        }
    )


def test_all_checks_pass_on_a_healthy_machine(monkeypatch):
    from turntable2mesh.ml import registry

    monkeypatch.setattr(registry, "verify", lambda path, mf: None)  # weights "present"
    checks = doctor.run_all(runner=healthy, cfg=CFG)
    assert all(c.ok or c.absent for c in checks), doctor.format_checks(checks)  # optional: –
    text = doctor.format_checks(checks)
    assert "✓ COLMAP version: 4.1.1 (without CUDA)" in text
    assert "✓ COLMAP ALIKED (ONNX)" in text
    assert "2 GPU(s)" in text and "GPU0 30.0/31.9 GB" in text
    assert "fix:" not in text


def test_every_failure_prints_a_fix_hint(tmp_path):
    cfg = CFG | {"paths": {"model_cache": str(tmp_path)}}  # empty cache: weights missing
    checks = doctor.run_all(runner=broken, cfg=cfg)
    failed = [c for c in checks if not c.ok and not c.absent]
    assert {c.name for c in failed} >= {
        "COLMAP",
        "ExifTool",
        "AMD GPUs",
        "PyTorch",
        "GPU visible to torch",
        "SAM 2",
        "weights birefnet-general",
    }
    assert all(c.hint for c in failed)
    text = doctor.format_checks(checks)
    assert text.count("    fix: ") == sum(1 for c in failed if c.affects_exit)
    assert text.splitlines()[-1].startswith(f"{sum(1 for c in failed if c.affects_exit)} failure")
    assert "SAM 2 weights cached" not in text  # the pinned weights check covers the SAM 2 file


def test_warnings_are_marked_and_dont_count_as_failures():
    checks = [doctor.Check("a", True, "fine"),
              doctor.Check("GPU0 2-D past 524,288 rows (rocblas)", False, "known ROCm bug",
                           "x", affects_exit=False)]  # fmt: skip
    text = doctor.format_checks(checks)
    assert "⚠ GPU0 2-D past 524,288 rows" in text and "✗" not in text
    assert "    note: x" in text
    assert text.splitlines()[-1].startswith("0 failures, 1 warning")


def test_install_defaults_used_only_when_unset_and_present(tmp_path, monkeypatch):
    from turntable2mesh.core import config as C

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("T2M_NO_INSTALL_DEFAULTS")
    monkeypatch.setitem(C.INSTALL_DEFAULTS, "colmap", str(tmp_path / "bin" / "colmap"))
    assert C.binary({}, "colmap") == "colmap"  # not installed there: the bare name, as before
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "colmap").write_text("#!/bin/sh\n")
    assert C.binary({}, "colmap") == str(tmp_path / "bin" / "colmap")
    assert C.binary({"binaries": {"colmap": "/opt/c/colmap"}}, "colmap") == "/opt/c/colmap"


def test_colmap_without_aliked_and_too_old():
    def old(cmd):
        if cmd[1] == "help":
            return 0, "COLMAP 3.9.1 (Commit x without CUDA)"
        return 0, "  --SiftExtraction.max_num_features"

    checks = {c.name: c for c in doctor.check_colmap("colmap", old)}
    assert not checks["COLMAP version"].ok and not checks["COLMAP ALIKED (ONNX)"].ok
    assert "ONNX" in checks["COLMAP ALIKED (ONNX)"].hint


def test_runner_captures_stderr(tmp_path):
    # COLMAP prints help to stderr; the real runner must see it.
    script = tmp_path / "fake_colmap"
    script.write_text("#!/bin/sh\necho 'COLMAP 4.1.1 (Commit x without CUDA)' >&2\n")
    script.chmod(0o755)
    code, out = doctor.run([str(script), "help"])
    assert code == 0 and "COLMAP 4.1.1" in out
    assert doctor.run(["/nonexistent/colmap"]) == (None, "")


def test_cli_exit_code(monkeypatch):
    from turntable2mesh.ml import registry

    monkeypatch.setattr(registry, "verify", lambda path, mf: None)
    real = doctor.run_all  # the lambdas must not call the patched name
    monkeypatch.setattr(doctor, "run_all", lambda: real(runner=broken, cfg=CFG))
    res = CliRunner().invoke(app, ["doctor"])
    assert res.exit_code == 1 and "✗ COLMAP" in res.output

    monkeypatch.setattr(doctor, "run_all", lambda: real(runner=healthy, cfg=CFG))
    res = CliRunner().invoke(app, ["doctor"])
    assert res.exit_code == 0 and "✗" not in res.output


def test_nothing_not_found_carries_a_tick(tmp_path, monkeypatch):
    """2026-12-15 release check: doctor printed "✓ OpenMVS: not found". Every check on a machine
    with nothing installed (no config file, optional tools absent or set to missing paths):
    no line that says something is missing, not found, not set or not installed shows ✓."""
    from turntable2mesh.core import config as C
    from turntable2mesh.stages import mesh

    monkeypatch.setattr(C, "CONFIG_PATH", tmp_path / "none.toml")
    monkeypatch.delenv(mesh.ENV, raising=False)
    missing = ("not found", "missing", "not set", "not installed", "no device", "not importable")
    for brush in (None, str(tmp_path / "no-brush")):
        cfg = CFG | {"paths": {"model_cache": str(tmp_path)},
                     "binaries": {"openmvs_dir": str(tmp_path / "no-openmvs")}
                     | ({"brush": brush} if brush else {})}  # fmt: skip
        monkeypatch.setattr(C, "load_config", lambda cfg=cfg: cfg)
        checks = doctor.run_all(runner=broken, cfg=cfg)
        names = {c.name for c in checks}
        assert {"OpenMVS", "Brush", "COLMAP", "ExifTool", "AMD GPUs", "config"} <= names
        for line in doctor.format_checks(checks).splitlines():
            if any(w in line.lower() for w in missing):
                assert not line.startswith("✓"), line
        text = doctor.format_checks(checks)
        assert "– OpenMVS: not found" in text
        assert text.splitlines()[-1].endswith("optional not installed") or "warning" in text


def test_finish_extra_is_listed_and_never_fails_doctor(monkeypatch):
    from turntable2mesh import finish
    from turntable2mesh.app import firstrun

    monkeypatch.setattr(finish, "missing_libs", lambda: ["xatlas"])
    (c,) = doctor.check_finish()
    assert doctor.mark(c) == "–" and "xatlas not installed" in c.detail
    assert "uv sync --extra finish" in c.hint
    row = {"name": c.name, "ok": c.ok, "detail": c.detail, "affects_exit": c.affects_exit}
    (item,) = firstrun.plain_checks([row])  # the Check setup window's row
    assert item.how == firstrun.FINISH_HOW and item.state == firstrun.WARN and not item.required
    monkeypatch.setattr(finish, "missing_libs", lambda: [])
    (c,) = doctor.check_finish()
    assert doctor.mark(c) == "✓"
