"""[gpu] blas (R1, ROCm GEMM bugs): the setting reaches the GPU workers, which apply it; doctor
shows the per-GPU self-test without failing on it."""

from __future__ import annotations

import json

import pytest

from turntable2mesh import doctor
from turntable2mesh.gpu import runner


def test_blas_setting_default_and_validation():
    assert runner.blas_setting({}) == runner.DEFAULT_BLAS
    assert runner.blas_setting({"gpu": {"blas": "rocBLAS"}}) == "rocblas"
    with pytest.raises(ValueError):
        runner.blas_setting({"gpu": {"blas": "cublas"}})


def test_gpu_env_carries_the_setting(monkeypatch):
    monkeypatch.delenv(runner.BLAS_ENV, raising=False)
    monkeypatch.setattr(runner, "blas_setting", lambda config=None: "rocblas")
    assert runner.gpu_env(1)[runner.BLAS_ENV] == "rocblas"


def test_gpu_env_switches_off_the_wrong_fp16_solver(monkeypatch):
    """MIOpen's ConvWinoFuryRxS<2-3> returns wrong fp16 output past 32,767 input channels x 9
    (empty backdrop masks on a new kernel cache); a user's own setting is kept."""
    key = "MIOPEN_DEBUG_AMD_WINOGRAD_FURY_RXS_F2X3"
    monkeypatch.setattr(runner, "blas_setting", lambda config=None: "rocblas")
    monkeypatch.delenv(key, raising=False)
    assert runner.gpu_env(0)[key] == "0"
    monkeypatch.setenv(key, "1")
    assert runner.gpu_env(0)[key] == "1"


def test_worker_applies_the_setting(monkeypatch):
    torch = pytest.importorskip("torch")
    from turntable2mesh.gpu import worker

    seen = []
    monkeypatch.setattr(
        torch.backends.cuda, "preferred_blas_library", lambda b=None: seen.append(b)
    )
    monkeypatch.setenv(runner.BLAS_ENV, "rocblas")
    assert worker.apply_blas() == "rocblas" and seen[-1] == "cublas"
    monkeypatch.setenv(runner.BLAS_ENV, "hipblaslt")
    assert worker.apply_blas() == "hipblaslt" and seen[-1] == "cublaslt"


def test_doctor_shows_the_self_test_per_gpu_without_failing():
    def fake(cmd):
        if cmd[-1] == "count":
            return 0, "PROBE" + json.dumps({"n": 2})
        gpu = int(next(c for c in cmd if c.startswith("HIP_VISIBLE_DEVICES=")).split("=")[1])
        r = {
            "blas": "rocblas",
            "name": "x",
            "batched_wrong": 0,
            "rows_wrong": 75712 if gpu else 0,
            "repeat_wrong": "HIP error: the operation cannot be performed" if gpu else 0,
        }
        return 0, "PROBE" + json.dumps(r)

    checks = doctor.check_blas(fake, "rocblas")
    assert len(checks) == 6 and not any(c.affects_exit for c in checks)
    text = doctor.format_checks(checks)
    assert "✓ GPU0 batched past 65,536 (rocblas)" in text
    assert "⚠ GPU1 2-D past 524,288 rows (rocblas): 75,712 wrong rows" in text  # warns only
    assert "✓ GPU0 repeat_interleave (tensor repeats): correct" in text
    assert "⚠ GPU1 repeat_interleave (tensor repeats): fails: HIP error" in text
