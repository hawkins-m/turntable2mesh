"""Run a GPU task in a child process pinned with HIP_VISIBLE_DEVICES (DESIGN.md §5).

The parent never imports torch. A task is a function registered in `gpu.worker.TASKS`; it
gets a JSON dict of arguments and returns a JSON-serialisable dict. The child writes its
result to a file, so stdout/stderr stay free for logs, which are streamed to this process's
log as they arrive.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from turntable2mesh import PACKAGE_SRC

log = logging.getLogger(__name__)


class GpuTaskError(RuntimeError):
    pass


BLAS_ENV = "TURNTABLE2MESH_BLAS"
EXPECT_BDF_ENV = "TURNTABLE2MESH_GPU_BDF"  # the PCI address amd-smi gives the chosen index

# MIOpen solvers switched off in every GPU worker (an existing setting is kept).
# ConvWinoFuryRxS<2-3> (an fp16 3x3 convolution for RDNA cards) returns wrong output once
# input channels x 9 passes 32,767 (MIOpen 3.5.1, ROCm 7.2.x, R9700: 3640 channels right,
# 3700 wrong). MIOpen's find step times it against the other solvers on a new kernel cache
# and keeps the fastest, so on some first runs BiRefNet's 5760-channel layer took it and
# every float16 backdrop mask came out empty (2026-12-14).
MIOPEN_OFF = {"MIOPEN_DEBUG_AMD_WINOGRAD_FURY_RXS_F2X3": "0"}


def blas_setting(config: dict | None = None) -> str:
    """[gpu] blas: "rocblas" or "hipblaslt" (torch's own default on gfx1201). See
    gpu/worker.py apply_blas for why."""
    if config is None:
        from turntable2mesh.core.config import load_config

        config = load_config()
    v = str(config.get("gpu", {}).get("blas", DEFAULT_BLAS)).lower()
    if v not in ("rocblas", "hipblaslt"):
        raise ValueError(f'[gpu] blas must be "rocblas" or "hipblaslt", not {v!r}')
    return v


# rocBLAS: measured with the same masks as hipBLASLt and no slowdown, and it gets batched
# products past batch index 65,535 right (gpu.worker.apply_blas)
DEFAULT_BLAS = "rocblas"


def gpu_env(gpu: int, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["HIP_VISIBLE_DEVICES"] = str(gpu)  # PyTorch on ROCm then sees it as cuda:0
    env.setdefault(BLAS_ENV, blas_setting())
    for k, v in MIOPEN_OFF.items():
        env.setdefault(k, v)
    # the worker must import the same copy of this package as its parent (a shared venv's
    # editable install may point at another checkout)
    src = str(PACKAGE_SRC)
    env["PYTHONPATH"] = os.pathsep.join(
        [src, *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != src]]
    )
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    return env


def run_gpu_task(task: str, args: dict[str, Any], gpu: int, timeout: float | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="turntable2mesh-gpu-") as td:
        a, r = Path(td) / "args.json", Path(td) / "result.json"
        a.write_text(json.dumps(args))
        cmd = [sys.executable, "-m", "turntable2mesh.gpu.worker", task, str(a), str(r)]
        from turntable2mesh.gpu.devices import bdf_of, gpu_label

        log.info("%s: task %s", gpu_label(gpu), task)
        env = gpu_env(gpu)
        bdf = bdf_of(gpu)
        if bdf:
            env[EXPECT_BDF_ENV] = bdf  # the worker checks HIP's device is this card
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            tail = (tail + [line])[-40:]
            log.debug("[gpu%d %s] %s", gpu, task, line)
        code = proc.wait(timeout=timeout)
        if code != 0 or not r.exists():
            raise GpuTaskError(
                f"GPU task '{task}' failed (exit {code}) on GPU {gpu}:\n" + "\n".join(tail[-15:])
            )
        return json.loads(r.read_text())


class PreviewServer:
    """A long-lived GPU worker (`worker serve`) for interactive previews (the picker).
    Use as a context manager; `request(dict) -> dict`."""

    def __init__(self, weights: str, gpu: int, timeout: float = 600) -> None:
        self.weights, self.gpu, self.timeout = weights, gpu, timeout
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> PreviewServer:
        cmd = [sys.executable, "-m", "turntable2mesh.gpu.worker", "serve", self.weights]
        self.proc = subprocess.Popen(
            cmd,
            env=gpu_env(self.gpu),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        first = self._read()
        if not first.get("ready"):
            raise GpuTaskError(f"preview server didn't start: {first}")
        log.info("preview server ready on GPU %d", self.gpu)
        return self

    def _read(self) -> dict:
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise GpuTaskError("preview server exited")
            try:
                msg = json.loads(line)
            except ValueError:  # stray library output on stdout
                continue
            if isinstance(msg, dict):
                return msg

    def request(self, req: dict) -> dict:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def __exit__(self, *exc) -> None:
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
