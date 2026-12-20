"""GPU discovery via `amd-smi metric -m --json` and the `--gpu N` choice (DESIGN.md §5)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass

log = logging.getLogger(__name__)


class GpuError(RuntimeError):
    pass


@dataclass
class Gpu:
    index: int
    total_mb: int
    used_mb: int
    free_mb: int


def parse_amd_smi(text: str) -> list[Gpu]:
    """Per-device memory from `amd-smi metric -m --json` (handles both the {"gpu_data": [...]}
    and the bare-list layouts; leading log lines are skipped)."""
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise GpuError("amd-smi printed no JSON")
    data = json.loads(text[start:])
    rows = data["gpu_data"] if isinstance(data, dict) else data
    gpus = []
    for r in rows:
        m = r["mem_usage"]
        gpus.append(
            Gpu(
                index=int(r["gpu"]),
                total_mb=int(m["total_vram"]["value"]),
                used_mb=int(m["used_vram"]["value"]),
                free_mb=int(m["free_vram"]["value"]),
            )
        )
    return gpus


def _amd_smi() -> str:
    try:
        r = subprocess.run(
            ["amd-smi", "metric", "-m", "--json"], capture_output=True, text=True, timeout=60
        )
    except FileNotFoundError as e:
        raise GpuError("amd-smi not found (is ROCm installed?)") from e
    if r.returncode != 0:
        raise GpuError(f"amd-smi failed: {r.stderr.strip()[-300:]}")
    return r.stdout


def list_gpus(query: Callable[[], str] = _amd_smi) -> list[Gpu]:
    return parse_amd_smi(query())


DEFAULT_GPU = 0  # project rule: GPU 0 does everything unless GPU 1 is chosen on purpose


def default_gpu(
    config_default: object = None, env: Mapping[str, str] | None = None
) -> tuple[int, str]:
    """The GPU to use when none was passed, and why: HIP_VISIBLE_DEVICES set to one index in the
    caller's environment, then `[gpu] default` in config.toml, then GPU 0. Free VRAM never
    decides (it once sent jobs to GPU 1 because GPU 0 held more models)."""
    env = os.environ if env is None else env
    hip = (env.get("HIP_VISIBLE_DEVICES") or "").strip()
    if hip.isdigit():
        return int(hip), f"HIP_VISIBLE_DEVICES={hip} in the environment"
    if config_default is not None and str(config_default).strip().isdigit():
        return int(str(config_default).strip()), f"[gpu] default = {config_default} in config.toml"
    return DEFAULT_GPU, "default"


def pick_gpu(
    choice: str | int | None,
    min_free_gb: float = 8.0,
    query: Callable[[], str] = _amd_smi,
    config_default: object = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """`resolve_gpu` without the reason."""
    return resolve_gpu(choice, min_free_gb, query, config_default, env)[0]


def resolve_gpu(
    choice: str | int | None,
    min_free_gb: float = 8.0,
    query: Callable[[], str] = _amd_smi,
    config_default: object = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str]:
    """Resolve `--gpu`: an index is used as given; None or 'auto' (the old free-VRAM pick, now an
    alias) means `default_gpu`. The GPU must exist; low free VRAM only warns. Logs which GPU
    and why."""
    if choice is None or str(choice).strip().lower() in ("", "auto", "default"):
        idx, why = default_gpu(config_default, env)
    else:
        idx, why = int(choice), "chosen (--gpu)"
    gpus = list_gpus(query)
    if not gpus:
        raise GpuError("amd-smi lists no GPUs")
    by_index = {g.index: g for g in gpus}
    if idx not in by_index:
        raise GpuError(f"GPU {idx} not found (have {sorted(by_index)}; {why})")
    g = by_index[idx]
    if g.free_mb < min_free_gb * 1024:
        log.warning(
            "GPU %d has only %.1f GB free (another process, e.g. ComfyUI, holds %.1f GB)",
            idx,
            g.free_mb / 1024,
            g.used_mb / 1024,
        )
    log.info("%s: %s (%.1f GB free)", gpu_label(idx), why, g.free_mb / 1024)
    return idx, why


_BDF_CACHE: dict[int, str] | None = None


def bdf_of(gpu: int, query: Callable[[], str] | None = None) -> str | None:
    """The PCI address (e.g. 0000:03:00.0) of the tool's GPU `gpu` (amd-smi's index), or None
    when amd-smi can't say. Cached per process unless `query` is given."""
    global _BDF_CACHE
    if query is not None:
        return parse_bdf(query()).get(gpu)
    if _BDF_CACHE is None:
        try:
            r = subprocess.run(["amd-smi", "list"], capture_output=True, text=True, timeout=60)
            _BDF_CACHE = parse_bdf(r.stdout) if r.returncode == 0 else {}
        except (OSError, subprocess.SubprocessError):
            _BDF_CACHE = {}
    return _BDF_CACHE.get(gpu)


def gpu_label(gpu: int, query: Callable[[], str] | None = None) -> str:
    """'GPU 0 (0000:03:00.0)': the tool's number and the physical card."""
    bdf = bdf_of(gpu, query)
    return f"GPU {gpu} ({bdf or 'PCI address unknown'})"


def parse_bdf(text: str) -> dict[int, str]:
    """GPU index -> PCI address (BDF, e.g. 0000:03:00.0) from `amd-smi list`."""
    out: dict[int, str] = {}
    cur = None
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("GPU:"):
            cur = int(s.split(":", 1)[1])
        elif s.startswith("BDF:") and cur is not None:
            out[cur] = s.split(":", 1)[1].strip()
    return out


def vulkan_env(gpu: int, query: Callable[[], str] | None = None) -> dict[str, str]:
    """Env that shows Vulkan apps (Brush) only this GPU: both cards share a vendor:device id,
    so pick by PCI address: DRI_PRIME=pci-0000_03_00_0 plus
    MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1."""
    import subprocess

    text = (
        query()
        if query
        else subprocess.run(["amd-smi", "list"], capture_output=True, text=True, check=True).stdout
    )
    bdf = parse_bdf(text).get(gpu)
    if bdf is None:
        raise GpuError(f"no GPU {gpu} in `amd-smi list`")
    tag = "pci-" + bdf.replace(":", "_").replace(".", "_")
    return {"DRI_PRIME": tag, "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE": "1"}
