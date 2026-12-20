"""GPU device pick and the subprocess runner (no GPU needed)."""

from __future__ import annotations

import json
import sys

import pytest

from turntable2mesh.gpu.devices import GpuError, parse_amd_smi, pick_gpu, resolve_gpu
from turntable2mesh.gpu.runner import GpuTaskError, gpu_env, run_gpu_task


def amd_smi(free=(31045, 2000)):
    return "WARNING: some log line\n" + json.dumps(
        {
            "gpu_data": [
                {
                    "gpu": i,
                    "mem_usage": {
                        "total_vram": {"value": 32624, "unit": "MB"},
                        "used_vram": {"value": 32624 - f, "unit": "MB"},
                        "free_vram": {"value": f, "unit": "MB"},
                    },
                }
                for i, f in enumerate(free)
            ]
        }
    )


def test_parse():
    g = parse_amd_smi(amd_smi())
    assert [x.index for x in g] == [0, 1]
    assert g[1].free_mb == 2000 and g[1].used_mb == 30624
    bare = json.dumps(json.loads(amd_smi()[amd_smi().index("{") :])["gpu_data"])
    assert len(parse_amd_smi(bare)) == 2


def test_pick_default_is_gpu0_not_most_free(caplog):
    caplog.set_level("INFO")
    q = lambda: amd_smi((2000, 31000))  # noqa: E731  GPU 1 has far more free VRAM
    for choice in (None, "auto", ""):
        assert pick_gpu(choice, query=q, env={}) == 0
    assert "GPU 0 (" in caplog.text and "): default" in caplog.text
    assert "only 2.0 GB free" in caplog.text  # low VRAM warns, never switches cards
    assert pick_gpu(1, query=lambda: amd_smi(), env={}) == 1  # explicit: allowed, with a warning
    with pytest.raises(GpuError, match="not found"):
        pick_gpu(3, query=lambda: amd_smi(), env={})


def test_pick_default_sources():
    q = lambda: amd_smi()  # noqa: E731
    assert resolve_gpu(None, query=q, env={}) == (0, "default")
    assert resolve_gpu(None, query=q, config_default=1, env={})[0] == 1
    assert resolve_gpu(None, query=q, config_default="auto", env={}) == (0, "default")
    idx, why = resolve_gpu(None, query=q, config_default=1, env={"HIP_VISIBLE_DEVICES": "0"})
    assert idx == 0 and "HIP_VISIBLE_DEVICES" in why  # the shell's pin beats config
    assert resolve_gpu(None, query=q, env={"HIP_VISIBLE_DEVICES": "0,1"}) == (0, "default")
    assert resolve_gpu("1", query=q, env={"HIP_VISIBLE_DEVICES": "0"}) == (1, "chosen (--gpu)")


def test_env_pins_one_device():
    env = gpu_env(1, {"CUDA_VISIBLE_DEVICES": "0,1", "PATH": "/bin"})
    assert env["HIP_VISIBLE_DEVICES"] == "1" and "CUDA_VISIBLE_DEVICES" not in env


def test_task_runs_in_child_with_device_set():
    before = "torch" in sys.modules  # other tests may have imported it already
    res = run_gpu_task("env", {"echo": "hi"}, gpu=1)
    assert res == {"HIP_VISIBLE_DEVICES": "1", "echo": "hi", "torch_imported": False}
    assert ("torch" in sys.modules) == before  # running a GPU task doesn't import torch here


def test_task_failure_surfaces_log():
    with pytest.raises(GpuTaskError, match="about to fail") as e:
        run_gpu_task("fail", {"message": "boom"}, gpu=0)
    assert "boom" in str(e.value)


AMD_SMI_LIST = """GPU: 0
    BDF: 0000:03:00.0
    UUID: x
GPU: 1
    BDF: 0000:0a:00.0
"""


def test_gpu_label_names_the_physical_card():
    from turntable2mesh.gpu.devices import gpu_label

    assert gpu_label(1, query=lambda: AMD_SMI_LIST) == "GPU 1 (0000:0a:00.0)"
    assert gpu_label(2, query=lambda: AMD_SMI_LIST) == "GPU 2 (PCI address unknown)"


def test_worker_formats_the_device_pci_address_like_amd_smi():
    from types import SimpleNamespace

    from turntable2mesh.gpu.worker import device_bdf

    props = SimpleNamespace(pci_domain_id=0, pci_bus_id=0x0A, pci_device_id=0)
    assert device_bdf(props) == "0000:0a:00.0"
    assert device_bdf(object()) is None
