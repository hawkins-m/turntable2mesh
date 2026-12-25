"""`turntable2mesh doctor`: check the external tools and ML stack this machine needs.

Every external call goes through one runner (`run`), so tests can mock it. Torch and SAM 2
are checked in a subprocess: GPU libraries never initialise in the calling process (project
rule: GPU work runs in a subprocess), and a broken install can't crash the CLI.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

from turntable2mesh.core import config as C
from turntable2mesh.core.config import binary, load_config
from turntable2mesh.core.durations import fmt_duration
from turntable2mesh.gpu.runner import blas_setting

MIN_COLMAP = (4, 0)
SAM2_REPO = {"sam2.1_hiera_large": ("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt")}

# (returncode, stdout+stderr). returncode None = binary not found.
Runner = Callable[[list[str]], tuple[int | None, str]]


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    hint: str = ""
    affects_exit: bool = True  # False: shown as a warning (⚠), doesn't fail `doctor`
    absent: bool = False  # an optional tool that isn't there (–): not a pass, not a warning


def run(cmd: list[str], timeout: float = 120) -> tuple[int | None, str]:
    """Run a command and return (returncode, combined output). COLMAP prints help and
    version to stderr, so both streams are captured together."""
    try:
        r = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout
        )
    except FileNotFoundError:
        return None, ""
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {fmt_duration(timeout)}"
    return r.returncode, r.stdout


def check_colmap(colmap: str, runner: Runner) -> list[Check]:
    hint = "build it with tools/colmap_install.sh (see docs/INSTALL.md)"
    code, out = runner([colmap, "help"])
    if code is None:
        return [
            Check(
                "COLMAP",
                False,
                f"'{colmap}' not found",
                hint + "; or set [binaries] colmap in ~/.config/turntable2mesh/config.toml",
            )
        ]
    m = re.search(r"COLMAP (\d+)\.(\d+)(?:\.(\d+))?", out)
    if not m:
        return [Check("COLMAP", False, "couldn't read a version from `colmap help`", hint)]
    ver = tuple(int(x) for x in m.groups() if x is not None)
    cuda = "with CUDA" if "with CUDA" in out else "without CUDA"
    checks = [
        Check(
            "COLMAP version",
            ver[:2] >= MIN_COLMAP,
            f"{'.'.join(map(str, ver))} ({cuda})",
            f"need COLMAP >= {MIN_COLMAP[0]}.{MIN_COLMAP[1]}; " + hint,
        )
    ]
    _, fe = runner([colmap, "feature_extractor", "-h"])
    checks.append(
        Check(
            "COLMAP ALIKED (ONNX)",
            "AlikedExtraction" in fe,
            "AlikedExtraction.* listed"
            if "AlikedExtraction" in fe
            else "AlikedExtraction.* not in feature_extractor -h",
            "rebuild with -DONNX_ENABLED=ON: tools/colmap_install.sh",
        )
    )
    return checks


def check_exiftool(exiftool: str, runner: Runner) -> list[Check]:
    code, out = runner([exiftool, "-ver"])
    if code is None or code != 0:
        return [Check("ExifTool", False, "not found", "sudo apt install libimage-exiftool-perl")]
    return [Check("ExifTool", True, out.strip().splitlines()[0] if out.strip() else "found")]


def check_gpus(runner: Runner) -> list[Check]:
    code, out = runner(["amd-smi", "metric", "-m", "--json"])
    if code is None:
        return [
            Check(
                "AMD GPUs",
                False,
                "amd-smi not found",
                "install ROCm (docs/INSTALL.md); NVIDIA and CPU-only are untested",
            )
        ]
    try:
        data = json.loads(out[out.index("{") :])
        gpus = data["gpu_data"] if isinstance(data, dict) else data
        free = [g["mem_usage"]["free_vram"]["value"] / 1024 for g in gpus]
        total = [g["mem_usage"]["total_vram"]["value"] / 1024 for g in gpus]
    except (ValueError, KeyError, TypeError):
        return [
            Check(
                "AMD GPUs",
                False,
                "couldn't parse `amd-smi metric -m --json`",
                "check that `amd-smi metric -m` works for your user",
            )
        ]
    if not gpus:
        return [Check("AMD GPUs", False, "amd-smi lists no GPUs", "check the amdgpu driver")]
    detail = f"{len(gpus)} GPU(s); free VRAM " + ", ".join(
        f"GPU{i} {f:.1f}/{t:.1f} GB" for i, (f, t) in enumerate(zip(free, total, strict=True))
    )
    return [Check("AMD GPUs", True, detail)]


_TORCH_PROBE = r"""
import json, sys
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    out["available"] = torch.cuda.is_available()
    out["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except Exception as e:
    out["torch_error"] = repr(e)
try:
    import sam2  # noqa: F401
    out["sam2"] = True
except Exception as e:
    out["sam2_error"] = repr(e)
try:
    from huggingface_hub import try_to_load_from_cache
    p = try_to_load_from_cache(sys.argv[1], sys.argv[2])
    out["weights"] = isinstance(p, str)
except Exception as e:
    out["weights_error"] = repr(e)
print("PROBE" + json.dumps(out))
"""


def check_ml(sam2_model: str, runner: Runner, python: str = sys.executable) -> list[Check]:
    repo, fname = SAM2_REPO.get(sam2_model, SAM2_REPO["sam2.1_hiera_large"])
    _, out = runner([python, "-c", _TORCH_PROBE, repo, fname])
    m = re.search(r"PROBE(\{.*\})", out)
    if not m:
        return [
            Check(
                "PyTorch",
                False,
                "probe failed: " + out.strip()[-200:],
                "run `uv sync` (ROCm PyTorch is in the default ml group; docs/INSTALL.md)",
            )
        ]
    p = json.loads(m.group(1))
    checks = []
    if "torch" not in p:
        checks.append(
            Check(
                "PyTorch",
                False,
                p.get("torch_error", "not importable"),
                "run `uv sync` (ROCm PyTorch is in the default ml group; docs/INSTALL.md)",
            )
        )
    else:
        backend = f"ROCm/HIP {p['hip']}" if p.get("hip") else "no HIP (CPU or CUDA build)"
        checks.append(
            Check(
                "PyTorch",
                bool(p.get("hip")),
                f"{p['torch']}, {backend}",
                "this build has no ROCm support; install the ROCm wheels "
                "(docs/INSTALL.md). NVIDIA/CPU are untested",
            )
        )
        devs = p.get("devices") or []
        checks.append(
            Check(
                "GPU visible to torch",
                bool(p.get("available") and devs),
                ", ".join(devs) if devs else "no device visible",
                "check HIP_VISIBLE_DEVICES, your user's render/video groups, "
                "and that the ROCm version matches the wheels",
            )
        )
    checks.append(
        Check(
            "SAM 2",
            bool(p.get("sam2")),
            "importable" if p.get("sam2") else p.get("sam2_error", "not importable"),
            "run `uv sync` (SAM 2 is in the default ml group; docs/INSTALL.md)",
        )
    )
    return checks


def check_weights(cfg: dict) -> list[Check]:
    """Pinned model weights present and matching their SHA-256 (no network)."""
    from turntable2mesh.ml import registry

    checks = []
    for name, mf in registry.MODELS.items():
        path = registry.weights_path(cfg, name)
        try:
            registry.verify(path, mf)
            checks.append(Check(f"weights {name}", True, f"{path.name} ({mf.source})"))
        except registry.WeightsError as e:
            checks.append(Check(f"weights {name}", False, str(e), "turntable2mesh models fetch"))
    return checks


def check_paths(cfg: dict) -> list[Check]:
    """Which config file and model cache are in use."""
    from turntable2mesh.ml import registry

    cp = C.config_path()
    return [
        Check("config", True, str(cp) if cp.exists() else f"none at {cp}: defaults in use"),
        Check("model cache", True, str(registry.model_cache(cfg))),
    ]


_BLAS_PROBE = r"""
import json, sys
import torch
if sys.argv[1] == "count":
    print("PROBE" + json.dumps({"n": torch.cuda.device_count()}))
    sys.exit()
from turntable2mesh.gpu.worker import apply_blas
blas = apply_blas()
torch.manual_seed(0)
a, b = torch.randn(70000, 3, 3), torch.randn(70000, 3, 3)
ref = (a[:, :, :, None] * b[:, None, :, :]).sum(2)
bat = int(((torch.bmm(a.cuda(), b.cuda()).cpu() - ref).abs().amax((1, 2)) > 1e-4).sum())
x, R = torch.randn(600000, 3), torch.randn(3, 3)
ref2 = (x.double() @ R.double()).float()
rows = int((((x.cuda() @ R.cuda()).cpu() - ref2).abs().amax(1) > 1e-4).sum())
c = torch.full((10,), 2)
try:
    got = torch.repeat_interleave(torch.arange(10, device="cuda"), c.cuda()).cpu()
    rep = int((got != torch.repeat_interleave(torch.arange(10), c)).sum())
except RuntimeError as e:
    rep = str(e).splitlines()[0][:120]
print("PROBE" + json.dumps({"blas": blas, "name": torch.cuda.get_device_name(0),
                            "batched_wrong": bat, "rows_wrong": rows, "repeat_wrong": rep}))
"""


def check_blas(runner: Runner, blas: str, python: str = sys.executable) -> list[Check]:
    """The two ROCm GEMM bugs (DESIGN.md §5), on each visible GPU under the
    active [gpu] blas setting: batched products past batch index 65,535 and 2-D products past
    524,288 rows; plus `torch.repeat_interleave` with tensor repeats, which fails on one card here
    (a card-specific fault, possibly its PCIe slot). Shown, not failing: our own GPU code
    avoids the GEMM bugs and the models stay below them; the renderer's tile binning (the one
    repeat_interleave user) runs on CPU in the pipeline."""
    _, out = runner(["env", "-u", "HIP_VISIBLE_DEVICES", python, "-c", _BLAS_PROBE, "count"])
    m = re.search(r"PROBE(\{.*\})", out)
    n = json.loads(m.group(1)).get("n") if m else None
    if not isinstance(n, int):
        return []  # no torch / no GPU: the PyTorch check reports it
    checks = []
    for i in range(n):
        _, out = runner(["env", f"HIP_VISIBLE_DEVICES={i}", f"TURNTABLE2MESH_BLAS={blas}", python,
                         "-c", _BLAS_PROBE, "gpu"])  # fmt: skip
        m = re.search(r"PROBE(\{.*\})", out)
        if not m:
            checks.append(Check(f"GPU{i} GEMM self-test", False, "probe failed", "",
                                affects_exit=False))  # fmt: skip
            continue
        r = json.loads(m.group(1))
        if "batched_wrong" not in r:
            continue
        for key, label in (("batched_wrong", "batched past 65,536"),
                           ("rows_wrong", "2-D past 524,288 rows")):  # fmt: skip
            bad = r[key]
            text = (
                "correct"
                if bad == 0
                else (
                    f"{bad:,} wrong rows (known ROCm bug; turntable2mesh's own GPU code avoids it)"
                )
            )
            checks.append(
                Check(f"GPU{i} {label} ({r['blas']})", bad == 0, text, affects_exit=False)
            )
        if "repeat_wrong" in r:
            rep = r["repeat_wrong"]
            if rep == 0:
                text = "correct"
            elif isinstance(rep, int):
                text = f"{rep} wrong elements"
            else:
                text = f"fails: {rep} (keep the GPU splat renderer off this GPU)"
            checks.append(Check(f"GPU{i} repeat_interleave (tensor repeats)", rep == 0, text,
                                affects_exit=False))  # fmt: skip
    return checks


PYCOLMAP_PIN = "4.1.1"  # pyproject.toml; the COLMAP version the CLI runs


def check_pycolmap() -> list[Check]:
    """pycolmap: the held bundle adjustment when photos are added (`turntable2mesh add`)."""
    try:
        import pycolmap
    except ImportError:
        return [Check("pycolmap", False, "not installed (needed to add photos to a solved project)",
                      "uv sync", affects_exit=False)]  # fmt: skip
    ok = pycolmap.__version__ == PYCOLMAP_PIN
    return [Check("pycolmap", ok, f"{pycolmap.__version__} ({pycolmap.COLMAP_version})",
                  f"uv sync (pinned to {PYCOLMAP_PIN})", affects_exit=False)]  # fmt: skip


def check_openmvs() -> list[Check]:
    """OpenMVS is optional (meshes only): not finding it is reported, not a failure."""
    from turntable2mesh.stages import mesh

    found, text = mesh.doctor_check()
    if not found:
        return [Check("OpenMVS", False, text, "build it: docs/INSTALL.md 3b", affects_exit=False,
                      absent=True)]  # fmt: skip
    return [Check("OpenMVS", True, text)]


def check_finish() -> list[Check]:
    """The `finish` extra is optional (finished asset only): missing is reported, not a failure."""
    from turntable2mesh import finish

    missing = finish.missing_libs()
    if missing:
        return [Check("Finish extra", False,
                      f"{', '.join(missing)} not installed (needed for the finished asset only)",
                      "uv sync --extra finish (docs/INSTALL.md 3d)", affects_exit=False,
                      absent=True)]  # fmt: skip
    return [Check("Finish extra", True, ", ".join(finish.LIBS))]


def check_brush(cfg: dict) -> list[Check]:
    """Which Brush the config names (splats only: never fails `doctor`), and a warning when it
    is the stock release while a patched build with a provenance record is on this machine."""
    from turntable2mesh.stages import splat

    path = cfg.get("binaries", {}).get("brush") or C.install_default("brush")
    if not path:
        return [Check("Brush", False, "not set (needed for splats only)", affects_exit=False,
                      absent=True)]  # fmt: skip
    path = binary({"binaries": {"brush": path}}, "brush")
    try:
        build = splat.brush_build(path)
    except OSError:
        return [Check("Brush", False, f"not found: {path}", "set [binaries] brush in the config",
                      affects_exit=False)]  # fmt: skip
    detail = f"{build['brush_build']} (sha256 {(build['brush_sha256'] or '')[:16]})"
    warn = splat.stock_brush_warning(build)
    if warn:
        return [Check("Brush", False, f"{detail}; {warn}", "point the config at the patched build",
                      affects_exit=False)]  # fmt: skip
    return [Check("Brush", True, detail)]


def run_all(runner: Runner = run, cfg: dict | None = None) -> list[Check]:
    cfg = cfg if cfg is not None else load_config()
    sam2_model = cfg.get("masking", {}).get("sam2_model", "sam2.1_hiera_large")
    return (
        check_paths(cfg)
        + check_colmap(binary(cfg, "colmap"), runner)
        + check_exiftool(binary(cfg, "exiftool"), runner)
        + check_gpus(runner)
        + check_ml(sam2_model, runner)
        + check_weights(cfg)
        + check_openmvs()
        + check_finish()
        + check_brush(cfg)
        + check_pycolmap()
        + check_blas(runner, blas_setting(cfg))
    )


def mark(c: Check) -> str:
    """✓ passed, ✗ a failure (fails `doctor`), ⚠ a warning (shown, doesn't fail it), – an
    optional tool that isn't there. Nothing found missing ever gets ✓."""
    if c.ok:
        return "✓"
    return "–" if c.absent else ("✗" if c.affects_exit else "⚠")


def format_checks(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f"{mark(c)} {c.name}: {c.detail}")
        if not c.ok and c.hint:
            lines.append(f"    {'fix' if c.affects_exit else 'note'}: {c.hint}")
    fails = sum(1 for c in checks if mark(c) == "✗")
    warns = sum(1 for c in checks if mark(c) == "⚠")
    absent = sum(1 for c in checks if mark(c) == "–")
    lines.append(
        f"{fails} failure{'s' * (fails != 1)}, {warns} warning{'s' * (warns != 1)}"
        + (f", {absent} optional not installed" if absent else "")
        + ("" if not warns else " (warnings don't stop anything; see docs/INSTALL.md 7)")
    )
    return "\n".join(lines)
