"""Child-process entry point: `python -m turntable2mesh.gpu.worker TASK ARGS RESULT`.

Tasks are looked up in TASKS by name; heavy imports (torch, SAM 2) happen inside the task
functions, i.e. only in this child process.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger("turntable2mesh.gpu.worker")


def task_env(args: dict[str, Any]) -> dict[str, Any]:
    """Diagnostic: what the child sees (used by tests and `doctor`)."""
    return {
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
        "echo": args.get("echo"),
        "torch_imported": "torch" in sys.modules,
    }


def task_fail(args: dict[str, Any]) -> dict[str, Any]:
    print("about to fail", flush=True)
    raise RuntimeError(args.get("message", "requested failure"))


def task_birefnet(args: dict[str, Any]) -> dict[str, Any]:
    """Backdrop masks. args: weights (hash-verified by the caller), items [[src, dst], ...],
    dtype ('float32' | 'bfloat16' | 'float16'), size. Writes 8-bit alpha PNGs (temp name, then
    rename). Returns timings and peak VRAM."""
    import time

    import numpy as np
    import torch
    from PIL import Image

    from turntable2mesh.ml import birefnet

    t0 = time.time()
    model = birefnet.load(Path(args["weights"]))
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    times = []
    for k, (src, dst) in enumerate(args["items"]):
        t = time.time()
        rgb = np.asarray(Image.open(src).convert("RGB"))
        alpha = birefnet.predict(model, rgb, args.get("size", 1024), args.get("dtype", "float32"))
        out = Path(dst)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.stem}.tmp.png")
        Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)).save(tmp)
        tmp.replace(out)
        times.append(time.time() - t)
        if (k + 1) % 25 == 0:
            log.info(
                "birefnet %d / %d (%.2f s/frame)",
                k + 1,
                len(args["items"]),
                float(np.median(times)),
            )
    return {
        "frames": len(times),
        "load_s": round(load_s, 2),
        "s_per_frame_median": round(float(np.median(times)), 3) if times else None,
        "s_total": round(float(sum(times)), 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "device": torch.cuda.get_device_name(0),
    }


def _png(path: str, prob) -> None:
    import numpy as np
    from PIL import Image

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.png")
    Image.fromarray((np.clip(prob, 0, 1) * 255 + 0.5).astype(np.uint8)).save(tmp)
    tmp.replace(out)


def _load_rgb_fg(image: str, fg: str | None):
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(image).convert("RGB"))
    fgm = np.asarray(Image.open(fg), np.float32) / 255 if fg else None
    return rgb, fgm


def task_sam2_frames(args: dict[str, Any]) -> dict[str, Any]:
    """Image-mode object masks for single frames (anchor previews, single-frame rings).
    args: weights, items [{image, fg, prompt {pos, neg, lasso, cut} in px, out}]."""
    import time

    import torch

    from turntable2mesh.ml import sam2

    t0 = time.time()
    pred = sam2.load_image(Path(args["weights"]))
    torch.cuda.reset_peak_memory_stats()
    for it in args["items"]:
        rgb, fg = _load_rgb_fg(it["image"], it.get("fg"))
        _png(it["out"], sam2.image_mask(pred, rgb, it["prompt"], fg))
    return {
        "frames": len(args["items"]),
        "s_total": round(time.time() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def task_sam2_rings(args: dict[str, Any]) -> dict[str, Any]:
    """Video propagation for several rings with the models loaded once.
    args: weights, rings [{ring, frames_dir, images [..], fgs [..], outs [..],
    anchors [{frame, pos, neg, lasso, cut} px], corrections [...], window (frames or None)}].
    Each ring's report has outside_window_px: {frame: px the corrections would have changed}."""
    import time

    import torch

    from turntable2mesh.ml import sam2

    t0 = time.time()
    video = sam2.load_video(Path(args["weights"]))
    image = sam2.load_image(Path(args["weights"]))
    load_s = time.time() - t0
    report = {}
    for r in args["rings"]:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        pairs = [_load_rgb_fg(i, f) for i, f in zip(r["images"], r["fgs"], strict=True)]
        rgbs, fgs = [p[0] for p in pairs], [p[1] for p in pairs]
        changes: dict[int, int] = {}
        probs = sam2.propagate(
            video,
            image,
            Path(r["frames_dir"]),
            rgbs,
            fgs,
            r["anchors"],
            r.get("corrections") or [],
            window=r.get("window"),
            changes=changes,
        )
        for prob, out in zip(probs, r["outs"], strict=True):
            _png(out, prob)
        dt = time.time() - t
        report[r["ring"]] = {
            "frames": len(probs),
            "s": round(dt, 1),
            "s_per_frame": round(dt / max(len(probs), 1), 3),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "outside_window_px": {str(k): v for k, v in sorted(changes.items())},
        }
        log.info(
            "sam2 %s: %d frames, %.2f s/frame",
            r["ring"],
            len(probs),
            report[r["ring"]]["s_per_frame"],
        )
    return {"load_s": round(load_s, 1), "rings": report, "device": torch.cuda.get_device_name(0)}


def serve(weights: str) -> int:
    """Persistent preview server for the picker: one JSON request per stdin line,
    {"image", "fg", "prompt", "out"} -> writes the mask, answers {"ok": true, "s": ...}.
    The model stays loaded; stdout carries only the answers."""
    import time

    from turntable2mesh.ml import sam2

    pred = sam2.load_image(Path(weights))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            t = time.time()
            rgb, fg = _load_rgb_fg(req["image"], req.get("fg"))
            _png(req["out"], sam2.image_mask(pred, rgb, req["prompt"], fg))
            print(json.dumps({"ok": True, "s": round(time.time() - t, 3)}), flush=True)
        except Exception as e:  # report and keep serving
            print(json.dumps({"ok": False, "error": repr(e)}), flush=True)
    return 0


TASKS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "env": task_env,
    "fail": task_fail,
    "birefnet": task_birefnet,
    "sam2_frames": task_sam2_frames,
    "sam2_rings": task_sam2_rings,
}


def apply_blas() -> str:
    """Pick torch's BLAS backend for this worker from TURNTABLE2MESH_BLAS ([gpu] blas). On
    torch 2.9.1 + ROCm 7.2.1 (gfx1201) the default hipBLASLt returns wrong batched products past
    batch index 65,535; rocBLAS gets those right. (Both get 2-D products wrong past 524,288 rows;
    our models stay far below.) torch's TORCH_BLAS_PREFER_HIPBLASLT
    variable has no effect on this build, so it is set in-process."""
    import torch

    want = os.environ.get("TURNTABLE2MESH_BLAS", "rocblas")
    if want == "rocblas":
        torch.backends.cuda.preferred_blas_library("cublas")  # rocBLAS on ROCm
    else:
        torch.backends.cuda.preferred_blas_library("cublaslt")  # hipBLASLt on ROCm
    log.info("BLAS: %s", want)
    return want


TORCH_TASKS = ("birefnet", "sam2_frames", "sam2_rings", "serve")  # tasks that run torch on the GPU


def device_bdf(props) -> str | None:
    """PCI address of a torch device's properties, as amd-smi writes it (0000:03:00.0)."""
    try:
        return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    except AttributeError:
        return None


def log_device() -> str | None:
    """Log the physical card HIP gave this worker (cuda:0 under HIP_VISIBLE_DEVICES), and warn
    when it isn't the card the parent chose (HIP's order differing from amd-smi's)."""
    import torch

    if not torch.cuda.is_available():
        log.warning("device: no GPU visible (HIP_VISIBLE_DEVICES=%s)",
                    os.environ.get("HIP_VISIBLE_DEVICES"))  # fmt: skip
        return None
    props = torch.cuda.get_device_properties(0)
    bdf = device_bdf(props)
    want = os.environ.get("TURNTABLE2MESH_GPU_BDF")
    log.info("device: %s at %s (HIP_VISIBLE_DEVICES=%s)", props.name, bdf,
             os.environ.get("HIP_VISIBLE_DEVICES"))  # fmt: skip
    if want and bdf and want.lower() != bdf.lower():
        log.warning("device: HIP index %s is %s, but the tool chose %s",
                    os.environ.get("HIP_VISIBLE_DEVICES"), bdf, want)  # fmt: skip
    return bdf


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if argv and argv[0] in TORCH_TASKS:
        apply_blas()
        log_device()
    if argv and argv[0] == "serve":
        logging.getLogger().handlers[0].setStream(sys.stderr)
        return serve(argv[1])
    task, args_path, result_path = argv
    if task not in TASKS:
        print(f"unknown GPU task: {task}", file=sys.stderr)
        return 2
    args = json.loads(Path(args_path).read_text())
    result = TASKS[task](args)
    Path(result_path).write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
