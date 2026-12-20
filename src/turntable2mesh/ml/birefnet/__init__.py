"""BiRefNet backdrop model (DESIGN.md §4.4 step 1): vendored code, pinned safetensors weights.

No remote code is fetched or executed (the upstream model would otherwise download and run
unreviewed Python at load time). Import only in a GPU worker.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 1024


def load(weights: Path, device: str = "cuda"):
    """Build the model and load the (already hash-verified) weights strictly."""
    import torch
    from safetensors.torch import load_file

    from turntable2mesh.ml.birefnet.model import BiRefNet

    model = BiRefNet()
    state = load_file(str(weights), device="cpu")
    model.load_state_dict(state, strict=True)
    return model.eval().to(device=device, dtype=torch.float32)


def predict(model, rgb: np.ndarray, size: int = SIZE, dtype: str = "float32") -> np.ndarray:
    """Foreground alpha (H, W) float32 in [0, 1] for an RGB uint8 image (H, W, 3).
    The image is resized to size x size (as in training), the sigmoid output resized back."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    h, w = rgb.shape[:2]
    x = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR), np.float32) / 255
    x = (x - MEAN) / STD
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(next(model.parameters()).device)
    with torch.inference_mode():
        if dtype == "float32":
            logits = model(t)
        else:
            with torch.autocast("cuda", dtype=getattr(torch, dtype)):
                logits = model(t)
        if dtype != "float32" and not torch.isfinite(logits).all():
            # half precision overflowed (BiRefNet's authors report NaNs in fp16 training):
            # redo this frame in float32
            logits = model(t)
        alpha = torch.sigmoid(logits.float())
        alpha = F.interpolate(alpha, size=(h, w), mode="bilinear", align_corners=False)
    return alpha[0, 0].cpu().numpy()
