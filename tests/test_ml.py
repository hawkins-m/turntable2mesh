"""Vendored BiRefNet and the weights registry (CPU only, no downloads)."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_image2patches_matches_einops_pattern():
    from turntable2mesh.ml.birefnet.model import image2patches

    x = torch.arange(2 * 3 * 8 * 12, dtype=torch.float32).view(2, 3, 8, 12)
    ref = torch.zeros(2, 4, 4)  # grid 2 x 3 -> patches of 4 x 4
    out = image2patches(x, ref)
    assert out.shape == (2, 3 * 2 * 3, 4, 4)
    # 'b c (hg h) (wg w) -> b (c hg wg) h w', written out
    for c in range(3):
        for hg in range(2):
            for wg in range(3):
                k = (c * 2 + hg) * 3 + wg
                assert torch.equal(out[:, k], x[:, c, hg * 4 : (hg + 1) * 4, wg * 4 : (wg + 1) * 4])


def test_model_builds_and_runs_on_cpu():
    from turntable2mesh.ml.birefnet.model import BiRefNet

    torch.manual_seed(0)
    m = BiRefNet().eval()
    n = sum(p.numel() for p in m.parameters())
    assert 200e6 < n < 240e6  # Swin-L BiRefNet: ~220 M parameters
    with torch.inference_mode():
        y = m(torch.randn(1, 3, 128, 128))
    assert y.shape == (1, 1, 128, 128) and torch.isfinite(y).all()
    # every parameter name the published state dict uses: spot-check a few
    names = set(m.state_dict())
    for k in (
        "bb.patch_embed.proj.weight",
        "bb.layers.2.blocks.17.attn.relative_position_bias_table",
        "squeeze_module.0.dec_att.aspp_deforms.2.atrous_conv.offset_conv.weight",
        "decoder.gdt_convs_attn_2.0.weight",
        "decoder.ipt_blk5.conv1.weight",
    ):
        assert k in names


def test_registry_refuses_wrong_hash_and_verifies_downloads(tmp_path, monkeypatch):
    from turntable2mesh.ml import registry

    data = b"not really weights" * 100
    good = registry.ModelFile(
        "toy",
        "https://example.invalid/toy",
        hashlib.sha256(data).hexdigest(),
        len(data),
        "MIT",
        "test",
    )
    monkeypatch.setitem(registry.MODELS, "toy", good)
    cfg = {"paths": {"model_cache": str(tmp_path)}}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

    p = registry.fetch(cfg, "toy", opener=lambda req: Resp(data))
    assert p.read_bytes() == data
    registry.verify(p, good)
    p.write_bytes(data[:-1] + b"X")  # same size, different content
    with pytest.raises(registry.WeightsError, match="SHA-256 mismatch"):
        registry.verify(p, good)
    p.unlink()
    with pytest.raises(registry.WeightsError, match="doesn't match"):
        registry.fetch(cfg, "toy", opener=lambda req: Resp(data[:-1] + b"X"))
    assert not p.exists() and not list(tmp_path.glob("*.part"))


def test_pinned_birefnet_entry():
    from turntable2mesh.ml.registry import MODELS

    mf = MODELS["birefnet-general"]
    assert "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4" in mf.url  # a fixed revision, not main
    assert len(mf.sha256) == 64 and mf.url.endswith(".safetensors")
    assert np.isclose(mf.size, 444_473_596)


def test_image_mask_cut_wins_over_lasso():
    """A cut removes its polygons from the mask prompt, after the lassos (no model needed:
    without clicks the predictor isn't called)."""
    from turntable2mesh.ml import sam2

    fg = np.ones((40, 40), np.float32)
    pr = {
        "pos": [],
        "neg": [],
        "lasso": [[[5, 5], [35, 5], [35, 35], [5, 35]]],
        "cut": [[[15, 15], [25, 15], [25, 25], [15, 25]]],
    }
    m = sam2.image_mask(None, np.zeros((40, 40, 3), np.uint8), pr, fg) > 0.5
    assert m[10, 10] and m[30, 30] and not m[20, 20] and not m[2, 2]
    assert sam2.is_mask_prompt({"cut": [[[0, 0], [1, 0], [1, 1]]]})
    assert not sam2.is_mask_prompt({"pos": [[1, 1]], "lasso": [], "cut": []})
    keep = np.ones((10, 10), bool)
    assert (sam2.apply_cut(keep, {"cut": []}) == keep).all()
