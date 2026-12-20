# BiRefNet, inference only. Vendored from ZhengPeng7/BiRefNet (Hugging Face revision
# e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4, file birefnet.py), MIT License, Copyright (c) 2024
# ZhengPeng; the Swin Transformer part is MIT, Copyright (c) 2021 Microsoft (Ze Liu, Yutong Lin,
# Yixuan Wei). Full notice in LICENSE-BiRefNet next to this file.
#
# Changes from the original (reviewed 2026-11-08):
#   - only the configuration the published `BiRefNet` (general) weights use: Swin-L backbone
#     run at full and half scale with the features concatenated, 3 context levels, one
#     BasicDecBlk squeeze block, BasicDecBlk decoders with deformable ASPP, BasicLatBlk
#     laterals, decoder image-patch inputs, gradient-attention heads; no refiner;
#   - training paths, the PVT/VGG/ResNet backbones, the dataset class list, losses and the
#     transformers PreTrainedModel/config wrapper are removed;
#   - every eval() on formatted strings is replaced by direct references;
#   - timm (DropPath, to_2tuple, trunc_normal_), einops and kornia are not used: stochastic
#     depth is a no-op at inference, the patch rearrangement is a reshape, and the Laplacian
#     was only used for training targets;
#   - module and parameter names are unchanged, so the published state dict loads strictly.
# Inputs: (B, 3, H, W) ImageNet-normalised RGB, H and W multiples of 32 (1024 x 1024 is what
# the model was trained at). Output: (B, 1, H, W) logits.

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d

# --- Swin Transformer v1 (backbone) ----------------------------------------------------


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        coords = torch.stack(
            torch.meshgrid(
                [torch.arange(window_size[0]), torch.arange(window_size[1])], indexing="ij"
            )
        )
        coords_flatten = torch.flatten(coords, 1)
        rel = (coords_flatten[:, :, None] - coords_flatten[:, None, :]).permute(1, 2, 0)
        rel = rel.contiguous()
        rel[:, :, 0] += window_size[0] - 1
        rel[:, :, 1] += window_size[1] - 1
        rel[:, :, 0] *= 2 * window_size[1] - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        n = self.window_size[0] * self.window_size[1]
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        attn = attn + bias.view(n, n, -1).permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, (window_size, window_size), num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.H = None
        self.W = None

    def forward(self, x, mask_matrix):
        B, L, C = x.shape
        H, W = self.H, self.W
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            attn_mask = None
        windows = window_partition(x, self.window_size).view(-1, self.window_size**2, C)
        windows = self.attn(windows, mask=attn_mask)
        x = window_reverse(
            windows.view(-1, self.window_size, self.window_size, C), self.window_size, Hp, Wp
        )
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()
        x = shortcut + x.view(B, H * W, C)
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        if H % 2 == 1 or W % 2 == 1:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x = torch.cat(
            [x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]],
            -1,
        ).view(B, -1, 4 * C)
        return self.reduction(self.norm(x))


class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size=7, downsample=False):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim, num_heads, window_size, 0 if i % 2 == 0 else window_size // 2
                )
                for i in range(depth)
            ]
        )
        self.downsample = PatchMerging(dim) if downsample else None

    def forward(self, x, H, W):
        ws, ss = self.window_size, self.shift_size
        Hp = int(np.ceil(H / ws)) * ws
        Wp = int(np.ceil(W / ws)) * ws
        img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)
        cnt = 0
        for h in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
            for w in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mw = window_partition(img_mask, ws).view(-1, ws * ws)
        attn_mask = mw.unsqueeze(1) - mw.unsqueeze(2)
        attn_mask = (
            attn_mask.masked_fill(attn_mask != 0, -100.0)
            .masked_fill(attn_mask == 0, 0.0)
            .to(x.dtype)
        )
        for blk in self.blocks:
            blk.H, blk.W = H, W
            x = blk(x, attn_mask)
        if self.downsample is not None:
            return x, H, W, self.downsample(x, H, W), (H + 1) // 2, (W + 1) // 2
        return x, H, W, x, H, W


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_channels=3, embed_dim=96):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        _, _, H, W = x.size()
        if W % self.patch_size[1] != 0:
            x = F.pad(x, (0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))
        x = self.proj(x)
        Wh, Ww = x.size(2), x.size(3)
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww)


class SwinTransformer(nn.Module):
    def __init__(self, embed_dim, depths, num_heads, window_size):
        super().__init__()
        self.num_layers = len(depths)
        self.patch_embed = PatchEmbed(4, 3, embed_dim)
        self.layers = nn.ModuleList(
            [
                BasicLayer(
                    int(embed_dim * 2**i),
                    depths[i],
                    num_heads[i],
                    window_size,
                    downsample=i < self.num_layers - 1,
                )
                for i in range(self.num_layers)
            ]
        )
        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        for i in range(self.num_layers):
            self.add_module(f"norm{i}", nn.LayerNorm(self.num_features[i]))

    def forward(self, x):
        x = self.patch_embed(x)
        Wh, Ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        outs = []
        for i, layer in enumerate(self.layers):
            x_out, H, W, x, Wh, Ww = layer(x, Wh, Ww)
            x_out = getattr(self, f"norm{i}")(x_out)
            outs.append(x_out.view(-1, H, W, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
        return tuple(outs)


def swin_v1_l() -> SwinTransformer:
    return SwinTransformer(
        embed_dim=192, depths=[2, 2, 18, 2], num_heads=[6, 12, 24, 48], window_size=12
    )


# --- decoder modules -------------------------------------------------------------------


class DeformableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        ks = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.padding = padding
        self.offset_conv = nn.Conv2d(in_channels, 2 * ks[0] * ks[1], ks, stride, padding, bias=True)
        self.modulator_conv = nn.Conv2d(in_channels, ks[0] * ks[1], ks, stride, padding, bias=True)
        self.regular_conv = nn.Conv2d(in_channels, out_channels, ks, stride, padding, bias=bias)

    def forward(self, x):
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return deform_conv2d(
            input=x,
            offset=offset,
            weight=self.regular_conv.weight,
            bias=self.regular_conv.bias,
            padding=self.padding,
            mask=modulator,
            stride=self.stride,
        )


class _ASPPModuleDeformable(nn.Module):
    def __init__(self, in_channels, planes, kernel_size, padding):
        super().__init__()
        self.atrous_conv = DeformableConv2d(in_channels, planes, kernel_size, 1, padding)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.atrous_conv(x)))


class ASPPDeformable(nn.Module):
    def __init__(self, in_channels, out_channels=None, parallel_block_sizes=(1, 3, 7)):
        super().__init__()
        out_channels = out_channels or in_channels
        mid = 256
        self.aspp1 = _ASPPModuleDeformable(in_channels, mid, 1, padding=0)
        self.aspp_deforms = nn.ModuleList(
            [
                _ASPPModuleDeformable(in_channels, mid, k, padding=k // 2)
                for k in parallel_block_sizes
            ]
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, mid, 1, stride=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(mid * (2 + len(parallel_block_sizes)), out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.aspp1(x)
        xs = [m(x) for m in self.aspp_deforms]
        x5 = F.interpolate(
            self.global_avg_pool(x), size=x1.size()[2:], mode="bilinear", align_corners=True
        )
        return self.relu(self.bn1(self.conv1(torch.cat((x1, *xs, x5), dim=1))))


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()
        inter = 64
        self.conv_in = nn.Conv2d(in_channels, inter, 3, 1, padding=1)
        self.relu_in = nn.ReLU(inplace=True)
        self.dec_att = ASPPDeformable(in_channels=inter)
        self.conv_out = nn.Conv2d(inter, out_channels, 3, 1, padding=1)
        self.bn_in = nn.BatchNorm2d(inter)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.relu_in(self.bn_in(self.conv_in(x)))
        return self.bn_out(self.conv_out(self.dec_att(x)))


class BasicLatBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x):
        return self.conv(x)


class SimpleConvs(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, inter_channels=64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, 1, 1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        return self.conv_out(self.conv1(x))


def image2patches(image: torch.Tensor, patch_ref: torch.Tensor) -> torch.Tensor:
    """'b c (hg h) (wg w) -> b (c hg wg) h w' with the grid taken from patch_ref's size."""
    b, c, H, W = image.shape
    hg, wg = H // patch_ref.shape[-2], W // patch_ref.shape[-1]
    h, w = H // hg, W // wg
    x = image.view(b, c, hg, h, wg, w).permute(0, 1, 2, 4, 3, 5)
    return x.reshape(b, c * hg * wg, h, w)


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        c = channels
        self.ipt_blk5 = SimpleConvs(2**10 * 3, c[0] // 8)
        self.ipt_blk4 = SimpleConvs(2**8 * 3, c[0] // 8)
        self.ipt_blk3 = SimpleConvs(2**6 * 3, c[1] // 8)
        self.ipt_blk2 = SimpleConvs(2**4 * 3, c[2] // 8)
        self.ipt_blk1 = SimpleConvs(2**0 * 3, c[3] // 8)
        self.decoder_block4 = BasicDecBlk(c[0] + c[0] // 8, c[1])
        self.decoder_block3 = BasicDecBlk(c[1] + c[0] // 8, c[2])
        self.decoder_block2 = BasicDecBlk(c[2] + c[1] // 8, c[3])
        self.decoder_block1 = BasicDecBlk(c[3] + c[2] // 8, c[3] // 2)
        self.conv_out1 = nn.Sequential(nn.Conv2d(c[3] // 2 + c[3] // 8, 1, 1, 1, 0))
        self.lateral_block4 = BasicLatBlk(c[1], c[1])
        self.lateral_block3 = BasicLatBlk(c[2], c[2])
        self.lateral_block2 = BasicLatBlk(c[3], c[3])
        # multi-scale supervision heads: trained, unused at inference, kept so the published
        # state dict loads strictly
        self.conv_ms_spvn_4 = nn.Conv2d(c[1], 1, 1, 1, 0)
        self.conv_ms_spvn_3 = nn.Conv2d(c[2], 1, 1, 1, 0)
        self.conv_ms_spvn_2 = nn.Conv2d(c[3], 1, 1, 1, 0)
        n = 16
        for k, ch in ((4, c[1]), (3, c[2]), (2, c[3])):
            self.add_module(
                f"gdt_convs_{k}",
                nn.Sequential(nn.Conv2d(ch, n, 3, 1, 1), nn.BatchNorm2d(n), nn.ReLU(inplace=True)),
            )
        for k in (4, 3, 2):  # gradient-prediction heads: training only, kept for loading
            self.add_module(f"gdt_convs_pred_{k}", nn.Sequential(nn.Conv2d(n, 1, 1, 1, 0)))
        for k in (4, 3, 2):  # gradient attention: used at inference
            self.add_module(f"gdt_convs_attn_{k}", nn.Sequential(nn.Conv2d(n, 1, 1, 1, 0)))

    def _ipt(self, blk, x, ref, size):
        return blk(
            F.interpolate(image2patches(x, ref), size=size, mode="bilinear", align_corners=True)
        )

    def _attend(self, k: int, p: torch.Tensor) -> torch.Tensor:
        g = getattr(self, f"gdt_convs_{k}")(p)
        return p * getattr(self, f"gdt_convs_attn_{k}")(g).sigmoid()

    def forward(self, features):
        x, x1, x2, x3, x4 = features
        up = dict(mode="bilinear", align_corners=True)
        x4 = torch.cat((x4, self._ipt(self.ipt_blk5, x, x4, x4.shape[2:])), 1)
        p4 = self._attend(4, self.decoder_block4(x4))
        _p3 = F.interpolate(p4, size=x3.shape[2:], **up) + self.lateral_block4(x3)
        _p3 = torch.cat((_p3, self._ipt(self.ipt_blk4, x, _p3, x3.shape[2:])), 1)
        p3 = self._attend(3, self.decoder_block3(_p3))
        _p2 = F.interpolate(p3, size=x2.shape[2:], **up) + self.lateral_block3(x2)
        _p2 = torch.cat((_p2, self._ipt(self.ipt_blk3, x, _p2, x2.shape[2:])), 1)
        p2 = self._attend(2, self.decoder_block2(_p2))
        _p1 = F.interpolate(p2, size=x1.shape[2:], **up) + self.lateral_block2(x1)
        _p1 = torch.cat((_p1, self._ipt(self.ipt_blk2, x, _p1, x1.shape[2:])), 1)
        _p1 = F.interpolate(self.decoder_block1(_p1), size=x.shape[2:], **up)
        _p1 = torch.cat((_p1, self._ipt(self.ipt_blk1, x, _p1, x.shape[2:])), 1)
        return self.conv_out1(_p1)


class BiRefNet(nn.Module):
    """BiRefNet (general) for inference. `forward` returns logits (B, 1, H, W)."""

    def __init__(self):
        super().__init__()
        self.bb = swin_v1_l()
        # lateral channels for swin_v1_l, doubled by the full + half scale concatenation
        channels = [c * 2 for c in (1536, 768, 384, 192)]
        cxt = channels[1:][::-1][-3:]
        self.squeeze_module = nn.Sequential(BasicDecBlk(channels[0] + sum(cxt), channels[0]))
        self.decoder = Decoder(channels)

    def forward_enc(self, x):
        x1, x2, x3, x4 = self.bb(x)
        _, _, H, W = x.shape
        up = dict(mode="bilinear", align_corners=True)
        half = self.bb(F.interpolate(x, size=(H // 2, W // 2), **up))
        x1, x2, x3, x4 = (
            torch.cat([a, F.interpolate(b, size=a.shape[2:], **up)], dim=1)
            for a, b in zip((x1, x2, x3, x4), half, strict=True)
        )
        x4 = torch.cat(
            (
                F.interpolate(x1, size=x4.shape[2:], **up),
                F.interpolate(x2, size=x4.shape[2:], **up),
                F.interpolate(x3, size=x4.shape[2:], **up),
                x4,
            ),
            dim=1,
        )
        return x1, x2, x3, x4

    def forward(self, x):
        x1, x2, x3, x4 = self.forward_enc(x)
        x4 = self.squeeze_module(x4)
        return self.decoder([x, x1, x2, x3, x4])
