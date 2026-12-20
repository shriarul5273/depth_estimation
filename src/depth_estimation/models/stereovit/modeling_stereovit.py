"""
StereoViT — Self-contained single-file stereo model implementation.

StereoViT: Stereo Vision Transformer for Robust Robot Manipulation
(Zhang et al., arXiv 2612.07985). All network components (Depth Anything V2
ViT encoder shared by both views, cross-view transformer decoder with row
cross-attention, disparity-classification head with convex upsampling) are
inlined here, ported from https://github.com/cvg/stereovit. Loads weights from
HuggingFace Hub (``Kristen-Z/StereoViT``).

Code and weights are released under CC BY-NC 4.0 (non-commercial use only).
Modifications from upstream: the encoder keeps only the DINOv2 code paths
StereoViT uses, inputs arrive already normalised by the shared processor, and
mixed precision uses autocast over float32 weights instead of casting them.
"""

# Network code adapted from cvg/stereovit (Copyright the StereoViT authors),
# licensed under CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/
# Encoder adapted from DINOv2 (Copyright (c) Meta Platforms, Inc. and
# affiliates), licensed under the Apache License, Version 2.0.

from __future__ import annotations

import logging
import math
from contextlib import nullcontext
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import trunc_normal_

from ...modeling_utils import BaseDepthModel
from .configuration_stereovit import StereoViTConfig

logger = logging.getLogger(__name__)

#: ViT patch size in pixels, which is also the head's upsampling factor.
PATCH = 14
#: The decoder splits the token grid into WINDOWS x WINDOWS windows, and its
#: global pass runs on a grid downsampled by DOWN_RATIO.
WINDOWS = 4
DOWN_RATIO = 2
#: Input sides are padded to a multiple of this.
INPUT_MULTIPLE = PATCH * math.lcm(WINDOWS, DOWN_RATIO)
#: The head classifies disparity into DISP_BINS bins, DISP_BIN_PX apart.
DISP_BINS = 128
DISP_BIN_PX = 8.0

_LUMA = (0.299, 0.587, 0.114)  # ITU-R BT.601

_PRECISIONS = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

# In the released checkpoints but never used: DINOv2's masked-image-modelling
# token.
_UNUSED_CHECKPOINT_KEYS = ("encoder.vit.mask_token",)

LayerNorm = partial(nn.LayerNorm, eps=1e-6)


def _resolve_precision(precision: str, device: torch.device) -> torch.dtype:
    """Map a config precision string to an autocast dtype for ``device``."""
    if precision == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if precision not in _PRECISIONS:
        raise ValueError(
            f"Unknown precision '{precision}'. "
            f"Choose 'auto' or one of {list(_PRECISIONS)}."
        )
    return _PRECISIONS[precision]


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


# ======================================================================
# Encoder: Depth Anything V2 (DINOv2) ViT
# ======================================================================


class PatchEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class EncoderAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = EncoderAttention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = LayerNorm(dim)
        self.mlp = Mlp(dim, 4 * dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class VisionTransformer(nn.Module):
    """DINOv2 ViT without register tokens, with a ``pos_grid`` x ``pos_grid``
    learned positional grid."""

    def __init__(self, dim: int, depth: int, num_heads: int, pos_grid: int):
        super().__init__()
        self.pos_grid = pos_grid
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, pos_grid**2 + 1, dim))
        self.blocks = nn.ModuleList([EncoderBlock(dim, num_heads) for _ in range(depth)])
        self.norm = LayerNorm(dim)
        trunc_normal_(self.pos_embed, std=0.02)

    def _pos_embed(self, h: int, w: int) -> Tensor:
        """Positional embedding for an ``h x w`` token grid, class token first."""
        g = self.pos_grid
        if (h, w) == (g, g):
            return self.pos_embed
        pos = self.pos_embed.float()
        grid = pos[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2)
        # DINOv2 samples with a 0.1-token offset in the scale factor; the
        # weights were trained with it, so size=(h, w) would be wrong.
        grid = F.interpolate(
            grid, scale_factor=((h + 0.1) / g, (w + 0.1) / g), mode="bicubic"
        )
        return torch.cat([pos[:, :1], grid.flatten(2).transpose(1, 2)], dim=1)

    def forward(self, x: Tensor, layers: Sequence[int]) -> List[Tensor]:
        """Normed patch tokens ``(B, H/14 * W/14, dim)`` after each of ``layers``."""
        h, w = int(x.shape[-2]) // PATCH, int(x.shape[-1]) // PATCH
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], dim=1)
        x = x + self._pos_embed(h, w).to(x.dtype)
        out = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in layers:
                out.append(self.norm(x)[:, 1:])
        return out


class Encoder(nn.Module):
    """``(B, 3, H, W)`` -> tapped ViT layers concatenated, ``(B, H/14, W/14, C)``."""

    def __init__(
        self, dim: int, depth: int, num_heads: int, pos_grid: int, layers: Sequence[int]
    ):
        super().__init__()
        self.vit = VisionTransformer(dim, depth, num_heads, pos_grid)
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        h, w = int(x.shape[-2]) // PATCH, int(x.shape[-1]) // PATCH
        feats = torch.cat(self.vit(x, self.layers), dim=-1)
        return feats.reshape(feats.shape[0], h, w, -1)


# ======================================================================
# Cross-view decoder
# ======================================================================


def _rope_2d(tokens: Tensor, positions: Tensor, base: float = 100.0) -> Tensor:
    """2D rotary position embedding, as CroCo's cuRoPE2D.

    Per head, channels ``[0, D/4)`` and ``[D/4, D/2)`` rotate as pairs with the
    row index and the other two quarters with the column index. Computed in
    float32 and rounded to the token dtype once.

    Args:
        tokens: ``(B, heads, N, D)``.
        positions: ``(B, N, 2)`` row and column indices.
    """
    quarter = tokens.shape[-1] // 4
    freqs = 1.0 / torch.pow(
        torch.tensor(base, dtype=torch.float32, device=tokens.device),
        torch.arange(quarter, device=tokens.device, dtype=torch.float32) / quarter,
    )
    pos = positions[:, None].float()
    row_u, row_v, col_u, col_v = tokens.float().split(quarter, dim=-1)
    out = []
    for axis, (u, v) in enumerate(((row_u, row_v), (col_u, col_v))):
        angle = pos[..., axis : axis + 1] * freqs
        cos, sin = angle.cos(), angle.sin()
        out += [u * cos - v * sin, v * cos + u * sin]
    return torch.cat(out, dim=-1).to(tokens.dtype)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, pos: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        q, k = _rope_2d(q, pos), _rope_2d(k, pos)
        # The attention temperature grows with the log of the token count.
        x = F.scaled_dot_product_attention(q, k, v, scale=self.scale * math.log(int(N)))
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class CrossAttention(nn.Module):
    """Queries from the left view, keys and values from the right view.

    With ``row_hw=(h, w)`` both views are an ``h x w`` grid and each query only
    attends to its own row (a rectified pair matches along rows). The
    temperature still uses the full token count.
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.projq = nn.Linear(dim, dim)
        self.projk = nn.Linear(dim, dim)
        self.projv = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def _heads(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        return x.reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        xpos: Tensor,
        ypos: Tensor,
        row_hw: Optional[Tuple[int, int]] = None,
    ) -> Tensor:
        B, N, C = x.shape
        q = _rope_2d(self._heads(self.projq(x)), xpos)
        k = _rope_2d(self._heads(self.projk(y)), ypos)
        v = self._heads(self.projv(y))
        scale = self.scale * math.log(int(N))
        if row_hw is None:
            out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        else:
            h, w = row_hw
            heads, d = self.num_heads, C // self.num_heads
            q, k, v = (
                t.reshape(B, heads, h, w, d).transpose(1, 2).reshape(B * h, heads, w, d)
                for t in (q, k, v)
            )
            out = F.scaled_dot_product_attention(q, k, v, scale=scale)
            out = out.reshape(B, h, heads, w, d).transpose(1, 2)
        return self.proj(out.reshape(B, self.num_heads, N, -1).transpose(1, 2).reshape(B, N, C))


class DecoderBlock(nn.Module):
    """Pre-norm self-attention, cross-attention to the right view, and MLP."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)
        self.norm3 = LayerNorm(dim)
        self.norm_y = LayerNorm(dim)
        self.attn = SelfAttention(dim, num_heads)
        self.cross_attn = CrossAttention(dim, num_heads)
        self.mlp = Mlp(dim, 4 * dim)

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        xpos: Tensor,
        ypos: Tensor,
        row_hw: Optional[Tuple[int, int]] = None,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), xpos)
        x = x + self.cross_attn(self.norm2(x), self.norm_y(y), xpos, ypos, row_hw)
        return x + self.mlp(self.norm3(x))


def _window_partition(x: Tensor, window: Tuple[int, int]) -> Tensor:
    """``(B, H, W, C)`` -> ``(B * n_windows, wh * ww, C)``."""
    _, H, W, C = x.shape
    wh, ww = window
    x = x.reshape(-1, H // wh, wh, W // ww, ww, C).transpose(2, 3)
    return x.reshape(-1, wh * ww, C)


def _window_reverse(x: Tensor, window: Tuple[int, int], H: int, W: int) -> Tensor:
    wh, ww = window
    C = x.shape[-1]
    x = x.reshape(-1, H // wh, W // ww, wh, ww, C).transpose(2, 3)
    return x.reshape(-1, H, W, C)


def _down(conv: nn.Module, x: Tensor) -> Tensor:
    """Strided conv on channels-last ``x``, flattened to ``(B, N, C)`` tokens."""
    return conv(x.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)


class StereoDecoderBlock(nn.Module):
    """Window, shifted-window and global passes over the left-view tokens."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.block1 = DecoderBlock(dim, num_heads)
        self.block2 = DecoderBlock(dim, num_heads)
        self.block_global = DecoderBlock(dim, num_heads)
        self.feat_down = nn.Conv2d(dim, dim, kernel_size=DOWN_RATIO, stride=DOWN_RATIO)
        self.feat_up = nn.ConvTranspose2d(dim, dim, kernel_size=DOWN_RATIO, stride=DOWN_RATIO)
        self.global_norm = LayerNorm(dim)

    def forward(self, x: Tensor, right: Dict[str, Tensor]) -> Tensor:
        B, C = x.shape[0], x.shape[-1]
        # int(): the ONNX exporter needs static shifts for torch.roll.
        H, W = int(x.shape[1]), int(x.shape[2])
        window = (H // WINDOWS, W // WINDOWS)
        shift = (window[0] // 2, window[1] // 2)

        out = self.block1(
            _window_partition(x, window), right["win"], right["win_pos"], right["win_pos"]
        )
        x = _window_reverse(out, window, H, W)

        shifted = torch.roll(x, (-shift[0], -shift[1]), (1, 2))
        out = self.block2(
            _window_partition(shifted, window),
            right["swin"],
            right["swin_pos"],
            right["swin_pos"],
        )
        x = torch.roll(_window_reverse(out, window, H, W), shift, (1, 2))

        h, w = H // DOWN_RATIO, W // DOWN_RATIO
        out = self.block_global(
            _down(self.feat_down, x),
            right["global"],
            right["global_pos"],
            right["global_pos"],
            row_hw=(h, w),
        )
        out = self.feat_up(out.transpose(1, 2).reshape(B, C, h, w)).permute(0, 2, 3, 1)
        return self.global_norm(x + out)


class StereoDecoder(nn.Module):
    """Left and right encoder tokens ``(B, H, W, C)`` -> left tokens ``(B, H, W, dim)``."""

    def __init__(self, in_dim: int, dim: int, depth: int, num_heads: int):
        super().__init__()
        self.decoder_embed = nn.Linear(in_dim, dim)
        self.decoder_feat_down = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=DOWN_RATIO, stride=DOWN_RATIO)
        )
        self.dec_blocks = nn.ModuleList(
            [StereoDecoderBlock(dim, num_heads) for _ in range(depth)]
        )
        self.dec_norm = LayerNorm(dim)

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        x, y = self.decoder_embed(left), self.decoder_embed(right)
        B, H, W = x.shape[0], int(x.shape[1]), int(x.shape[2])
        window = (H // WINDOWS, W // WINDOWS)
        shift = (-(window[0] // 2), -(window[1] // 2))
        rows, cols = torch.meshgrid(
            torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij"
        )
        pos = torch.stack([rows, cols], dim=-1).expand(B, H, W, 2)

        # The right view is never updated, so every block shares its inputs.
        right_inputs = {
            "win": _window_partition(y, window),
            "win_pos": _window_partition(pos, window),
            "swin": _window_partition(torch.roll(y, shift, (1, 2)), window),
            "swin_pos": _window_partition(torch.roll(pos, shift, (1, 2)), window),
            "global": _down(self.decoder_feat_down, y),
            "global_pos": pos[:, : H // DOWN_RATIO, : W // DOWN_RATIO].reshape(B, -1, 2),
        }
        for block in self.dec_blocks:
            x = block(x, right_inputs)
        return self.dec_norm(x)


# ======================================================================
# Disparity head and full network
# ======================================================================


class DisparityHead(nn.Module):
    """Expected disparity over classification bins, one value per token, then
    RAFT-style convex upsampling by the patch size."""

    #: Extra channels (mixture-of-Laplace parameters) that the released
    #: weights predict for upstream's training loss only.
    MOL_CHANNELS = 3

    def __init__(self, dim: int):
        super().__init__()
        self.main_path = nn.Sequential(
            nn.Conv2d(dim, 4 * dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4 * dim, 4096, kernel_size=1),
            nn.ReLU(),
            nn.ConvTranspose2d(4096, 9 + self.MOL_CHANNELS, kernel_size=PATCH, stride=PATCH),
        )
        self.cls = nn.Conv2d(4096, DISP_BINS, kernel_size=1)

    def _upsample_logits(self, x: Tensor) -> Tensor:
        """The 9 convex-upsampling channels of ``main_path[-1](x)``.

        Its kernel equals its stride, so it is a linear map from each token to
        its own patch. Computed as one because cuDNN's transposed convolution
        took 44 s at 952x1680 on an RTX 5060.
        """
        B, C, h, w = x.shape
        up = self.main_path[-1]
        weight = up.weight[:, :9].reshape(C, -1).t()
        bias = up.bias[:9].repeat_interleave(PATCH * PATCH)
        x = F.linear(x.permute(0, 2, 3, 1), weight, bias)
        x = x.reshape(B, h, w, 9, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, 9, h * PATCH, w * PATCH)

    @staticmethod
    def _convex_upsample(disp: Tensor, logits: Tensor) -> Tensor:
        _, _, h, w = disp.shape
        mask = logits.float().reshape(-1, 9, h, PATCH, w, PATCH).softmax(1)
        # F.unfold(disp, 3, padding=1), which ONNX cannot export with a
        # dynamic batch.
        padded = F.pad(disp[:, 0], (1, 1, 1, 1))
        neighbours = torch.stack(
            [padded[:, i : i + h, j : j + w] for i in range(3) for j in range(3)], dim=1
        ).reshape(-1, 9, h, 1, w, 1)
        return (mask * neighbours).sum(1).reshape(-1, 1, h * PATCH, w * PATCH)

    def forward(self, x: Tensor) -> Tensor:
        x = self.main_path[:-1](x)
        prob = self.cls(x).float().softmax(dim=1)
        bins = torch.arange(DISP_BINS, device=x.device, dtype=prob.dtype) * DISP_BIN_PX
        disp = (prob * bins.reshape(1, -1, 1, 1)).sum(1, keepdim=True)
        return self._convex_upsample(disp, self._upsample_logits(x))


class StereoViTNetwork(nn.Module):
    """The StereoViT network. Attribute names match the released checkpoints."""

    def __init__(self, config: StereoViTConfig):
        super().__init__()
        self.encoder = Encoder(
            config.embed_dim,
            config.num_layers,
            config.num_heads,
            config.pos_grid,
            config.encoder_layers,
        )
        self.decoder = StereoDecoder(
            len(config.encoder_layers) * config.embed_dim,
            config.decoder_dim,
            config.decoder_depth,
            config.decoder_heads,
        )
        self.head = DisparityHead(config.decoder_dim)

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        """Left-view disparity ``(B, 1, H, W)`` in pixels, float32.

        Args:
            left, right: ImageNet-normalised ``(B, 3, H, W)``. Any size works:
                inputs are edge-padded to a multiple of 56 and cropped back.
        """
        H, W = int(left.shape[-2]), int(left.shape[-1])
        ph, pw = -H % INPUT_MULTIPLE, -W % INPUT_MULTIPLE
        top, start = ph // 2, pw // 2
        x = torch.cat([left, right], dim=0)
        if ph or pw:
            x = F.pad(x, [start, pw - start, top, ph - top], mode="replicate")
        feat_left, feat_right = self.encoder(x).chunk(2, dim=0)
        tokens = self.decoder(feat_left, feat_right)
        disp = self.head(tokens.permute(0, 3, 1, 2).contiguous())
        return disp[..., top : top + H, start : start + W]


# ======================================================================
# Library wrapper
# ======================================================================

ImageLike = Union[str, np.ndarray, "Image.Image", Tensor]  # noqa: F821


class StereoViTModel(BaseDepthModel):
    """StereoViT stereo matching model.

    Takes a rectified stereo pair and predicts the left view's disparity.
    ``forward()`` takes the pair stacked on the channel axis, ``(B, 6, H, W)``
    = left RGB then right RGB, which is what the shared processor produces for
    a ``(left, right)`` tuple.

    Usage::

        from depth_estimation import pipeline

        pipe = pipeline("depth-estimation", model="stereovit-l")
        result = pipe(("left.png", "right.png"))  # relative depth (disparity)

        model = pipe.model
        out = model.infer("left.png", "right.png",
                          focal_length_px=1000.0, baseline=0.12)
        out["disparity"]   # (H, W) pixels of the input images
        out["depth"]       # (H, W) in the baseline's unit
    """

    config_class = StereoViTConfig
    # Set by export_onnx(): trace plain float32 (no autocast) so the graph
    # has no mixed-precision casts.
    onnx_compatible_mode = False

    def __init__(self, config: StereoViTConfig):
        super().__init__(config)
        self.net = StereoViTNetwork(config)

    @property
    def precision(self) -> torch.dtype:
        return _resolve_precision(self.config.precision, self.device)

    def _compute_context(self):
        """Autocast context for float32 weights.

        Weights cast to another dtype (``quantize_model``) run as they are:
        the network is dtype-clean, and pure bfloat16 is how upstream runs.
        Training follows the caller's autocast (DepthTrainer's
        ``mixed_precision``).
        """
        if (
            self.onnx_compatible_mode
            or self.training
            or self._param_dtype != torch.float32
            or self.precision == torch.float32
        ):
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.precision)

    @property
    def _param_dtype(self) -> torch.dtype:
        return self.net.encoder.vit.pos_embed.dtype

    # ------------------------------------------------------------------
    # Core prediction
    # ------------------------------------------------------------------

    def forward(self, pixel_values: Tensor) -> Tensor:
        """Run forward pass at the resolution of ``pixel_values``.

        Args:
            pixel_values: Stereo pairs ``(B, 6, H, W)`` — left RGB in channels
                0-2, right RGB in 3-5 — ImageNet-normalised.

        Returns:
            Left-view disparity ``(B, H, W)`` in pixels of the input
            resolution. Disparity is inverse depth (larger = closer).
        """
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 6:
            raise ValueError(
                "StereoViT is a stereo model: forward() takes a (B, 6, H, W) "
                "tensor (left and right RGB stacked on channels), got "
                f"{tuple(pixel_values.shape)}. With the pipeline, pass a "
                "(left, right) tuple: pipe((left_image, right_image))."
            )
        left, right = pixel_values.to(self._param_dtype).split(3, dim=1)
        with self._compute_context():
            return self.net(left, right)[:, 0]

    def _to_tensor(self, image: ImageLike) -> Tensor:
        """Load and normalise one image to ``(B, 3, H, W)`` at native resolution."""
        if isinstance(image, Tensor):
            if image.ndim == 3:
                image = image.unsqueeze(0)
            if image.ndim != 4 or image.shape[1] != 3:
                raise ValueError(
                    f"Expected a (3, H, W) or (B, 3, H, W) tensor, got {tuple(image.shape)}."
                )
            return image.float()

        from ...processing_utils import DepthProcessor

        rgb = np.ascontiguousarray(DepthProcessor(self.config)._load_image(image))
        rgb = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
        mean, std = self._mean_std(rgb)
        return (rgb - mean) / std

    def _mean_std(self, like: Tensor) -> Tuple[Tensor, Tensor]:
        return (
            like.new_tensor(self.config.mean).reshape(1, 3, 1, 1),
            like.new_tensor(self.config.std).reshape(1, 3, 1, 1),
        )

    def _to_gray(self, x: Tensor) -> Tensor:
        """Replace normalised RGB by its luma, repeated over the channels."""
        mean, std = self._mean_std(x)
        luma = x.new_tensor(_LUMA).reshape(1, 3, 1, 1)
        gray = ((x * std + mean) * luma).sum(1, keepdim=True)
        return (gray - mean) / std

    @torch.no_grad()
    def infer(
        self,
        left: ImageLike,
        right: ImageLike,
        focal_length_px: Optional[float] = None,
        baseline: Optional[float] = None,
        doffs: float = 0.0,
        size: Union[str, Tuple[int, int]] = "train",
        gray: bool = False,
    ) -> Dict[str, Optional[Tensor]]:
        """Stereo inference, with optional metric depth.

        Args:
            left, right: The rectified pair. Each is a path, URL, PIL image or
                ``(H, W, 3)`` uint8 RGB array, or a tensor ``(3, H, W)`` /
                ``(B, 3, H, W)`` already ImageNet-normalised.
            focal_length_px: Rectified focal length in pixels of the input
                images.
            baseline: Distance between the camera centres. ``depth`` is in
                this unit (e.g. metres).
            doffs: Principal-point x offset between the cameras
                (``cx_right - cx_left``), as in Middlebury ``calib.txt``.
            size: Resolution the network runs at: ``"train"`` (the model's
                training shape ``config.input_shape``, as for all results
                upstream reports), ``"native"`` (the input size) or
                ``(H, W)``. Outputs are always at the input size.
            gray: Run on grayscale versions of both views, which upstream
                found more stable on some real cameras.

        Returns:
            Dict with ``disparity`` (pixels of the input images) and ``depth``
            (``baseline * focal_length_px / (disparity + doffs)``, ``inf``
            where that denominator is <= 0; ``None`` unless both
            ``focal_length_px`` and ``baseline`` are given). Each is
            ``(H, W)``, or ``(B, H, W)`` for batched tensor input.
        """
        left_t, right_t = self._to_tensor(left), self._to_tensor(right)
        if left_t.shape != right_t.shape:
            raise ValueError(
                f"Left and right images must have the same shape, got "
                f"{tuple(left_t.shape)} and {tuple(right_t.shape)}."
            )
        batched = isinstance(left, Tensor) and left.ndim == 4
        native = tuple(left_t.shape[-2:])
        if size == "train":
            target = tuple(self.config.input_shape or native)
        elif size == "native":
            target = native
        elif isinstance(size, str):
            raise ValueError(f"size must be 'train', 'native' or (H, W), got {size!r}.")
        else:
            target = tuple(size)

        pair = torch.cat([left_t, right_t], dim=1)
        if gray:
            pair = torch.cat([self._to_gray(v) for v in pair.split(3, dim=1)], dim=1)
        pair = pair.to(self.device)
        if target != native:
            pair = F.interpolate(pair, size=target, mode="bilinear", align_corners=False)
        disp = self(pair).float()
        if target != native:
            disp = F.interpolate(
                disp[:, None], size=native, mode="bilinear", align_corners=False
            )[:, 0] * (native[1] / target[1])

        depth = None
        if focal_length_px is not None and baseline is not None:
            denom = disp + doffs
            depth = torch.where(
                denom > 0,
                baseline * focal_length_px / denom.clamp(min=1e-6),
                torch.full_like(denom, float("inf")),
            )
        if not batched:
            disp = disp[0]
            depth = depth[0] if depth is not None else None
        return {"disparity": disp, "depth": depth}

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def _backbone_module(self) -> nn.Module:
        return self.net.encoder.vit

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def _load_pretrained_weights(
        cls,
        model_id: str,
        device: str = "cpu",
        **kwargs: Any,
    ) -> "StereoViTModel":
        """Build the architecture and load the checkpoint from HF Hub."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        config = StereoViTConfig.from_variant(model_id)
        for key, value in kwargs.items():
            setattr(config, key, value)

        model = cls(config)
        path = hf_hub_download(repo_id=config.hub_repo_id, filename=config.hub_filename)
        state_dict = load_file(path)
        for key in _UNUSED_CHECKPOINT_KEYS:
            state_dict.pop(key, None)
        model.net.load_state_dict(state_dict, strict=True)

        logger.info("Loaded %s from %s/%s", model_id, config.hub_repo_id, config.hub_filename)
        return model
