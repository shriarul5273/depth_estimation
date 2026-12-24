"""
MoGe-3: MoGe-2 plus a sparse 3D refiner over the predicted point map.

Ported from https://github.com/microsoft/MoGe (MIT License, Copyright (c)
Microsoft Corporation). The encoder, neck and heads are shared with the MoGe-2
code in ``modeling_moge.py``.

Upstream runs the refiner on FlexGEMM, a Triton/CUDA extension. The refiner
only needs three sparse operations (3x3x3 submanifold convolution, mean pooling
and nearest upsampling), which are written here in plain PyTorch so that no
extra dependency is needed and the model also runs without CUDA.
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_moge import (
    _MoGeModelV2,
    _normalized_view_plane_uv,
    _recover_focal_shift,
    _round_to_int,
)

logger = logging.getLogger(__name__)

# Upper bound on the number of neighbour features gathered at once, which caps
# the temporary memory of a sparse convolution (the finest level has ~1M voxels).
_CONV_CHUNK_ELEMENTS = 2**23


# ═════════════════════════════════════════════════════════════════════════════
# §1  Sparse operations
#
# A sparse tensor is (feats (M, C), coords (M, 4) as (batch, i, j, z), size),
# with size = (B, H, W, Z).
# ═════════════════════════════════════════════════════════════════════════════


def _submanifold_neighbors(coords: torch.Tensor, size) -> torch.Tensor:
    """For every voxel, the row index of each of its 27 neighbours.

    Neighbours are ordered like a flattened (3, 3, 3) kernel. Missing ones get
    the index ``M``, which callers point at a row of zeros.
    """
    batch, i, j, z = coords.long().unbind(dim=1)
    _, height, width, depth = size

    def flat_key(b, x, y, d):
        return ((b * height + x) * width + y) * depth + d

    sorted_keys, order = torch.sort(flat_key(batch, i, j, z))
    num = coords.shape[0]

    neighbors = torch.empty((num, 27), dtype=torch.long, device=coords.device)
    for v, (di, dj, dz) in enumerate(itertools.product((-1, 0, 1), repeat=3)):
        x, y, d = i + di, j + dj, z + dz
        inside = (
            (x >= 0) & (x < height) & (y >= 0) & (y < width) & (d >= 0) & (d < depth)
        )
        query = flat_key(batch, x, y, d)
        position = torch.searchsorted(sorted_keys, query).clamp_(max=num - 1)
        found = inside & (sorted_keys[position] == query)
        neighbors[:, v] = torch.where(found, order[position], num)
    return neighbors


class _SubmanifoldConv3d(nn.Module):
    """3x3x3 convolution evaluated at, and reading from, occupied voxels only.

    Equals ``conv3d`` on the dense grid (empty voxels as zeros) sampled at the
    occupied voxels. ``weight`` is (out, 3, 3, 3, in), matching the checkpoint.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, 3, 3, 3, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(27 * in_channels)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, feats: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        channels = feats.shape[1]
        weight = self.weight.reshape(self.weight.shape[0], -1)  # (out, 27 * in)
        padded = torch.cat([feats, feats.new_zeros(1, channels)])
        chunk = max(1, _CONV_CHUNK_ELEMENTS // (27 * channels))
        out = []
        for block in neighbors.split(chunk):
            gathered = padded.index_select(0, block.reshape(-1))
            out.append(
                F.linear(gathered.reshape(block.shape[0], -1), weight, self.bias)
            )
        return torch.cat(out)


def _pool(feats: torch.Tensor, coords: torch.Tensor, size, factor: int):
    """Mean-pool occupied voxels by ``factor`` along i, j and z.

    Returns the pooled features, coords, size, and for every input voxel the row
    of the output voxel it fell into (used to upsample again).
    """
    parents = coords.long().clone()
    parents[:, 1:] //= factor
    coarse, inverse = torch.unique(parents, dim=0, return_inverse=True)
    pooled = feats.new_zeros(coarse.shape[0], feats.shape[1])
    pooled.index_add_(0, inverse, feats)
    counts = torch.bincount(inverse, minlength=coarse.shape[0])
    pooled = pooled / counts.unsqueeze(1).to(pooled.dtype)
    coarse_size = (size[0], *(-(-int(s) // factor) for s in size[1:]))
    return pooled, coarse, coarse_size, inverse


# ═════════════════════════════════════════════════════════════════════════════
# §2  Refiner
# ═════════════════════════════════════════════════════════════════════════════


class _SparseResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.conv1 = _SubmanifoldConv3d(channels, channels)
        self.conv2 = _SubmanifoldConv3d(channels, channels)

    def forward(self, feats: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(feats).type_as(feats))
        h = F.silu(self.conv1(h, neighbors))
        return self.conv2(h, neighbors) + feats


class _PoolDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor: int):
        super().__init__()
        self.factor = factor
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, feats, coords, size):
        feats, coords, size, inverse = _pool(feats, coords, size, self.factor)
        return self.linear(feats), coords, size, inverse


class _NearestUp(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, feats: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
        return self.linear(feats)[inverse]


class _Sparse3DUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        encoder_channels: int,
        model_channels: List[int],
        encoder_blocks_per_level,
        decoder_blocks_per_level,
        bottleneck_blocks: int = 1,
        downsample_factors: Optional[List[int]] = None,
        encoder_downsample: int = 16,
        **deprecated_kwargs,
    ):
        super().__init__()
        levels = len(model_channels)
        if downsample_factors is None:
            downsample_factors = [2] * (levels - 1)
        if isinstance(encoder_blocks_per_level, int):
            encoder_blocks_per_level = [encoder_blocks_per_level] * levels
        if isinstance(decoder_blocks_per_level, int):
            decoder_blocks_per_level = [decoder_blocks_per_level] * (levels - 1)
        if math.prod(downsample_factors) != encoder_downsample:
            raise ValueError(
                f"encoder_downsample ({encoder_downsample}) must equal the product "
                f"of downsample_factors ({math.prod(downsample_factors)})"
            )

        def stage(channels, blocks):
            return nn.ModuleList([_SparseResBlock3d(channels) for _ in range(blocks)])

        bottleneck_channels = model_channels[-1]
        self.input_proj = nn.Linear(in_channels, model_channels[0])
        self.encoder_fuse = nn.Linear(encoder_channels, bottleneck_channels)
        self.fuse_proj = nn.Sequential(
            nn.Linear(bottleneck_channels * 2, bottleneck_channels),
            nn.SiLU(),
            nn.Linear(bottleneck_channels, bottleneck_channels),
        )
        self.down_stages = nn.ModuleList(
            [stage(c, n) for c, n in zip(model_channels, encoder_blocks_per_level)]
        )
        self.downsample_blocks = nn.ModuleList(
            [
                _PoolDown(model_channels[i], model_channels[i + 1], f)
                for i, f in enumerate(downsample_factors)
            ]
        )
        self.bottleneck_stage = stage(bottleneck_channels, bottleneck_blocks)
        self.upsample_blocks = nn.ModuleList(
            [
                _NearestUp(model_channels[i + 1], model_channels[i])
                for i in reversed(range(levels - 1))
            ]
        )
        self.up_stages = nn.ModuleList(
            [
                stage(model_channels[levels - 2 - i], n)
                for i, n in enumerate(decoder_blocks_per_level)
            ]
        )
        self.out_proj = nn.Linear(model_channels[0], out_channels)

    def forward(self, feats, coords, size, encoder_feature):
        feats = self.input_proj(feats)

        # One neighbour table per level, shared by the down and up passes.
        neighbors, skips = [], []
        for level, blocks in enumerate(self.down_stages):
            neighbors.append(_submanifold_neighbors(coords, size))
            for block in blocks:
                feats = block(feats, neighbors[level])
            if level < len(self.downsample_blocks):
                skip = feats
                feats, coarse, size, inverse = self.downsample_blocks[level](
                    feats, coords, size
                )
                skips.append((skip, inverse))
                coords = coarse

        batch, i, j = coords[:, :3].long().unbind(dim=1)
        context = self.encoder_fuse(encoder_feature[batch, :, i, j])
        feats = self.fuse_proj(torch.cat([feats, context], dim=-1))

        for block in self.bottleneck_stage:
            feats = block(feats, neighbors[-1])

        for i, (upsample, blocks) in enumerate(
            zip(self.upsample_blocks, self.up_stages)
        ):
            level = len(skips) - 1 - i
            skip, inverse = skips[level]
            feats = upsample(feats, inverse) + skip
            for block in blocks:
                feats = block(feats, neighbors[level])

        return self.out_proj(feats)


# ═════════════════════════════════════════════════════════════════════════════
# §3  Model
# ═════════════════════════════════════════════════════════════════════════════


def _intrinsics_from_focal(fx: torch.Tensor, fy: torch.Tensor) -> torch.Tensor:
    """Normalised intrinsics (B, 3, 3) with a centred principal point."""
    K = fx.new_zeros(*fx.shape, 3, 3)
    K[..., 0, 0] = fx
    K[..., 1, 1] = fy
    K[..., 0, 2] = 0.5
    K[..., 1, 2] = 0.5
    K[..., 2, 2] = 1.0
    return K


def _depth_to_points(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Back-project depth (B, H, W) through normalised intrinsics (B, 3, 3)."""
    height, width = depth.shape[-2:]
    u = (torch.arange(width, device=depth.device, dtype=depth.dtype) + 0.5) / width
    v = (torch.arange(height, device=depth.device, dtype=depth.dtype) + 0.5) / height
    x = (u.view(1, 1, -1) - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]
    y = (v.view(1, -1, 1) - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
    return torch.stack([x * depth, y * depth, depth], dim=-1)


class _MoGeModelV3(_MoGeModelV2):
    def __init__(
        self,
        refiner=None,
        refiner_depth_resolution: float = 256,
        remap_output="exp",
        **kwargs,
    ):
        super().__init__(remap_output="exp", **kwargs)
        if refiner is None:
            raise ValueError("MoGe-3 checkpoints must define a refiner.")
        self.refiner_depth_resolution = refiner_depth_resolution
        self.refiner = _Sparse3DUNet(**refiner)

    def _refine_logz(self, coord: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        """Predict a new log-depth for a (B, H, W, 3) map of (x/z, y/z, log z)."""
        coord = coord.float()
        batch_size, height, width, _ = coord.shape
        device = coord.device
        logz = coord[..., 2]

        # One occupied voxel per pixel, at its quantised log-depth.
        z = torch.round(logz * self.refiner_depth_resolution).long()
        z = z - z.amin(dim=(1, 2), keepdim=True)
        size = (batch_size, height, width, int(z.amax()) + 1)
        b, i, j = torch.meshgrid(
            torch.arange(batch_size, device=device),
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        coords = torch.stack([b, i, j, z], dim=-1).reshape(-1, 4)

        delta = self.refiner(coord.reshape(-1, 3), coords, size, feature)
        return logz + delta.float().reshape(batch_size, height, width)

    def forward(self, image, num_tokens, refine_steps: int = 3):
        batch_size, _, img_h, img_w = image.shape
        dtype, device = image.dtype, image.device
        aspect_ratio = img_w / img_h
        base_h = _round_to_int((num_tokens / aspect_ratio) ** 0.5)
        base_w = _round_to_int((num_tokens * aspect_ratio) ** 0.5)

        features, cls_token = self.encoder(
            image, base_h, base_w, return_class_token=True
        )
        features = [features, None, None, None, None]

        for level in range(5):
            uv = _normalized_view_plane_uv(
                base_w * 2**level,
                base_h * 2**level,
                aspect_ratio=aspect_ratio,
                dtype=dtype,
                device=device,
            )
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            features[level] = (
                uv
                if features[level] is None
                else torch.cat([features[level], uv], dim=1)
            )

        neck_features = self.neck(features)
        coord = self.points_head(neck_features)[-1].permute(0, 2, 3, 1).float()
        normal, mask = (
            getattr(self, head)(neck_features)[-1] if hasattr(self, head) else None
            for head in ("normal_head", "mask_head")
        )
        metric_scale = (
            self.scale_head(cls_token) if hasattr(self, "scale_head") else None
        )

        for _ in range(refine_steps):
            logz = self._refine_logz(coord, features[0])
            coord = torch.cat([coord[..., :2], logz.unsqueeze(-1)], dim=-1)

        def resize(x):
            return F.interpolate(
                x, (img_h, img_w), mode="bilinear", align_corners=False
            )

        ret = {
            "points": self._remap_points(
                resize(coord.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            )
        }
        if normal is not None:
            ret["normal"] = F.normalize(resize(normal).permute(0, 2, 3, 1), dim=-1)
        if mask is not None:
            ret["mask"] = resize(mask).squeeze(1).sigmoid()
        if metric_scale is not None:
            ret["metric_scale"] = metric_scale.squeeze(1).exp()
        return ret

    @torch.inference_mode()
    def infer(
        self,
        image,
        num_tokens=None,
        resolution_level=9,
        force_projection=True,
        apply_mask=True,
        fov_x=None,
        refine_steps=3,
        use_fp16=False,
    ):
        """Metric depth, points, intrinsics, normals and mask for RGB in [0, 1].

        Args:
            image: (B, 3, H, W) or (3, H, W) tensor.
            num_tokens: ViT token budget; derived from ``resolution_level`` (0-9)
                when None.
            fov_x: horizontal field of view in degrees, if known.
            refine_steps: number of sparse 3D refinement passes (0 disables).
        """
        omit_batch = image.dim() == 3
        if omit_batch:
            image = image.unsqueeze(0)
        image = image.to(dtype=self.dtype, device=self.device)
        height, width = image.shape[-2:]
        aspect_ratio = width / height

        if num_tokens is None:
            low, high = self.num_tokens_range
            num_tokens = int(low + (resolution_level / 9) * (high - low))

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=use_fp16 and self.dtype != torch.float16,
        ):
            output = self.forward(image, num_tokens, refine_steps=refine_steps)

        points, normal, mask, metric_scale = (
            None if output.get(k) is None else output[k].float()
            for k in ("points", "normal", "mask", "metric_scale")
        )
        mask = None if mask is None else mask > 0.5

        diagonal = (1 + aspect_ratio**2) ** 0.5
        if fov_x is None:
            focal, shift = _recover_focal_shift(points, mask)
        else:
            half_fov = torch.deg2rad(
                torch.as_tensor(fov_x, device=points.device, dtype=points.dtype) / 2
            )
            focal = aspect_ratio / diagonal / torch.tan(half_fov)
            if focal.ndim == 0:
                focal = focal[None].expand(points.shape[0])
            _, shift = _recover_focal_shift(points, mask, focal=focal)

        intrinsics = _intrinsics_from_focal(
            focal / 2 * diagonal / aspect_ratio, focal / 2 * diagonal
        )
        depth = points[..., 2] + shift[..., None, None]
        if mask is not None:
            mask = mask & (depth > 0)
        if force_projection:
            points = _depth_to_points(depth, intrinsics)
        else:
            points = torch.cat([points[..., :2], depth.unsqueeze(-1)], dim=-1)

        if metric_scale is not None:
            points = points * metric_scale[:, None, None, None]
            depth = depth * metric_scale[:, None, None]

        if apply_mask and mask is not None:
            points = torch.where(mask[..., None], points, torch.inf)
            depth = torch.where(mask, depth, torch.inf)
            if normal is not None:
                normal = torch.where(mask[..., None], normal, torch.zeros_like(normal))

        ret = {
            "points": points,
            "intrinsics": intrinsics,
            "depth": depth,
            "mask": mask,
            "normal": normal,
        }
        return {
            k: v.squeeze(0) if omit_batch else v
            for k, v in ret.items()
            if v is not None
        }
