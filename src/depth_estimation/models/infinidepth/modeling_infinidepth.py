"""
InfiniDepth (CVPR 2026): depth queried at arbitrary image coordinates.

Ported from the RGB-only model in https://github.com/zju3dv/InfiniDepth.

License: InfiniDepth is distributed under the Project Registration License in
this folder. Research, education, evaluation and personal use are free; use by
a company or other organisation in any project must be registered first.

A DINOv3 ViT-L/16 (built with timm) and a small convolutional encoder produce
feature maps; an MLP predicts inverse depth from the features sampled at each
query point, so the output resolution is independent of the input resolution.
"""

from typing import Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from ...modeling_utils import BaseDepthModel
from .configuration_infinidepth import InfiniDepthConfig

_REPO_ID = "ritianyu/InfiniDepth"
_FILENAME = "infinidepth.ckpt"
_BACKBONE = "vit_large_patch16_dinov3"
# Query points decoded at once; bounds memory, independent of the output size.
_QUERY_CHUNK = 2**16


class _ResidualBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1)
        self.norm = nn.InstanceNorm2d(planes)
        self.downsample = None
        if stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride),
                nn.InstanceNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm(self.conv1(x)))
        y = F.relu(self.norm(self.conv2(y)))
        if self.downsample is not None:
            x = self.downsample(x)
        return F.relu(x + y)


class _BasicEncoder(nn.Module):
    """Multi-scale convolutional features at 1/4 resolution."""

    def __init__(self, dim: int = 128):
        super().__init__()
        widths = [dim // 2, dim // 4 * 3, dim, dim]
        self.conv1 = nn.Conv2d(3, dim // 2, 7, stride=2, padding=3)
        in_planes = dim // 2
        for index, (width, stride) in enumerate(zip(widths, (1, 2, 2, 2)), 1):
            layer = nn.Sequential(
                _ResidualBlock(in_planes, width, stride),
                _ResidualBlock(width, width),
            )
            setattr(self, f"layer{index}", layer)
            in_planes = width
        self.conv2 = nn.Conv2d(sum(widths), dim * 2, 3, padding=1)
        self.conv3 = nn.Conv2d(dim * 2, dim, 1)
        self.norm = nn.InstanceNorm2d(dim // 2)
        self.norm_out = nn.InstanceNorm2d(dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = (x.shape[-2] // 4, x.shape[-1] // 4)
        x = F.relu(self.norm(self.conv1(x)))
        scales = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            scales.append(F.interpolate(x, size, mode="bilinear", align_corners=True))
        x = F.relu(self.norm_out(self.conv2(torch.cat(scales, dim=1))))
        return self.conv3(x)


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden=(1024, 256, 32)):
        super().__init__()
        layers = []
        for width in hidden:
            layers += [nn.Linear(in_dim, width), nn.ReLU()]
            in_dim = width
        layers += [nn.Linear(in_dim, 1), nn.ELU()]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _ImplicitHead(nn.Module):
    def __init__(self, hidden_dim: int, basic_dim: int = 128):
        super().__init__()
        self.out_layer = _MLP(hidden_dim + basic_dim)


class InfiniDepthModel(BaseDepthModel):
    """InfiniDepth relative inverse depth (larger values are closer)."""

    config_class = InfiniDepthConfig

    def __init__(self, config: InfiniDepthConfig):
        super().__init__(config)
        self.pretrained = timm.create_model(_BACKBONE, pretrained=False)
        self.basic_encoder = _BasicEncoder()
        self.depth_implicit_head = _ImplicitHead(self.pretrained.embed_dim)
        for name, value in (
            ("_mean", [0.485, 0.456, 0.406]),
            ("_std", [0.229, 0.224, 0.225]),
        ):
            self.register_buffer(
                name, torch.tensor(value).view(1, 3, 1, 1), persistent=False
            )

    def forward(
        self,
        pixel_values: torch.Tensor,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Predict inverse depth.

        Args:
            pixel_values: (B, 3, H, W) RGB in [0, 1], H and W divisible by 16.
            output_size: (height, width) of the returned map; any resolution.
                Defaults to (H, W).

        Returns:
            (B, height, width) tensor.
        """
        x = pixel_values.to(self.device)
        batch, _, h, w = x.shape
        out_h, out_w = output_size or (h, w)

        normalized = (x - self._mean) / self._std
        with torch.autocast(
            x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"
        ):
            tokens = self.pretrained.forward_features(normalized)
        tokens = tokens[:, self.pretrained.num_prefix_tokens :].float()
        semantic = tokens.transpose(1, 2).reshape(batch, -1, h // 16, w // 16)
        detail = self.basic_encoder(2.0 * x - 1.0)

        # Pixel-centre query coordinates in [-1, 1], (x, y) as grid_sample wants.
        ys = (torch.arange(out_h, device=x.device) + 0.5) / out_h * 2 - 1
        xs = (torch.arange(out_w, device=x.device) + 0.5) / out_w * 2 - 1
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        query = torch.stack([grid_x, grid_y], dim=-1).reshape(1, 1, -1, 2)

        preds = []
        for chunk in query.split(_QUERY_CHUNK, dim=2):
            chunk = chunk.expand(batch, -1, -1, -1)
            sampled = [
                F.grid_sample(f, chunk, mode="bilinear", align_corners=False)
                for f in (semantic, detail)
            ]
            features = torch.cat(sampled, dim=1)[:, :, 0].transpose(1, 2)
            preds.append(self.depth_implicit_head.out_layer(features)[..., 0])
        return torch.cat(preds, dim=1).reshape(batch, out_h, out_w)

    def _backbone_module(self) -> nn.Module:
        return self.pretrained

    def unfreeze_top_k_backbone_layers(self, k: int) -> None:
        for block in self.pretrained.blocks[-k:]:
            for param in block.parameters():
                param.requires_grad = True

    def _load_checkpoint(self, state_dict) -> None:
        """Load an upstream state dict (keys without the ``pipeline.`` prefix)."""
        converted = {}
        periods = None
        for key, value in state_dict.items():
            if key in ("_mean", "_std"):
                continue
            if key.startswith("pretrained."):
                name = key.removeprefix("pretrained.")
                if name == "rope_embed.periods":
                    periods = value
                    continue
                # mask_token is unused at inference; the attention biases are
                # masked to zero in this checkpoint and timm has none.
                if name == "mask_token" or ".attn.qkv.bias" in name:
                    continue
                name = name.replace("storage_tokens", "reg_token")
                name = name.replace(".ls1.gamma", ".gamma_1")
                name = name.replace(".ls2.gamma", ".gamma_2")
                key = "pretrained." + name
            converted[key] = value
        self.load_state_dict(converted, strict=True)
        # The reference model uses the (slightly rounded) periods it stored.
        if periods is not None:
            self.pretrained.rope.periods.copy_(periods)

    @classmethod
    def _load_pretrained_weights(
        cls, model_id: str, device: str = "cpu", **kwargs
    ) -> "InfiniDepthModel":
        model = cls(InfiniDepthConfig.from_variant(model_id))
        path = hf_hub_download(_REPO_ID, _FILENAME)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model._load_checkpoint(
            {
                k.removeprefix("pipeline."): v
                for k, v in checkpoint["state_dict"].items()
            }
        )
        return model.to(device)
