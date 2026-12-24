"""
DepthART (ACM MM 2026): relative depth with TinyViM and MobileNetV4 encoders.

https://github.com/xuefeng-cvr/DepthART

The S/B/L encoders use a selective scan. It runs through a compiled
``selective_scan_cuda`` extension when one is installed, and otherwise through
a slower pure-PyTorch implementation.
"""

import torch
from huggingface_hub import hf_hub_download

from ...modeling_utils import BaseDepthModel
from .configuration_depthart import DepthARTConfig

_REPO_ID = "Fengxue93/DepthART"

# These checkpoints predict values that grow with distance, the reverse of the
# others. Upstream's evaluation fits a signed scale, so it never shows there.
_REVERSED_BACKBONES = ("b", "mnv4m")


def _build_network(encoder: str) -> torch.nn.Module:
    if encoder in ("S", "B", "L"):
        from .arch.dpt import TinyVimDepth

        return TinyVimDepth(encoder=encoder)

    from .arch.mnv4_model import MobileNetV4Depth, MobileNetV4MSlimSPFDepth

    if encoder == "MNV4-M-SLIM-SPF":
        return MobileNetV4MSlimSPFDepth()
    return MobileNetV4Depth(encoder.split("-")[1])


class DepthARTModel(BaseDepthModel):
    """DepthART relative depth (inverse depth: larger values are closer)."""

    config_class = DepthARTConfig

    def __init__(self, config: DepthARTConfig):
        super().__init__(config)
        self.net = _build_network(config.encoder)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        depth = self.net(pixel_values.to(self.device))
        if depth.dim() == 4:
            depth = depth.squeeze(1)
        if self.config.backbone in _REVERSED_BACKBONES:
            # Mirror within each image's own range: an affine change, so the
            # prediction is equivalent, and values keep their sign.
            depth = depth.amax((-2, -1), True) + depth.amin((-2, -1), True) - depth
        return depth

    def _backbone_module(self) -> torch.nn.Module:
        if hasattr(self.net, "pretrained"):
            return self.net.pretrained
        return self.net.backbone

    @classmethod
    def _load_pretrained_weights(
        cls, model_id: str, device: str = "cpu", **kwargs
    ) -> "DepthARTModel":
        config = DepthARTConfig.from_variant(model_id)
        model = cls(config)
        path = hf_hub_download(_REPO_ID, config.checkpoint_filename)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        model.net.load_state_dict(
            {k.removeprefix("module."): v for k, v in state.items()}, strict=True
        )
        return model.to(device)
