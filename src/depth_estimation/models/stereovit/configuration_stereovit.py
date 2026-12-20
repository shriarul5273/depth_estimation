"""
StereoViT configuration.
"""

from typing import List, Optional, Sequence

from ...configuration_utils import BaseDepthConfig


_VIT_B = {
    "backbone": "vitb",
    "embed_dim": 768,
    "num_heads": 12,
    "num_layers": 12,
    "encoder_layers": [2, 5, 8, 11],
    "decoder_dim": 384,
    "decoder_depth": 6,
    "decoder_heads": 6,
}
_VIT_L = {
    "backbone": "vitl",
    "embed_dim": 1024,
    "num_heads": 16,
    "num_layers": 24,
    "encoder_layers": [4, 11, 17, 23],
    "decoder_dim": 512,
    "decoder_depth": 8,
    "decoder_heads": 8,
}

# Architecture presets, mirroring the ``{variant}/config.json`` files in
# ``Kristen-Z/StereoViT``.
_STEREOVIT_VARIANT_MAP = {
    "stereovit-m": {**_VIT_B, "input_shape": [952, 1680]},
    "stereovit-l": {**_VIT_L, "input_shape": [952, 1680]},
    "stereovit-l-bench": {**_VIT_L, "input_shape": [1456, 2520]},
}


class StereoViTConfig(BaseDepthConfig):
    """Configuration for StereoViT (Stereo Vision Transformer, 2026).

    StereoViT is a **stereo** model: it takes a rectified left/right image pair
    and predicts the left view's disparity. Pass a pair to the pipeline as a
    tuple, ``pipe((left, right))``. Disparity is inverse depth, so
    ``forward()`` / ``pipeline()`` return it as a relative depth map (larger =
    closer). For metric depth, call
    ``model.infer(left, right, focal_length_px=..., baseline=...)``.

    ``input_shape`` is the ``(H, W)`` the model was trained at. The processor
    and ``infer()`` resize every pair to it, ignoring aspect ratio, as for all
    results upstream reports. With ``input_shape=None`` the processor instead
    keeps the aspect ratio and resizes the shorter side to ``input_size``, and
    ``infer()`` runs at native resolution.

    ``patch_size`` is the processor's resize multiple, 56: the ViT's 14 px
    patches times the decoder's 4x4 window grid. Other sizes work too, since
    the network pads to that multiple.

    ``precision`` is the autocast dtype: ``"auto"`` (bfloat16 on CUDA, float32
    elsewhere), ``"float32"``, ``"bfloat16"`` or ``"float16"``.
    """

    model_type = "stereovit"

    def __init__(
        self,
        backbone: str = "vitb",
        input_size: int = 952,
        input_shape: Optional[Sequence[int]] = None,
        patch_size: int = 56,
        embed_dim: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        encoder_layers: Sequence[int] = (2, 5, 8, 11),
        decoder_dim: int = 384,
        decoder_depth: int = 6,
        decoder_heads: int = 6,
        pos_grid: int = 148,
        precision: str = "auto",
        hub_repo_id: str = "Kristen-Z/StereoViT",
        hub_filename: Optional[str] = None,
        is_stereo: bool = True,
        is_metric: bool = False,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
        **kwargs,
    ):
        super().__init__(
            backbone=backbone,
            input_size=input_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            is_metric=is_metric,
            mean=mean,
            std=std,
            **kwargs,
        )
        self.input_shape = list(input_shape) if input_shape is not None else None
        self.encoder_layers = list(encoder_layers)
        self.decoder_dim = decoder_dim
        self.decoder_depth = decoder_depth
        self.decoder_heads = decoder_heads
        self.pos_grid = pos_grid
        self.precision = precision
        self.hub_repo_id = hub_repo_id
        self.hub_filename = hub_filename
        self.is_stereo = is_stereo

    @classmethod
    def from_variant(cls, variant_id: str) -> "StereoViTConfig":
        if variant_id not in _STEREOVIT_VARIANT_MAP:
            raise ValueError(
                f"Unknown StereoViT variant '{variant_id}'. "
                f"Available: {list(_STEREOVIT_VARIANT_MAP.keys())}"
            )
        preset = _STEREOVIT_VARIANT_MAP[variant_id]
        return cls(
            input_size=preset["input_shape"][0],
            hub_filename=f"{variant_id}/model.safetensors",
            **preset,
        )
