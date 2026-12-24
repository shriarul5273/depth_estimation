"""
InfiniDepth configuration.
"""

from ...configuration_utils import BaseDepthConfig

_INFINIDEPTH_VARIANT_MAP = {"infinidepth": "vitl"}


class InfiniDepthConfig(BaseDepthConfig):
    """InfiniDepth, RGB-only: affine-invariant relative depth.

    Images are resized to ``input_shape`` (the reference 768x1024). The model
    normalises internally, so the processor only scales to [0, 1].
    """

    model_type = "infinidepth"

    def __init__(self, backbone: str = "vitl", input_shape=(768, 1024), **kwargs):
        kwargs.setdefault("patch_size", 16)
        kwargs.setdefault("is_metric", False)
        kwargs.setdefault("input_size", min(input_shape))
        kwargs.setdefault("mean", [0.0, 0.0, 0.0])
        kwargs.setdefault("std", [1.0, 1.0, 1.0])
        super().__init__(backbone=backbone, **kwargs)
        # Read by DepthProcessor: fixed (H, W) resize.
        self.input_shape = tuple(input_shape)

    @classmethod
    def from_variant(cls, variant_id: str) -> "InfiniDepthConfig":
        if variant_id not in _INFINIDEPTH_VARIANT_MAP:
            raise ValueError(
                f"Unknown InfiniDepth variant '{variant_id}'. "
                f"Available: {list(_INFINIDEPTH_VARIANT_MAP)}"
            )
        return cls(backbone=_INFINIDEPTH_VARIANT_MAP[variant_id])
