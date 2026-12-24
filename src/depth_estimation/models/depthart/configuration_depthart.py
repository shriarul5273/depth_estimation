"""
DepthART configuration.
"""

from ...configuration_utils import BaseDepthConfig

_ENCODERS = {
    "s": "S",
    "b": "B",
    "l": "L",
    "mnv4s": "MNV4-S",
    "mnv4m": "MNV4-M",
    "mnv4m-slim": "MNV4-M-SLIM-SPF",
}

# "depthart-<size>" runs at 448x448, "depthart-<size>-224" at 224x224. Each has
# its own checkpoint.
_DEPTHART_VARIANT_MAP = {
    f"depthart-{key}{suffix}": (key, resolution)
    for key in _ENCODERS
    for suffix, resolution in (("", 448), ("-224", 224))
}


class DepthARTConfig(BaseDepthConfig):
    """DepthART: compact affine-invariant relative depth models.

    Images are resized to a fixed square, as in the reference implementation.
    """

    model_type = "depthart"

    def __init__(self, backbone: str = "s", input_size: int = 448, **kwargs):
        kwargs.setdefault("patch_size", 32)
        kwargs.setdefault("is_metric", False)
        super().__init__(backbone=backbone, input_size=input_size, **kwargs)
        # Read by DepthProcessor: resize to (input_size, input_size).
        self.keep_aspect_ratio = False

    @property
    def encoder(self) -> str:
        return _ENCODERS[self.backbone]

    @property
    def checkpoint_filename(self) -> str:
        name = self.backbone.replace("-", "_")
        return f"relative/depthart_relative_{name}_{self.input_size}.pth"

    @classmethod
    def from_variant(cls, variant_id: str) -> "DepthARTConfig":
        if variant_id not in _DEPTHART_VARIANT_MAP:
            raise ValueError(
                f"Unknown DepthART variant '{variant_id}'. "
                f"Available: {list(_DEPTHART_VARIANT_MAP)}"
            )
        backbone, resolution = _DEPTHART_VARIANT_MAP[variant_id]
        return cls(backbone=backbone, input_size=resolution)
