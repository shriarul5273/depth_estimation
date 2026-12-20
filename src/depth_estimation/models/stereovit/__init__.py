"""StereoViT stereo model package — self-registers with MODEL_REGISTRY."""

from .configuration_stereovit import StereoViTConfig, _STEREOVIT_VARIANT_MAP
from ...registry import MODEL_REGISTRY


def _load_model_cls():
    from .modeling_stereovit import StereoViTModel

    return StereoViTModel


MODEL_REGISTRY.register(
    model_type="stereovit",
    config_cls=StereoViTConfig,
    model_cls=_load_model_cls,
    variant_ids=list(_STEREOVIT_VARIANT_MAP.keys()),
)


def __getattr__(name):
    if name == "StereoViTModel":
        from .modeling_stereovit import StereoViTModel

        return StereoViTModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["StereoViTConfig", "StereoViTModel"]
