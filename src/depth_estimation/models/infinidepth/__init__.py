"""InfiniDepth model package — self-registers with MODEL_REGISTRY."""

from .configuration_infinidepth import InfiniDepthConfig, _INFINIDEPTH_VARIANT_MAP
from ...registry import MODEL_REGISTRY


def _load_model_cls():
    from .modeling_infinidepth import InfiniDepthModel

    return InfiniDepthModel


MODEL_REGISTRY.register(
    model_type="infinidepth",
    config_cls=InfiniDepthConfig,
    model_cls=_load_model_cls,
    variant_ids=list(_INFINIDEPTH_VARIANT_MAP.keys()),
)


def __getattr__(name):
    if name == "InfiniDepthModel":
        from .modeling_infinidepth import InfiniDepthModel

        return InfiniDepthModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["InfiniDepthConfig", "InfiniDepthModel"]
