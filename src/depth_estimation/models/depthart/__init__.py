"""DepthART model package — self-registers with MODEL_REGISTRY."""

from .configuration_depthart import DepthARTConfig, _DEPTHART_VARIANT_MAP
from ...registry import MODEL_REGISTRY


def _load_model_cls():
    from .modeling_depthart import DepthARTModel

    return DepthARTModel


MODEL_REGISTRY.register(
    model_type="depthart",
    config_cls=DepthARTConfig,
    model_cls=_load_model_cls,
    variant_ids=list(_DEPTHART_VARIANT_MAP.keys()),
)


def __getattr__(name):
    if name == "DepthARTModel":
        from .modeling_depthart import DepthARTModel

        return DepthARTModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["DepthARTConfig", "DepthARTModel"]
