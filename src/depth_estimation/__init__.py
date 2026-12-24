"""
depth_estimation — A Transformers-style Python library for monocular depth estimation.

Provides a unified, modular API for running, comparing, and integrating
depth estimation models.
"""

from .output import DepthOutput
from .configuration_utils import BaseDepthConfig
from .registry import MODEL_REGISTRY

# Auto classes
from .models.auto import AutoDepthModel, AutoProcessor

# Ensure model modules are imported so they self-register.
# These are now torch-free — modeling classes are loaded lazily on first use.
from .models import depth_anything_v1
from .models import depth_anything_v2
from .models import depth_anything_v3
from .models import zoedepth
from .models import midas
from .models import depth_pro
from .models import depth_pro_2
from .models import pixel_perfect_depth
from .models import marigold_dc
from .models import marigold_v2
from .models import moge
from .models import omnivggt
from .models import vggt
from .models import s2m2
from .models import stereovit
from .models import depthart
from .models import infinidepth


def load_dataset(
    name, split="train", root=None, download=True, transform=None, **kwargs
):
    """Load a depth dataset by name. See :mod:`depth_estimation.data` for details."""
    from .data import load_dataset as _load

    return _load(
        name, split=split, root=root, download=download, transform=transform, **kwargs
    )


def __getattr__(name):
    """Defer torch-heavy imports until first use."""
    if name == "BaseDepthModel":
        from .modeling_utils import BaseDepthModel

        globals()["BaseDepthModel"] = BaseDepthModel
        return BaseDepthModel
    if name == "DepthProcessor":
        from .processing_utils import DepthProcessor

        globals()["DepthProcessor"] = DepthProcessor
        return DepthProcessor
    if name == "DepthPipeline":
        from .pipeline_utils import DepthPipeline

        globals()["DepthPipeline"] = DepthPipeline
        return DepthPipeline
    if name == "pipeline":
        from .pipeline_utils import pipeline

        globals()["pipeline"] = pipeline
        return pipeline
    # Training symbols
    if name == "DepthTrainer":
        from .trainer import DepthTrainer

        globals()["DepthTrainer"] = DepthTrainer
        return DepthTrainer
    if name == "DepthTrainingArguments":
        from .training_args import DepthTrainingArguments

        globals()["DepthTrainingArguments"] = DepthTrainingArguments
        return DepthTrainingArguments
    if name == "CombinedDepthLoss":
        from .losses import CombinedDepthLoss

        globals()["CombinedDepthLoss"] = CombinedDepthLoss
        return CombinedDepthLoss
    if name == "ScaleInvariantLoss":
        from .losses import ScaleInvariantLoss

        globals()["ScaleInvariantLoss"] = ScaleInvariantLoss
        return ScaleInvariantLoss
    if name == "GradientLoss":
        from .losses import GradientLoss

        globals()["GradientLoss"] = GradientLoss
        return GradientLoss
    if name == "BerHuLoss":
        from .losses import BerHuLoss

        globals()["BerHuLoss"] = BerHuLoss
        return BerHuLoss
    if name == "DisparityLoss":
        from .losses import DisparityLoss

        globals()["DisparityLoss"] = DisparityLoss
        return DisparityLoss
    if name == "get_stereo_train_transforms":
        from .data.stereo import get_stereo_train_transforms

        globals()["get_stereo_train_transforms"] = get_stereo_train_transforms
        return get_stereo_train_transforms
    if name == "get_stereo_val_transforms":
        from .data.stereo import get_stereo_val_transforms

        globals()["get_stereo_val_transforms"] = get_stereo_val_transforms
        return get_stereo_val_transforms
    if name == "get_train_transforms":
        from .data.transforms import get_train_transforms

        globals()["get_train_transforms"] = get_train_transforms
        return get_train_transforms
    if name == "get_val_transforms":
        from .data.transforms import get_val_transforms

        globals()["get_val_transforms"] = get_val_transforms
        return get_val_transforms
    # Video & streaming
    if name == "VideoStream":
        from .video import VideoStream

        globals()["VideoStream"] = VideoStream
        return VideoStream
    if name == "process_video":
        from .video import process_video

        globals()["process_video"] = process_video
        return process_video
    # Visualization toolkit
    if name == "viz":
        from . import viz

        globals()["viz"] = viz
        return viz
    # ONNX export
    if name == "export_onnx":
        from .export import export_onnx

        globals()["export_onnx"] = export_onnx
        return export_onnx
    # Pruning
    if name == "prune_model":
        from .pruning import prune_model

        globals()["prune_model"] = prune_model
        return prune_model
    if name == "compute_sparsity":
        from .pruning import compute_sparsity

        globals()["compute_sparsity"] = compute_sparsity
        return compute_sparsity
    if name == "make_pruning_permanent":
        from .pruning import make_pruning_permanent

        globals()["make_pruning_permanent"] = make_pruning_permanent
        return make_pruning_permanent
    # Quantization
    if name == "quantize_model":
        from .quantization import quantize_model

        globals()["quantize_model"] = quantize_model
        return quantize_model
    if name == "quantize_onnx":
        from .quantization import quantize_onnx

        globals()["quantize_onnx"] = quantize_onnx
        return quantize_onnx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DepthOutput",
    "BaseDepthConfig",
    "BaseDepthModel",
    "DepthProcessor",
    "DepthPipeline",
    "pipeline",
    "AutoDepthModel",
    "AutoProcessor",
    "MODEL_REGISTRY",
    "load_dataset",
    # Training
    "DepthTrainer",
    "DepthTrainingArguments",
    "CombinedDepthLoss",
    "ScaleInvariantLoss",
    "GradientLoss",
    "BerHuLoss",
    "DisparityLoss",
    "get_stereo_train_transforms",
    "get_stereo_val_transforms",
    "get_train_transforms",
    "get_val_transforms",
    # Video & streaming
    "VideoStream",
    "process_video",
    # Visualization
    "viz",
    # ONNX export
    "export_onnx",
    # Pruning
    "prune_model",
    "compute_sparsity",
    "make_pruning_permanent",
    # Quantization
    "quantize_model",
    "quantize_onnx",
]

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("depth_estimation")
except PackageNotFoundError:
    # Package not installed (e.g. running from a source checkout without
    # `pip install -e .`) — no metadata to read the version from.
    __version__ = "0.0.0+unknown"
