"""DepthART wrapper tests with randomly initialised networks (no downloads)."""

import pytest
import torch

from depth_estimation import MODEL_REGISTRY, AutoProcessor
from depth_estimation.models.depthart import DepthARTConfig
from depth_estimation.models.depthart.modeling_depthart import DepthARTModel

_ENCODERS = ["s", "b", "l", "mnv4s", "mnv4m", "mnv4m-slim"]


def test_variants_are_registered():
    variants = set(MODEL_REGISTRY.list_variants())
    assert {f"depthart-{e}{s}" for e in _ENCODERS for s in ("", "-224")} <= variants


def test_config_selects_checkpoint_and_square_resize():
    config = DepthARTConfig.from_variant("depthart-mnv4m-slim-224")
    assert config.checkpoint_filename == "relative/depthart_relative_mnv4m_slim_224.pth"
    processor = AutoProcessor.from_pretrained("depthart-mnv4m-slim-224")
    image = torch.zeros(100, 300, 3, dtype=torch.uint8).numpy()
    assert processor(image)["pixel_values"].shape == (1, 3, 224, 224)


@pytest.mark.parametrize("encoder", _ENCODERS)
def test_forward_returns_one_map_per_image(encoder):
    model = DepthARTModel(DepthARTConfig.from_variant(f"depthart-{encoder}-224")).eval()
    with torch.no_grad():
        assert model(torch.rand(2, 3, 224, 224)).shape == (2, 224, 224)


@pytest.mark.parametrize("encoder, reversed_", [("s", False), ("b", True)])
def test_reversed_checkpoints_are_mirrored(encoder, reversed_):
    model = DepthARTModel(DepthARTConfig.from_variant(f"depthart-{encoder}-224"))
    raw = torch.tensor([[[[1.0, 2.0], [3.0, 7.0]]]])
    model.net.forward = lambda x: raw
    expected = 8.0 - raw[0] if reversed_ else raw[0]
    torch.testing.assert_close(model(torch.zeros(1, 3, 224, 224)), expected)
