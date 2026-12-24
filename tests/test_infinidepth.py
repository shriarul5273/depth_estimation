"""InfiniDepth wrapper tests (no downloads; the backbone is randomly initialised)."""

import torch

from depth_estimation import MODEL_REGISTRY, AutoProcessor
from depth_estimation.models.infinidepth import InfiniDepthConfig
from depth_estimation.models.infinidepth import modeling_infinidepth as modeling


def test_variant_is_registered():
    assert "infinidepth" in MODEL_REGISTRY.list_variants()


def test_processor_resizes_to_reference_shape_without_normalising():
    processor = AutoProcessor.from_pretrained("infinidepth")
    image = torch.full((100, 300, 3), 255, dtype=torch.uint8).numpy()
    pixels = processor(image)["pixel_values"]

    assert pixels.shape == (1, 3, 768, 1024)
    torch.testing.assert_close(pixels, torch.ones_like(pixels))


def test_output_resolution_is_independent_and_chunking_is_exact(monkeypatch):
    model = modeling.InfiniDepthModel(InfiniDepthConfig()).eval()
    x = torch.rand(2, 3, 32, 48)
    with torch.no_grad():
        assert model(x).shape == (2, 32, 48)
        whole = model(x, output_size=(20, 30))
        monkeypatch.setattr(modeling, "_QUERY_CHUNK", 7)
        chunked = model(x, output_size=(20, 30))

    assert whole.shape == (2, 20, 30)
    torch.testing.assert_close(chunked, whole)
