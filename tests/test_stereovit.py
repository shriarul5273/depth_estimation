"""StereoViT, exercised with a tiny random-weight network (no downloads)."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch

from depth_estimation.models.stereovit.configuration_stereovit import StereoViTConfig
from depth_estimation.models.stereovit.modeling_stereovit import StereoViTModel
from depth_estimation.pipeline_utils import DepthPipeline
from depth_estimation.processing_utils import DepthProcessor


def _config(**kwargs) -> StereoViTConfig:
    return StereoViTConfig(
        **{
            "input_size": 112,
            "embed_dim": 48,
            "num_heads": 3,
            "num_layers": 4,
            "encoder_layers": [0, 1, 2, 3],
            "decoder_dim": 32,
            "decoder_depth": 2,
            "decoder_heads": 2,
            "pos_grid": 12,
            **kwargs,
        }
    )


def _model(**kwargs) -> StereoViTModel:
    torch.manual_seed(0)
    return StereoViTModel(_config(**kwargs)).eval()


def _rgb(seed: int, h: int = 90, w: int = 130) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


class TestForward:
    # 112x168 fits the 56 px multiple; 90x130 needs padding and cropping back.
    @pytest.mark.parametrize("h,w", [(112, 168), (90, 130)])
    def test_output_shape(self, h, w):
        out = _model()(torch.randn(2, 6, h, w))
        assert out.shape == (2, h, w) and out.dtype == torch.float32
        assert torch.isfinite(out).all()

    def test_rejects_single_image(self):
        with pytest.raises(ValueError, match="stereo model"):
            _model()(torch.randn(1, 3, 112, 112))

    def test_batch_matches_single(self):
        model, x = _model(), torch.randn(2, 6, 112, 168)
        with torch.no_grad():
            batched, single = model(x), torch.cat([model(x[:1]), model(x[1:])])
        assert torch.allclose(batched, single, atol=1e-2)

    def test_native_positional_grid_is_not_resampled(self):
        vit = _model().net.encoder.vit
        assert vit._pos_embed(12, 12) is vit.pos_embed
        assert vit._pos_embed(8, 12).shape == (1, 8 * 12 + 1, 48)


class TestDisparityHead:
    def test_upsample_logits_match_transposed_conv(self):
        head, x = _model().net.head, torch.randn(2, 4096, 3, 5)
        with torch.no_grad():
            expected = head.main_path[-1](x)[:, :9]
            assert torch.allclose(head._upsample_logits(x), expected, atol=1e-4)

    def test_convex_upsample_matches_unfold(self):
        # Upstream's formulation, which ONNX cannot export.
        disp, logits = torch.rand(2, 1, 3, 5), torch.randn(2, 9, 42, 70)
        mask = logits.view(2, 9, 3, 14, 5, 14).permute(0, 1, 3, 5, 2, 4).softmax(1)
        up = torch.nn.functional.unfold(disp, 3, padding=1).view(2, 9, 1, 1, 3, 5)
        expected = (mask * up).sum(1).permute(0, 3, 1, 4, 2).reshape(2, 1, 42, 70)
        out = StereoViTModel(_config()).net.head._convex_upsample(disp, logits)
        assert torch.allclose(out, expected, atol=1e-6)


class TestProcessorShape:
    def test_input_shape_overrides_aspect_ratio(self):
        processor = DepthProcessor.from_config(_config(input_shape=[112, 224]))
        out = processor.preprocess((_rgb(0), _rgb(1)))
        assert out["pixel_values"].shape == (1, 6, 112, 224)
        assert out["original_sizes"] == [(90, 130)]

    def test_without_input_shape_keeps_aspect_ratio(self):
        processor = DepthProcessor.from_config(_config())
        assert processor.preprocess((_rgb(0), _rgb(1)))["pixel_values"].shape == (1, 6, 112, 112)

    def test_pipeline(self):
        config = _config(input_shape=[112, 168])
        pipe = DepthPipeline(_model(), DepthProcessor.from_config(config), device="cpu")
        # A fixed shape lets pairs of different sizes share a batch.
        results = pipe([(_rgb(0), _rgb(1)), (_rgb(2, 60, 70), _rgb(3, 60, 70))], batch_size=2)
        assert [r.depth.shape for r in results] == [(90, 130), (60, 70)]


class TestInfer:
    @pytest.mark.parametrize(
        "size,expected", [("train", (112, 168)), ("native", (90, 130)), ((56, 112), (56, 112))]
    )
    def test_size_sets_network_resolution(self, monkeypatch, size, expected):
        model = _model(input_shape=[112, 168])
        seen = []

        def constant_disparity(x):
            seen.append(tuple(x.shape[-2:]))
            return torch.full((x.shape[0], *x.shape[-2:]), 10.0)

        monkeypatch.setattr(model, "forward", constant_disparity)
        disp = model.infer(_rgb(0), _rgb(1), size=size)["disparity"]
        assert seen == [expected]
        assert disp.shape == (90, 130)
        # Disparity is rescaled to pixels of the input images.
        assert torch.allclose(disp, torch.full_like(disp, 10.0 * 130 / expected[1]))

    def test_bad_inputs(self):
        with pytest.raises(ValueError, match="size must be"):
            _model().infer(_rgb(0), _rgb(1), size="full")
        with pytest.raises(ValueError, match="same shape"):
            _model().infer(_rgb(0), _rgb(1, 90, 131))

    def test_depth(self, monkeypatch):
        model = _model()
        disp = torch.tensor([[[10.0, 0.0], [20.0, -1.0]]])
        monkeypatch.setattr(model, "forward", lambda x: disp)
        img = np.zeros((2, 2, 3), dtype=np.uint8)
        assert model.infer(img, img)["depth"] is None
        depth = model.infer(img, img, focal_length_px=100.0, baseline=0.5)["depth"]
        assert depth[:, 0].tolist() == pytest.approx([5.0, 2.5])
        assert torch.isinf(depth[:, 1]).all()
        depth = model.infer(img, img, focal_length_px=100.0, baseline=0.5, doffs=10.0)["depth"]
        assert depth[0, 0].item() == pytest.approx(2.5)

    def test_tensor_input_matches_array_input(self):
        model = _model()
        left, right = _rgb(0), _rgb(1)
        tensors = [model._to_tensor(v) for v in (left, right)]
        from_array = model.infer(left, right)["disparity"]
        from_tensor = model.infer(*tensors)["disparity"]
        assert from_tensor.shape == (1, 90, 130)
        assert torch.equal(from_array, from_tensor[0])

    def test_gray_ignores_colour(self):
        model = _model()
        gray = model._to_gray(model._to_tensor(_rgb(0)))
        mean, std = model._mean_std(gray)
        rgb = gray * std + mean
        assert torch.allclose(rgb[:, :1].expand_as(rgb), rgb, atol=1e-6)
        luma = (_rgb(0) / 255.0) @ np.array([0.299, 0.587, 0.114])
        np.testing.assert_allclose(rgb[0, 0].numpy(), luma, atol=1e-5)


class TestWeightLoading:
    def test_strict_and_drops_mask_token(self, monkeypatch):
        import huggingface_hub
        import safetensors.torch

        state = dict(_model().net.state_dict())
        state["encoder.vit.mask_token"] = torch.zeros(1, 48)
        monkeypatch.setattr(StereoViTConfig, "from_variant", classmethod(lambda c, v: _config()))
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **k: "unused")
        monkeypatch.setattr(safetensors.torch, "load_file", lambda p: dict(state))
        model = StereoViTModel.from_pretrained("stereovit-m", device="cpu")
        assert not model.training
        assert StereoViTModel.from_pretrained("stereovit-m", device="cpu", for_training=True).training

        del state["head.cls.weight"]
        with pytest.raises(RuntimeError, match="Missing key"):
            StereoViTModel.from_pretrained("stereovit-m", device="cpu")


class TestTraining:
    def test_backbone_helpers(self):
        model = _model()
        model.freeze_backbone()
        assert not any(p.requires_grad for p in model.net.encoder.parameters())
        assert all(p.requires_grad for p in model.net.decoder.parameters())
        model.unfreeze_top_k_backbone_layers(1)
        blocks = model.net.encoder.vit.blocks
        assert all(p.requires_grad for p in blocks[-1].parameters())
        assert not any(p.requires_grad for p in blocks[0].parameters())

    def test_gradients_reach_every_parameter(self):
        model = _model().train()
        assert isinstance(model._compute_context(), nullcontext)
        model(torch.randn(1, 6, 112, 112)).mean().backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        assert missing == []


class TestExportAndPrecision:
    def test_onnx_export_and_verify(self, tmp_path):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        from depth_estimation.export import export_onnx

        model = _model()
        path = export_onnx(model, tmp_path / "m.onnx", input_size=112, verify=True)
        assert model.onnx_compatible_mode is False
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        assert [i.name for i in sess.get_inputs()] == ["left", "right"]
        x = np.random.default_rng(0).normal(size=(2, 3, 112, 112)).astype(np.float32)
        out = sess.run(None, {"left": x, "right": x[::-1].copy()})[0]
        with torch.no_grad():
            expected = model(torch.from_numpy(np.concatenate([x, x[::-1]], axis=1)))
        np.testing.assert_allclose(out, expected.numpy(), atol=1e-2)  # dynamic batch

    def test_onnx_dynamic_spatial_rejected(self, tmp_path):
        from depth_estimation.export import export_onnx

        with pytest.raises(ValueError, match="multiple of 56"):
            export_onnx(_model(), tmp_path / "m.onnx", input_size=112, dynamic_spatial=True)

    @pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int8"])
    def test_quantize(self, dtype):
        from depth_estimation import quantize_model

        model, x = _model(), torch.randn(1, 6, 112, 168)
        with torch.no_grad():
            reference = model(x)
            out = quantize_model(model, dtype)(x)
        assert out.shape == reference.shape
        assert (out - reference).abs().mean() < 5.0

    def test_unknown_precision(self):
        with pytest.raises(ValueError, match="Unknown precision"):
            _model(precision="float8")(torch.randn(1, 6, 112, 112))
