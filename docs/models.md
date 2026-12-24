# Supported Models

18 model families · 58 variants

**Column key:**
- **Inference** — `model.predict()` / `pipeline()` / CLI predict
- **CLI** — available via `depth-estimate` commands
- **Trainable** — supports `DepthTrainer` / `freeze_backbone()` / `get_parameter_groups()`

---

## Depth Anything v1

| Variant ID | Backbone | Source | Inference | CLI | Trainable |
|---|---|---|:---:|:---:|:---:|
| `depth-anything-v1-vits` | ViT-S | `LiheYoung/depth-anything-small` | ✅ | ✅ | ✅ |
| `depth-anything-v1-vitb` | ViT-B | `LiheYoung/depth-anything-base` | ✅ | ✅ | ✅ |
| `depth-anything-v1-vitl` | ViT-L | `LiheYoung/depth-anything-large` | ✅ | ✅ | ✅ |

## Depth Anything v2

| Variant ID | Backbone | Source | Inference | CLI | Trainable |
|---|---|---|:---:|:---:|:---:|
| `depth-anything-v2-vits` | ViT-S | `depth-anything/Depth-Anything-V2-Small` | ✅ | ✅ | ✅ |
| `depth-anything-v2-vitb` | ViT-B | `depth-anything/Depth-Anything-V2-Base` | ✅ | ✅ | ✅ |
| `depth-anything-v2-vitl` | ViT-L | `depth-anything/Depth-Anything-V2-Large` | ✅ | ✅ | ✅ |

## Depth Anything v3

| Variant ID | Source | Inference | CLI | Trainable |
|---|---|:---:|:---:|:---:|
| `depth-anything-v3-small` | `depth-anything/DA3-SMALL` | ✅ | ✅ | ✅ |
| `depth-anything-v3-base` | `depth-anything/DA3-BASE` | ✅ | ✅ | ✅ |
| `depth-anything-v3-large` | `depth-anything/DA3-LARGE` | ✅ | ✅ | ✅ |
| `depth-anything-v3-giant` | `depth-anything/DA3-GIANT` | ✅ | ✅ | ✅ |
| `depth-anything-v3-nested-giant-large` | `depth-anything/DA3NESTED-GIANT-LARGE` | ✅ | ✅ | ✅ |
| `depth-anything-v3-metric-large` | `depth-anything/DA3METRIC-LARGE` | ✅ | ✅ | ✅ |
| `depth-anything-v3-mono-large` | `depth-anything/DA3MONO-LARGE` | ✅ | ✅ | ✅ |

## ZoeDepth (Metric)

| Variant ID | Source | Inference | CLI | Trainable |
|---|---|:---:|:---:|:---:|
| `zoedepth` | `Intel/zoedepth-nyu-kitti` | ✅ | ✅ | ❌¹ |

¹ Wraps a HuggingFace pipeline — no directly accessible `nn.Module` parameters.

## MiDaS

| Variant ID | Source | Inference | CLI | Trainable |
|---|---|:---:|:---:|:---:|
| `midas-dpt-large` | `Intel/dpt-large` | ✅ | ✅ | ✅ |
| `midas-dpt-hybrid` | `Intel/dpt-hybrid-midas` | ✅ | ✅ | ✅ |
| `midas-beit-large` | `Intel/dpt-beit-large-512` | ✅ | ✅ | ✅ |

## Apple DepthPro (Metric)

| Variant ID | Source | Inference | CLI | Trainable |
|---|---|:---:|:---:|:---:|
| `depth-pro` | `apple/DepthPro` | ✅ | ✅ | ✅ |

## Apple Depth Pro 2 (Metric)

Sharp, temporally consistent metric depth from a DINOv3 multi-view
transformer. Every size loads the shared focal-length estimator
(`apple/DepthPro2-focal`, 23.5M params) to recover metric scale when the
focal length is unknown. Runs at the processor's resolution (shorter side
`input_size`, default 768) padded to a multiple of 32. The DINOv3 backbones
come from `timm>=1.0.20`, which the package installs.

| Variant ID | Backbone | Params | Source | Inference | CLI | Trainable |
|---|---|---|---|:---:|:---:|:---:|
| `depth-pro-2-s` | ViT-S/16 | 24M | `apple/DepthPro2-S` | ✅ | ✅ | ✅ |
| `depth-pro-2-b` | ViT-B/16 | 97M | `apple/DepthPro2-B` | ✅ | ✅ | ✅ |
| `depth-pro-2-l` | ViT-L/16 | 334M | `apple/DepthPro2-L` | ✅ | ✅ | ✅ |
| `depth-pro-2-h` | ViT-H+/16 | 872M | `apple/DepthPro2-H` | ✅ | ✅ | ✅ |

Weights are released under the Apple AMLR license: **research use only**
(non-commercial scientific research and academic development).

`forward()` / `pipeline()` set sky (infinite depth) and anything beyond
`config.max_depth` (default 1000 m) to 0, like MoGe. For raw predictions,
a known focal length, or video clips whose frames attend to each other,
call `infer()` directly:

```python
from depth_estimation import AutoDepthModel, AutoProcessor

model = AutoDepthModel.from_pretrained("depth-pro-2-l")
processor = AutoProcessor.from_pretrained("depth-pro-2-l")
x = processor("photo.jpg")["pixel_values"][0]   # (3, H, W)
out = model.infer(x, f_px=None)                 # or f_px from EXIF
out["depth"]           # (H, W) metres, inf for sky
out["focallength_px"]  # estimated focal length in pixels
# clip = torch.stack(frames)  -> model.infer(clip) gives (T, H, W)
```

## Pixel-Perfect Depth

| Variant ID | Source | Inference | CLI | Trainable |
|---|---|:---:|:---:|:---:|
| `pixel-perfect-depth` | `gangweix/Pixel-Perfect-Depth` | ✅ | ✅ | ❌² |

² `forward()` runs iterative diffusion sampling — not differentiable for supervised training.

## Marigold V2

Single-step diffusion transformer depth estimation using a Qwen-Image-Edit-2509
backbone with LoRA adapters. Outputs affine-invariant depth (log-space by default).
Its dependencies (`diffusers>=0.38`, `peft`, `safetensors`) are installed with
the package; for 4-bit quantization on CUDA also install
`pip install "depth-estimation[4bit]"` (`bitsandbytes`, needs torch>=2.4). The Qwen base model (~17 GB) must be accessible as
`Qwen/Qwen-Image-Edit-2509` on HuggingFace Hub or via a local path set in config.

| Variant ID | Checkpoint | Output | Inference | CLI | Trainable |
|---|---|---|:---:|:---:|:---:|
| `marigold-v2` | `depth/Log-stage2` | affine-invariant log depth (paper model) | ✅ | ✅ | ❌⁵ |
| `marigold-v2-log-layered` | `depth/Log-layered` | see-through log depth (glass) | ✅ | ✅ | ❌⁵ |
| `marigold-v2-uniform` | `depth/Uniform-base` | affine-invariant linear depth | ✅ | ✅ | ❌⁵ |
| `marigold-v2-disparity` | `depth/Disparity-base` | affine-invariant disparity | ✅ | ✅ | ❌⁵ |

⁵ Wraps a Qwen-Image-Edit diffusion pipeline — fine-tuning requires the full
`marigoldv2` training framework. Access `model._transformer` (a PeftModel) for
direct LoRA parameter manipulation.

## Marigold-DC (Depth Completion)

| Variant ID | Source | Inference | CLI | Trainable |
|---|---|:---:|:---:|:---:|
| `marigold-dc` | `prs-eth/marigold-depth-v1-0` | ✅ | ✅ | ❌¹ |

¹ Wraps a diffusers pipeline — not directly trainable.

## MoGe (Metric)

| Variant ID | Backbone | Source | Inference | CLI | Trainable |
|---|---|---|:---:|:---:|:---:|
| `moge-v1` | ViT-L | `Ruicheng/moge-vitl` | ✅ | ✅ | ❌³ |
| `moge-v2-vitl` | ViT-L | `Ruicheng/moge-2-vitl` | ✅ | ✅ | ❌³ |
| `moge-v2-vitl-normal` | ViT-L | `Ruicheng/moge-2-vitl-normal` | ✅ | ✅ | ❌³ |
| `moge-v2-vitb-normal` | ViT-B | `Ruicheng/moge-2-vitb-normal` | ✅ | ✅ | ❌³ |
| `moge-v2-vits-normal` | ViT-S | `Ruicheng/moge-2-vits-normal` | ✅ | ✅ | ❌³ |
| `moge-v3-vitl` | ViT-L (370M) | `microsoft/moge-3-vitl` | ✅ | ✅ | ❌³ |
| `moge-v3-vitg` | ViT-G (1.25B) | `microsoft/moge-3-vitg` | ✅ | ✅ | ❌³ |

³ `forward()` calls `infer()` which includes non-differentiable Gauss-Newton focal/shift recovery.

**MoGe-3** adds a sparse 3D refiner to MoGe-2 (metric depth and normals). The
refiner is written in plain PyTorch, so FlexGEMM is not needed. The `v3`
weights are CC BY-NC-SA 4.0 (**non-commercial**).

## DepthART (Relative)

Compact affine-invariant inverse depth (larger values are closer). Images are
resized to a square. The metric DepthART checkpoints are not included, because
they need camera intrinsics.

| Variant ID | Encoder | Resolution | Source | Inference | CLI | Trainable |
|---|---|---|---|:---:|:---:|:---:|
| `depthart-s`, `-b`, `-l` | TinyViM | 448 | `Fengxue93/DepthART` | ✅ | ✅ | ✅ |
| `depthart-mnv4s`, `-mnv4m`, `-mnv4m-slim` | MobileNetV4 | 448 | `Fengxue93/DepthART` | ✅ | ✅ | ✅ |
| any of the above with `-224` | | 224 | `Fengxue93/DepthART` | ✅ | ✅ | ✅ |

The `s`, `b` and `l` encoders use a selective scan, which runs in pure PyTorch
unless a compiled `selective_scan_cuda` extension is installed.

The `b` and `mnv4m` checkpoints predict values that grow with distance. The
wrapper mirrors them within each image's range so that every variant agrees.

DepthART's own code is CC BY 4.0. Third-party parts keep their own terms, and
the checkpoints were trained with supervision from Depth Anything V2-L, whose
weights are CC BY-NC 4.0. See the
[upstream notices](https://github.com/xuefeng-cvr/DepthART) before commercial use.

## InfiniDepth (Relative)

RGB-only InfiniDepth: affine-invariant inverse depth that can be queried at any
resolution. Images are resized to 768×1024.

| Variant ID | Backbone | Source | Inference | CLI | Trainable |
|---|---|---|:---:|:---:|:---:|
| `infinidepth` | DINOv3 ViT-L/16 | `ritianyu/InfiniDepth` | ✅ | ✅ | ✅ |

```python
model = AutoDepthModel.from_pretrained("infinidepth")
pixels = AutoProcessor.from_pretrained("infinidepth")("photo.jpg")["pixel_values"]
with torch.no_grad():
    depth = model(pixels, output_size=(1536, 2048))  # any output resolution
```

**License:** InfiniDepth uses the Project Registration License. Research,
education and personal use are free. Any use by a company or other organisation,
commercial or not, must be
[registered first](https://github.com/zju3dv/InfiniDepth/blob/main/LICENSE).

## OmniVGGT (Metric)

| Variant ID | Backbone | License | Source | Inference | CLI | Trainable |
|---|---|---|---|:---:|:---:|:---:|
| `omnivggt` | ViT-L | MIT | `Livioni/OmniVGGT` | ✅ | ✅ | ✅ |

## VGGT (Metric)

| Variant ID | Backbone | Source | Inference | CLI | Trainable |
|---|---|---|:---:|:---:|:---:|
| `vggt` | ViT-L | `facebook/VGGT-1B` | ✅ | ✅ | ✅ |
| `vggt-commercial` | ViT-L | `facebook/VGGT-1B-Commercial` | ✅⁴ | ✅⁴ | ✅⁴ |

⁴ Gated on Hugging Face — downloading requires a logged-in `huggingface-hub` session that has accepted the repo's license at its Hugging Face page (set `HF_TOKEN`, or run `huggingface-cli login`). Without this, loading raises `GatedRepoError` (401 Unauthorized). Confirmed: this is the only variant of the 28 that fails in this package's own scheduled slow-test CI run, precisely because that runner has no such login configured.

## S2M2 (Stereo)

S2M2 (ICCV 2025) is a **stereo** model: it takes a rectified left/right pair
and predicts the left view's disparity, plus occlusion and confidence maps.
The network is ported into a single self-contained file. With the same
inputs, its outputs are identical to the reference implementation in float32
and float16.

| Variant ID | Channels | Transformers | Params | Source | Inference | CLI | Trainable |
|---|---|---|---|---|:---:|:---:|:---:|
| `s2m2-s` | 128 | 1 | 26.5M | `minimok/s2m2` (`CH128NTR1.pth`) | ✅ | ✅ | ✅ |
| `s2m2-m` | 192 | 2 | 80.5M | `minimok/s2m2` (`CH192NTR2.pth`) | ✅ | ✅ | ✅ |
| `s2m2-l` | 256 | 3 | 181M | `minimok/s2m2` (`CH256NTR3.pth`) | ✅ | ✅ | ✅ |
| `s2m2-xl` | 384 | 3 | 406M | `minimok/s2m2` (`CH384NTR3.pth`) | ✅ | ✅ | ✅ |

Code and weights are released under **CC BY-NC 4.0** (non-commercial use only).

Pass each sample to the pipeline as a `(left, right)` tuple. `forward()` /
`pipeline()` return disparity, which is inverse depth (larger = closer), so the
pipeline treats it as relative depth. The processor resizes both views
identically (shorter side `input_size`, default 512, multiple of 32). For
native-resolution disparity and metric depth, call `infer()`:

```python
from depth_estimation import pipeline

pipe = pipeline("depth-estimation", model="s2m2-l")
result = pipe(("left.png", "right.png"))   # DepthOutput, relative depth

out = pipe.model.infer("left.png", "right.png",
                       focal_length_px=1000.0, baseline=0.12)  # your rig's values
out["disparity"]    # (H, W) pixels at native resolution
out["depth"]        # baseline * f / (disparity + doffs), inf where <= 0
out["occlusion"]    # 0 = occluded, 1 = visible in both views
out["confidence"]   # probability the disparity error is under 4 px
```

`config.allow_negative=True` permits negative disparity for imperfectly
rectified pairs, `config.refine_iter` sets the number of refinement steps
(default 3), and `config.precision` defaults to float16 on CUDA, as upstream.

Stereo video, Middlebury / KITTI 2015 evaluation, fine-tuning, ONNX export
and quantization are covered in the [stereo guide](stereo.md).

## StereoViT (Stereo)

StereoViT (2026) is a **stereo** model built from plain vision transformers: a
Depth Anything V2 encoder shared by both views, a cross-view decoder whose
global pass matches along image rows, and a disparity classification head. It
predicts the left view's disparity only, with no occlusion or confidence maps.
The network is ported into a single self-contained file. In float32 its
disparity matches the reference implementation to about 0.0002 px on average.

| Variant ID | Encoder | Params | Runs at (H×W) | Source | Inference | CLI | Trainable |
|---|---|---|---|---|:---:|:---:|:---:|
| `stereovit-m` | ViT-B | 176M | 952×1680 | `Kristen-Z/StereoViT` | ✅ | ✅ | ✅ |
| `stereovit-l` | ViT-L | 474M | 952×1680 | `Kristen-Z/StereoViT` | ✅ | ✅ | ✅ |
| `stereovit-l-bench` | ViT-L | 474M | 1456×2520 | `Kristen-Z/StereoViT` | ✅ | ✅ | ✅ |

`stereovit-m` and `stereovit-l` are trained on synthetic data only.
`stereovit-l-bench` is `stereovit-l` fine-tuned on real data (Middlebury,
KITTI, ...) for the stereo leaderboards, so don't use it to report zero-shot
results on those datasets.

Code and weights are released under **CC BY-NC 4.0** (non-commercial use only).

```python
from depth_estimation import pipeline

pipe = pipeline("depth-estimation", model="stereovit-l")
result = pipe(("left.png", "right.png"))   # DepthOutput, relative depth

out = pipe.model.infer("left.png", "right.png",
                       focal_length_px=1000.0, baseline=0.12)  # your rig's values
out["disparity"]    # (H, W) pixels of the input images
out["depth"]        # baseline * f / (disparity + doffs), inf where <= 0
```

As upstream does for all its reported results, the pipeline and `infer()`
resize every pair to the model's training shape (`config.input_shape`),
ignoring aspect ratio, and scale the disparity back to the input images.
`infer(size="native")` or `infer(size=(H, W))` runs at another resolution, and
`infer(gray=True)` runs on grayscale views, which upstream found more stable on
some real cameras. For the pipeline, set `pipe.processor.input_shape`.

`config.precision` defaults to bfloat16 autocast on CUDA. Upstream instead
casts the weights to bfloat16; `quantize_model(model, "bfloat16")` does the
same and halves the memory the weights take.

Stereo video, evaluation, fine-tuning, ONNX export and quantization are covered
in the [stereo guide](stereo.md).

---

## Citations

| Model | Repository |
|---|---|
| **Depth Anything v1** | [github.com/LiheYoung/Depth-Anything](https://github.com/LiheYoung/Depth-Anything) |
| **Depth Anything v2** | [github.com/DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) |
| **Depth Anything v3** | [github.com/DepthAnything/Depth-Anything-V3](https://github.com/DepthAnything/Depth-Anything-V3) |
| **DINOv2** | [github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| **DepthPro** | [github.com/apple/ml-depth-pro](https://github.com/apple/ml-depth-pro) |
| **Depth Pro 2** | [github.com/apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2) |
| **ZoeDepth** | [github.com/isl-org/ZoeDepth](https://github.com/isl-org/ZoeDepth) |
| **MiDaS** | [github.com/isl-org/MiDaS](https://github.com/isl-org/MiDaS) |
| **Pixel-Perfect Depth** | [github.com/gangweix/Pixel-Perfect-Depth](https://github.com/gangweix/Pixel-Perfect-Depth) |
| **Marigold-DC** | [github.com/prs-eth/Marigold-DC](https://github.com/prs-eth/Marigold-DC) |
| **Marigold V2** | [github.com/huawei-bayerlab/marigold-v2](https://github.com/huawei-bayerlab/marigold-v2) |
| **MoGe** | [github.com/microsoft/MoGe](https://github.com/microsoft/MoGe) |
| **DepthART** | [github.com/xuefeng-cvr/DepthART](https://github.com/xuefeng-cvr/DepthART) |
| **InfiniDepth** | [github.com/zju3dv/InfiniDepth](https://github.com/zju3dv/InfiniDepth) |
| **VGGT** | [github.com/facebookresearch/vggt](https://github.com/facebookresearch/vggt) |
| **OmniVGGT** | [github.com/Livioni/OmniVGGT](https://github.com/Livioni/OmniVGGT) |
| **S2M2** | [github.com/junhong-3dv/s2m2](https://github.com/junhong-3dv/s2m2) |
| **StereoViT** | [github.com/cvg/stereovit](https://github.com/cvg/stereovit) |
