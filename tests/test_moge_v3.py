"""MoGe-3 sparse operations, checked against dense equivalents (no downloads)."""

import pytest
import torch
import torch.nn.functional as F

from depth_estimation.models.moge import modeling_moge_v3 as v3


def _random_voxels(batch=2, height=6, width=5, depth=7, num=90, channels=4):
    generator = torch.Generator().manual_seed(0)
    size = (batch, height, width, depth)
    flat = torch.randperm(batch * height * width * depth, generator=generator)[:num]
    coords = torch.stack(torch.unravel_index(flat, size), dim=1)
    feats = torch.randn(num, channels, generator=generator)
    return feats, coords, size


def _densify(feats, coords, size):
    batch, height, width, depth = size
    dense = feats.new_zeros(batch, feats.shape[1], height, width, depth)
    b, i, j, z = coords.unbind(1)
    dense[b, :, i, j, z] = feats
    return dense


@pytest.mark.parametrize("chunk_elements", [2**23, 1])
def test_submanifold_conv_matches_dense_conv(monkeypatch, chunk_elements):
    monkeypatch.setattr(v3, "_CONV_CHUNK_ELEMENTS", chunk_elements)
    feats, coords, size = _random_voxels()
    conv = v3._SubmanifoldConv3d(4, 3)
    out = conv(feats, v3._submanifold_neighbors(coords, size))

    dense = F.conv3d(
        _densify(feats, coords, size),
        conv.weight.permute(0, 4, 1, 2, 3),
        conv.bias,
        padding=1,
    )
    b, i, j, z = coords.unbind(1)
    torch.testing.assert_close(out, dense[b, :, i, j, z])


def test_pool_averages_occupied_voxels_only():
    feats, coords, size = _random_voxels()
    pooled, coarse, coarse_size, inverse = v3._pool(feats, coords, size, 2)

    assert coarse_size == (2, 3, 3, 4)
    for row, parent in enumerate(coarse):
        children = (coords[:, 0] == parent[0]) & (coords[:, 1:] // 2 == parent[1:]).all(
            1
        )
        torch.testing.assert_close(pooled[row], feats[children].mean(0))
        assert (inverse[children] == row).all()


def test_refiner_keeps_one_output_per_voxel():
    feats, coords, size = _random_voxels(height=8, width=8, depth=8, channels=3)
    net = v3._Sparse3DUNet(
        in_channels=3,
        out_channels=1,
        encoder_channels=5,
        model_channels=[4, 8, 8],
        encoder_blocks_per_level=1,
        decoder_blocks_per_level=1,
        encoder_downsample=4,
    )
    out = net(feats, coords, size, torch.randn(2, 5, 2, 2))

    assert out.shape == (feats.shape[0], 1)
    out.sum().backward()
    assert net.input_proj.weight.grad is not None


def test_points_reproject_to_their_pixels():
    depth = torch.full((1, 4, 6), 2.0)
    K = v3._intrinsics_from_focal(torch.tensor([1.2]), torch.tensor([0.8]))
    points = v3._depth_to_points(depth, K)

    projected = points @ K[0].T
    uv = projected[..., :2] / projected[..., 2:]
    torch.testing.assert_close(uv[0, 0, 0], torch.tensor([0.5 / 6, 0.5 / 4]))
    torch.testing.assert_close(points[..., 2], depth)


def test_variants_are_registered():
    from depth_estimation import MODEL_REGISTRY

    variants = MODEL_REGISTRY.list_variants()
    assert {"moge-v3-vitl", "moge-v3-vitg"} <= set(variants)
