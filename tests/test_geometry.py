import numpy as np
import pytest
import torch

from sgdnet.config import DEFECTS
from sgdnet.geometry import descriptors, normals_for_synthesis, perturb
from sgdnet.spatial import interpolation, upsample


def sphere(n=384):
    x = np.random.default_rng(5).normal(size=(n, 3))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("f")


@pytest.mark.parametrize("kind", DEFECTS)
def test_defects(kind):
    p = sphere()
    normals = normals_for_synthesis(p)
    out, mask = perturb(p, normals, kind, np.random.default_rng(7))
    moved = np.linalg.norm(out - p, axis=1) > 0
    assert out.shape == p.shape and moved.any()
    assert 0 < mask.sum() <= 128
    if kind == "hole":
        assert np.all(mask[moved] == 0)
        assert len(np.unique(out, axis=0)) < len(p)
    else:
        assert np.all(mask[moved] == 1)
    if kind in ("bulge", "sink"):
        sign = 1 if kind == "bulge" else -1
        assert (sign * np.sum((out - p)[moved] * normals[moved], -1) > 0).all()


def test_frames_and_curvatures():
    xyz = sphere(1024)
    h, frame = descriptors(xyz, [16, 32, 64])
    assert np.isfinite(h).all() and h.shape == (len(xyz), 7)
    assert np.max(np.abs(frame.transpose(0, 2, 1) @ frame - np.eye(3))) < 1e-5
    assert (h[:, :3] * xyz).sum(-1).mean() > 0.97
    assert np.allclose(np.median(h[:, 3:5], 0), [-0.5, -0.5], atol=0.1)
    assert (h[:, 5] >= 0).all() and (h[:, 6] <= 1.00001).all()


def test_flat_surface():
    grid = np.mgrid[-1:1:20j, -1:1:20j].reshape(2, -1).T
    h, _ = descriptors(np.column_stack([grid, np.zeros(len(grid))]), [16])
    assert np.abs(h[:, 3:6]).max() < 1e-6
    assert np.allclose(h[:, -1], 1)


def test_inverse_distance_interpolation():
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    idx, w = interpolation(x, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    data = torch.tensor([[[1.0], [2.0], [3.0]]], requires_grad=True)
    result = upsample(data, torch.from_numpy(idx)[None], torch.from_numpy(w)[None])
    assert torch.allclose(result.flatten(), torch.tensor([1.0, 12 / 7]))
    result.sum().backward()
    assert data.grad.min() > 0
