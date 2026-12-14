import numpy as np
import torch
from scipy.spatial import cKDTree


def fps(xyz, count):
    import fpsample

    start = int(np.square(xyz - xyz.mean(0)).sum(1).argmax())
    indices = fpsample.bucket_fps_kdline_sampling(
        np.ascontiguousarray(xyz, np.float32), count, h=min(5, len(xyz).bit_length() - 2), start_idx=start
    )
    return indices.astype(np.int64)


def knn(source, query, k):
    ids = cKDTree(source).query(query, k=k)[1]
    return ids.reshape(len(query), k).astype(np.int64)


def interpolation(source, query):
    dist, idx = cKDTree(source).query(query, k=3)
    w = 1 / (dist + 1e-8)
    return idx.astype(np.int64), (w / w.sum(1, keepdims=True)).astype("f")


def patch_layout(xyz, cfg):
    centers = xyz[fps(xyz, cfg.patches)]
    groups = knn(xyz, centers, cfg.patch_size)
    up, weights = interpolation(centers, xyz)
    return dict(centers=centers, patches=xyz[groups] - centers[:, None], t_idx=up, t_w=weights)


def hierarchy(xyz, cfg):
    first = fps(xyz, len(xyz) // 2)
    second = np.arange(len(first) // 2)
    half, quarter = xyz[first], xyz[first[second]]
    k = cfg.neighbors
    full_nn = knn(xyz, xyz, k)
    half_nn = knn(half, half, k)
    quarter_nn = knn(quarter, quarter, k)
    up, weights = interpolation(quarter, xyz)
    return dict(
        first=first,
        second=second,
        full_nn=full_nn,
        half_nn=half_nn,
        quarter_nn=quarter_nn,
        s_idx=up,
        s_w=weights,
    )


def gather(x, idx):
    batch = torch.arange(len(x), device=x.device).view(-1, *([1] * (idx.ndim - 1)))
    return x[batch, idx]


def upsample(x, idx, weights):
    result = gather(x, idx[..., 0]) * weights[..., 0:1]
    for i in range(1, idx.size(-1)):
        result = result + gather(x, idx[..., i]) * weights[..., i : i + 1]
    return result
