import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import cKDTree


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def orient(points, normals, indices):
    i = np.repeat(np.arange(len(points)), indices.shape[1])
    j = indices.ravel()
    cost = 1.0 - np.abs(dot(normals[i], normals[j])) + 1e-6
    forest = minimum_spanning_tree(csr_matrix((cost, (i, j)), shape=(len(points),) * 2))
    seen = np.zeros(len(points), bool)
    signs = np.ones(len(points))
    centered = points - points.mean(0)
    for root in np.argsort(-dot(centered, centered)):
        if seen[root]:
            continue
        order, parent = breadth_first_order(forest, root, directed=False)
        seen[order] = True
        edges = order[1:]
        flips = np.where(dot(normals[edges], normals[parent[edges]]) < 0, -1, 1)
        for child, direction in zip(edges, flips):
            signs[child] = signs[parent[child]] * direction
        if np.sum(signs[order] * dot(centered[order], normals[order])) < 0:
            signs[order] *= -1
        if seen.all():
            break
    return normals * signs[:, None]


def local_frame(points, indices):
    neighbors = points[indices]
    diff = neighbors - neighbors.mean(1, keepdims=True)
    cov = diff.transpose(0, 2, 1) @ diff / indices.shape[1]
    values, vectors = np.linalg.eigh(cov)
    normal = orient(points, vectors[:, :, 0], indices)
    return normal, vectors[:, :, 2:0:-1], np.sqrt(values[:, 0].clip(min=0))


def fit_surface(offset, basis, normal):
    local = offset @ basis
    u, v = local[..., 0], local[..., 1]
    z = dot(offset, normal[:, None])
    design = np.stack([u * u, u * v, v * v], -1)
    lhs = design.transpose(0, 2, 1) @ design
    rhs = design.transpose(0, 2, 1) @ z[..., None]
    ridge = np.trace(lhs, axis1=1, axis2=2) * 1e-7 + 1e-16
    a, b, c = np.linalg.solve(lhs + ridge[:, None, None] * np.eye(3), rhs)[..., 0].T
    shape = np.stack([a, b / 2, b / 2, c], -1).reshape(-1, 2, 2)
    return basis @ shape @ basis.transpose(0, 2, 1)


def descriptors(xyz, scales):
    import open3d as o3d

    points = np.ascontiguousarray(xyz, np.float64)
    cloud = o3d.core.Tensor.from_numpy(points)
    index = o3d.core.nns.NearestNeighborSearch(cloud)
    index.knn_index()
    neighbors = index.knn_search(cloud, max(scales))[0].numpy()
    frames = [local_frame(points, neighbors[:, :k]) for k in scales]
    reference = frames[len(scales) // 2][0]
    normals, surfaces, roughness, consistency = [], [], [], []
    for k, (normal, basis, rho) in zip(scales, frames):
        normal = np.where(dot(normal, reference)[:, None] < 0, -normal, normal)
        idx = neighbors[:, :k]
        normals.append(normal)
        surfaces.append(fit_surface(points[idx] - points[:, None], basis, normal))
        roughness.append(rho)
        consistency.append(np.abs(dot(normal[:, None], normal[idx])).mean(1))

    # Average operators in world coordinates before diagonalizing in the common tangent plane.
    n = unit(np.mean(normals, axis=0))
    axis = np.eye(3)[np.argmin(np.abs(n), axis=-1)]
    t = unit(np.cross(n, axis))
    plane = np.stack([t, np.cross(n, t)], axis=2)
    curvature, rotation = np.linalg.eigh(plane.transpose(0, 2, 1) @ np.mean(surfaces, 0) @ plane)
    e1 = (plane @ rotation)[:, :, 0]
    lead = np.take_along_axis(e1, np.abs(e1).argmax(1)[:, None], axis=1)
    e1 = np.where(lead < 0, -e1, e1)
    frame = np.stack([e1, np.cross(n, e1), n], -1)
    h = np.column_stack([n, curvature, np.mean(roughness, 0), np.mean(consistency, 0)])
    return h.astype("f"), frame.astype("f")


def normals_for_synthesis(points):
    p = points.astype(np.float64)
    idx = cKDTree(p).query(p, k=min(32, len(p)))[1]
    return local_frame(p, idx)[0].astype("f")


def perturb(xyz, normals, kind, rng):
    seed = rng.integers(len(xyz))
    offsets = xyz - xyz[seed]
    d2 = dot(offsets, offsets)
    k = min(int(rng.integers(32, 129)), len(xyz))
    region = np.argpartition(d2, k - 1)[:k]
    weight = np.exp(-d2[region] / max(2 * d2[region].mean(), 1e-12))
    out = xyz.copy()
    mask = np.zeros(len(xyz), np.float32)
    mask[region] = 1
    if kind in ("bulge", "sink"):
        alpha = rng.uniform(0.01, 0.04) * (1 if kind == "bulge" else -1)
        out[region] += alpha * weight[:, None] * normals[region]
    elif kind == "crack":
        tangent = unit(np.cross(normals[seed], rng.normal(size=3)))
        band = np.abs(offsets[region] @ tangent) < rng.uniform(0.005, 0.015)
        affected = region[band]
        out[affected] -= rng.uniform(0.01, 0.03) * normals[affected]
    elif kind == "hole":
        removed = d2 < rng.uniform(0.01, 0.04) ** 2
        remaining = np.flatnonzero(~removed)
        if not len(remaining):
            raise ValueError("Degenerate point cloud")
        out[removed] = xyz[rng.choice(remaining, removed.sum())]
        mask[removed] = 0
        if not mask.any():
            rim = remaining[np.argsort(d2[remaining])[:k]]
            mask[rim] = 1
    elif kind == "deformation":
        affine = rng.normal(0, 0.03, size=(3, 3))
        out[region] += weight[:, None] * (offsets[region] @ affine.T)
    else:
        raise ValueError(kind)
    return out, mask
