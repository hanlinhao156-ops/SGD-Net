from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def fit_weight(semantic, geometric, target):
    x = np.column_stack((semantic.ravel(), geometric.ravel())).astype(np.float64)
    y = target.ravel().astype(np.float64)
    if not 0 < y.mean() < 1:
        raise ValueError("Learned fusion requires both normal and synthetic points")
    weight = np.where(y > 0, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))

    def objective(params):
        w, b = params[:2], params[2]
        z = np.sum(x * w, axis=1) + b
        loss = (weight * (np.logaddexp(0, z) - y * z)).sum() + 1e-5 * np.sum(w * w)
        err = weight * (expit(z) - y)
        grad = np.r_[(x * err[:, None]).sum(0) + 2e-5 * w, err.sum()]
        return loss, grad

    fit = minimize(objective, [1.0, 1.0, 0.0], jac=True, bounds=[(0, None), (0, None), (None, None)])
    a, b = fit.x[:2]
    return float(a / (a + b)) if a + b > 0 else 0.5


def cauchy_statistic(reference, scores):
    n = len(reference)
    cdf = np.searchsorted(reference, scores, side="right") / n
    # Keep both empirical endpoints inside the finite range of tan.
    cdf = cdf.clip(0.5 / n, 1 - 0.5 / n)
    return np.tan(np.pi * (cdf - 0.5))


def fuse(sem, geo, mode, calibration=None, weight=0.5):
    if mode == "semantic":
        return sem
    if mode == "geometric":
        return geo
    if mode == "mean":
        return (sem + geo) / 2
    if mode == "learned":
        weight = float(calibration["weight"])
    elif mode == "cauchy":
        sem = cauchy_statistic(calibration["sem"], sem)
        geo = cauchy_statistic(calibration["geo"], geo)
    else:
        raise ValueError(mode)
    return weight * sem + (1 - weight) * geo


def auroc(labels, scores):
    y = np.asarray(labels, bool).ravel()
    s = np.asarray(scores).ravel()
    if not np.isfinite(s).all() or y.shape != s.shape:
        raise ValueError("Invalid scores or labels")
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return None
    ranks = rankdata(s, method="average")
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


class Metrics:
    def __init__(self):
        self.groups = defaultdict(list)

    def add(self, category, label, mask, score):
        self.groups[category].append((label, mask, score))

    def report(self):
        if not self.groups:
            raise ValueError("No test samples found")
        result = {}
        for category, items in self.groups.items():
            labels, masks, scores = zip(*items)
            result[category] = {
                "objects": len(items),
                "O-ROC": auroc(labels, np.max(scores, axis=1)),
                "P-ROC": auroc(masks, scores),
            }
        mean = {}
        for key in ("O-ROC", "P-ROC"):
            values = [r[key] for r in result.values() if r[key] is not None]
            mean[key] = float(np.mean(values)) if values else None
        return {"classes": result, "mean": mean}


def save_map(path, batch, i, sem, geo, score):
    path.parent.mkdir(exist_ok=True, parents=True)
    arrays = {k: batch[k][i].numpy() for k in ("index", "xyz", "center", "scale", "mask", "label")}
    arrays["xyz"] = arrays["xyz"] * arrays["scale"] + arrays["center"]
    arrays.update(semantic=sem, score=score, object_score=score.max())
    if geo is not None:
        arrays["geometric"] = geo
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    quantile = rankdata(score) / len(score)
    rgb = np.clip(1.5 - np.abs(4 * quantile[:, None] - np.array([3, 2, 1])), 0, 1)
    header = (
        f"ply\nformat ascii 1.0\nelement vertex {len(score)}\nproperty float x\nproperty float y\n"
        "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header"
    )
    np.savetxt(
        path.with_suffix(".ply"),
        np.c_[arrays["xyz"], rgb * 255],
        header=header,
        comments="",
        fmt="%.8g %.8g %.8g %d %d %d",
    )
