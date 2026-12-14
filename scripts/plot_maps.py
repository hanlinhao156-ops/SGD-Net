import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def project(xyz, azimuth, elevation):
    a, e = np.radians([azimuth, elevation])
    right = np.array([-np.sin(a), np.cos(a), 0])
    front = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    basis = np.stack([right, np.cross(front, right), front])
    return np.einsum("ni,ji->nj", xyz - xyz.mean(0), basis)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("maps.png"))
    parser.add_argument("--azimuth", type=float, default=-60)
    parser.add_argument("--elevation", type=float, default=25)
    args = parser.parse_args()
    n = len(args.files)
    fig, axes = plt.subplots(2, n, squeeze=False, figsize=(3 * n + 0.8, 5.6), layout="constrained")
    for column, file in enumerate(args.files):
        with np.load(file) as data:
            view = project(data["xyz"], args.azimuth, args.elevation)
            order = view[:, 2].argsort()
            x, y = view[order, :2].T
            mask = data["mask"][order].astype(bool)
            raw = data["score"][order]
        low, high = np.quantile(raw, [0.5, 0.999])
        scores = np.clip((raw - low) / max(high - low, 1e-9), 0, 1)
        top, bottom = axes[:, column]
        top.set_title(file.stem, fontsize=10)
        top.scatter(x, y, c=np.where(mask, "#D33927", "#AAC4D8"), s=1.8, linewidths=0)
        heat = bottom.scatter(x, y, c=scores, cmap="turbo", s=1.8, vmin=0, vmax=1, linewidths=0)
        for ax in (top, bottom):
            radius = max(np.ptp(x), np.ptp(y)) * 0.55
            ax.set_xlim((x.min() + x.max()) / 2 + np.array([-radius, radius]))
            ax.set_ylim((y.min() + y.max()) / 2 + np.array([-radius, radius]))
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    axes[0, 0].set_ylabel("Ground truth")
    axes[1, 0].set_ylabel("Anomaly score")
    fig.colorbar(heat, ax=axes[1, :], shrink=0.7, aspect=15, ticks=[0, 0.5, 1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
