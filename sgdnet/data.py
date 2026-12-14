import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from .geometry import descriptors, normals_for_synthesis, perturb
from .spatial import hierarchy, patch_layout

CLOUD_TYPES = {".pcd", ".ply", ".xyz", ".txt", ".asc", ".npy", ".npz"}


@dataclass(frozen=True)
class Sample:
    path: Path
    category: str
    gt: Path | None = None
    split: str = "train"

    @property
    def name(self):
        return f"{self.category}/{self.split}/{self.path.name}"


def files(folder):
    return sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in CLOUD_TYPES and not p.name.startswith(".")
    )


def discover(cfg):
    root = Path(cfg.root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")
    folders = {p.name.lower(): p for p in root.iterdir() if (p / "train").is_dir()}
    names = cfg.categories or sorted(folders)
    if not names or len(set(names)) != len(names) or not set(cfg.holdout) < set(names):
        raise ValueError("Check categories and held-out class names")
    train, candidates, test = [], [], []
    rng = np.random.default_rng(cfg.seed)
    for category in names:
        if category.lower() not in folders:
            raise FileNotFoundError(root / category / "train")
        folder = folders[category.lower()]
        if category not in cfg.holdout:
            paths = files(folder / "train")
            if not paths:
                raise ValueError(f"No normal training samples in {folder}")
            rng.shuffle(paths)
            train.append(Sample(paths[0], category))
            candidates.extend(Sample(p, category) for p in paths[1:])
        if cfg.holdout and category not in cfg.holdout:
            continue
        gt = {
            p.stem.lower(): p
            for sub in folder.iterdir()
            if sub.name.lower() in ("gt", "ground_truth")
            for p in files(sub)
        }
        paths = files(folder / "test")
        for p in paths:
            mask = gt.pop(p.stem.lower(), None)
            test.append(Sample(p, category, mask, "test"))
        test.extend(Sample(p, category, p, "test") for p in gt.values())
    if not candidates:
        raise ValueError("Calibration needs at least one extra normal scan")
    rng.shuffle(candidates)
    count = min(len(candidates), max(1, round((len(train) + len(candidates)) * cfg.calibration)))
    train.extend(candidates[count:])
    return list(names), train, candidates[:count], test


def read_array(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with path.open() as stream:
        delimiter = "," if "," in stream.readline() else None
    return np.loadtxt(path, delimiter=delimiter, ndmin=2, dtype=np.float64)


def read_cloud(path):
    suffix = path.suffix.lower()
    if suffix in (".pcd", ".ply"):
        import open3d as o3d

        pc = o3d.io.read_point_cloud(str(path))
        return np.asarray(pc.points).copy(), None
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return z["xyz"], z.get("mask")
    arr = read_array(path)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected XYZ columns in {path}")
    return arr[:, :3], arr[:, -1] if arr.shape[1] in (4, 7) else None


def sample_cloud(sample, count, seed):
    xyz, mask = read_cloud(sample.path)
    if sample.gt is not None and sample.gt != sample.path:
        annotation = read_array(sample.gt)
        if annotation.ndim == 2 and annotation.shape[1] >= 4:
            coords = annotation[:, :3]
            if coords.shape == xyz.shape and np.allclose(coords, xyz, rtol=0, atol=1e-6):
                mask = annotation[:, -1]
            else:
                distance, matched = cKDTree(coords).query(xyz)
                if distance.max() > 1e-3 * np.linalg.norm(np.ptp(xyz, axis=0)):
                    raise ValueError(f"Annotation does not match cloud: {sample.gt}")
                mask = annotation[matched, -1]
        else:
            mask = annotation.ravel()
    if mask is None:
        normal = re.search(r"good|(?<!ab)normal|positive|prototype|template", sample.path.stem.lower())
        if (
            sample.split == "test"
            and not normal
            and sample.path.parent.name.lower() not in ("good", "normal")
        ):
            raise ValueError(f"Missing mask for {sample.path}")
        mask = np.zeros(len(xyz))
    mask = np.asarray(mask).reshape(-1)
    if len(mask) != len(xyz) or not len(xyz) or not np.isfinite(mask).all() or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid cloud or mask in {sample.path}")
    mask = (mask > 0.5).astype("f")
    label = int(mask.any())
    if sample.split == "train" and label:
        raise ValueError(f"Anomaly in normal split: {sample.path}")
    xyz = np.asarray(xyz, np.float64)
    center = xyz.mean(axis=0)
    xyz = xyz - center
    scale = np.linalg.norm(xyz, axis=1).max()
    if scale < 1e-10:
        raise ValueError(f"Degenerate cloud in {sample.path}")
    identity = sample.name.replace("/predict/", "/test/")
    key = int.from_bytes(hashlib.blake2s(identity.encode(), digest_size=4).digest(), "little")
    rng = np.random.default_rng([seed, key])
    ids = rng.choice(len(xyz), min(count, len(xyz)), replace=False)
    if count > len(ids):
        ids = np.concatenate((ids, rng.choice(len(xyz), count - len(ids))))
    return dict(
        xyz=(xyz[ids] / scale).astype("f"),
        mask=mask[ids],
        label=np.int64(label),
        index=ids,
        center=center,
        scale=np.float64(scale),
    )


def prepare(sample, cfg, stage):
    item = sample_cloud(sample, cfg.points, cfg.seed)
    xyz = item["xyz"]
    if stage == "teacher":
        item["normals"] = normals_for_synthesis(xyz)
    if stage == "student":
        if cfg.geometry != "none":
            item["h"], item["frame"] = descriptors(xyz, cfg.scales)
        item.update(hierarchy(xyz, cfg))
    item.update(patch_layout(xyz, cfg))
    return item


class Clouds(Dataset):
    def __init__(self, samples, names, cfg, stage, augment=False):
        self.samples, self.cfg, self.stage = samples, cfg, stage
        self.class_ids = {name: i for i, name in enumerate(names)}
        self.augment = augment
        self.epoch = torch.zeros((), dtype=torch.long).share_memory_()

    def __len__(self):
        return len(self.samples)

    def cached(self, sample):
        c = self.cfg
        if not c.cache or sample.split != "train":
            return prepare(sample, c, self.stage)
        key = (
            "v1",
            self.stage,
            str(sample.path.resolve()),
            sample.path.stat().st_mtime_ns,
            c.seed,
            c.points,
            c.patches,
            c.patch_size,
            c.neighbors,
            c.scales,
            c.geometry,
        )
        digest = hashlib.blake2b(repr(key).encode(), digest_size=16).hexdigest()
        path = Path(c.cache) / f"{digest}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                return {k: v[()] if v.ndim == 0 else v for k, v in data.items()}
        item = prepare(sample, c, self.stage)
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(temp, **item)
        temp.replace(path)
        return item

    def __getitem__(self, i):
        sample = self.samples[i]
        item = self.cached(sample)
        item.update(cls=self.class_ids[sample.category], name=sample.name)
        if not self.augment:
            return item
        rng = np.random.default_rng([self.cfg.seed, int(self.epoch), i])
        kind = rng.choice(self.cfg.defects)
        xyz, mask = perturb(item["xyz"], item.pop("normals"), kind, rng)
        fake = dict(xyz=xyz, mask=mask, cls=item["cls"], **patch_layout(xyz, self.cfg))
        return {key: np.stack([item[key], val]) for key, val in fake.items()}
