from pathlib import Path

import numpy as np
import pytest

from sgdnet.config import Config
from sgdnet.data import Sample, discover, sample_cloud
from sgdnet.scoring import Metrics, auroc, fit_weight, fuse
from sgdnet.train import lr_factor


def test_split_and_alignment(tmp_path):
    rng = np.random.default_rng(27)
    points = rng.normal(size=(300, 3))
    y = (points[:, 1] > 0).astype(int)
    for name in ("bag0", "cap0", "cup0"):
        for folder in ("train", "test", "GT"):
            (tmp_path / name / folder).mkdir(parents=True)
        for i in range(4):
            np.save(tmp_path / name / "train" / f"{i}.npy", points + i)
        np.save(tmp_path / name / "test" / "broken0.npy", points)
        annotation = np.column_stack([points, y])[::-1]
        np.savetxt(tmp_path / name / "GT" / "broken0.txt", annotation, delimiter=",")
    cfg = Config(str(tmp_path), "run", holdout=["cup0"])
    names, train, cal, test = discover(cfg)
    assert names == ["bag0", "cap0", "cup0"]
    assert len(train) == 7 and len(cal) == 1 and len(test) == 1
    assert not set(train).intersection(cal)
    assert not any(p.category == "cup0" for p in train + cal)
    sample = sample_cloud(test[0], 256, 10)
    pred = sample_cloud(Sample(test[0].path, "cup0", split="predict"), 256, 10)
    assert np.array_equal(sample["index"], pred["index"])
    assert np.array_equal(sample["mask"], y[sample["index"]])
    assert np.allclose(
        sample["xyz"] * sample["scale"] + sample["center"], points[sample["index"]], atol=1e-6
    )


def test_training_mask_rejected(tmp_path):
    path = Path(tmp_path / "anomaly.npz")
    np.savez(path, xyz=np.ones((100, 3)), mask=np.ones(100))
    with pytest.raises(ValueError, match="Anomaly in normal"):
        sample_cloud(Sample(path, "cap0"), 64, 0)


def test_roc_ties_and_macro():
    assert auroc([1, 0, 1], [3.0, 3.0, 4.0]) == 0.75
    assert auroc([1], [0]) is None
    meter = Metrics()
    for category, scores in [("a", [0.2, 0.8]), ("b", [0.8, 0.2])]:
        meter.add(category, 0, [0, 0], [scores[0], 0])
        meter.add(category, 1, [1, 0], [scores[1], 0])
    assert meter.report()["mean"]["O-ROC"] == 0.5


def test_fusion():
    ref = {"sem": np.arange(10), "geo": np.arange(10)}
    x = np.array([-2.0, 2.0, 4.0, 8.0, 10.0])
    y = np.full_like(x, 4)
    fused = fuse(x, y, "cauchy", ref)
    assert np.isfinite(fused).all() and (np.diff(fused) > 0).all()
    assert fused[2] == 0
    assert np.isclose(fused[1], 0.5 * np.tan(-0.2 * np.pi))
    assert fit_weight(np.array([0.0, 0.0, 1.0, 1.0]), np.ones(4), np.array([0, 0, 1, 1])) > 0.95


def test_schedule():
    factors = [lr_factor(i, 100, 5) for i in range(100)]
    assert factors[:5] == [0.2, 0.4, 0.6, 0.8, 1]
    assert np.all(np.diff(factors[5:]) < 0)
