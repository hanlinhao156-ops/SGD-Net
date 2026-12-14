import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from sgdnet.__main__ import load_checkpoint, run
from sgdnet.config import Config
from sgdnet.student import Student


@pytest.mark.parametrize("name", ["cap0_t100_s200", "shapenet40_t1_s1"])
def test_packaged_weights(tmp_path, name):
    state = load_checkpoint(Path("checkpoints") / name)
    cfg = Config.from_dict(dict(state["config"], output=str(tmp_path)))
    Student(cfg).load_state_dict(state["student"], strict=True)
    assert len(cfg.categories) == state["teacher"]["context"].shape[0]
    assert set(state["calibration"]) == {"sem", "geo"}
    for values in state["calibration"].values():
        assert values.ndim == 1 and len(values) % cfg.points == 0
        assert torch.isfinite(values).all() and torch.all(values[1:] >= values[:-1])


@pytest.mark.skipif(not Path("weights/ulip2.pt").exists(), reason="ULIP-2 weights missing")
def test_two_stage_pipeline(tmp_path):
    cfg = Config(
        root=str(tmp_path / "data"),
        output=str(tmp_path / "run"),
        cache=str(tmp_path / "cache"),
        points=128,
        patches=16,
        patch_size=8,
        neighbors=8,
        widths=[16, 32, 48, 64],
        device="cpu",
        workers=0,
        micro_batch=2,
        teacher_epochs=1,
        student_epochs=1,
        warmup=0,
        seed=703,
    )
    rng = np.random.default_rng(cfg.seed)
    folder = Path(cfg.root) / "bowl"
    (folder / "train").mkdir(parents=True)
    (folder / "test").mkdir()
    for i in range(4):
        np.save(folder / "train" / f"{i}.npy", rng.normal(size=(140, 3)))
    for name, label in [("good", 0), ("dent", 1)]:
        xyz = rng.normal(size=(140, 3))
        mask = label * (xyz[:, 2] > 0.5)
        np.savez(folder / "test" / f"{name}.npz", xyz=xyz, mask=mask)
    args = Namespace(command="run", resume=False, maps=True)
    report = run(args, cfg)
    assert 0 <= report["cauchy"]["mean"]["O-ROC"] <= 1
    assert 0 <= report["cauchy"]["mean"]["P-ROC"] <= 1
    split = json.loads((cfg.run / "splits.json").read_text())
    assert set(split["train"]).isdisjoint(split["calibration"])
    with np.load(cfg.run / "calibration.npz") as ref:
        assert ref["sem"].shape == (128,) and ref["geo"].shape == (128,)
        assert (np.diff(ref["sem"]) >= 0).all()
    args.command = "predict"
    args.cloud = folder / "test" / "dent.npz"
    args.category = "bowl"
    args.save = cfg.run / "single"
    run(args, Config.read(cfg.run / "config.yaml"))
    with np.load(cfg.run / "maps/bowl/dent.npz") as ref, np.load(cfg.run / "single.npz") as pred:
        assert np.array_equal(pred["index"], ref["index"])
        assert np.isclose(pred["object_score"], ref["object_score"], rtol=0.001)
        assert np.allclose(pred["geometric"], ref["geometric"], atol=1e-5)
