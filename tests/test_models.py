from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from sgdnet.config import Config
from sgdnet.data import Clouds, Sample
from sgdnet.student import Student, discrepancy
from sgdnet.teacher import SemanticTeacher, segmentation_loss


@pytest.fixture
def tiny(tmp_path):
    cfg = Config(
        str(tmp_path),
        str(tmp_path / "results"),
        points=128,
        patches=16,
        patch_size=12,
        widths=[16, 24, 32, 48],
        workers=0,
        neighbors=8,
        chunk=32,
        cache=str(tmp_path / "cache"),
    )
    path = tmp_path / "normal.npy"
    np.save(path, np.random.default_rng(5).normal(size=(180, 3)).astype("f"))
    return cfg, [Sample(path, "cap0")]


@pytest.mark.parametrize("mode", ["none", "concat", "isotropic", "anisotropic"])
def test_student(tiny, mode):
    cfg, samples = tiny
    cfg.geometry = mode
    batch = default_collate([Clouds(samples, ["cap0"], cfg, "student")[0]])
    model = Student(cfg)
    assert model(batch, dense=False).shape == (1, 32, 512)
    out = model(batch)
    assert out.shape == (1, 128, 512)
    assert torch.allclose(discrepancy(out, 2 * out), torch.zeros(1, 128), atol=1e-6)
    target = torch.randn_like(out)
    loss = discrepancy(target, out).mean()
    loss.backward()
    assert torch.isfinite(model.stages[0].reduce.weight.grad).all()
    if mode == "anisotropic":
        assert model.branches[0].gamma.weight.grad.norm() > 0
        with torch.no_grad():
            for branch in model.branches:
                branch.gamma.weight.normal_(std=0.01)
        model.zero_grad()
        discrepancy(target, model(batch)).mean().backward()
        assert model.branches[-1].bias[0].weight.grad.norm() > 0


def test_paired_sampling(tiny):
    cfg, samples = tiny
    data = Clouds(samples, ["cap0"], cfg, "teacher", augment=True)
    a = data[0]
    assert a["mask"][0].sum() == 0 and a["mask"][1].sum() > 0
    assert np.array_equal(a["xyz"], data[0]["xyz"])
    data.epoch.fill_(1)
    assert not np.array_equal(a["xyz"], data[0]["xyz"])


@pytest.mark.skipif(not Path("weights/ulip2.pt").exists(), reason="ULIP-2 weights missing")
def test_official_checkpoint(tiny):
    cfg, samples = tiny
    teacher = SemanticTeacher(cfg, ["cap0", "cup0"])
    batch = default_collate([Clouds(samples, ["cap0"], cfg, "teacher", augment=True)[0]])
    batch = {key: value.flatten(0, 1) for key, value in batch.items()}
    sem, target = teacher(batch)
    assert target.shape == (2, 128, 512) and sem.shape == (2, 128)
    segmentation_loss(sem, batch["mask"], cfg).backward()
    assert all(p.grad is None for p in teacher.ulip.parameters())
    assert not teacher.ulip.training
    for param in [
        teacher.context,
        teacher.category,
        teacher.instance.weight,
        *(layer[0].weight for layer in teacher.adapters),
    ]:
        assert param.grad.norm() > 0
    teacher.eval()
    with torch.no_grad():
        assert torch.allclose(teacher(batch)[0], sem, atol=1e-6)
