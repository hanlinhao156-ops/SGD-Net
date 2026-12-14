import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .spatial import gather, upsample


def chunked(fn, size, recompute, shared, *arrays):
    outputs = []
    for start in range(0, arrays[0].size(1), size):
        args = (*shared, *(x[:, start : start + size] for x in arrays))
        if recompute and torch.is_grad_enabled():
            outputs.append(checkpoint(fn, *args, use_reentrant=False))
        else:
            outputs.append(fn(*args))
    return torch.cat(outputs, dim=1)


class ResidualMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class PointMLPStage(nn.Module):
    def __init__(self, din, dim, cfg):
        super().__init__()
        self.chunk, self.recompute = cfg.chunk, cfg.checkpoint_blocks
        hidden = min(64, dim // 2)
        self.reduce = nn.Linear(din, hidden)
        self.alpha = nn.Parameter(torch.ones(hidden))
        self.beta = nn.Parameter(torch.zeros(hidden))
        self.pre = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), ResidualMLP(hidden))
        self.post = nn.Sequential(nn.Linear(hidden, dim), ResidualMLP(dim), nn.LayerNorm(dim))

    def pool(self, source, center, idx):
        relative = gather(source, idx) - center[:, :, None]
        rms = relative.float().square().mean((-2, -1), keepdim=True).add(1e-6).sqrt()
        local = self.alpha * (relative / rms) + self.beta
        group = torch.cat([local, center[:, :, None].expand_as(local)], -1)
        return self.pre(group).max(2).values

    def forward(self, x, centers, idx):
        source = self.reduce(x)
        anchor = source if centers is None else gather(source, centers)
        pooled = chunked(self.pool, self.chunk, self.recompute, (source,), anchor, idx)
        return self.post(pooled)


class GeometricBranch(nn.Module):
    def __init__(self, previous, dim, cfg):
        super().__init__()
        self.heads = 4
        self.chunk, self.recompute = cfg.chunk, cfg.checkpoint_blocks
        self.query = nn.Linear(previous, dim) if previous != dim else nn.Identity()
        self.phi = nn.Linear(dim, dim)
        self.bias = None
        if cfg.geometry == "anisotropic":
            self.bias = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 1))
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * dim, dim)
        )
        self.gamma = nn.Linear(dim, dim)
        self.beta = nn.Linear(dim, dim)
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def attend(self, kv, xyz, query, center, frame, kappa, idx):
        b, n, dim = query.shape
        width = dim // self.heads
        neighbors = gather(kv, idx).reshape(b, n, -1, self.heads, width)
        q = query.reshape(b, n, self.heads, width)
        logits = torch.einsum("bnhd,bnkhd->bnkh", q, neighbors) * width**-0.5
        if self.bias is not None:
            delta = gather(xyz, idx) - center[:, :, None]
            local = delta @ frame
            r = torch.cat([local[..., :2] * kappa.abs()[:, :, None], local[..., 2:]], -1)
            logits = logits + self.bias(r)
        weights = logits.float().softmax(dim=2).to(kv.dtype)
        return torch.einsum("bnkh,bnkhd->bnhd", weights, neighbors).reshape(b, n, dim)

    def forward(self, x, g, xyz, frame, kappa, idx):
        q = self.query(g)
        attended = chunked(
            self.attend, self.chunk, self.recompute, (self.phi(x), xyz), q, xyz, frame, kappa, idx
        )
        g = self.ffn(q + attended)
        return self.gamma(g) * x + self.beta(g), g


class Student(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg.geometry
        self.stages = nn.ModuleList()
        self.branches = nn.ModuleList()
        din = 10 if self.mode == "concat" else 3
        if self.mode in ("isotropic", "anisotropic"):
            self.embed = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 512))
        previous = 512
        for dim in cfg.widths:
            self.stages.append(PointMLPStage(din, dim, cfg))
            if self.mode in ("isotropic", "anisotropic"):
                self.branches.append(GeometricBranch(previous, dim, cfg))
            din = previous = dim
        self.projection = nn.Identity() if din == 512 else nn.Linear(din, 512)

    def forward(self, batch, dense=True):
        xyz = x = batch["xyz"]
        if self.mode == "concat":
            x = torch.cat([x, batch["h"]], -1)
        if self.branches:
            g = self.embed(batch["h"])
            frame, kappa = batch["frame"], batch["h"][..., 3:5]
        centers = (None, batch["first"], None, batch["second"])
        full, half, quarter = batch["full_nn"], batch["half_nn"], batch["quarter_nn"]
        for i, (stage, ids, source_nn, target_nn) in enumerate(
            zip(self.stages, centers, (full, full, half, half), (full, half, half, quarter))
        ):
            groups = source_nn if ids is None else gather(source_nn, ids)
            x = stage(x, ids, groups)
            if self.branches:
                if ids is not None:
                    xyz, frame, kappa, g = (gather(z, ids) for z in (xyz, frame, kappa, g))
                x, g = self.branches[i](x, g, xyz, frame, kappa, target_nn)
        x = self.projection(x)
        return upsample(x, batch["s_idx"], batch["s_w"]) if dense else x


def discrepancy(teacher, student):
    t, s = (F.normalize(x.float(), dim=-1) for x in (teacher, student))
    return (t - s).square().sum(-1)
