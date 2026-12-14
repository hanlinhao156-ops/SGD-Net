import json
import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Clouds
from .student import discrepancy
from .teacher import segmentation_loss


def device_for(cfg):
    if cfg.device != "auto":
        return torch.device(cfg.device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader(dataset, batch_size, workers, shuffle=False):
    generator = torch.Generator().manual_seed(dataset.cfg.seed)
    return DataLoader(
        dataset,
        batch_size,
        shuffle=shuffle,
        num_workers=workers,
        generator=generator,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=1 if workers else None,
    )


def to_device(batch, device, start=0, end=None):
    return {
        k: v[start:end].to(device, non_blocking=device.type == "cuda")
        for k, v in batch.items()
        if torch.is_tensor(v) and k not in ("scale", "center", "index", "label")
    }


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return (1 + math.cos(math.pi * progress)) / 2


def precision(cfg, device):
    enabled = cfg.amp and device.type == "cuda"
    dtype = torch.bfloat16 if enabled and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype, enabled=enabled)


def atomic_save(obj, path):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_model(path, model, cfg, names, *, resume=False):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    teacher = path.stem == "teacher"
    keys = ["points", "patches", "patch_size", "head", "prompt", "context", "holdout"]
    if not teacher:
        keys += ["geometry", "widths", "neighbors", "scales"]
    if resume:
        keys += [
            "seed",
            "batch",
            "calibration",
            "warmup",
            "root",
            "defects",
            "focal",
            "dice",
            f"{path.stem}_epochs",
            f"{path.stem}_lr",
            f"{path.stem}_decay",
        ]
    changed = [k for k in keys if ckpt["config"][k] != getattr(cfg, k)]
    if names != ckpt["classes"] or changed:
        raise ValueError(f"Incompatible checkpoint {path}. Check categories and {changed}")
    if teacher:
        model.load_adapted(ckpt["model"])
    else:
        model.load_state_dict(ckpt["model"])
    return ckpt


def train_stage(cfg, names, samples, teacher, device, student=None, resume=False):
    first = student is None
    stage = "teacher" if first else "student"
    if first and cfg.head == "frozen":
        return
    if not first:
        teacher.eval().requires_grad_(False)
    model = (teacher if first else student).train()
    path = cfg.run / f"{stage}.pt"
    dataset = Clouds(samples, names, cfg, stage, augment=first)
    batches = loader(dataset, cfg.batch // 2 if first else cfg.batch, cfg.workers, shuffle=True)
    batches.sampler.generator = torch.Generator()
    epochs = cfg.teacher_epochs if first else cfg.student_epochs
    lr = cfg.teacher_lr if first else cfg.student_lr
    decay = cfg.teacher_decay if first else cfg.student_decay
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=decay)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=cfg.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported()
    )
    start = 0
    if resume and path.exists():
        state = load_model(path, model, cfg, names, resume=True)
        opt.load_state_dict(state["optimizer"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start = state["epoch"]
        del state
    if start >= epochs:
        return
    steps = len(batches)
    log_path = cfg.run / f"{stage}.jsonl"
    for epoch in range(start, epochs):
        start_time = time.monotonic()
        seed = cfg.seed + (0 if first else 100000) + epoch
        seed_all(seed)
        batches.sampler.generator.manual_seed(seed)
        dataset.epoch.fill_(epoch)
        running, seen = 0.0, 0
        for step, batch in enumerate(batches):
            if first:
                batch = {k: v.flatten(0, 1) for k, v in batch.items()}
            count = len(batch["xyz"])
            factor = lr_factor(epoch * steps + step, epochs * steps, min(epochs, cfg.warmup) * steps)
            opt.param_groups[0]["lr"] = lr * factor
            opt.zero_grad(set_to_none=True)
            for i in range(0, count, cfg.micro_batch):
                x = to_device(batch, device, i, i + cfg.micro_batch)
                size = len(x["xyz"])
                with precision(cfg, device):
                    if first:
                        pred, _ = teacher(x, features=False)
                        loss = segmentation_loss(pred, x["mask"], cfg)
                    else:
                        with torch.no_grad():
                            _, target = teacher(x, scores=False)
                        loss = discrepancy(target, student(x)).mean()
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise FloatingPointError(
                        f"{stage} epoch {epoch + 1}, batch {step + 1}: non-finite loss"
                    )
                scaler.scale(loss * (size / count)).backward()
                running += value * size
                seen += size
            scaler.step(opt)
            scaler.update()
        record = dict(
            stage=stage,
            epoch=epoch + 1,
            loss=running / seen,
            lr=lr * factor,
            seconds=round(time.monotonic() - start_time, 3),
        )
        print(json.dumps(record), flush=True)
        with log_path.open("w" if epoch == 0 else "a") as log:
            log.write(json.dumps(record) + "\n")
        state = dict(
            epoch=epoch + 1,
            config=asdict(cfg),
            classes=names,
            model=model.adapted_state() if first else model.state_dict(),
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),
        )
        atomic_save(state, path)
