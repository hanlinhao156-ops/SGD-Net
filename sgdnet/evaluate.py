import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from .data import Clouds, Sample, prepare
from .geometry import descriptors, normals_for_synthesis, perturb
from .scoring import Metrics, fit_weight, fuse, save_map
from .spatial import hierarchy, patch_layout
from .student import discrepancy
from .train import loader, precision, to_device


class Detector:
    def __init__(self, cfg, names, teacher, student, device, calibration=None):
        self.cfg, self.names, self.device = cfg, names, device
        self.calibration = calibration
        self.teacher = teacher.eval()
        self.student = student.eval() if student is not None else None
        self.stage = "student" if student is not None else "semantic"

    @torch.no_grad()
    def forward(self, batch):
        x = to_device(batch, self.device)
        with precision(self.cfg, self.device):
            sem, target = self.teacher(x, features=self.student is not None)
            geo = discrepancy(target, self.student(x)) if self.student is not None else None
        return sem.float().cpu().numpy(), None if geo is None else geo.cpu().numpy()

    def batches(self, samples):
        data = Clouds(samples, self.names, self.cfg, self.stage)
        yield from loader(data, self.cfg.micro_batch, self.cfg.workers)

    def learned_weight(self, train):
        rng = np.random.default_rng(self.cfg.seed)
        semantic, geometric, masks = [], [], []
        for sample in train:
            normal = prepare(sample, self.cfg, self.stage)
            p = normal["xyz"]
            xyz, mask = perturb(p, normals_for_synthesis(p), rng.choice(self.cfg.defects), rng)
            fake = dict(xyz=xyz, mask=mask, **patch_layout(xyz, self.cfg), **hierarchy(xyz, self.cfg))
            if self.cfg.geometry != "none":
                fake["h"], fake["frame"] = descriptors(xyz, self.cfg.scales)
            for item in (normal, fake):
                item["cls"] = self.names.index(sample.category)
                sem, geo = self.forward(default_collate([item]))
                semantic.append(sem)
                geometric.append(geo)
                masks.append(item["mask"])
        return fit_weight(np.concatenate(semantic), np.concatenate(geometric), np.stack(masks))

    def calibrate(self, samples, train):
        scores = [self.forward(b) for b in self.batches(samples)]
        sem, geo = zip(*scores)
        ref = {
            "sem": np.sort(np.concatenate(sem), axis=None),
            "geo": np.sort(np.concatenate(geo), axis=None),
        }
        if self.cfg.fusion == "learned":
            ref["weight"] = self.learned_weight(train)
        if not all(np.isfinite(v).all() for v in ref.values()):
            raise ValueError("Non-finite calibration scores")
        np.savez(self.cfg.run / "calibration.npz", **ref)
        print(f"Calibration: {len(samples)} scans, {len(ref['sem'])} points", flush=True)
        return ref

    def reference(self):
        if self.cfg.fusion not in ("cauchy", "learned"):
            return None
        if self.calibration is not None:
            return self.calibration
        with np.load(self.cfg.run / "calibration.npz") as data:
            return dict(data)

    def evaluate(self, samples, export=False):
        cfg = self.cfg
        reference = self.reference()
        modes = [cfg.fusion]
        if self.student is not None:
            modes = list(dict.fromkeys(modes + ["semantic", "geometric", "mean"]))
        if cfg.fusion == "learned":
            modes.extend(f"cauchy_{w}" for w in (0.3, 0.4, 0.5, 0.6, 0.7))
        results = {k: Metrics() for k in modes}
        objects = []
        for batch in self.batches(samples):
            sem, geo = self.forward(batch)
            if len(objects) // 100 < (len(objects) + len(sem)) // 100:
                print(f"Evaluating {len(objects) + len(sem)}/{len(samples)}", flush=True)
            labels, masks = batch["label"].numpy(), batch["mask"].numpy().copy()
            for mode, meter in results.items():
                rule, _, weight = mode.partition("_")
                scores = fuse(sem, geo, rule, reference, float(weight) if weight else cfg.sem_weight)
                for i, name in enumerate(batch["name"]):
                    category = self.names[int(batch["cls"][i])]
                    meter.add(category, labels[i], masks[i], scores[i])
                    if mode == cfg.fusion:
                        objects.append(
                            dict(name=name, label=int(labels[i]), score=float(scores[i].max()))
                        )
                        if export:
                            path = cfg.run / "maps" / category / Path(name).stem
                            save_map(path, batch, i, sem[i], None if geo is None else geo[i], scores[i])
        report = {mode: meter.report() for mode, meter in results.items()}
        for name, values in (("metrics", report), ("scores", objects)):
            (cfg.run / f"{name}.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
        print(json.dumps({mode: v["mean"] for mode, v in report.items()}, indent=2))
        return report

    def predict(self, cloud, category, output):
        sample = Sample(Path(cloud), category, split="predict")
        data = Clouds([sample], self.names, self.cfg, self.stage)
        batch = default_collate([data[0]])
        sem, geo = self.forward(batch)
        score = fuse(sem, geo, self.cfg.fusion, self.reference(), self.cfg.sem_weight)
        save_map(Path(output), batch, 0, sem[0], None if geo is None else geo[0], score[0])
        print(f"{cloud}  {score.max():.8g}")

    def profile(self, samples, repeat):
        from torch.utils.flop_counter import FlopCounterMode

        cfg = self.cfg
        size = min(cfg.micro_batch, len(samples))
        data = Clouds(samples[:size], self.names, cfg, self.stage)
        batch = default_collate([data[i] for i in range(size)])
        reference = self.reference()
        self.forward(batch)
        with FlopCounterMode(display=False) as counter:
            self.forward(batch)
        params = sum(
            p.numel()
            for model in (self.teacher, self.student)
            if model is not None
            for p in model.parameters()
        )
        text = sum(p.numel() for p in self.teacher.ulip.text.parameters())
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        clouds = batch["xyz"].numpy()
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            items = [{"xyz": xyz, "cls": int(cls)} for xyz, cls in zip(clouds, batch["cls"])]
            if self.student is not None and cfg.geometry != "none":
                for item in items:
                    item["h"], item["frame"] = descriptors(item["xyz"], cfg.scales)
            desc_end = time.perf_counter()
            for item in items:
                item.update(patch_layout(item["xyz"], cfg))
                if self.student is not None:
                    item.update(hierarchy(item["xyz"], cfg))
            batch = default_collate(items)
            group_end = time.perf_counter()
            sem, geo = self.forward(batch)
            fuse(sem, geo, cfg.fusion, reference, cfg.sem_weight)
            times.append([desc_end - start, group_end - desc_end, time.perf_counter() - group_end])
        desc, grouping, net = np.mean(times, axis=0) / size
        stats = dict(
            batch=size,
            parameters=params,
            excluding_text=params - text,
            counted_flops_per_scan=counter.get_total_flops() / size,
            descriptor_ms=desc * 1000,
            grouping_ms=grouping * 1000,
            model_and_fusion_ms=net * 1000,
            fps_from_resampled_xyz=1 / (desc + grouping + net),
        )
        if self.device.type == "cuda":
            stats["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(self.device)
        print(json.dumps(stats, indent=2))
        (cfg.run / "profile.json").write_text(json.dumps(stats, indent=2) + "\n")
