import argparse
import csv
import json
import statistics
import subprocess
import sys
from dataclasses import replace

from .config import DEFECTS, Config


def variants(cfg):
    yield "repeat", {f"seed{s}": dict(seed=s) for s in range(cfg.seed, cfg.seed + 3)}
    yield (
        "core",
        {
            "frozen": dict(head="frozen", fusion="semantic"),
            "adapted": dict(fusion="semantic"),
            "backbone": dict(geometry="none", fusion="mean"),
            "mean": dict(fusion="mean"),
            "full": {},
        },
    )
    yield "prompts", {k: dict(prompt=k) for k in ("instance", "category", "both")}
    yield "geometry", {k: dict(geometry=k) for k in ("none", "concat", "isotropic", "anisotropic")}
    yield (
        "defects",
        {
            "all": {},
            **{f"without_{kind}": dict(defects=[k for k in DEFECTS if k != kind]) for kind in DEFECTS},
        },
    )
    yield "context", {f"n{n}": dict(context=n) for n in (2, 4, 6, 8, 12)}
    yield "scales", {f"k{k}": dict(scales=[k]) for k in (16, 24, 32, 48, 64)}
    yield "loss", {f"focal{f}": dict(focal=f, dice=round(1 - f, 1)) for f in (0.1, 0.2, 0.3, 0.5, 0.7)}
    yield (
        "language",
        {
            f"{key}_{head}": dict(head=head, fusion="semantic", holdout=held)
            for key, held in [("standard", []), ("cross", cfg.categories[len(cfg.categories) // 2 :])]
            for head in ("binary", "shuffled", "text")
        },
    )
    yield "fusion", {"all": dict(fusion="learned")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite")
    parser.add_argument("-c", "--config", default="configs/real3d.yaml")
    parser.add_argument("-o", "--override", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = Config.read(args.config, args.override)
    suites = dict(variants(cfg))
    if args.suite not in suites:
        parser.error(f"Choose one of {', '.join(suites)}")
    output = cfg.run / args.suite
    rows = []
    for name, params in suites[args.suite].items():
        run = replace(cfg, output=str(output / name), **params)
        print(name, params, flush=True)
        if args.dry_run:
            continue
        run.run.mkdir(exist_ok=True, parents=True)
        path = run.run / "experiment.yaml"
        run.save(path)
        cmd = [sys.executable, "-m", "sgdnet", "run", "-c", str(path)]
        if args.resume:
            cmd.append("--resume")
        subprocess.run(cmd, check=True)
        results = json.loads((run.run / "metrics.json").read_text())
        for mode, report in results.items():
            rows.append([name, mode, report["mean"]["O-ROC"], report["mean"]["P-ROC"]])
    if not rows:
        return
    if args.suite == "repeat":
        for mode in sorted({r[1] for r in rows}):
            scores = [r[2:] for r in rows if r[1] == mode]
            for key, fn in [("mean", statistics.mean), ("std", statistics.stdev)]:
                rows.append([key, mode, *(fn(v) if None not in v else None for v in zip(*scores))])
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "fusion", "O-ROC", "P-ROC"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
