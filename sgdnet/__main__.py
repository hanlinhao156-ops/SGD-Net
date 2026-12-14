import argparse
import json
from pathlib import Path

from .config import Config


def load_checkpoint(path):
    import torch

    if path.is_dir():
        state = torch.load(path / "teacher.pt", map_location="cpu", weights_only=True)
        state["student"] = torch.load(path / "student.pt", map_location="cpu", weights_only=True)
        return state
    return torch.load(path, map_location="cpu", weights_only=True)


def run(args, cfg, checkpoint=None):
    from .data import discover
    from .evaluate import Detector
    from .student import Student
    from .teacher import SemanticTeacher
    from .train import device_for, load_model, seed_all, train_stage

    action = args.command
    device = device_for(cfg)
    seed_all(cfg.seed)
    cfg.run.mkdir(parents=True, exist_ok=True)
    split_file = cfg.run / "splits.json"
    if action == "predict":
        names = (
            cfg.categories if checkpoint is not None else json.loads(split_file.read_text())["categories"]
        )
        if args.category not in names or not args.cloud:
            raise ValueError(f"Provide --cloud and --category from {names}")
    else:
        names, train, cal, test = discover(cfg)
        split = dict(
            categories=names,
            train=[s.name for s in train],
            calibration=[s.name for s in cal],
            test=[s.name for s in test],
        )
        if (
            checkpoint is None
            and split_file.exists()
            and (args.resume or action not in ("teacher", "run"))
        ):
            saved = json.loads(split_file.read_text())
            if any(saved[key] != split[key] for key in ("categories", "train", "calibration")):
                raise ValueError("Training or calibration split differs from the saved run")
        if checkpoint is None and (action in ("run", "teacher") or not split_file.exists()):
            split_file.write_text(json.dumps(split, indent=2) + "\n")
        if action in ("run", "teacher", "student"):
            cfg.save(cfg.run / "config.yaml")
        print(
            f"{device} | {len(names)} classes | train {len(train)} | calibration {len(cal)} | test {len(test)}",
            flush=True,
        )

    teacher = SemanticTeacher(cfg, names).to(device)
    if checkpoint is not None:
        teacher.load_adapted(checkpoint["teacher"])
    elif action in ("teacher", "run"):
        train_stage(cfg, names, train, teacher, device, resume=args.resume)
        if action == "teacher":
            return
    elif cfg.head != "frozen":
        load_model(cfg.run / "teacher.pt", teacher, cfg, names)
    student = None
    if cfg.fusion != "semantic" or action in ("student", "calibrate"):
        seed_all(cfg.seed + 100000)
        student = Student(cfg).to(device)
        if checkpoint is not None:
            student.load_state_dict(checkpoint["student"])
        elif action in ("student", "run"):
            train_stage(cfg, names, train, teacher, device, student, args.resume)
            if action == "student":
                return
        else:
            load_model(cfg.run / "student.pt", student, cfg, names)

    calibration = None
    if checkpoint is not None:
        calibration = {k: v.numpy() for k, v in checkpoint["calibration"].items()}
    model = Detector(cfg, names, teacher, student, device, calibration)
    if action == "calibrate" or (action == "run" and cfg.fusion in ("learned", "cauchy")):
        model.calibrate(cal, train)
    if action in ("run", "evaluate"):
        return model.evaluate(test, args.maps)
    if action == "predict":
        output = args.save or cfg.run / "predictions" / Path(args.cloud).stem
        model.predict(args.cloud, args.category, output)
    if action == "profile":
        model.profile(test or cal, args.repeat)


def main():
    parser = argparse.ArgumentParser(
        prog="python -m sgdnet",
        description="SGD-Net for 3D anomaly detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "python -m sgdnet download\n"
            "python -m sgdnet run -c configs/shapenet.yaml\n"
            "python -m sgdnet predict --checkpoint checkpoints/cap0_t100_s200 "
            "--category cap0 --cloud sample.pcd\n"
            "python -m sgdnet evaluate --checkpoint checkpoints/shapenet40_t1_s1\n\n"
            "Checkpoint suffixes give the number of teacher and student epochs.\n"
            "The 40-class checkpoint is a one-epoch pipeline check."
        ),
    )
    parser.add_argument(
        "command",
        choices=["download", "teacher", "student", "calibrate", "evaluate", "predict", "run", "profile"],
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "-c", "--config", help="Training or run configuration (default configs/real3d.yaml)"
    )
    source.add_argument("--checkpoint", type=Path, help="Load a packaged model for inference")
    parser.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--maps", action="store_true")
    parser.add_argument("--category")
    parser.add_argument("--cloud")
    parser.add_argument("--save")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.checkpoint:
        if args.command not in ("predict", "evaluate", "profile") or args.resume:
            parser.error("--checkpoint supports predict, evaluate and profile")
        runtime = {
            "root",
            "output",
            "weights",
            "device",
            "amp",
            "micro_batch",
            "workers",
            "chunk",
            "cache",
        }
        if any(item.partition("=")[0] not in runtime for item in args.override):
            parser.error("Checkpoint overrides must be runtime options: " + ", ".join(sorted(runtime)))
        state = load_checkpoint(args.checkpoint)
        settings = dict(state["config"], output=str(Path("runs") / args.checkpoint.stem))
        return run(args, Config.from_dict(settings, args.override), state)
    cfg = Config.read(args.config or "configs/real3d.yaml", args.override)
    if args.command == "download":
        from .ulip import fetch_weights

        fetch_weights(cfg.weights)
    else:
        run(args, cfg)


if __name__ == "__main__":
    main()
