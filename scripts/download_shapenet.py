import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

URL = "https://huggingface.co/datasets/Chopper233/Anomaly-ShapeNet/resolve/main/Anomaly-ShapeNet-v2.rar"
SHA256 = "b3d5a6162bd8d780b34fab8f80920b848bed5ed4adac58a1508c9d3b5afa1dc0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/Anomaly-ShapeNet", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    target = args.root / "pcd"
    if target.exists():
        print(f"{target} already exists")
        return
    tar = shutil.which("bsdtar")
    if not tar:
        raise SystemExit("Install bsdtar (libarchive-tools) to extract RAR archives")
    args.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.root) as cache:
        archive = args.archive or Path(cache) / "Anomaly-ShapeNet-v2.rar"
        if args.archive is None:
            subprocess.run(["curl", "-fL", "--retry", "3", URL, "-o", str(archive)], check=True)
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError(f"Invalid SHA-256 for {archive}")
        subprocess.run(
            [
                tar,
                "-xf",
                str(archive.resolve()),
                "-C",
                cache,
                "--strip-components",
                "2",
                "Anomaly-ShapeNet-v2/dataset/pcd/*",
            ],
            check=True,
        )
        source = Path(cache) / "pcd"
        if len(list(source.glob("*/train"))) != 40:
            raise ValueError("Expected 40 categories")
        source.rename(target)
    print(target)


if __name__ == "__main__":
    main()
