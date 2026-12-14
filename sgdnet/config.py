from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

DEFECTS = ("bulge", "sink", "crack", "hole", "deformation")


@dataclass
class Config:
    root: str
    output: str
    weights: str = "weights/ulip2.pt"
    cache: str = ".cache"
    categories: list[str] = field(default_factory=list)
    holdout: list[str] = field(default_factory=list)
    seed: int = 42
    calibration: float = 0.1
    points: int = 8192
    patches: int = 64
    patch_size: int = 32
    context: int = 6
    prompt: str = "both"
    head: str = "text"
    defects: list[str] = field(default_factory=lambda: list(DEFECTS))
    scales: list[int] = field(default_factory=lambda: [16, 32, 64])
    neighbors: int = 24
    geometry: str = "anisotropic"
    widths: list[int] = field(default_factory=lambda: [128, 256, 512, 512])
    chunk: int = 512
    checkpoint_blocks: bool = True
    teacher_epochs: int = 100
    student_epochs: int = 200
    teacher_lr: float = 5e-4
    student_lr: float = 1e-3
    teacher_decay: float = 0.01
    student_decay: float = 0.05
    warmup: int = 5
    focal: float = 0.3
    dice: float = 0.7
    batch: int = 16
    micro_batch: int = 4
    workers: int = 4
    device: str = "auto"
    amp: bool = True
    sem_weight: float = 0.5
    fusion: str = "cauchy"

    def __post_init__(self):
        for key, allowed in {
            "prompt": ("both", "category", "instance", "none"),
            "head": ("text", "binary", "shuffled", "frozen"),
            "geometry": ("none", "concat", "isotropic", "anisotropic"),
            "fusion": ("semantic", "geometric", "mean", "learned", "cauchy"),
        }.items():
            if getattr(self, key) not in allowed:
                raise ValueError(f"{key} must be one of {allowed}")
        if not self.defects or not set(self.defects) <= set(DEFECTS):
            raise ValueError(f"Invalid defects: {self.defects}")
        if not 0 < self.calibration < 1 or not 0 <= self.sem_weight <= 1:
            raise ValueError("Invalid calibration or fusion weight")
        if self.points % 4 or self.points < 32 or self.points // 4 < self.neighbors:
            raise ValueError("points must be divisible by 4 and support all neighborhoods")
        if not 3 <= self.patches <= self.points or not 1 <= self.patch_size <= self.points:
            raise ValueError("Invalid patch settings")
        if not self.scales or min(self.scales) < 3 or max(self.scales) > self.points:
            raise ValueError("Invalid geometric scales")
        if len(self.widths) != 4 or any(d % 4 or d < 8 for d in self.widths):
            raise ValueError("Expected four widths divisible by 4")
        if self.batch % 2 or min(self.batch, self.chunk, self.micro_batch, self.neighbors) < 1:
            raise ValueError("batch must be even and sizes positive")
        if min(self.teacher_epochs, self.student_epochs) < 1 or self.context < 0:
            raise ValueError("Invalid training lengths")
        if (
            self.workers < 0
            or self.warmup < 0
            or min(self.focal, self.dice) < 0
            or self.focal + self.dice == 0
        ):
            raise ValueError("Invalid optimizer or worker settings")

    @property
    def run(self):
        return Path(self.output)

    def save(self, path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))

    @classmethod
    def read(cls, path, overrides=()):
        return cls.from_dict(yaml.safe_load(Path(path).read_text()), overrides)

    @classmethod
    def from_dict(cls, settings, overrides=()):
        values = dict(settings)
        for item in overrides:
            key, sep, value = item.partition("=")
            if not sep or key not in cls.__dataclass_fields__:
                raise ValueError(f"Invalid option: {item}")
            values[key] = yaml.safe_load(value)
        return cls(**values)
