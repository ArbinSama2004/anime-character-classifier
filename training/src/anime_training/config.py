"""Typed training configuration, loaded from YAML.

Everything that changes between experiments lives here so that a run is fully
described by one config file plus a seed. The values that must also be known at
serving time (input size, normalization, crop ratio) are written into the model
metadata by the training script, so the backend never has to guess them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ImageNet statistics. Both ResNet-18 and MobileNetV2 pretrained weights expect
# these; changing them without retraining silently degrades every prediction.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHITECTURES = ("resnet18", "mobilenet_v2")


@dataclass
class DataConfig:
    input_size: int = 224
    batch_size: int = 32
    num_workers: int = 4

    # Fraction of the shorter edge kept by the deterministic centre crop.
    # 0.875 is the classic ImageNet ratio (224/256) and is what makes the
    # inference scale agree with the training crop -- see transforms.py.
    center_crop_ratio: float = 0.875

    def __post_init__(self) -> None:
        if self.input_size % 32 != 0:
            raise ValueError(f"input_size should be a multiple of 32, got {self.input_size}")
        if not 0.5 <= self.center_crop_ratio <= 1.0:
            raise ValueError(f"center_crop_ratio must be in [0.5, 1.0], got {self.center_crop_ratio}")


@dataclass
class AugmentConfig:
    # RandomResizedCrop area range. The lower bound is deliberately mild: at
    # 0.55 the mean sampled area (~0.775) matches the area the deterministic
    # centre crop keeps (0.875^2 = 0.766), which is what keeps train and serve
    # looking at the same scale.
    min_scale: float = 0.55
    max_scale: float = 1.0
    hflip_prob: float = 0.5
    rotation_degrees: float = 8.0
    # Mild, because character identity here is carried largely by hair and
    # costume colour. Aggressive jitter destroys the signal it is meant to
    # regularize.
    color_jitter: float = 0.2
    blur_prob: float = 0.15

    def __post_init__(self) -> None:
        if not 0 < self.min_scale <= self.max_scale <= 1.0:
            raise ValueError("require 0 < min_scale <= max_scale <= 1.0")


@dataclass
class ModelConfig:
    architecture: str = "resnet18"
    pretrained: bool = True
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}")


@dataclass
class TrainConfig:
    # Stage A: backbone frozen, only the new head learns. Without this the
    # random head's large gradients would wreck the pretrained features.
    head_epochs: int = 8
    head_lr: float = 1e-3
    # Stage B: upper backbone unfrozen, much lower learning rate.
    finetune_epochs: int = 30
    finetune_lr: float = 1e-4
    unfreeze_from: str = "layer3"
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    early_stopping_patience: int = 8
    # Model selection metric. Macro F1 rather than accuracy because the test set
    # is tiny and per-class behaviour is what the evaluation reports.
    monitor: str = "macro_f1"


@dataclass
class Config:
    name: str = "resnet18-baseline"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        payload: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            name=payload.get("name", cls.name),
            seed=payload.get("seed", cls.seed),
            data=DataConfig(**payload.get("data", {})),
            augment=AugmentConfig(**payload.get("augment", {})),
            model=ModelConfig(**payload.get("model", {})),
            train=TrainConfig(**payload.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
