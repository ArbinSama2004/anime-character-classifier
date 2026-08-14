"""Datasets and loaders built from the Stage 1 split manifests.

Nothing here globs the filesystem. Every image comes from a manifest CSV, and
labels come from assets/characters.json, so the class ordering baked into a
checkpoint is reproducible on any machine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import PROJECT_ROOT

# Registers the AVIF decoder. Processed images are JPEG, but keeping this here
# means the same loader also works if pointed at raw files.
try:
    import pillow_avif  # noqa: F401
except ImportError:  # pragma: no cover
    pass

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
CHARACTERS_JSON = PROJECT_ROOT / "assets" / "characters.json"


@dataclass(frozen=True)
class ClassMap:
    """Frozen slug <-> index mapping, the single source of truth for label order."""

    slugs: tuple[str, ...]
    names: tuple[str, ...]
    series: tuple[str, ...]

    @property
    def num_classes(self) -> int:
        return len(self.slugs)

    def index_of(self, slug: str) -> int:
        return self.slugs.index(slug)

    def to_dict(self) -> dict[str, int]:
        return {slug: i for i, slug in enumerate(self.slugs)}


def load_class_map() -> ClassMap:
    payload = json.loads(CHARACTERS_JSON.read_text(encoding="utf-8"))
    entries = sorted(payload["characters"], key=lambda c: c["class_index"])
    if [e["class_index"] for e in entries] != list(range(len(entries))):
        raise ValueError("characters.json class_index values must be contiguous from 0")
    return ClassMap(
        slugs=tuple(e["slug"] for e in entries),
        names=tuple(e["name"] for e in entries),
        series=tuple(e["series"] for e in entries),
    )


class KnownDataset(Dataset):
    """Supported-character images with integer labels."""

    def __init__(self, manifest: str | Path, transform, class_map: ClassMap):
        self.frame = pd.read_csv(manifest).reset_index(drop=True)
        self.transform = transform
        self.class_map = class_map

        unexpected = set(self.frame["class_slug"]) - set(class_map.slugs)
        if unexpected:
            raise ValueError(f"manifest contains unknown classes: {sorted(unexpected)}")

        # Labels are resolved from characters.json, never from the CSV's own
        # class_index column, so a stale manifest cannot silently shift labels.
        self.labels = [class_map.index_of(s) for s in self.frame["class_slug"]]

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = PROJECT_ROOT / self.frame.loc[index, "processed_path"]
        image = Image.open(path).convert("RGB")
        return self.transform(image), self.labels[index]


class OODDataset(Dataset):
    """Unknown images. Returns a sentinel label of -1: these are never trained on."""

    def __init__(self, manifest: str | Path, transform):
        self.frame = pd.read_csv(manifest).reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = PROJECT_ROOT / self.frame.loc[index, "processed_path"]
        image = Image.open(path).convert("RGB")
        return self.transform(image), -1


def build_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool,
    num_workers: int,
    seed: int | None = None,
) -> DataLoader:
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        # Dropping a trailing partial batch matters during training because
        # BatchNorm statistics from a 1- or 2-sample batch are noise.
        drop_last=shuffle and len(dataset) > batch_size,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def split_path(name: str) -> Path:
    path = SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run the Stage 1 pipeline (scripts/make_splits.py) first"
        )
    return path
