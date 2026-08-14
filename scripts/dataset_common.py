"""Shared helpers for the Stage 1 dataset pipeline.

Everything that both validate_dataset.py, preprocess.py and make_splits.py need
lives here so the three scripts cannot drift apart on paths, class ordering or
image-decoding rules.

The actual pixel-processing primitives (open_rgb, pad_to_square, sniff_format)
live in anime_training.preprocessing and are re-exported here, because the
Stage 3 backend needs the identical functions for live uploads -- see that
module's docstring.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from anime_training.characters import Character, load_characters
from anime_training.preprocessing import (
    AVIF_SUPPORT,
    MODEL_INPUT,
    PAD_COLOR,
    PROCESSED_SIZE,
    open_rgb,
    pad_to_square,
    sniff_format,
)

__all__ = [
    "AVIF_SUPPORT",
    "CHARACTERS_JSON",
    "DATA_DIR",
    "METADATA_DIR",
    "MODEL_INPUT",
    "OOD_CATEGORIES",
    "PAD_COLOR",
    "PROCESSED_DIR",
    "PROCESSED_SIZE",
    "PROJECT_ROOT",
    "RAW_DIR",
    "SPLITS_DIR",
    "Character",
    "iter_image_files",
    "load_characters",
    "md5_of",
    "open_rgb",
    "pad_to_square",
    "sniff_format",
    "union_find_groups",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
SPLITS_DIR = DATA_DIR / "splits"
CHARACTERS_JSON = PROJECT_ROOT / "assets" / "characters.json"

OOD_CATEGORIES = ("same_series", "other_anime", "non_anime")


def iter_image_files(root: Path):
    """Yield real files under root, skipping OS cruft and hidden entries."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        yield path


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def union_find_groups(items: list[str], edges: list[tuple[int, int]]) -> list[str]:
    """Assign a group label per item given pairwise 'same group' edges."""
    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    return [items[find(i)] for i in range(len(items))]
