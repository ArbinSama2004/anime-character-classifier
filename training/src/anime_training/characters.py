"""Canonical loader for assets/characters.json -- the frozen 15-class list.

Single source of truth for character metadata and class-index ordering. The
Stage 1 dataset pipeline (via scripts/dataset_common.py), the Stage 2 training
pipeline (via .data.ClassMap) and the Stage 3 serving API all import this rather
than each parsing the JSON themselves, so they agree on class ordering by
construction instead of by three implementations staying in sync by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT

CHARACTERS_JSON = PROJECT_ROOT / "assets" / "characters.json"


@dataclass(frozen=True)
class Character:
    class_index: int
    slug: str
    name: str
    series: str
    series_slug: str
    raw_dir: str


def load_characters(path: Path | None = None) -> list[Character]:
    """Load the frozen class list. Order is by class_index, never by directory listing."""
    payload = json.loads((path or CHARACTERS_JSON).read_text(encoding="utf-8"))
    characters = [Character(**entry) for entry in payload["characters"]]
    characters.sort(key=lambda c: c.class_index)

    expected = list(range(len(characters)))
    actual = [c.class_index for c in characters]
    if actual != expected:
        raise ValueError(f"class_index must be contiguous from 0; got {actual}")

    slugs = [c.slug for c in characters]
    if len(set(slugs)) != len(slugs):
        raise ValueError("duplicate slug in characters.json")

    return characters
