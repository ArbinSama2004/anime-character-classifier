"""Shared helpers for the Stage 1 dataset pipeline.

Everything that both validate_dataset.py, preprocess.py and make_splits.py need
lives here so the three scripts cannot drift apart on paths, class ordering or
image-decoding rules.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

# Registers the AVIF decoder with Pillow. Eight files in data/raw/known carry a
# .png extension but are actually AVIF; without this import they fail to decode.
try:
    import pillow_avif  # noqa: F401

    AVIF_SUPPORT = True
except ImportError:  # pragma: no cover - environment-dependent
    AVIF_SUPPORT = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
SPLITS_DIR = DATA_DIR / "splits"
CHARACTERS_JSON = PROJECT_ROOT / "assets" / "characters.json"

# Offline preprocessing writes squares larger than the model input so that
# training-time RandomResizedCrop has headroom to crop without upscaling.
# Inference downsizes PROCESSED_SIZE -> MODEL_INPUT deterministically.
PROCESSED_SIZE = 320
MODEL_INPUT = 224

# Constant used to letterbox non-square images. Must stay identical between
# offline preprocessing and serving, or inference sees borders it never trained on.
PAD_COLOR = (114, 114, 114)

OOD_CATEGORIES = ("same_series", "other_anime", "non_anime")

# Magic-number table. File extensions in this dataset are unreliable: 176 files
# carry an extension that disagrees with their actual container, so format is
# always decided by content.
_MAGIC = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
)


@dataclass(frozen=True)
class Character:
    class_index: int
    slug: str
    name: str
    series: str
    series_slug: str
    raw_dir: str


def load_characters() -> list[Character]:
    """Load the frozen class list. Order is by class_index, never by directory listing."""
    payload = json.loads(CHARACTERS_JSON.read_text(encoding="utf-8"))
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


def sniff_format(path: Path) -> str:
    """Return the real container format from the file header, ignoring the extension."""
    with path.open("rb") as handle:
        header = handle.read(32)

    if header[4:8] == b"ftyp":
        brand = header[8:12]
        return "avif" if brand in (b"avif", b"avis") else "heic"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    for magic, name in _MAGIC:
        if header.startswith(magic):
            return name
    return "unknown"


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


def open_rgb(path: Path) -> Image.Image:
    """Decode to an upright RGB image.

    EXIF rotation is applied before anything else so that geometry downstream
    matches what a human sees in a file browser. Transparency is flattened onto
    the pad colour rather than onto black, so a transparent PNG and a letterboxed
    JPEG present the same background to the network.
    """
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*PAD_COLOR, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")

    return image.convert("RGB")


def pad_to_square(image: Image.Image, size: int = PROCESSED_SIZE) -> Image.Image:
    """Resize preserving aspect ratio, then letterbox to a centred square.

    Padding rather than centre-cropping is deliberate: 261 of the raw images have
    an aspect ratio beyond 1.6, and a centre crop on full-body character art
    routinely removes the head, which is the most class-discriminative region.
    """
    width, height = image.size
    scale = size / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(new_size, Image.LANCZOS)

    canvas = Image.new("RGB", (size, size), PAD_COLOR)
    canvas.paste(resized, ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return canvas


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
