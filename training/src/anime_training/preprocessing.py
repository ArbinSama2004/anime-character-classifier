"""Image decoding and offline preprocessing primitives.

Shared, verbatim, between the Stage 1 dataset pipeline
(scripts/preprocess.py, via scripts/dataset_common.py) and the Stage 3 serving
path (backend's model service). A live upload must see the same pixels a
training image saw -- duplicating this logic is exactly how the Stage 2
temperature-scaling mismatch happened, so it lives in one place and both sides
import it.

backend/tests/test_serving_parity.py pins that the two callers stay in sync.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO

from PIL import Image, ImageOps

# Registers the AVIF decoder with Pillow. Eight files in data/raw/known carry a
# .png extension but are actually AVIF; without this import they fail to decode.
try:
    import pillow_avif  # noqa: F401

    AVIF_SUPPORT = True
except ImportError:  # pragma: no cover - environment-dependent
    AVIF_SUPPORT = False

# Offline preprocessing writes squares larger than the model input so that
# training-time RandomResizedCrop has headroom to crop without upscaling.
# Inference downsizes PROCESSED_SIZE -> MODEL_INPUT deterministically.
PROCESSED_SIZE = 320
MODEL_INPUT = 224

# Constant used to letterbox non-square images. Must stay identical between
# offline preprocessing and serving, or inference sees borders it never trained on.
PAD_COLOR = (114, 114, 114)

# Magic-number table. File extensions in this dataset are unreliable: 176 raw
# training files carry an extension that disagrees with their actual container,
# so format is always decided by content, never by filename or client-supplied
# Content-Type.
_MAGIC = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
)


def sniff_format_bytes(header: bytes) -> str:
    """Identify a container format from its first bytes. `header` needs >= 32 bytes."""
    if header[4:8] == b"ftyp":
        brand = header[8:12]
        return "avif" if brand in (b"avif", b"avis") else "heic"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    for magic, name in _MAGIC:
        if header.startswith(magic):
            return name
    return "unknown"


def sniff_format(path: Path) -> str:
    """Identify a file's real container format from its header, ignoring its extension."""
    with path.open("rb") as handle:
        return sniff_format_bytes(handle.read(32))


def open_rgb(source: Path | IO[bytes]) -> Image.Image:
    """Decode to an upright RGB image. Accepts a file path or an in-memory buffer.

    EXIF rotation is applied before anything else so geometry downstream matches
    what a human sees in a file browser. Transparency is flattened onto the pad
    colour rather than onto black, so a transparent PNG and a letterboxed JPEG
    present the same background to the network.
    """
    image = Image.open(source)
    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*PAD_COLOR, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")

    return image.convert("RGB")


def pad_to_square(image: Image.Image, size: int = PROCESSED_SIZE) -> Image.Image:
    """Resize preserving aspect ratio, then letterbox to a centred square.

    Padding rather than centre-cropping is deliberate: a large share of raw
    images have an aspect ratio beyond 1.6, and a centre crop on full-body
    character art routinely removes the head, which is the most
    class-discriminative region.
    """
    width, height = image.size
    scale = size / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(new_size, Image.LANCZOS)

    canvas = Image.new("RGB", (size, size), PAD_COLOR)
    canvas.paste(resized, ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return canvas
