"""Validates and decodes an uploaded image before it reaches the model.

Format is decided by content, never by filename or the client-supplied
Content-Type header -- the same rule scripts/validate_dataset.py applies to raw
training images, and for the same reason: headers and extensions lie.
"""

from __future__ import annotations

import io

from PIL import Image, UnidentifiedImageError

from anime_training.preprocessing import open_rgb, sniff_format_bytes

from .errors import InvalidImageError, PayloadTooLargeError, UnsupportedMediaTypeError

# Per the API contract: JPEG and PNG only. Animated GIF is explicitly rejected
# by the spec; excluding GIF from this set rejects it (animated or not) as a
# side effect, which is a superset of what was asked but consistent with it.
ACCEPTED_FORMATS = frozenset({"jpeg", "png"})


def validate_and_decode(raw_bytes: bytes, max_bytes: int) -> Image.Image:
    """Validate size and format, then decode to an upright RGB image.

    Raises InvalidImageError (400), UnsupportedMediaTypeError (415) or
    PayloadTooLargeError (413); the caller maps these to HTTP responses.
    """
    if not raw_bytes:
        raise InvalidImageError("uploaded file is empty")
    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeError(
            f"upload is {len(raw_bytes)} bytes, exceeding the {max_bytes}-byte limit"
        )

    real_format = sniff_format_bytes(raw_bytes[:32])
    if real_format not in ACCEPTED_FORMATS:
        raise UnsupportedMediaTypeError(
            f"detected format '{real_format}' -- only JPEG and PNG are accepted"
        )

    # Probed separately from the real decode below: is_animated is unreliable
    # to check after open_rgb's internal convert(), and a corrupt file should
    # fail here with a clear reason before any other processing runs.
    try:
        probe = Image.open(io.BytesIO(raw_bytes))
        probe.load()
    except Image.DecompressionBombError as exc:
        # A small file claiming huge pixel dimensions (e.g. a solid-colour PNG
        # at 20000x20000) -- treated as an invalid upload, not a server bug.
        raise InvalidImageError(f"image dimensions are implausibly large: {exc}") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError(f"file could not be decoded as an image: {exc}") from exc

    if getattr(probe, "is_animated", False):
        raise UnsupportedMediaTypeError("animated images are not accepted")

    try:
        return open_rgb(io.BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError) as exc:  # pragma: no cover - probe already caught this
        raise InvalidImageError(f"file could not be decoded as an image: {exc}") from exc
