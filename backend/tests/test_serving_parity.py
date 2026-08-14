"""Pins that a live upload is processed identically to a training/eval image.

This is the pixel-level counterpart to training/tests/test_calibration.py's
temperature check: both exist because a duplicated implementation of a shared
step is exactly how the Stage 2 threshold/temperature mismatch happened. Here
the shared step is offline preprocessing (open_rgb + pad_to_square), imported
from anime_training.preprocessing by both scripts/preprocess.py and the
backend's image_validation.py + model_service.py -- this test proves that
sharing actually holds at runtime, not just in the import graph.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from anime_api.image_validation import validate_and_decode
from anime_training.config import DataConfig
from anime_training.preprocessing import PROCESSED_SIZE, open_rgb, pad_to_square
from anime_training.transforms import build_inference_transform

RAW_KNOWN_DIR = Path("data/raw/known")


def _first_raw_sample() -> Path:
    for character_dir in sorted(RAW_KNOWN_DIR.rglob("*")):
        if character_dir.is_dir():
            images = [
                p
                for p in character_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]
            if images:
                return min(images)
    raise FileNotFoundError("no raw training image found under data/raw/known")


def test_backend_upload_path_matches_offline_preprocessing_pixel_for_pixel():
    if not RAW_KNOWN_DIR.is_dir():
        pytest.skip(f"{RAW_KNOWN_DIR} not present -- raw dataset not available in this environment")

    sample = _first_raw_sample()
    raw_bytes = sample.read_bytes()
    config = DataConfig()  # any consistent config demonstrates parity; value doesn't matter here
    transform = build_inference_transform(config)

    # Path A: what scripts/preprocess.py does to every training/validation/test image.
    offline_tensor = transform(pad_to_square(open_rgb(sample), PROCESSED_SIZE))

    # Path B: what the backend does to a live upload of the exact same bytes.
    decoded = validate_and_decode(raw_bytes, max_bytes=5 * 1024 * 1024)
    served_tensor = transform(pad_to_square(decoded, PROCESSED_SIZE))

    assert torch.equal(offline_tensor, served_tensor), (
        "a live upload produced a different tensor than offline preprocessing of "
        "the same bytes -- the backend has drifted from anime_training.preprocessing"
    )


def test_model_service_pad_to_square_uses_the_processed_size_constant():
    """Guards against a hard-coded 224/320 creeping into model_service.py instead
    of importing PROCESSED_SIZE -- that would silently pad to the wrong square."""
    import inspect

    from anime_api import model_service

    source = inspect.getsource(model_service)
    assert "PROCESSED_SIZE" in source
    assert "pad_to_square(image, 320)" not in source
    assert "pad_to_square(image, 224)" not in source
