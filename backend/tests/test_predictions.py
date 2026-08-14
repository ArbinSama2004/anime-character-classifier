"""Tests for POST /predictions, against real Stage 1 test-split images.

Assertions on accept/reject outcomes are statistical, not per-image, because a
single image's confidence can land on either side of the threshold even for a
well-behaved model -- see docs/stage2-results.md for the measured rates these
tolerances are set against.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest
from PIL import Image

from anime_training.config import PROJECT_ROOT

KNOWN_TEST = PROJECT_ROOT / "data" / "splits" / "known_test.csv"
OOD_TEST = PROJECT_ROOT / "data" / "splits" / "ood_test.csv"


def _require_split(path):
    if not path.exists():
        pytest.skip(f"{path} not found -- run the Stage 1 pipeline first")
    return pd.read_csv(path)


def test_prediction_on_a_real_known_image_is_well_formed(client):
    frame = _require_split(KNOWN_TEST)
    row = frame.iloc[0]
    raw_bytes = (PROJECT_ROOT / row.processed_path).read_bytes()

    response = client.post("/predictions", files={"file": ("x.jpg", raw_bytes, "image/jpeg")})
    assert response.status_code == 200

    body = response.json()
    assert body["model_version"]
    assert 0.0 <= body["confidence"] <= 1.0
    if body["accepted"]:
        assert body["character"]["slug"]
        assert body["character"]["name"]
        assert body["character"]["series"]
    else:
        assert body["character"] is None
        assert body["message"]


def test_known_test_images_are_mostly_accepted(client):
    """Statistical check against the classifier, not the rejection layer.

    resnet18-baseline's false rejection rate on this split is ~0.24 (see
    docs/stage2-results.md); this asserts the API surfaces that behaviour
    end-to-end rather than pinning an exact count.
    """
    frame = _require_split(KNOWN_TEST)
    sample = frame.head(20)
    accepted = 0
    for _, row in sample.iterrows():
        raw_bytes = (PROJECT_ROOT / row.processed_path).read_bytes()
        response = client.post("/predictions", files={"file": ("x.jpg", raw_bytes, "image/jpeg")})
        assert response.status_code == 200
        accepted += response.json()["accepted"]
    assert accepted >= len(sample) * 0.5


def test_most_non_anime_ood_images_are_rejected(client):
    """This model's non-anime false-acceptance rate is ~12% (Stage 2 results);
    generous slack here keeps the test from being flaky on a handful of samples
    while still checking the rejection mechanism works end-to-end.
    """
    frame = _require_split(OOD_TEST)
    subset = frame[frame.category == "non_anime"].head(10)
    if subset.empty:
        pytest.skip("no non_anime images in ood_test.csv")

    accepted = 0
    for _, row in subset.iterrows():
        raw_bytes = (PROJECT_ROOT / row.processed_path).read_bytes()
        response = client.post("/predictions", files={"file": ("x.jpg", raw_bytes, "image/jpeg")})
        assert response.status_code == 200
        accepted += response.json()["accepted"]
    assert accepted <= max(3, len(subset) // 2)


def test_oversized_upload_is_rejected_with_413(client):
    payload = b"\xff\xd8\xff" + b"0" * (6 * 1024 * 1024)
    response = client.post("/predictions", files={"file": ("big.jpg", payload, "image/jpeg")})
    assert response.status_code == 413
    assert response.json()["error_type"] == "payload_too_large"


def test_empty_upload_is_rejected_as_invalid(client):
    response = client.post("/predictions", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == 400
    assert response.json()["error_type"] == "invalid_image"


def test_non_image_bytes_are_rejected_as_unsupported_media_type(client):
    response = client.post(
        "/predictions", files={"file": ("x.jpg", b"not an image at all", "image/jpeg")}
    )
    assert response.status_code == 415
    assert response.json()["error_type"] == "unsupported_media_type"


def test_static_gif_is_rejected(client):
    buffer = io.BytesIO()
    Image.new("RGB", (40, 40), "red").save(buffer, format="GIF")
    response = client.post("/predictions", files={"file": ("a.gif", buffer.getvalue(), "image/gif")})
    assert response.status_code == 415
    assert response.json()["error_type"] == "unsupported_media_type"


def test_animated_gif_is_rejected(client):
    buffer = io.BytesIO()
    frames = [Image.new("RGB", (40, 40), color) for color in ("red", "blue")]
    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:], loop=0)
    response = client.post("/predictions", files={"file": ("a.gif", buffer.getvalue(), "image/gif")})
    assert response.status_code == 415


def test_corrupted_image_is_rejected_as_invalid(client):
    corrupt = b"\xff\xd8\xff\xe0" + b"\x00" * 50
    response = client.post("/predictions", files={"file": ("bad.jpg", corrupt, "image/jpeg")})
    assert response.status_code == 400
    assert response.json()["error_type"] == "invalid_image"


def test_client_supplied_content_type_is_not_trusted(client):
    """A real PNG mislabelled with a text/plain header must still be processed --
    format is decided by content, matching how raw training data is validated."""
    buffer = io.BytesIO()
    Image.new("RGB", (40, 40), "green").save(buffer, format="PNG")
    response = client.post(
        "/predictions", files={"file": ("sneaky.txt", buffer.getvalue(), "text/plain")}
    )
    assert response.status_code == 200
