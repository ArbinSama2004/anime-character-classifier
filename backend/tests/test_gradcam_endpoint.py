"""Grad-CAM behaviour on POST /predictions."""

from __future__ import annotations

import base64
import io

import pandas as pd
import pytest
from PIL import Image

from anime_training.config import PROJECT_ROOT

KNOWN_TEST = PROJECT_ROOT / "data" / "splits" / "known_test.csv"


@pytest.fixture(scope="module")
def sample_bytes():
    if not KNOWN_TEST.exists():
        pytest.skip(f"{KNOWN_TEST} not found -- run the Stage 1 pipeline first")
    frame = pd.read_csv(KNOWN_TEST)
    return (PROJECT_ROOT / frame.iloc[0].processed_path).read_bytes()


def _decode_data_uri(uri: str) -> Image.Image:
    prefix = "data:image/png;base64,"
    assert uri.startswith(prefix)
    return Image.open(io.BytesIO(base64.b64decode(uri[len(prefix) :])))


def test_gradcam_is_absent_unless_requested(client, sample_bytes):
    """The default response must still match the original API contract."""
    response = client.post("/predictions", files={"file": ("x.jpg", sample_bytes, "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["gradcam"] is None


def test_requested_gradcam_decodes_to_the_model_input_size(client, sample_bytes, model_service):
    response = client.post(
        "/predictions?include_gradcam=true",
        files={"file": ("x.jpg", sample_bytes, "image/jpeg")},
    )
    assert response.status_code == 200

    overlay = _decode_data_uri(response.json()["gradcam"])
    expected = model_service.metadata["input_size"]
    assert overlay.size == (expected, expected)


def test_gradcam_does_not_change_the_prediction(client, sample_bytes):
    """Grad-CAM runs a second forward pass; it must not perturb the model.

    A stray zero_grad or a left-attached hook would show up here as a changed
    confidence between the two calls.
    """
    plain = client.post(
        "/predictions", files={"file": ("x.jpg", sample_bytes, "image/jpeg")}
    ).json()
    explained = client.post(
        "/predictions?include_gradcam=true",
        files={"file": ("x.jpg", sample_bytes, "image/jpeg")},
    ).json()

    assert plain["accepted"] == explained["accepted"]
    assert plain["confidence"] == pytest.approx(explained["confidence"])


def test_repeated_gradcam_requests_stay_stable(client, sample_bytes):
    """Catches hook accumulation across requests on the long-lived model."""
    confidences = []
    for _ in range(3):
        body = client.post(
            "/predictions?include_gradcam=true",
            files={"file": ("x.jpg", sample_bytes, "image/jpeg")},
        ).json()
        confidences.append(body["confidence"])

    assert confidences[0] == pytest.approx(confidences[1]) == pytest.approx(confidences[2])


def test_rejected_prediction_still_reports_the_nearest_class(client):
    """A refusal is more useful with "here is what I nearly said" attached."""
    # Flat grey is reliably out of distribution and low confidence.
    buffer = io.BytesIO()
    Image.new("RGB", (400, 400), (128, 128, 128)).save(buffer, format="PNG")

    body = client.post(
        "/predictions?include_gradcam=true",
        files={"file": ("grey.png", buffer.getvalue(), "image/png")},
    ).json()

    if body["accepted"]:
        pytest.skip("flat grey was accepted by this checkpoint; nothing to assert")

    assert body["character"] is None
    assert body["nearest_slug"] is not None
    assert body["gradcam"] is not None
