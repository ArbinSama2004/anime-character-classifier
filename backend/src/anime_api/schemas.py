"""Pydantic response models, matching the API contract in docs/project-overview.md."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str
    architecture: str
    num_classes: int
    rejection_threshold: float


class CharacterSummary(BaseModel):
    slug: str
    name: str
    series: str


class CharacterDetail(BaseModel):
    slug: str
    name: str
    series: str
    image_url: str | None
    voice_url: str | None


class PredictedCharacter(BaseModel):
    """The character embedded in an accepted prediction response.

    Carries one randomly selected image/audio pair so the frontend can render
    the result without a second /characters/{slug} round trip.
    """

    slug: str
    name: str
    series: str
    image_url: str | None
    voice_url: str | None


# Grad-CAM is returned inline as a `data:image/png;base64,...` URI rather than
# as a URL to a stored file. Storing it would make the API stateful (needing a
# cache, keyed on an upload the server has no reason to retain) for an image the
# client displays once and discards. Only populated when the request asks for
# it via ?include_gradcam=true, so the default response matches the original
# API contract exactly.
GradcamDataUri = str | None


class AcceptedPrediction(BaseModel):
    accepted: Literal[True]
    character: PredictedCharacter
    confidence: float
    model_version: str
    gradcam: GradcamDataUri = None


class RejectedPrediction(BaseModel):
    accepted: Literal[False]
    character: None = None
    confidence: float
    message: str = "I'm not confident that this image contains one of the 15 supported characters."
    model_version: str
    # Populated for rejections too: "here is what I was looking at when I wasn't
    # sure" is more useful to a user than a bare refusal, and the nearest class
    # is still well defined below the threshold.
    gradcam: GradcamDataUri = None
    nearest_slug: str | None = None
