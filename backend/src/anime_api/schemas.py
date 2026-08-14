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


class AcceptedPrediction(BaseModel):
    accepted: Literal[True]
    character: PredictedCharacter
    confidence: float
    model_version: str


class RejectedPrediction(BaseModel):
    accepted: Literal[False]
    character: None = None
    confidence: float
    message: str = "I'm not confident that this image contains one of the 15 supported characters."
    model_version: str
