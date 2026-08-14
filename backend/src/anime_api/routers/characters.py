"""GET /characters, GET /characters/{character_slug}"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..assets_service import AssetService
from ..dependencies import get_asset_service
from ..errors import AssetNotFoundError
from ..schemas import CharacterDetail, CharacterSummary

router = APIRouter(tags=["characters"])


@router.get("/characters", response_model=list[CharacterSummary])
def list_characters(
    asset_service: AssetService = Depends(get_asset_service),
) -> list[CharacterSummary]:
    return [
        CharacterSummary(slug=c.slug, name=c.name, series=c.series)
        for c in asset_service.list_characters()
    ]


@router.get("/characters/{character_slug}", response_model=CharacterDetail)
def get_character(
    character_slug: str,
    asset_service: AssetService = Depends(get_asset_service),
) -> CharacterDetail:
    character = asset_service.get(character_slug)
    if character is None:
        raise AssetNotFoundError(
            f"unknown character slug: {character_slug!r}. See GET /characters for valid slugs."
        )

    image_path = asset_service.random_image_path(character.slug)
    audio_path = asset_service.audio_path(character.slug)

    return CharacterDetail(
        slug=character.slug,
        name=character.name,
        series=character.series,
        image_url=asset_service.image_url(character.slug, image_path),
        voice_url=asset_service.audio_url(audio_path),
    )
