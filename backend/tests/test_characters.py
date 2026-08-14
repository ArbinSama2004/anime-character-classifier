from __future__ import annotations

import pytest


def test_list_characters_returns_all_fifteen_in_class_index_order(client, asset_service):
    response = client.get("/characters")
    assert response.status_code == 200

    body = response.json()
    assert len(body) == 15
    expected = [c.slug for c in asset_service.list_characters()]
    assert [c["slug"] for c in body] == expected


def test_get_known_character_returns_asset_urls_under_the_assets_mount(client):
    response = client.get("/characters/naruto-uzumaki")
    assert response.status_code == 200

    body = response.json()
    assert body == {
        "slug": "naruto-uzumaki",
        "name": "Naruto Uzumaki",
        "series": "Naruto",
        "image_url": body["image_url"],  # may legitimately be None; shape checked below
        "voice_url": body["voice_url"],
    }
    if body["image_url"] is not None:
        assert body["image_url"].startswith("/assets/images/naruto-uzumaki/")
    if body["voice_url"] is not None:
        assert body["voice_url"].startswith("/assets/audio/naruto-uzumaki.")


def test_get_unknown_character_returns_404_with_consistent_error_shape(client):
    response = client.get("/characters/not-a-real-character")
    assert response.status_code == 404

    body = response.json()
    assert set(body.keys()) == {"detail", "error_type"}
    assert body["error_type"] == "not_found"


def test_random_image_selection_can_return_more_than_one_file(client, asset_service):
    """Asserts randomness is actually wired up, not just a single fixed choice.

    Skips if fewer than 2 images are collected for this character, since with
    only 1 there is nothing to vary -- see scripts/validate_assets.py.
    """
    available = list((asset_service.images_dir / "naruto-uzumaki").glob("*"))
    if len(available) < 2:
        pytest.skip("fewer than 2 images collected for naruto-uzumaki")

    seen = {client.get("/characters/naruto-uzumaki").json()["image_url"] for _ in range(30)}
    assert len(seen) > 1
