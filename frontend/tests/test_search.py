"""Tests for Character Explorer search."""

from __future__ import annotations

import base64

from anime_ui.search import filter_characters

CHARACTERS = [
    {"slug": "naruto-uzumaki", "name": "Naruto Uzumaki", "series": "Naruto"},
    {"slug": "roronoa-zoro", "name": "Roronoa Zoro", "series": "One Piece"},
    {"slug": "ichigo-kurosaki", "name": "Ichigo Kurosaki", "series": "Bleach"},
    {"slug": "byakuya-kuchiki", "name": "Byakuya Kuchiki", "series": "Bleach"},
]


def test_empty_query_returns_everything():
    assert len(filter_characters(CHARACTERS, "")) == 4
    assert len(filter_characters(CHARACTERS, "   ")) == 4


def test_match_is_case_insensitive():
    assert filter_characters(CHARACTERS, "ZORO")[0]["slug"] == "roronoa-zoro"
    assert filter_characters(CHARACTERS, "zoro")[0]["slug"] == "roronoa-zoro"


def test_partial_name_matches():
    assert filter_characters(CHARACTERS, "naru")[0]["slug"] == "naruto-uzumaki"


def test_series_matches_every_character_in_it():
    assert len(filter_characters(CHARACTERS, "bleach")) == 2


def test_slug_form_matches():
    assert len(filter_characters(CHARACTERS, "byakuya-kuchiki")) == 1


def test_unknown_query_returns_nothing():
    """Drives the "Sorry, I only know the 15 supported characters" message."""
    assert filter_characters(CHARACTERS, "goku") == []
    assert filter_characters(CHARACTERS, "madara") == []


def test_surrounding_whitespace_is_ignored():
    assert len(filter_characters(CHARACTERS, "  zoro  ")) == 1


def test_data_uri_decoding_round_trips():
    from anime_ui.components.render import decode_data_uri

    payload = b"\x89PNG\r\n\x1a\nfake image bytes"
    uri = "data:image/png;base64," + base64.b64encode(payload).decode()
    assert decode_data_uri(uri) == payload
