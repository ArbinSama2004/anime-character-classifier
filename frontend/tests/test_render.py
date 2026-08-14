"""Tests for render_character_assets' audio behaviour.

st.audio itself isn't exercised (it needs a real Streamlit script-run context
to do anything meaningful); what's under test is that this module calls it
with the right loop/autoplay arguments for a given `autoplay` request. That's
the only thing a Streamlit component wrapper like this can usefully assert
without a running app -- see docs/stage4-frontend-deployment.md's note on why
there's no browser-level test suite here.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from anime_ui.components import render

CHARACTER = {
    "slug": "naruto-uzumaki",
    "name": "Naruto Uzumaki",
    "series": "Naruto",
    "image_url": "/assets/images/naruto-uzumaki/1.jpg",
    "voice_url": "/assets/audio/naruto-uzumaki.mp3",
}


@pytest.fixture
def stubbed_streamlit(monkeypatch):
    """Replace st.image/st.audio/st.iframe and the network-backed cached_asset."""
    monkeypatch.setattr(render, "cached_asset", lambda path: b"fake-bytes")
    monkeypatch.setattr(render.st, "image", MagicMock())
    monkeypatch.setattr(render.st, "iframe", MagicMock())
    audio = MagicMock()
    monkeypatch.setattr(render.st, "audio", audio)
    return audio


def test_audio_always_loops(stubbed_streamlit):
    """The clip must keep playing alongside the image until paused, not stop
    after one pass -- this is the behaviour requested and is unconditional."""
    render.render_character_assets(CHARACTER, autoplay=False)
    assert stubbed_streamlit.call_args.kwargs["loop"] is True


def test_autoplay_defaults_to_off(stubbed_streamlit):
    render.render_character_assets(CHARACTER)
    assert stubbed_streamlit.call_args.kwargs["autoplay"] is False


def test_autoplay_true_is_passed_through(stubbed_streamlit):
    render.render_character_assets(CHARACTER, autoplay=True)
    assert stubbed_streamlit.call_args.kwargs["autoplay"] is True
    assert stubbed_streamlit.call_args.kwargs["loop"] is True


def test_no_audio_call_when_voice_url_is_missing(stubbed_streamlit):
    character = {**CHARACTER, "voice_url": None}
    render.render_character_assets(character, autoplay=True)
    stubbed_streamlit.assert_not_called()


def test_loop_enforcement_script_is_injected_alongside_audio(stubbed_streamlit):
    """Regression guard for the loop=True kwarg not being honoured.

    Verified against a real running app (Streamlit 1.61.1): st.audio accepts
    loop=True but does not apply the native `loop` attribute to the rendered
    element. render_character_assets works around it with a small injected
    script; this pins that the workaround fires, since the underlying
    Streamlit bug would otherwise be silently reintroduced by anyone removing
    it as "redundant" after seeing loop=True already being passed above.
    """
    render.render_character_assets(CHARACTER)
    assert render.st.iframe.called
    injected_html = render.st.iframe.call_args.args[0]
    assert "audio" in injected_html
    assert ".loop = true" in injected_html


def test_no_loop_enforcement_script_when_there_is_no_audio(stubbed_streamlit):
    character = {**CHARACTER, "voice_url": None}
    render.render_character_assets(character)
    render.st.iframe.assert_not_called()


def test_mp3_maps_to_the_correct_mime_type(stubbed_streamlit):
    render.render_character_assets(CHARACTER)
    assert stubbed_streamlit.call_args.kwargs["format"] == "audio/mpeg"


@pytest.mark.parametrize(
    ("extension", "expected_mime"),
    [(".wav", "audio/wav"), (".m4a", "audio/mp4"), (".ogg", "audio/ogg")],
)
def test_other_extensions_map_to_their_mime_type(stubbed_streamlit, extension, expected_mime):
    character = {**CHARACTER, "voice_url": f"/assets/audio/naruto-uzumaki{extension}"}
    render.render_character_assets(character)
    assert stubbed_streamlit.call_args.kwargs["format"] == expected_mime
