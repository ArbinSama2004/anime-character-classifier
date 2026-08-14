"""Shared rendering helpers for both pages."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import streamlit as st

from ..services.api_client import ApiError
from ..services.cached import cached_asset

_AUDIO_MIME = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
}


def show_api_error(error: ApiError) -> None:
    """Render a backend failure without dumping a traceback at the user."""
    if error.error_type == "connection_error":
        st.error(
            "Cannot reach the API. Start it with:\n\n"
            "```\nuv run --package anime-api uvicorn anime_api.main:app --reload\n```"
        )
        st.caption(error.detail)
        return

    st.error(error.detail)
    st.caption(f"error type: {error.error_type}")


def decode_data_uri(uri: str) -> bytes:
    """Decode a `data:image/png;base64,...` payload from the prediction response."""
    _, _, encoded = uri.partition(",")
    return base64.b64decode(encoded)


def render_character_assets(character: dict, *, image_caption: str | None = None) -> None:
    """Show a character's image and voice clip, tolerating either being absent.

    A missing asset is normal, not an error: assets/audio/ is gitignored by
    design, so a fresh checkout has no clips at all.
    """
    image_url = character.get("image_url")
    voice_url = character.get("voice_url")

    if image_url:
        try:
            st.image(
                cached_asset(image_url),
                caption=image_caption or character["name"],
                use_container_width=True,
            )
        except ApiError as exc:
            st.warning(f"Could not load image: {exc.detail}")
    else:
        st.info("No image collected for this character yet.")

    if voice_url:
        try:
            mime = _AUDIO_MIME.get(Path(voice_url).suffix.lower(), "audio/mpeg")
            st.audio(io.BytesIO(cached_asset(voice_url)), format=mime)
        except ApiError as exc:
            st.warning(f"Could not load audio: {exc.detail}")
    else:
        st.caption("No voice clip available for this character.")


def render_gradcam(gradcam_uri: str | None) -> None:
    if not gradcam_uri:
        return

    st.image(
        decode_data_uri(gradcam_uri),
        caption="Grad-CAM: regions that most influenced this prediction",
        use_container_width=True,
    )
    st.caption(
        "Shown over the 224x224 crop the model actually received, not your "
        "original upload — the heatmap is only meaningful over the pixels the "
        "network saw. Warm regions pushed the score toward the predicted class."
    )
