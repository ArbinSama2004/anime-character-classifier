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

# Streamlit 1.61.1's st.audio(..., loop=True) accepts the argument but does not
# apply the native `loop` attribute to the rendered <audio> element -- verified
# against a real running app, not assumed from the Python signature. Enforced
# here instead: a MutationObserver sets .loop on every stAudio element,
# including ones Streamlit renders after this script first runs (a page
# rerun, or a later match on the Explorer page), and is installed once per
# browser tab via the `__animeUiLoopObserver` guard so repeated calls from
# multiple character cards don't stack up duplicate observers.
_ENFORCE_AUDIO_LOOP_JS = """
<script>
(function() {
  // st.iframe rejects height=0, so this renders at 1px; hide that sliver by
  // collapsing its own Streamlit wrapper. window.frameElement is the <iframe>
  // node as seen from the parent document -- available because this is a
  // same-origin srcdoc iframe, not a cross-origin embed.
  try {
    const selfFrame = window.frameElement;
    const wrapper = selfFrame && selfFrame.closest('[data-testid="stIFrame"]');
    if (wrapper) { wrapper.style.display = 'none'; }
  } catch (e) {}

  const doc = window.parent.document;
  function applyLoop() {
    doc.querySelectorAll('audio[data-testid="stAudio"]').forEach(function(a) {
      a.loop = true;
    });
  }
  applyLoop();
  if (!doc.__animeUiLoopObserver) {
    const observer = new MutationObserver(applyLoop);
    observer.observe(doc.body, {childList: true, subtree: true});
    doc.__animeUiLoopObserver = observer;
  }
})();
</script>
"""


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


def render_character_assets(
    character: dict, *, image_caption: str | None = None, autoplay: bool = False
) -> None:
    """Show a character's image and voice clip, tolerating either being absent.

    A missing asset is normal, not an error: assets/audio/ is gitignored by
    design, so a fresh checkout has no clips at all.

    The clip always loops once started, so it keeps playing alongside the
    image until the user pauses it rather than stopping after one pass.
    `autoplay` additionally starts it without a click and should only be set
    when this is the one card on screen (a single search match, or the
    Recognition result) -- multiple autoplaying cards at once would overlap.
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
            st.audio(
                io.BytesIO(cached_asset(voice_url)),
                format=mime,
                loop=True,  # honoured for the players that do respect it
                autoplay=autoplay,
            )
            # Belt-and-suspenders for the ones that don't -- see the module
            # docstring above _ENFORCE_AUDIO_LOOP_JS. height=0 isn't a valid
            # value for st.iframe (it raises StreamlitInvalidHeightError); 1px
            # is as close to invisible as the API allows.
            st.iframe(_ENFORCE_AUDIO_LOOP_JS, height=1)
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
