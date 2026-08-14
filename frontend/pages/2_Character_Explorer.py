"""Search the 15 supported characters by name. No machine learning involved."""

from __future__ import annotations

import streamlit as st
from anime_ui.components.render import render_character_assets, show_api_error
from anime_ui.search import filter_characters
from anime_ui.services.api_client import ApiError
from anime_ui.services.cached import cached_characters, get_client

st.set_page_config(page_title="Character Explorer", page_icon="📖", layout="wide")

st.title("Character Explorer")
st.caption(
    "A deterministic lookup over the 15 supported characters — no model runs here. "
    "Each lookup shows one of the character's stored images at random."
)

try:
    characters = cached_characters()
except ApiError as exc:
    show_api_error(exc)
    st.stop()

query = st.text_input("Search by name or series", placeholder="e.g. Naruto, Zoro, Bleach")

if not query.strip():
    st.subheader("Supported characters")
    for series in dict.fromkeys(c["series"] for c in characters):
        st.markdown(f"**{series}**")
        st.markdown(
            "  ·  ".join(c["name"] for c in characters if c["series"] == series)
        )
    st.stop()

matches = filter_characters(characters, query)

if not matches:
    st.warning("Sorry, I only know the 15 supported characters included in this project.")
    st.caption("Clear the search box to see the full list.")
    st.stop()

st.caption(f"{len(matches)} match{'' if len(matches) == 1 else 'es'}")

for character in matches:
    with st.container(border=True):
        st.subheader(character["name"])
        st.caption(character["series"])
        try:
            # Deliberately uncached: the backend randomises which image it
            # returns, and caching would pin one choice for the session.
            detail = get_client().get_character(character["slug"])
        except ApiError as exc:
            show_api_error(exc)
            continue

        left, _ = st.columns([1, 1])
        with left:
            # Autoplay only when this is the one card on screen -- several
            # autoplaying clips at once (a broad search like "bleach") would
            # overlap into noise. With one match, it's unambiguous.
            render_character_assets(detail, autoplay=len(matches) == 1)
