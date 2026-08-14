"""Upload an image, get a prediction or an honest refusal."""

from __future__ import annotations

import streamlit as st
from anime_ui.components.render import (
    render_character_assets,
    render_gradcam,
    show_api_error,
)
from anime_ui.services.api_client import ApiError
from anime_ui.services.cached import get_client

st.set_page_config(page_title="Character Recognition", page_icon="🔍", layout="wide")

st.title("Character Recognition")
st.caption(
    "Upload a JPEG or PNG containing one prominent character. Maximum 5 MB. "
    "The model is not designed to handle several characters in one image."
)

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
include_gradcam = st.checkbox(
    "Show Grad-CAM explanation",
    value=True,
    help="Highlights the regions that most influenced the prediction. Costs an extra forward pass.",
)

if uploaded is None:
    st.info("Upload an image to get started.")
    st.stop()

upload_column, result_column = st.columns(2)

with upload_column:
    st.subheader("Your image")
    st.image(uploaded, use_container_width=True)

with result_column:
    st.subheader("Result")
    try:
        with st.spinner("Running inference..."):
            result = get_client().predict(
                uploaded.getvalue(),
                uploaded.name,
                include_gradcam=include_gradcam,
            )
    except ApiError as exc:
        show_api_error(exc)
        st.stop()

    confidence = result["confidence"]

    if result["accepted"]:
        character = result["character"]
        st.success(f"**{character['name']}**")
        st.caption(f"{character['series']} — {confidence:.1%} confidence")
        st.progress(min(confidence, 1.0))
        render_character_assets(
            character, image_caption=f"{character['name']} (reference image)", autoplay=True
        )
    else:
        st.warning(result["message"])
        st.caption(f"Highest confidence was {confidence:.1%}, below the acceptance threshold.")
        st.progress(min(confidence, 1.0))
        if result.get("nearest_slug"):
            st.caption(
                f"For what it's worth, the closest class was `{result['nearest_slug']}` — "
                "but not confidently enough to report it as a match."
            )

if result.get("gradcam"):
    st.divider()
    st.subheader("What the model looked at")
    left, _ = st.columns(2)
    with left:
        render_gradcam(result["gradcam"])
