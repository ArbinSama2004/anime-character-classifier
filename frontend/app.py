"""Streamlit entry point.

Run with:  uv run --package anime-ui streamlit run frontend/app.py

Streamlit discovers the two pages from frontend/pages/ automatically.
"""

from __future__ import annotations

import streamlit as st
from anime_ui.components.render import show_api_error
from anime_ui.services.api_client import ApiError
from anime_ui.services.cached import cached_health

st.set_page_config(page_title="Anime Character Recognition", page_icon="🎌", layout="wide")

st.title("Anime Character Recognition")
st.markdown(
    """
Recognises **15 characters** from Naruto, One Piece and Bleach using a
fine-tuned ResNet-18, and declines to guess when it isn't confident.

Use the sidebar to switch pages:

- **Character Recognition** — upload an image and get a prediction
- **Character Explorer** — look up any supported character directly
"""
)

st.divider()
st.subheader("Backend status")

try:
    health = cached_health()
except ApiError as exc:
    show_api_error(exc)
else:
    left, middle, right = st.columns(3)
    left.metric("Model", health["architecture"])
    middle.metric("Classes", health["num_classes"])
    right.metric("Confidence threshold", f"{health['rejection_threshold']:.3f}")
    st.caption(f"Model version {health['model_version']} — status: {health['status']}")

st.divider()
with st.expander("How the confidence threshold works"):
    st.markdown(
        """
The model is a closed-set 15-class classifier: it always produces a
distribution over those 15 characters, even for an image of a dog. Rejection is
a decision layer on top — the top probability must clear a threshold that was
calibrated against a separate set of unsupported images.

That threshold was chosen on the basis that **wrongly refusing a real character
is worse than occasionally accepting an unknown one**, so the app answers
confidently most of the time and is sometimes wrong about lookalikes.

Measured behaviour on held-out test data: unrelated images (real people,
animals, other anime) are correctly rejected around 88% of the time.
Characters *from the same three series* who aren't among the supported 15 —
Madara, Aizen, Yhwach and so on — are the hard case and are wrongly accepted
about 31% of the time. See `docs/stage2-results.md` for the full numbers.
"""
    )
