"""Streamlit-cached wrappers around ApiClient.

Kept separate from api_client.py so that module stays free of Streamlit imports
and can be unit-tested without a script run context.

What is deliberately *not* cached: get_character. The backend picks one of the
character's images at random per request, so caching it would freeze the choice
and silently undo the randomness the Character Explorer is specified to have.
"""

from __future__ import annotations

import streamlit as st

from ..config import get_settings
from .api_client import ApiClient


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient(get_settings())


@st.cache_data(ttl=300, show_spinner=False)
def cached_characters() -> list[dict]:
    """The 15 supported characters. Static for a given deployment."""
    return get_client().list_characters()


@st.cache_data(ttl=300, show_spinner=False)
def cached_health() -> dict:
    return get_client().health()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_asset(path: str) -> bytes:
    """Asset bytes, keyed by path.

    Safe to cache despite the random image selection: the path already names a
    specific file, so a different random pick is a different cache key.
    """
    return get_client().fetch_asset(path)
