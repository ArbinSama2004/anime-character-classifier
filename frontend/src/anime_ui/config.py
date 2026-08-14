"""Frontend configuration, from environment variables (prefix ANIME_UI_)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class UiSettings:
    # Under Docker Compose this is the service hostname (http://backend:8000),
    # which is resolvable from the Streamlit container but not from the user's
    # browser. That distinction is why assets are proxied through this process
    # rather than linked directly -- see services/api_client.fetch_asset.
    api_base_url: str = "http://localhost:8000"
    request_timeout_seconds: float = 30.0


def get_settings() -> UiSettings:
    return UiSettings(
        api_base_url=os.getenv("ANIME_UI_API_BASE_URL", UiSettings.api_base_url).rstrip("/"),
        request_timeout_seconds=float(
            os.getenv("ANIME_UI_REQUEST_TIMEOUT_SECONDS", UiSettings.request_timeout_seconds)
        ),
    )
