"""HTTP client for the anime-api backend.

Asset bytes are fetched *through this process* rather than handed to the
browser as URLs. Under Docker Compose the backend is reachable at
http://backend:8000 from inside the Streamlit container but not from the user's
browser, so an <img src> pointing at the API's own hostname would break.
Proxying keeps local development and Compose behaving identically and avoids
needing CORS or a second browser-facing URL.
"""

from __future__ import annotations

import httpx

from ..config import UiSettings


class ApiError(Exception):
    """A structured failure from the backend, or an inability to reach it."""

    def __init__(self, detail: str, *, status_code: int | None = None, error_type: str = "unknown"):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.error_type = error_type


class ApiClient:
    def __init__(self, settings: UiSettings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        # A persistent client rather than module-level httpx.request calls: it
        # reuses connections across Streamlit's frequent script reruns, and
        # `transport` gives tests a seam that needs no live server.
        self._client = httpx.Client(
            base_url=settings.api_base_url,
            timeout=settings.request_timeout_seconds,
            transport=transport,
        )

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.RequestError as exc:
            raise ApiError(
                f"could not reach the API at {self.settings.api_base_url}: {exc}",
                error_type="connection_error",
            ) from exc

        if response.is_success:
            return response

        # The backend returns a consistent {detail, error_type} body for every
        # failure, so surface its own wording rather than inventing one here.
        detail, error_type = f"HTTP {response.status_code}", "http_error"
        try:
            body = response.json()
            detail = body.get("detail", detail)
            error_type = body.get("error_type", error_type)
        except ValueError:
            pass

        raise ApiError(detail, status_code=response.status_code, error_type=error_type)

    def health(self) -> dict:
        return self._request("GET", "/health").json()

    def list_characters(self) -> list[dict]:
        return self._request("GET", "/characters").json()

    def get_character(self, slug: str) -> dict:
        return self._request("GET", f"/characters/{slug}").json()

    def predict(self, data: bytes, filename: str, *, include_gradcam: bool = False) -> dict:
        return self._request(
            "POST",
            "/predictions",
            params={"include_gradcam": str(include_gradcam).lower()},
            # Content type is left generic on purpose: the backend decides format
            # from the file's magic bytes and explicitly does not trust this header.
            files={"file": (filename, data, "application/octet-stream")},
        ).json()

    def fetch_asset(self, path: str) -> bytes:
        """Fetch an /assets/... path returned by the API."""
        return self._request("GET", path).content
