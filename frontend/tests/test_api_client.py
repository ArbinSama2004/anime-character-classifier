"""Tests for the API client, using a mock transport rather than a live backend.

The error-mapping tests matter most: the client's job is to turn the backend's
{detail, error_type} body into something the UI can present without showing a
traceback, and a wrong mapping here surfaces as an unhelpful error message to
the user rather than as a crash.
"""

from __future__ import annotations

import json

import httpx
import pytest
from anime_ui.config import UiSettings
from anime_ui.services.api_client import ApiClient, ApiError

SETTINGS = UiSettings(api_base_url="http://testserver", request_timeout_seconds=5.0)


def make_client(handler) -> ApiClient:
    return ApiClient(SETTINGS, transport=httpx.MockTransport(handler))


def test_health_returns_the_parsed_body():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok", "architecture": "resnet18"})

    assert make_client(handler).health()["architecture"] == "resnet18"


def test_list_characters_returns_the_list():
    def handler(request):
        return httpx.Response(200, json=[{"slug": "a"}, {"slug": "b"}])

    assert len(make_client(handler).list_characters()) == 2


def test_predict_sends_the_gradcam_flag_as_a_query_parameter():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["query"] = dict(request.url.params)
        return httpx.Response(200, json={"accepted": False, "confidence": 0.1})

    make_client(handler).predict(b"bytes", "x.jpg", include_gradcam=True)
    assert captured["query"]["include_gradcam"] == "true"


def test_predict_omits_gradcam_by_default():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["query"] = dict(request.url.params)
        return httpx.Response(200, json={"accepted": False, "confidence": 0.1})

    make_client(handler).predict(b"bytes", "x.jpg")
    assert captured["query"]["include_gradcam"] == "false"


@pytest.mark.parametrize(
    ("status", "error_type"),
    [(400, "invalid_image"), (413, "payload_too_large"), (415, "unsupported_media_type"),
     (404, "not_found"), (500, "internal_error")],
)
def test_backend_error_bodies_are_surfaced_verbatim(status, error_type):
    def handler(request):
        return httpx.Response(status, json={"detail": "the reason", "error_type": error_type})

    with pytest.raises(ApiError) as excinfo:
        make_client(handler).health()

    assert excinfo.value.status_code == status
    assert excinfo.value.error_type == error_type
    assert excinfo.value.detail == "the reason"


def test_non_json_error_response_does_not_crash_the_client():
    """A proxy or crashed worker can return HTML; the UI still needs a message."""

    def handler(request):
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    with pytest.raises(ApiError) as excinfo:
        make_client(handler).health()

    assert excinfo.value.status_code == 502
    assert "502" in excinfo.value.detail


def test_unreachable_backend_maps_to_a_connection_error():
    """This drives the UI's "start the API" hint, so the type must be exact."""

    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError) as excinfo:
        make_client(handler).health()

    assert excinfo.value.error_type == "connection_error"
    assert "http://testserver" in excinfo.value.detail


def test_fetch_asset_returns_raw_bytes():
    payload = b"\x89PNG\r\n\x1a\n binary"

    def handler(request):
        assert request.url.path == "/assets/images/naruto-uzumaki/1.jpg"
        return httpx.Response(200, content=payload)

    result = make_client(handler).fetch_asset("/assets/images/naruto-uzumaki/1.jpg")
    assert result == payload


def test_get_character_requests_the_slug_path():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/characters/roronoa-zoro"
        return httpx.Response(200, json={"slug": "roronoa-zoro"})

    assert make_client(handler).get_character("roronoa-zoro")["slug"] == "roronoa-zoro"


def test_trailing_slash_in_configured_url_does_not_produce_a_double_slash():
    settings = UiSettings(api_base_url="http://testserver/", request_timeout_seconds=5.0)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={})

    ApiClient(settings, transport=httpx.MockTransport(handler)).health()
    assert "//health" not in seen["url"]
    assert json.loads("{}") == {}
