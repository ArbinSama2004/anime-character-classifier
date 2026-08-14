"""Shared fixtures for the backend test suite.

Tests run against the real Stage 2 checkpoint and real collected assets when
present on disk, rather than mocked stand-ins -- the same approach as the rest
of the project's test suite (scripts/tests, training/tests). If the checkpoint
hasn't been trained yet, the client fixture skips rather than erroring, so a
fresh clone before Stage 2 has run gets a clear message instead of a wall of
failures.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from anime_api.main import app


@pytest.fixture(scope="session")
def client():
    context = TestClient(app)
    try:
        test_client = context.__enter__()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
        return
    yield test_client
    context.__exit__(None, None, None)


@pytest.fixture(scope="session")
def model_service(client):
    return app.state.model_service


@pytest.fixture(scope="session")
def asset_service(client):
    return app.state.asset_service
