from __future__ import annotations

import pytest


def test_health_returns_ok_and_matches_the_loaded_checkpoint(client, model_service):
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["architecture"] == model_service.metadata["architecture"]
    assert body["num_classes"] == 15
    assert body["rejection_threshold"] == pytest.approx(model_service.threshold)
