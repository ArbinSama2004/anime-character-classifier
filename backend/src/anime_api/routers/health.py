"""GET /health"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..dependencies import get_model_service
from ..model_service import ModelService
from ..schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(model_service: ModelService = Depends(get_model_service)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_version=model_service.metadata.get("model_version", "unknown"),
        architecture=model_service.metadata["architecture"],
        num_classes=model_service.metadata["num_classes"],
        rejection_threshold=model_service.threshold,
    )
