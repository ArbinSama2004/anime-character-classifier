"""FastAPI dependency providers, backed by singletons built once at startup.

Both services are expensive to construct (the model service loads a checkpoint)
and hold no per-request state, so they are built once in main.py's lifespan and
just handed out from app.state here rather than reconstructed per request.
"""

from __future__ import annotations

from fastapi import Request

from .assets_service import AssetService
from .model_service import ModelService


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_asset_service(request: Request) -> AssetService:
    return request.app.state.asset_service
