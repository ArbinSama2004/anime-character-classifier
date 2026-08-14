"""FastAPI application: startup, routing, error handling.

Run with:  uv run --package anime-api uvicorn anime_api.main:app --reload
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from .assets_service import AssetService
from .config import get_settings
from .errors import (
    AssetNotFoundError,
    ErrorResponse,
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from .model_service import ModelService
from .routers import characters, health, predictions

logger = logging.getLogger("anime_api")


class TimeoutMiddleware(BaseHTTPMiddleware):
    """Enforces the configured request timeout (ANIME_API_REQUEST_TIMEOUT_SECONDS)."""

    def __init__(self, app, timeout_seconds: float):
        super().__init__(app)
        self.timeout_seconds = timeout_seconds

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint):
        try:
            return await asyncio.wait_for(call_next(request), timeout=self.timeout_seconds)
        except TimeoutError:
            return JSONResponse(
                status_code=504,
                content=ErrorResponse(
                    detail=f"request exceeded the {self.timeout_seconds}s timeout",
                    error_type="timeout",
                ).model_dump(),
            )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.model_service = ModelService(settings.model_checkpoint, settings.device)
    app.state.asset_service = AssetService(settings.characters_json, settings.assets_dir)
    yield
    # Nothing to release: the model holds no external resources beyond memory.


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Anime Character Classifier API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(TimeoutMiddleware, timeout_seconds=settings.request_timeout_seconds)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # Serves assets/images/<slug>/*, assets/audio/<slug>.* and, incidentally,
    # assets/characters.json itself -- harmless to expose, it carries nothing
    # sensitive and duplicates what GET /characters already returns shaped.
    if settings.assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=settings.assets_dir), name="assets")

    app.include_router(health.router)
    app.include_router(characters.router)
    app.include_router(predictions.router)

    _register_exception_handlers(app)
    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """One handler per domain exception, plus catch-alls, all returning ErrorResponse.

    A client never has to branch on response shape to read an error: every
    failure mode in the API contract ends up as {detail, error_type}.
    """

    def _handler(status_code: int, error_type: str):
        async def handler(request: Request, exc: Exception) -> JSONResponse:
            return JSONResponse(
                status_code=status_code,
                content=ErrorResponse(detail=str(exc), error_type=error_type).model_dump(),
            )

        return handler

    app.add_exception_handler(InvalidImageError, _handler(400, "invalid_image"))
    app.add_exception_handler(UnsupportedMediaTypeError, _handler(415, "unsupported_media_type"))
    app.add_exception_handler(PayloadTooLargeError, _handler(413, "payload_too_large"))
    app.add_exception_handler(AssetNotFoundError, _handler(404, "not_found"))

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=str(exc.detail), error_type="http_error").model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(detail=str(exc), error_type="validation_error").model_dump(),
        )

    @app.exception_handler(Exception)
    async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        # Full traceback server-side; the client gets a generic message so
        # internals (paths, stack frames) never leak into a response.
        logger.exception("Unhandled error serving %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail="internal inference failure", error_type="internal_error"
            ).model_dump(),
        )


app = create_app()
