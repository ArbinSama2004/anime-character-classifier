"""Domain exceptions and the consistent error response they all map to.

Every failure mode in the API contract -- invalid image, wrong media type,
oversized upload, missing character, internal failure -- ends up as the same
ErrorResponse shape. main.py registers one handler per exception type here plus
catch-alls for FastAPI's own validation and HTTP exceptions, so a client never
has to branch on response shape to read an error.
"""

from __future__ import annotations

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    detail: str
    error_type: str


class InvalidImageError(Exception):
    """The upload could not be decoded as an image. Maps to HTTP 400."""


class UnsupportedMediaTypeError(Exception):
    """The upload's real content is not an accepted format. Maps to HTTP 415."""


class PayloadTooLargeError(Exception):
    """The upload exceeds the configured size limit. Maps to HTTP 413."""


class AssetNotFoundError(Exception):
    """A requested character slug or asset does not exist. Maps to HTTP 404."""
