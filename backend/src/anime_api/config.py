"""Runtime configuration, loaded from environment variables (prefix ANIME_API_).

Every value with a serving-time consequence lives here, so the backend's actual
behaviour is visible from one file rather than scattered across modules.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/src/anime_api/config.py -> repo root is three parents up.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANIME_API_", env_file=".env", extra="ignore")

    # The Stage 2 selection: see docs/stage2-results.md's architecture comparison.
    model_checkpoint: Path = PROJECT_ROOT / "models" / "resnet18-baseline.pt"
    characters_json: Path = PROJECT_ROOT / "assets" / "characters.json"
    assets_dir: Path = PROJECT_ROOT / "assets"

    # None -> auto-select (cuda > mps > cpu) via anime_training.models.select_device.
    device: str | None = None

    # Upload and error rules, per the API contract in docs/project-overview.md.
    max_upload_bytes: int = 5 * 1024 * 1024
    request_timeout_seconds: float = 10.0

    # Streamlit's default port, for local Stage 4 development.
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])


@lru_cache
def get_settings() -> Settings:
    return Settings()
