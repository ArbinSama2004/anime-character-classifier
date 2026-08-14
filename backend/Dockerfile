# Built from the repository root, not from backend/:
#   docker build -f backend/Dockerfile .
# The backend imports anime_training (for the model, transforms and
# preprocessing it shares with the training pipeline), so the build context has
# to include training/ as well as backend/.

FROM python:3.12-slim AS base

# uv is copied from its official image rather than pip-installed, which keeps
# the layer small and the version pinned.
COPY --from=ghcr.io/astral-sh/uv:0.8.18 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependency manifests first so the (slow, ~1 GB torch) install layer is cached
# and only re-runs when dependencies actually change, not on every code edit.
COPY pyproject.toml uv.lock README.md ./
COPY backend/pyproject.toml backend/
COPY training/pyproject.toml training/
COPY frontend/pyproject.toml frontend/

# The workspace members must exist as importable packages for the lock to
# resolve, but their real source arrives in the next layer.
RUN mkdir -p backend/src/anime_api training/src/anime_training frontend/src/anime_ui \
    && touch backend/src/anime_api/__init__.py \
            training/src/anime_training/__init__.py \
            frontend/src/anime_ui/__init__.py \
    && uv sync --locked --package anime-api --no-dev

COPY training/src training/src
COPY backend/src backend/src

# Re-sync so the workspace packages themselves are installed from real source
# rather than the placeholder __init__.py files above.
RUN uv sync --locked --package anime-api --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# assets/ and models/ are mounted at runtime by docker-compose rather than
# baked in: model weights are gitignored build artifacts, and voice clips are
# copyrighted audio that deliberately never enters an image or git history.
ENV ANIME_API_MODEL_CHECKPOINT=/app/models/resnet18-baseline.pt \
    ANIME_API_ASSETS_DIR=/app/assets \
    ANIME_API_CHARACTERS_JSON=/app/assets/characters.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "anime_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
