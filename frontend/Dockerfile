# Built from the repository root, not from frontend/:
#   docker build -f frontend/Dockerfile .
# The build needs the workspace root's pyproject.toml and uv.lock.

FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.8.18 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY frontend/pyproject.toml frontend/
COPY backend/pyproject.toml backend/
COPY training/pyproject.toml training/

RUN mkdir -p frontend/src/anime_ui backend/src/anime_api training/src/anime_training \
    && touch frontend/src/anime_ui/__init__.py \
            backend/src/anime_api/__init__.py \
            training/src/anime_training/__init__.py \
    && uv sync --locked --package anime-ui --no-dev

COPY frontend/src frontend/src
COPY frontend/app.py frontend/
COPY frontend/pages frontend/pages
COPY frontend/.streamlit frontend/.streamlit

RUN uv sync --locked --package anime-ui --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Service name, not localhost: inside Compose the backend is a separate
# container. The browser never uses this URL -- assets are proxied through this
# process precisely so no backend hostname has to be browser-reachable.
ENV ANIME_UI_API_BASE_URL=http://backend:8000

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "frontend/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
