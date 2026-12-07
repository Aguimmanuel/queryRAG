# Build the Next.js static export that FastAPI serves at `/`.
FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Install uv from its official image, then run the Python API and static UI together.
FROM ghcr.io/astral-sh/uv:0.10.2 AS uv-bin
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# PyMuPDF layout processing uses ONNX Runtime, which needs libgomp on slim Debian.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv-bin /uv /uvx /usr/local/bin/

WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock backend/README.md ./
COPY backend/src ./src
COPY backend/migrations ./migrations
COPY backend/alembic.ini ./alembic.ini
RUN uv sync --locked --no-dev --no-editable

# main.py serves this directory when the API process runs from /app/backend.
COPY --from=frontend-build /build/frontend/out /app/frontend/out

ENV PATH="/app/backend/.venv/bin:${PATH}" \
    PORT=10000

EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn queryrag.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
