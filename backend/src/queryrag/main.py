from pathlib import Path

import psycopg
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from queryrag.api.documents import router as documents_router
from queryrag.api.query import router as query_router
from queryrag.api.search import router as search_router
from queryrag.config import get_settings
from queryrag.observability import RequestIDMiddleware, configure_logging
from queryrag.schemas import HealthResponse, ReadinessResponse

settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(
    title="QueryRAG API",
    version="0.1.0",
)


def add_cors(app: FastAPI, origins: list[str]) -> None:
    """Let a browser page on another origin (e.g. Next.js dev on :3000) call the API.

    In production the frontend is served by this app (same origin), so the list
    is empty and no CORS headers are sent.
    """
    if not origins:
        return

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID", "X-Session-ID"],
        expose_headers=["X-Request-ID"],  # lets frontend code read it
    )


app.add_middleware(RequestIDMiddleware)
add_cors(app, settings.cors_origin_list())  # added last = runs first

# Product routes live under /api so they never clash with frontend pages.
# /health and /ready stay at the root for Render and monitoring.
app.include_router(documents_router, prefix="/api")
app.include_router(search_router, prefix="/api")
app.include_router(query_router, prefix="/api")


@app.get("/health", response_model=HealthResponse)
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "queryrag",
    }


@app.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Not ready: database missing or unreachable",
        },
    },
)
def ready() -> dict[str, str] | JSONResponse:
    settings = get_settings()

    if not settings.database_url:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "database": "missing_configuration",
            },
        )

    try:
        with psycopg.connect(
            settings.database_url,
            connect_timeout=2,
        ) as connection:
            connection.execute("SELECT 1")
    except psycopg.Error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "database": "unavailable",
            },
        )

    return {
        "status": "ready",
        "database": "ok",
    }


# A production build runs `npm run build` first. Check both the source tree and
# the repo working directory, so this also works if the backend is installed.
# Local backend-only tests can still import the API before the static frontend exists.
frontend_candidates = (
    Path(__file__).resolve().parents[3] / "frontend" / "out",
    Path.cwd() / "frontend" / "out",
    Path.cwd().parent / "frontend" / "out",
)
frontend_static_dir = next(
    (candidate for candidate in frontend_candidates if candidate.is_dir()),
    frontend_candidates[0],
)
if frontend_static_dir.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(frontend_static_dir), html=True),
        name="frontend",
    )
