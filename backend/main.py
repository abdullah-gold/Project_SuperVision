"""FastAPI entry point for the Super Vision AI local server."""

from __future__ import annotations

from fastapi import FastAPI

from backend.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Bengali-first personal visual intelligence assistant — local PC server.",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Basic liveness check used by scripts, tests, and the Android client."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
    }
