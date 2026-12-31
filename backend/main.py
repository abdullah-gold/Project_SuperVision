"""FastAPI entry point for the Super Vision AI local server (Phase 9/10).

The public surface is a single liveness route (`/health`) plus authenticated REST routes
under `/api/v1` and an authenticated WebSocket at `/ws/chat`. Heavy AI libraries are
constructed lazily behind ``ServiceRegistry`` and all inference runs in the bounded
``JobQueue`` worker threads, never inside request handlers or on the event loop. Phase 10
initializes the local SQLite app database and storage layout lazily in the lifespan, then
persists chat turns and job snapshots locally without touching the user visual-memory store
until the user saves observations.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.api import chat as chat_api
from backend.api import jobs as jobs_api
from backend.api import media as media_api
from backend.api import memory as memory_api
from backend.api import storage as storage_api
from backend.api import system as system_api
from backend.api import ws as ws_api
from backend.api.deps import auth_error_response, client_host
from backend.core.config import Settings, get_settings
from backend.database import Database, StorageManager
from backend.schemas import HealthResponse
from backend.security import (
    SlidingWindowRateLimiter,
    evaluate_auth,
    install_log_redaction,
    is_loopback_host,
)
from backend.services.monitor import Monitor
from backend.services.queue import JobQueue
from backend.services.registry import ServiceRegistry

logger = logging.getLogger("supervision.server")

PROTECTED_PREFIX = "/api/v1"


def create_app(
    settings: Settings | None = None,
    *,
    services: ServiceRegistry | None = None,
    queue: JobQueue | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    monitor: Monitor | None = None,
    database: Database | None = None,
) -> FastAPI:
    """Build a configured FastAPI app; tests may inject fakes for all collaborators."""
    settings = settings or get_settings()
    install_log_redaction()
    services = services or ServiceRegistry(settings)
    queue = queue or JobQueue(
        max_workers=int(settings.queue_workers),
        max_pending=int(settings.queue_max_pending),
        retention_s=float(settings.job_retention_s),
    )
    database = database or Database(settings)
    limiter = rate_limiter or SlidingWindowRateLimiter(int(settings.rate_limit_per_minute))
    monitor = monitor or Monitor(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not settings.api_token and not is_loopback_host(settings.host):
            logger.warning(
                "server_lan_without_token host=%s: protected routes reject non-loopback "
                "clients until SUPERVISION_API_TOKEN is configured",
                settings.host,
            )
        database_ready = False
        try:
            StorageManager(settings).ensure_layout()
            database.initialize()
            interrupted = database.jobs.mark_interrupted()
            if interrupted:
                logger.warning("jobs_marked_interrupted count=%s", interrupted)
            max_result_bytes = int(settings.job_persist_result_max_bytes)

            def persist_job_snapshot(snapshot: dict[str, object]) -> None:
                database.jobs.upsert(
                    snapshot,
                    max_result_bytes=max_result_bytes,
                )

            queue.set_persistence(persist_job_snapshot)
            database_ready = True
        except Exception as exc:  # noqa: BLE001 - keep server usable in memory-only mode
            logger.warning("database_init_failed error_type=%s", type(exc).__name__)
        queue.start()
        logger.info(
            "server_started host=%s port=%s queue_workers=%s queue_max_pending=%s "
            "token_configured=%s database_ready=%s",
            settings.host,
            settings.port,
            queue.max_workers,
            queue.max_pending,
            bool(settings.api_token),
            database_ready,
        )
        try:
            yield
        finally:
            queue.shutdown(cancel_pending=True, wait=True, timeout=5.0)
            queue.set_persistence(None)
            services.close()
            database.close()
            logger.info("server_stopped")

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Bengali-first personal visual intelligence assistant — local PC server.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.services = services
    app.state.queue = queue
    app.state.rate_limiter = limiter
    app.state.monitor = monitor
    app.state.database = database

    max_upload_bytes = int(settings.max_upload_mb) * 1024 * 1024
    max_body_bytes = max_upload_bytes + 1024 * 1024

    @app.middleware("http")
    async def guard_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        path = request.url.path
        protected = path == PROTECTED_PREFIX or path.startswith(PROTECTED_PREFIX + "/")
        request_id = uuid.uuid4().hex[:12]
        monitor.request_started()
        started = time.perf_counter()
        status_code = 500
        try:
            if protected:
                host = client_host(request)
                allowed, retry_after = limiter.check(host)
                if not allowed:
                    status_code = 429
                    response = JSONResponse(
                        status_code=429,
                        content={
                            "detail": {
                                "code": "rate_limited",
                                "message": "Too many requests; retry later.",
                            }
                        },
                        headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
                    )
                    response.headers["X-Request-ID"] = request_id
                    return response
                auth = evaluate_auth(request.headers, settings.api_token, host)
                if not auth.allowed:
                    status_code = auth.status_code
                    response = auth_error_response(auth)
                    response.headers["X-Request-ID"] = request_id
                    return response
                if request.method in ("POST", "PUT", "PATCH"):
                    declared = request.headers.get("content-length")
                    if declared is not None:
                        try:
                            length = int(declared)
                        except ValueError:
                            length = 0
                        if length > max_body_bytes:
                            status_code = 413
                            response = JSONResponse(
                                status_code=413,
                                content={
                                    "detail": {
                                        "code": "request_too_large",
                                        "message": "Request body exceeds the upload size limit.",
                                    }
                                },
                            )
                            response.headers["X-Request-ID"] = request_id
                            return response
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            monitor.request_finished(status_code, (time.perf_counter() - started) * 1000.0)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, str]:
        """Public liveness check used by scripts, tests, and the Android client."""
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        }

    app.include_router(system_api.router)
    app.include_router(chat_api.router)
    app.include_router(memory_api.router)
    app.include_router(media_api.router)
    app.include_router(storage_api.router)
    app.include_router(jobs_api.router)
    app.include_router(ws_api.router)
    return app


app = create_app()


__all__ = ["app", "create_app"]
