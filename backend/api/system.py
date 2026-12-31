"""System status and monitoring routes (Phase 9)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.security import public_auth_status

from .deps import (
    get_database,
    get_monitor,
    get_queue,
    get_rate_limiter,
    get_services,
    require_auth,
)

router = APIRouter(prefix="/api/v1", tags=["system"], dependencies=[Depends(require_auth)])


@router.get("/status")
def status(request: Request) -> dict[str, object]:
    """Service summary: auth mode (no secrets), queue, instantiated services, counters."""
    settings = request.app.state.settings
    queue = get_queue(request)
    services = get_services(request)
    monitor = get_monitor(request)
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "uptime_s": round(monitor.uptime_s, 3),
        "auth": public_auth_status(settings.api_token),
        "queue": queue.stats(),
        "services": services.info(),
        "database": get_database(request).health(),
        "websocket_connections": monitor.ws_connections,
        "requests": monitor.stats(),
    }


@router.get("/monitor")
def monitor_snapshot(request: Request) -> dict[str, object]:
    """System/process/GPU/queue/WebSocket monitoring snapshot (no model loading)."""
    queue = get_queue(request)
    monitor = get_monitor(request)
    services = get_services(request)
    limiter = get_rate_limiter(request)
    return monitor.snapshot(
        queue_stats=queue.stats(),
        extra={
            "services_instantiated": services.instantiated(),
            "rate_limit": limiter.stats(),
            "database": get_database(request).health(),
        },
    )


__all__ = ["router"]
