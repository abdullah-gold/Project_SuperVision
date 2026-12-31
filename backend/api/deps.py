"""FastAPI dependencies, auth wiring and HTTP error mapping (Phase 9/10)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, NoReturn

from fastapi import Depends, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.core.config import Settings
from backend.database import Database
from backend.security import AuthResult, evaluate_auth, evaluate_ws_auth
from backend.services.errors import QueueClosedError, QueueFullError, TaskError
from backend.services.monitor import Monitor
from backend.services.queue import Job, JobQueue
from backend.services.registry import ServiceRegistry
from backend.services.runner import submit_and_wait

# HTTPBearer is used only to document the scheme; actual policy lives in evaluate_auth and
# accepts either `Authorization: Bearer` or `X-API-Token`.
logger = logging.getLogger("supervision.api")

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="Local API token (SUPERVISION_API_TOKEN) via Authorization: Bearer or X-API-Token.",
)


def client_host(request: Request | WebSocket) -> str:
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client is not None else None
    return str(host or "unknown")


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_services(request: Request) -> ServiceRegistry:
    return request.app.state.services


def get_queue(request: Request) -> JobQueue:
    return request.app.state.queue


def get_monitor(request: Request) -> Monitor:
    return request.app.state.monitor


def get_rate_limiter(request: Request) -> Any:
    return request.app.state.rate_limiter


def get_database(request: Request) -> Database:
    return request.app.state.database


def persist_chat_turn(
    request: Request | WebSocket,
    *,
    session_id: str,
    user_text: str,
    result: dict[str, Any],
) -> None:
    """Persist one successful chat turn locally; failures never break the reply."""
    database = getattr(request.app.state, "database", None)
    if database is None:
        return
    try:
        database.chat.record_turn(session_id, user_text, result)
    except Exception as exc:  # noqa: BLE001 - history persistence is best-effort
        logger.warning("chat_persist_failed error_type=%s", type(exc).__name__)


async def require_auth(
    request: Request,
    _credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthResult:
    settings: Settings = request.app.state.settings
    result = evaluate_auth(request.headers, settings.api_token, client_host(request))
    if not result.allowed:
        raise HTTPException(status_code=result.status_code, detail=result.error_detail())
    return result


def auth_error_response(result: AuthResult) -> JSONResponse:
    return JSONResponse(
        status_code=result.status_code,
        content={"detail": result.error_detail()},
    )


def authenticate_websocket(websocket: WebSocket) -> AuthResult:
    settings: Settings = websocket.app.state.settings
    query_token = websocket.query_params.get("token")
    return evaluate_ws_auth(
        websocket.headers,
        query_token,
        settings.api_token,
        client_host(websocket),
    )


def confirmation_error(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"code": "confirmation_required", "message": message})


def bad_request(code: str, message: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"code": code, "message": message})


def not_found(code: str, message: str) -> HTTPException:
    return HTTPException(status_code=404, detail={"code": code, "message": message})


def submit_job_or_http(
    queue: JobQueue,
    kind: str,
    func: Callable[[], Any],
    *,
    meta: dict[str, Any] | None = None,
) -> Job:
    try:
        return queue.submit(kind, func, meta=meta)
    except QueueFullError as exc:
        raise HTTPException(
            status_code=429,
            detail={"code": "queue_full", "message": str(exc)},
            headers={"Retry-After": "1"},
        ) from exc
    except QueueClosedError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "queue_closed", "message": "Job queue is shutting down."},
        ) from exc


def raise_for_job_error(snapshot: dict[str, Any]) -> NoReturn:
    error = snapshot.get("error") or {}
    code = str(error.get("code") or "job_failed")
    message = str(error.get("message") or "Task failed.")
    try:
        status_code = int(error.get("status_code") or 500)
    except (TypeError, ValueError):
        status_code = 500
    if not 400 <= status_code <= 599:
        status_code = 500
    raise HTTPException(status_code=status_code, detail={"code": code, "message": message})


async def wait_for_job_result(
    request: Request,
    queue: JobQueue,
    kind: str,
    func: Callable[[], Any],
    *,
    meta: dict[str, Any] | None = None,
) -> Any:
    settings: Settings = request.app.state.settings
    try:
        snapshot = await submit_and_wait(
            queue,
            kind,
            func,
            timeout_s=settings.request_timeout_s,
            meta=meta,
        )
    except QueueFullError as exc:
        raise HTTPException(
            status_code=429,
            detail={"code": "queue_full", "message": str(exc)},
            headers={"Retry-After": "1"},
        ) from exc
    except QueueClosedError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "queue_closed", "message": "Job queue is shutting down."},
        ) from exc
    except TaskError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
    if snapshot.get("status") != "succeeded":
        raise_for_job_error(snapshot)
    return snapshot.get("result")


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload with a hard byte cap (413 when exceeded, 400 when empty)."""
    data = await upload.read(int(max_bytes) + 1)
    if len(data) > int(max_bytes):
        megabytes = max_bytes / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail={
                "code": "file_too_large",
                "message": f"Uploaded file exceeds the {megabytes:.0f} MB limit.",
            },
        )
    if not data:
        raise HTTPException(
            status_code=400,
            detail={"code": "empty_file", "message": "Uploaded file is empty."},
        )
    return data


def job_submit_payload(job: Job) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "poll_url": f"/api/v1/jobs/{job.id}",
    }


__all__ = [
    "auth_error_response",
    "authenticate_websocket",
    "bad_request",
    "bearer_scheme",
    "client_host",
    "confirmation_error",
    "get_database",
    "get_monitor",
    "get_queue",
    "get_rate_limiter",
    "get_services",
    "get_settings",
    "job_submit_payload",
    "not_found",
    "persist_chat_turn",
    "raise_for_job_error",
    "read_upload_limited",
    "require_auth",
    "submit_job_or_http",
    "wait_for_job_result",
]
