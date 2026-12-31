"""WebSocket real-time chat endpoint (Phase 9)."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from backend.schemas import ChatRequest
from backend.security import record_security_audit
from backend.services.errors import QueueClosedError, QueueFullError, TaskError
from backend.services.runner import submit_and_wait
from backend.services.tasks import chat_task

from .deps import authenticate_websocket, client_host, persist_chat_turn

logger = logging.getLogger("supervision.ws")
router = APIRouter(tags=["realtime"])


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _error(code: str, message: str) -> dict[str, str]:
    return {"type": "error", "code": code, "message": message}


def _validation_message(exc: ValidationError) -> str:
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    if not errors:
        return "Invalid request."
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "invalid value"))[:160]
    return f"Invalid {location}: {message}" if location else message


@router.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    """Authenticated JSON chat socket with ping/pong, status and heartbeat messages.

    Client -> server: ``{"type":"chat","text":...}``, ``{"type":"ping"}``,
    ``{"type":"status"}``. Server -> client: ``hello``, ``reply``, ``pong``, ``status``,
    ``heartbeat`` and ``error`` messages. Chat turns run in the shared inference queue,
    so the event loop stays responsive and GPU/RAM load stays bounded.
    """
    settings = websocket.app.state.settings
    auth = authenticate_websocket(websocket)
    host = client_host(websocket)
    if not auth.allowed:
        # Reject during the handshake; the reason never echoes the presented token.
        record_security_audit(
            websocket.app.state,
            "security.auth_failed",
            client_host=host,
            detail={"reason": auth.reason, "surface": "ws", "path": "/ws/chat"},
        )
        await websocket.close(code=1008, reason=auth.reason)
        return
    limiter = websocket.app.state.rate_limiter
    allowed, retry_after = limiter.check(f"ws:{host}")
    if not allowed:
        record_security_audit(
            websocket.app.state,
            "security.rate_limited",
            client_host=host,
            detail={
                "surface": "ws_connect",
                "path": "/ws/chat",
                "retry_after_s": round(retry_after, 1),
            },
        )
        await websocket.close(code=1008, reason="rate_limited")
        return

    monitor = websocket.app.state.monitor
    services = websocket.app.state.services
    queue = websocket.app.state.queue
    await websocket.accept()
    monitor.ws_opened()
    heartbeat_s = max(0.05, float(settings.ws_heartbeat_s))
    max_message_bytes = int(settings.ws_max_message_bytes)
    try:
        await websocket.send_json(
            {
                "type": "hello",
                "app": settings.app_name,
                "version": settings.app_version,
                "heartbeat_s": heartbeat_s,
                "protocol": 1,
            }
        )
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=heartbeat_s)
            except TimeoutError:
                await websocket.send_json({"type": "heartbeat", "ts": _utc_now()})
                continue
            if len(raw.encode("utf-8")) > max_message_bytes:
                await websocket.send_json(
                    _error("message_too_large", "Message exceeds the maximum size.")
                )
                await websocket.close(code=1009, reason="message too large")
                break
            message_allowed, message_retry = limiter.check(f"ws-msg:{host}")
            if not message_allowed:
                record_security_audit(
                    websocket.app.state,
                    "security.rate_limited",
                    client_host=host,
                    detail={
                        "surface": "ws_message",
                        "path": "/ws/chat",
                        "retry_after_s": round(message_retry, 1),
                    },
                )
                await websocket.send_json(
                    _error("rate_limited", "Too many messages; retry later.")
                )
                await websocket.close(code=1008, reason="rate_limited")
                break
            monitor.ws_message()
            try:
                data = json.loads(raw)
            except ValueError:
                await websocket.send_json(_error("invalid_json", "Message must be valid JSON."))
                continue
            if not isinstance(data, dict):
                await websocket.send_json(
                    _error("invalid_message", "Message must be a JSON object.")
                )
                continue
            message_type = data.get("type")
            if message_type == "ping":
                await websocket.send_json({"type": "pong", "ts": _utc_now()})
            elif message_type == "status":
                await websocket.send_json(
                    {
                        "type": "status",
                        "status": {
                            "app": settings.app_name,
                            "version": settings.app_version,
                            "queue": queue.stats(),
                            "monitor": monitor.stats(),
                        },
                    }
                )
            elif message_type == "chat":
                payload = {key: value for key, value in data.items() if key != "type"}
                try:
                    chat_request = ChatRequest.model_validate(payload)
                except ValidationError as exc:
                    await websocket.send_json(
                        _error("invalid_request", _validation_message(exc))
                    )
                    continue
                try:
                    snapshot = await submit_and_wait(
                        queue,
                        "chat_ws",
                        chat_task(services, chat_request),
                        timeout_s=float(settings.request_timeout_s),
                        meta={"visual_items": len(chat_request.visual_context)},
                    )
                except QueueFullError:
                    await websocket.send_json(
                        _error("queue_full", "Server queue is full; retry later.")
                    )
                    continue
                except QueueClosedError:
                    await websocket.send_json(
                        _error("queue_closed", "Server queue is shutting down.")
                    )
                    continue
                except TaskError as exc:
                    await websocket.send_json(_error(exc.code, exc.message))
                    continue
                if snapshot.get("status") == "succeeded":
                    result = snapshot.get("result")
                    if isinstance(result, dict):
                        await asyncio.to_thread(
                            persist_chat_turn,
                            websocket,
                            session_id=chat_request.session_id,
                            user_text=chat_request.text,
                            result=result,
                        )
                    await websocket.send_json({"type": "reply", "reply": result})
                else:
                    error = snapshot.get("error") or {}
                    await websocket.send_json(
                        _error(
                            str(error.get("code") or "job_failed"),
                            str(error.get("message") or "Task failed."),
                        )
                    )
            else:
                await websocket.send_json(
                    _error("unknown_type", "Supported message types: chat, ping, status.")
                )
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - connection errors must not crash the server
        logger.warning("ws_error error_type=%s", type(exc).__name__)
    finally:
        monitor.ws_closed()


__all__ = ["router"]
