"""Chat, brain info and local chat-history routes (Phase 9/10)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Path, Query, Request

from backend.schemas import SESSION_ID_PATTERN, ChatRequest, ChatResponse
from backend.services.tasks import chat_task

from .deps import (
    confirmation_error,
    get_database,
    get_queue,
    get_services,
    not_found,
    persist_chat_turn,
    require_auth,
    wait_for_job_result,
)

router = APIRouter(prefix="/api/v1", tags=["chat"], dependencies=[Depends(require_auth)])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    """Run one user turn through the brain in the inference queue and return its reply."""
    services = get_services(request)
    queue = get_queue(request)
    result = await wait_for_job_result(
        request,
        queue,
        "chat",
        chat_task(services, body),
        meta={"visual_items": len(body.visual_context)},
    )
    response = ChatResponse.model_validate(result)
    await asyncio.to_thread(
        persist_chat_turn,
        request,
        session_id=body.session_id,
        user_text=body.text,
        result=response.model_dump(),
    )
    return response


@router.get("/brain/info")
def brain_info(request: Request) -> dict[str, object]:
    """Local brain configuration, whitelisted tools and context stats (no LLM call)."""
    return get_services(request).brain().info()


@router.get("/chat/sessions")
def list_chat_sessions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """List persisted local chat sessions newest first (Phase 10)."""
    sessions = get_database(request).chat.list_sessions(limit=limit)
    return {"sessions": sessions, "count": len(sessions)}


@router.get("/chat/sessions/{session_id}")
def get_chat_session(
    request: Request,
    session_id: str = Path(..., pattern=SESSION_ID_PATTERN),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    """Return one persisted chat session with its most recent messages."""
    session = get_database(request).chat.get_session(
        session_id,
        include_messages=True,
        limit=limit,
    )
    if session is None:
        raise not_found("session_not_found", "Chat session not found.")
    return session


@router.delete("/chat/sessions/{session_id}")
def delete_chat_session(
    request: Request,
    session_id: str = Path(..., pattern=SESSION_ID_PATTERN),
    confirm: bool = Query(default=False),
) -> dict[str, Any]:
    """Delete one persisted chat session and its messages; requires ``?confirm=true``."""
    if not confirm:
        raise confirmation_error(
            "Deleting a chat session requires the query parameter confirm=true."
        )
    database = get_database(request)
    if not database.chat.delete_session(session_id):
        raise not_found("session_not_found", "Chat session not found.")
    database.record_audit("chat.session_deleted", actor="api", subject=session_id)
    return {"deleted": True, "session_id": session_id}


__all__ = ["router"]
