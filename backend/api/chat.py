"""Chat and brain info routes (Phase 9)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.schemas import ChatRequest, ChatResponse
from backend.services.tasks import chat_task

from .deps import get_queue, get_services, require_auth, wait_for_job_result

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
    return ChatResponse.model_validate(result)


@router.get("/brain/info")
def brain_info(request: Request) -> dict[str, object]:
    """Local brain configuration, whitelisted tools and context stats (no LLM call)."""
    return get_services(request).brain().info()


__all__ = ["router"]
