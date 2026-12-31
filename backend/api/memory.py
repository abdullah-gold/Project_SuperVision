"""User-controlled visual-memory REST routes (Phase 9)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, Query, Request, UploadFile

from backend.database import StorageManager, StorageQuotaError
from backend.schemas import (
    MemoryDeleteAllRequest,
    MemoryPruneRequest,
    MemorySearchTextRequest,
    parse_tags_param,
)
from backend.services.tasks import (
    memory_save_task,
    memory_search_image_task,
    memory_search_text_task,
    public_observation,
    public_search_result,
)

from .deps import (
    bad_request,
    confirmation_error,
    get_services,
    get_settings,
    not_found,
    read_upload_limited,
    require_auth,
    wait_for_job_result,
)

router = APIRouter(prefix="/api/v1", tags=["memory"], dependencies=[Depends(require_auth)])

_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"


def _tags_or_400(raw: str | None) -> list[str]:
    try:
        return parse_tags_param(raw)
    except ValueError as exc:
        raise bad_request("invalid_tags", str(exc)) from exc


@router.get("/memory/stats")
def memory_stats(request: Request) -> dict[str, Any]:
    """Store counts/sizes/embedding info (does not load the embedding model)."""
    return get_services(request).memory().stats()


@router.get("/memory/observations")
def list_observations(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    start_time: datetime | None = Query(default=None),
    end_time: datetime | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    source: str | None = Query(default=None, max_length=128),
    tags: str | None = Query(default=None),
) -> dict[str, Any]:
    """List saved observations (newest first) with optional metadata filters."""
    tag_list = _tags_or_400(tags)
    memory = get_services(request).memory()
    try:
        observations = memory.list_observations(
            limit=limit,
            start_time=start_time,
            end_time=end_time,
            min_confidence=min_confidence,
            source=source,
            tags=tag_list or None,
        )
    except (ValueError, TypeError) as exc:
        raise bad_request("invalid_query", str(exc)[:200]) from exc
    return {
        "observations": [public_observation(obs.to_dict()) for obs in observations],
        "count": len(observations),
        "total": memory.count(),
    }


@router.get("/memory/observations/{observation_id}")
def get_observation(
    request: Request,
    observation_id: str = Path(..., pattern=_ID_PATTERN),
) -> dict[str, Any]:
    observation = get_services(request).memory().get(observation_id)
    if observation is None:
        raise not_found("observation_not_found", "Observation not found.")
    return public_observation(observation.to_dict())


@router.post("/memory/observations")
async def save_observation(
    request: Request,
    file: UploadFile = File(...),
    confidence: float = Form(...),
    confirm: bool = Form(default=False),
    description: str | None = Form(default=None),
    source: str | None = Form(default=None),
    tags: str | None = Form(default=None),
    observation_id: str | None = Form(default=None),
    timestamp: datetime | None = Form(default=None),
) -> dict[str, Any]:
    """Save one explicitly confirmed observation (image + metadata) to visual memory."""
    if not confirm:
        raise confirmation_error("Saving an observation requires the form field confirm=true.")
    if not 0.0 <= float(confidence) <= 1.0:
        raise bad_request("invalid_observation", "confidence must be between 0 and 1.")
    tag_list = _tags_or_400(tags)
    settings = get_settings(request)
    raw = await read_upload_limited(file, int(settings.max_upload_mb) * 1024 * 1024)
    try:
        StorageManager(settings).check_capacity(len(raw))
    except StorageQuotaError as exc:
        raise HTTPException(
            status_code=507,
            detail={"code": "storage_quota_exceeded", "message": str(exc)},
        ) from exc
    services = get_services(request)
    queue = request.app.state.queue
    result = await wait_for_job_result(
        request,
        queue,
        "memory_save",
        memory_save_task(
            services,
            raw,
            confidence=float(confidence),
            timestamp=timestamp,
            description=description,
            source=source,
            tags=tag_list or None,
            observation_id=observation_id,
        ),
        meta={"size_bytes": len(raw)},
    )
    return dict(result)


@router.post("/memory/search")
async def search_memory_text(
    request: Request,
    body: MemorySearchTextRequest,
) -> dict[str, Any]:
    """Search saved observations by English text query (CLIP embedding similarity)."""
    services = get_services(request)
    queue = request.app.state.queue
    result = await wait_for_job_result(
        request,
        queue,
        "memory_search",
        memory_search_text_task(
            services,
            query_text=body.query_text,
            top_k=body.top_k,
            start_time=body.start_time,
            end_time=body.end_time,
            min_confidence=body.min_confidence,
            source=body.source,
            tags=body.tags or None,
        ),
    )
    return public_search_result(result)


@router.post("/memory/search/image")
async def search_memory_image(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Form(default=10, ge=1, le=100),
    start_time: datetime | None = Form(default=None),
    end_time: datetime | None = Form(default=None),
    min_confidence: float | None = Form(default=None, ge=0.0, le=1.0),
    source: str | None = Form(default=None),
    tags: str | None = Form(default=None),
) -> dict[str, Any]:
    """Search saved observations by an uploaded image."""
    tag_list = _tags_or_400(tags)
    settings = get_settings(request)
    raw = await read_upload_limited(file, int(settings.max_upload_mb) * 1024 * 1024)
    services = get_services(request)
    queue = request.app.state.queue
    result = await wait_for_job_result(
        request,
        queue,
        "memory_search_image",
        memory_search_image_task(
            services,
            raw,
            top_k=top_k,
            start_time=start_time,
            end_time=end_time,
            min_confidence=min_confidence,
            source=source,
            tags=tag_list or None,
        ),
        meta={"size_bytes": len(raw)},
    )
    return public_search_result(result)


@router.delete("/memory/observations/{observation_id}")
def delete_observation(
    request: Request,
    observation_id: str = Path(..., pattern=_ID_PATTERN),
    confirm: bool = Query(default=False),
) -> dict[str, Any]:
    """Delete one saved observation and its image; requires ``?confirm=true``."""
    if not confirm:
        raise confirmation_error("Deleting an observation requires the query parameter confirm=true.")
    deleted = get_services(request).memory().delete(observation_id)
    if not deleted:
        raise not_found("observation_not_found", "Observation not found.")
    return {"deleted": True, "observation_id": observation_id}


@router.post("/memory/delete-all")
def delete_all_observations(request: Request, body: MemoryDeleteAllRequest) -> dict[str, Any]:
    """Delete every saved observation; requires confirm=true and confirm_text='DELETE ALL'."""
    if not body.confirm or body.confirm_text != "DELETE ALL":
        raise confirmation_error(
            'Deleting all observations requires confirm=true and confirm_text="DELETE ALL".'
        )
    deleted = get_services(request).memory().delete_all()
    return {"deleted": int(deleted)}


@router.post("/memory/prune")
def prune_observations(request: Request, body: MemoryPruneRequest) -> dict[str, Any]:
    """Delete observations older than N days; requires confirm=true."""
    if not body.confirm:
        raise confirmation_error("Pruning observations requires confirm=true.")
    deleted = get_services(request).memory().prune_older_than(body.older_than_days)
    return {"deleted": int(deleted), "older_than_days": float(body.older_than_days)}


__all__ = ["router"]
