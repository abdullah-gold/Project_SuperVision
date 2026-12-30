"""Background job inspection and cancellation routes (Phase 9)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from backend.schemas import JobListResponse, JobSnapshot
from backend.services.errors import JobNotCancellableError, JobNotFoundError

from .deps import get_queue, not_found, require_auth

router = APIRouter(prefix="/api/v1", tags=["jobs"], dependencies=[Depends(require_auth)])

_JOB_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


@router.get("/jobs", response_model=JobListResponse)
def list_jobs(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """List recent jobs newest first (results omitted; fetch one job for its result)."""
    jobs = get_queue(request).list_jobs(limit=limit, include_result=False)
    return {"jobs": jobs, "count": len(jobs)}


@router.get("/jobs/{job_id}", response_model=JobSnapshot)
def get_job(
    request: Request,
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
) -> dict[str, Any]:
    try:
        return get_queue(request).get(job_id, include_result=True)
    except JobNotFoundError as exc:
        raise not_found("job_not_found", "Job not found or expired.") from exc


@router.delete("/jobs/{job_id}", response_model=JobSnapshot)
def cancel_job(
    request: Request,
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
) -> dict[str, Any]:
    """Cancel a still-queued job; running/finished jobs cannot be cancelled."""
    try:
        return get_queue(request).cancel(job_id)
    except JobNotFoundError as exc:
        raise not_found("job_not_found", "Job not found or expired.") from exc
    except JobNotCancellableError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "job_not_cancellable",
                "message": f"Job cannot be cancelled in status {exc.status!r}.",
            },
        ) from exc


__all__ = ["router"]
