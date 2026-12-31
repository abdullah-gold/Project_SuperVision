"""Background job inspection, history and cancellation routes (Phase 9/10)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from backend.schemas import JobListResponse, JobSnapshot
from backend.services.errors import JobNotCancellableError, JobNotFoundError

from .deps import get_database, get_queue, not_found, require_auth

logger = logging.getLogger("supervision.jobs")
router = APIRouter(prefix="/api/v1", tags=["jobs"], dependencies=[Depends(require_auth)])

_JOB_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


@router.get("/jobs", response_model=JobListResponse)
def list_jobs(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """List recent jobs newest first (live queue + persisted history, results omitted)."""
    jobs = get_queue(request).list_jobs(limit=limit, include_result=False)
    try:
        history = get_database(request).jobs.list_jobs(limit=limit, include_result=False)
    except Exception as exc:  # noqa: BLE001 - history must not break live job listing
        logger.warning("job_history_list_failed error_type=%s", type(exc).__name__)
        history = []
    seen = {str(row.get("job_id")) for row in jobs}
    for row in history:
        if len(jobs) >= limit:
            break
        job_id = str(row.get("job_id"))
        if job_id in seen:
            continue
        seen.add(job_id)
        jobs.append(row)
    return {"jobs": jobs, "count": len(jobs)}


@router.get("/jobs/{job_id}", response_model=JobSnapshot)
def get_job(
    request: Request,
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
) -> dict[str, Any]:
    try:
        return get_queue(request).get(job_id, include_result=True)
    except JobNotFoundError as exc:
        try:
            persisted = get_database(request).jobs.get(job_id, include_result=True)
        except Exception as db_exc:  # noqa: BLE001 - report not found if history unavailable
            logger.warning("job_history_get_failed error_type=%s", type(db_exc).__name__)
            persisted = None
        if persisted is not None:
            return persisted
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
        try:
            persisted = get_database(request).jobs.get(job_id, include_result=False)
        except Exception as db_exc:  # noqa: BLE001 - history optional for cancellation
            logger.warning("job_history_get_failed error_type=%s", type(db_exc).__name__)
            persisted = None
        if persisted is not None:
            status = str(persisted.get("status"))
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "job_not_cancellable",
                    "message": f"Job cannot be cancelled in status {status!r}.",
                },
            ) from exc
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
