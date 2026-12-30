"""Shared Pydantic base models and common response schemas (Phase 9)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base model rejecting unknown fields so clients get clear validation errors."""

    model_config = ConfigDict(extra="forbid")


class HealthResponse(StrictModel):
    status: str
    app: str
    version: str
    environment: str


class ErrorDetail(StrictModel):
    code: str
    message: str


class ErrorResponse(StrictModel):
    detail: ErrorDetail


class JobSubmitResponse(StrictModel):
    job_id: str
    kind: str
    status: str
    poll_url: str
    created_at: str | None = None


class JobSnapshot(StrictModel):
    job_id: str
    kind: str
    status: str
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    queue_wait_ms: float | None = None
    duration_ms: float | None = None
    result: Any | None = None
    error: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None


class JobListResponse(StrictModel):
    jobs: list[JobSnapshot]
    count: int


__all__ = [
    "ErrorDetail",
    "ErrorResponse",
    "HealthResponse",
    "JobListResponse",
    "JobSnapshot",
    "JobSubmitResponse",
    "StrictModel",
]
