"""Chat and brain request/response schemas (Phase 9)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, field_validator

from .common import StrictModel

SESSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$"


class VisualContextIn(StrictModel):
    """One current visual observation supplied by a client/vision model."""

    observation_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=1000)
    timestamp: datetime | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    source: str | None = Field(default=None, max_length=128)
    tags: list[str] = Field(default_factory=list, max_length=32)
    score: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("observation_id", "description")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = " ".join(str(value).split())
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned


class ChatRequest(StrictModel):
    text: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default", pattern=SESSION_ID_PATTERN)
    visual_context: list[VisualContextIn] = Field(default_factory=list, max_length=10)
    debug: bool = False

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


class ChatResponse(StrictModel):
    text: str
    session_id: str
    intent: str
    route: str
    language: str
    llm_used: bool = False
    tools_used: list[str] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty: dict[str, Any] | None = None
    query_original: str | None = None
    query_used: str | None = None
    translated: bool = False
    translation_source: str | None = None
    routing_source: str | None = None
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0
    decision: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


__all__ = ["SESSION_ID_PATTERN", "ChatRequest", "ChatResponse", "VisualContextIn"]
