"""Visual-memory request schemas (Phase 9)."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, field_validator

from .common import StrictModel

MAX_TAGS = 32
MAX_TAG_LEN = 64


class MemorySearchTextRequest(StrictModel):
    query_text: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=10, ge=1, le=100)
    start_time: datetime | None = None
    end_time: datetime | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: str | None = Field(default=None, max_length=128)
    tags: list[str] = Field(default_factory=list, max_length=MAX_TAGS)

    @field_validator("query_text")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("query_text must not be blank")
        return cleaned


class MemoryDeleteAllRequest(StrictModel):
    confirm: bool = False
    confirm_text: str = Field(default="", max_length=64)


class MemoryPruneRequest(StrictModel):
    older_than_days: float = Field(ge=0.0, le=36500.0)
    confirm: bool = False


def parse_tags_param(raw: str | None) -> list[str]:
    """Parse comma-separated tag query/form values into a bounded list."""
    if raw is None:
        return []
    tags: list[str] = []
    seen: set[str] = set()
    for part in str(raw).split(","):
        item = " ".join(part.split())
        if not item:
            continue
        if len(item) > MAX_TAG_LEN:
            raise ValueError(f"each tag must be at most {MAX_TAG_LEN} characters")
        if item not in seen:
            seen.add(item)
            tags.append(item)
    if len(tags) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags are allowed")
    return tags


__all__ = [
    "MAX_TAGS",
    "MAX_TAG_LEN",
    "MemoryDeleteAllRequest",
    "MemoryPruneRequest",
    "MemorySearchTextRequest",
    "parse_tags_param",
]
