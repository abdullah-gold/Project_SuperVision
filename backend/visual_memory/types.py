"""Data types for user-controlled visual memory (Phase 7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def ensure_utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime; naive datetimes are interpreted as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def now_utc() -> datetime:
    return datetime.now(UTC)


def utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return ensure_utc(value).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class Observation:
    """A selected visual memory item saved explicitly by the user.

    Every saved observation carries its observation timestamp and model confidence.
    The image lives in the local store; ``image_path`` is the resolved local path.
    """

    id: str
    timestamp: datetime
    confidence: float
    image_path: str
    description: str | None = None
    source: str | None = None
    tags: tuple[str, ...] = ()
    width: int = 0
    height: int = 0
    image_sha256: str = ""
    embedding_model: str = ""
    created_at: datetime | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": utc_iso(self.timestamp),
            "confidence": round(float(self.confidence), 6),
            "image_path": self.image_path,
            "description": self.description,
            "source": self.source,
            "tags": list(self.tags),
            "width": self.width,
            "height": self.height,
            "image_sha256": self.image_sha256,
            "embedding_model": self.embedding_model,
            "created_at": utc_iso(self.created_at),
            "extra": self.extra,
        }


@dataclass(frozen=True)
class MemoryMatch:
    """One search hit with cosine similarity and uncertainty flag."""

    observation: Observation
    score: float
    low_similarity: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(float(self.score), 6),
            "low_similarity": self.low_similarity,
            **self.observation.to_dict(),
        }


@dataclass(frozen=True)
class MemorySearchResult:
    """Search response that always states uncertainty and returns timestamps/confidence."""

    query_type: str
    matches: tuple[MemoryMatch, ...]
    match_threshold: float
    uncertain: bool
    note: str
    best_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "matches": [match.to_dict() for match in self.matches],
            "best_score": None if self.best_score is None else round(float(self.best_score), 6),
            "match_threshold": self.match_threshold,
            "uncertain": self.uncertain,
            "note": self.note,
        }
