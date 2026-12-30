"""Types for conversation/session context and visual-context freshness (Phase 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

LanguageCode = Literal["bn", "en", "mixed"]


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return ensure_utc(value).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class VisualContextItem:
    """A current visual observation supplied by a vision model (timestamped + confidence)."""

    observation_id: str
    description: str
    timestamp: datetime
    confidence: float
    source: str | None = None
    tags: tuple[str, ...] = ()
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "description": self.description,
            "timestamp": utc_iso(self.timestamp),
            "confidence": round(float(self.confidence), 6),
            "source": self.source,
            "tags": list(self.tags),
            "score": None if self.score is None else round(float(self.score), 6),
        }


@dataclass(frozen=True)
class ConversationTurn:
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": utc_iso(self.timestamp),
            "meta": self.meta,
        }


@dataclass(frozen=True)
class ContextSnapshot:
    """What the context manager actually placed into the LLM prompt."""

    session_id: str
    messages: tuple[dict[str, str], ...]
    language: LanguageCode
    included_turns: int
    dropped_turns: int
    summary: str
    visual_items_included: int
    stale_visual_items: int
    estimated_tokens: int
    max_prompt_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "messages": [dict(message) for message in self.messages],
            "language": self.language,
            "included_turns": self.included_turns,
            "dropped_turns": self.dropped_turns,
            "summary": self.summary,
            "visual_items_included": self.visual_items_included,
            "stale_visual_items": self.stale_visual_items,
            "estimated_tokens": self.estimated_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
        }
