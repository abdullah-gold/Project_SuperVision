"""Types for the deterministic decision engine (Phase 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from backend.context_manager.types import LanguageCode

Route = Literal[
    "quick_reply",
    "refuse",
    "memory_search",
    "memory_recent",
    "memory_stats",
    "visual_answer",
    "llm_chat",
]

Intent = Literal[
    "empty",
    "unsafe",
    "memory_mutation",
    "memory_search",
    "memory_recent",
    "memory_stats",
    "visual_question",
    "capabilities",
    "identity",
    "privacy",
    "greeting",
    "general_chat",
]


@dataclass(frozen=True)
class Decision:
    """Deterministic pre-routing result for one user utterance."""

    intent: Intent
    route: Route
    language: LanguageCode
    needs_llm: bool
    reason: str
    tool_name: str | None = None
    query_text: str | None = None
    requires_confirmation: bool = False
    direct_reply: str | None = None
    allowed_tools: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "route": self.route,
            "language": self.language,
            "needs_llm": self.needs_llm,
            "reason": self.reason,
            "tool_name": self.tool_name,
            "query_text": self.query_text,
            "requires_confirmation": self.requires_confirmation,
            "direct_reply": self.direct_reply,
            "allowed_tools": list(self.allowed_tools),
            "meta": self.meta,
        }
