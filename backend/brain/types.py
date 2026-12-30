"""Types for the Phase 8 personal AI brain orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BrainConfig:
    """Local-only defaults for the brain (Ollama loopback + deterministic guards)."""

    model: str = "qwen3.5:0.8b"
    base_url: str = "http://127.0.0.1:11434"
    timeout_s: float = 120.0
    temperature: float = 0.2
    max_tokens: int = 256
    context_tokens: int = 4096
    seed: int = 42
    top_k: int = 3
    max_history_turns: int = 40
    max_prompt_tokens: int = 1536
    visual_ttl_s: float = 300.0
    translation_max_tokens: int = 24

    @classmethod
    def from_settings(cls, settings: Any) -> BrainConfig:
        return cls(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_s=settings.llm_timeout_s,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            context_tokens=settings.llm_context_tokens,
            seed=settings.llm_seed,
            top_k=settings.llm_top_k,
            max_history_turns=settings.brain_max_history_turns,
            max_prompt_tokens=settings.llm_max_prompt_tokens,
            visual_ttl_s=settings.llm_visual_ttl_s,
        )


@dataclass(frozen=True)
class BrainReply:
    """Structured reply returned by the brain for one user turn."""

    text: str
    session_id: str
    intent: str
    route: str
    language: str
    llm_used: bool = False
    tools_used: tuple[str, ...] = ()
    tool_results: tuple[dict[str, Any], ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    uncertainty: dict[str, Any] | None = None
    query_original: str | None = None
    query_used: str | None = None
    translated: bool = False
    translation_source: str | None = None
    routing_source: str | None = None
    llm_calls: tuple[dict[str, Any], ...] = ()
    latency_ms: float = 0.0
    decision: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "session_id": self.session_id,
            "intent": self.intent,
            "route": self.route,
            "language": self.language,
            "llm_used": self.llm_used,
            "tools_used": list(self.tools_used),
            "tool_results": list(self.tool_results),
            "sources": list(self.sources),
            "uncertainty": self.uncertainty,
            "query_original": self.query_original,
            "query_used": self.query_used,
            "translated": self.translated,
            "translation_source": self.translation_source,
            "routing_source": self.routing_source,
            "llm_calls": list(self.llm_calls),
            "latency_ms": round(float(self.latency_ms), 3),
            "decision": self.decision,
            "context": self.context,
            "error": self.error,
        }
