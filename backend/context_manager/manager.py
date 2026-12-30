"""In-memory conversation/session context manager with deterministic prompt assembly.

Phase 8 scope: keep per-session turns, enforce a prompt token budget with a deterministic
extractive summary of dropped turns, track freshness of visual observations, and inject
the assistant's honesty rules (no invented visual details, timestamps + confidence,
uncertainty stated). Persistence across restarts belongs to Phase 10.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from .types import (
    ContextSnapshot,
    ConversationTurn,
    LanguageCode,
    VisualContextItem,
    ensure_utc,
    utc_iso,
)

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
MAX_TURN_CHARS = 4000
MAX_USER_TEXT_CHARS = 4000
MAX_SUMMARY_CHARS = 600

SYSTEM_RULES = """You are Super Vision AI, a Bengali-first local personal visual assistant.

Non-negotiable rules:
- Use ONLY the visual observations and tool results supplied in this conversation.
  Never invent or imply seeing something that was not supplied.
- Every visual claim must keep the observation timestamp and confidence; if confidence
  is low or an observation is stale/uncertain, say so honestly.
- Similarity scores are not calibrated probabilities.
- If no current visual observation is available, say you cannot see anything right now
  instead of guessing.
- Reply in the user's language: Bengali if the user wrote Bengali, otherwise English.
  Keep answers concise and practical.
- You cannot run shell commands, read arbitrary files, browse the web, or upload user
  data to cloud services. Refuse those requests briefly."""


def estimate_tokens(text: str) -> int:
    """Conservative token-count heuristic (not a model tokenizer).

    Latin text is estimated at ~4 chars/token; non-ASCII scripts (e.g. Bengali) are
    estimated at ~1.2 chars/token because they tokenize less efficiently in typical
    BPE/SentencePiece vocabularies.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 4.0 + non_ascii / 1.2))


def _clean_snippet(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 1)].rstrip() + "…"


@dataclass
class _Session:
    turns: list[ConversationTurn] = field(default_factory=list)
    updated_at: datetime | None = None


class ContextManager:
    """Per-session conversation history + visual-context prompt assembly."""

    def __init__(
        self,
        *,
        max_history_turns: int = 40,
        max_prompt_tokens: int = 1536,
        max_visual_items: int = 5,
        visual_ttl_s: float = 300.0,
        summary_max_chars: int = MAX_SUMMARY_CHARS,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if max_history_turns < 2:
            raise ValueError("max_history_turns must be >= 2")
        if max_prompt_tokens < 256:
            raise ValueError("max_prompt_tokens must be >= 256")
        if max_visual_items < 1:
            raise ValueError("max_visual_items must be >= 1")
        if visual_ttl_s <= 0:
            raise ValueError("visual_ttl_s must be positive")
        self.max_history_turns = int(max_history_turns)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_visual_items = int(max_visual_items)
        self.visual_ttl_s = float(visual_ttl_s)
        self.summary_max_chars = int(summary_max_chars)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ helpers
    def _now(self) -> datetime:
        return ensure_utc(self._clock())

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
            raise ValueError(
                "session_id must be 1-64 chars of letters, digits, '_', '.', ':', '-'"
            )
        return session_id

    def _session(self, session_id: str) -> _Session:
        sid = self._validate_session_id(session_id)
        session = self._sessions.get(sid)
        if session is None:
            session = _Session()
            self._sessions[sid] = session
        return session

    # ------------------------------------------------------------------ turns
    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        timestamp: datetime | None = None,
        meta: dict[str, Any] | None = None,
    ) -> ConversationTurn:
        if role not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("turn content must be a non-empty string")
        if len(content) > MAX_TURN_CHARS:
            raise ValueError(f"turn content exceeds {MAX_TURN_CHARS} chars")
        ts = ensure_utc(timestamp) if timestamp is not None else self._now()
        turn = ConversationTurn(
            role=role,  # type: ignore[arg-type]
            content=content.strip(),
            timestamp=ts,
            meta=dict(meta or {}),
        )
        with self._lock:
            session = self._session(session_id)
            session.turns.append(turn)
            if len(session.turns) > self.max_history_turns:
                session.turns = session.turns[-self.max_history_turns :]
            session.updated_at = ts
        return turn

    def history(self, session_id: str) -> tuple[ConversationTurn, ...]:
        with self._lock:
            session = self._sessions.get(session_id)
            return tuple(session.turns) if session else ()

    def reset(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._sessions)
            self._sessions.clear()
            return count

    def session_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._sessions)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "turns": sum(len(session.turns) for session in self._sessions.values()),
                "max_history_turns": self.max_history_turns,
                "max_prompt_tokens": self.max_prompt_tokens,
                "max_visual_items": self.max_visual_items,
                "visual_ttl_s": self.visual_ttl_s,
            }

    # ------------------------------------------------------------------ prompt build
    def _summarize(self, turns: Sequence[ConversationTurn]) -> str:
        if not turns:
            return ""
        if len(turns) == 1:
            only = turns[0]
            return _clean_snippet(f"{only.role}: {only.content}", self.summary_max_chars)
        per_turn = max(40, self.summary_max_chars // len(turns) - 3)
        parts = [f"{turn.role}: {_clean_snippet(turn.content, per_turn)}" for turn in turns]
        return _clean_snippet(" | ".join(parts), self.summary_max_chars)

    def _visual_lines(
        self,
        visual_context: Sequence[VisualContextItem] | None,
        now: datetime,
    ) -> tuple[list[str], int, int]:
        if not visual_context:
            return [], 0, 0
        ordered = sorted(
            visual_context,
            key=lambda item: ensure_utc(item.timestamp),
            reverse=True,
        )[: self.max_visual_items]
        lines: list[str] = []
        stale = 0
        cutoff = now - timedelta(seconds=self.visual_ttl_s)
        for item in ordered:
            ts = ensure_utc(item.timestamp)
            age_s = max(0.0, (now - ts).total_seconds())
            is_stale = ts < cutoff
            if is_stale:
                stale += 1
            tags = ",".join(item.tags[:6]) if item.tags else "-"
            desc = _clean_snippet(item.description or "(no description)", 300)
            source = item.source or "unknown"
            lines.append(
                f"- id={item.observation_id} | seen={utc_iso(ts)} | age_s={age_s:.0f} | "
                f"confidence={float(item.confidence):.2f} | source={source} | tags={tags} | "
                f"stale={'yes (older than TTL; not current)' if is_stale else 'no'} | "
                f"description={desc}"
            )
        return lines, len(lines), stale

    def build_messages(
        self,
        session_id: str,
        user_text: str,
        *,
        system_prompt: str = SYSTEM_RULES,
        visual_context: Sequence[VisualContextItem] | None = None,
        language: LanguageCode = "bn",
        now: datetime | None = None,
        max_prompt_tokens: int | None = None,
    ) -> ContextSnapshot:
        """Assemble system + context + budgeted history + current user message."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string")
        if len(user_text) > MAX_USER_TEXT_CHARS:
            raise ValueError(f"user_text exceeds {MAX_USER_TEXT_CHARS} chars")
        if language not in ("bn", "en", "mixed"):
            raise ValueError("language must be 'bn', 'en' or 'mixed'")
        sid = self._validate_session_id(session_id)
        current = self._now() if now is None else ensure_utc(now)
        budget = self.max_prompt_tokens if max_prompt_tokens is None else int(max_prompt_tokens)
        if budget < 256:
            raise ValueError("max_prompt_tokens must be >= 256")

        user_clean = user_text.strip()
        visual_lines, visual_included, stale_count = self._visual_lines(visual_context, current)
        if visual_lines:
            visual_block = (
                "Current visual observations (UTC; confidence is model confidence, not "
                "certainty of identity):\n" + "\n".join(visual_lines)
            )
        else:
            visual_block = (
                "Current visual observations: NONE. Do not claim to see or have seen "
                "anything in the live camera right now."
            )
        language_line = (
            "Response language: Bengali (user wrote Bengali)."
            if language == "bn"
            else "Response language: mixed Bengali/English -> reply in Bengali unless the user "
            "clearly asked in English only."
            if language == "mixed"
            else "Response language: English."
        )
        header = (
            f"{system_prompt.strip()}\n\n"
            f"Session: {sid}\n"
            f"Current UTC time: {utc_iso(current)}\n"
            f"{language_line}\n\n"
            f"{visual_block}"
        )

        with self._lock:
            session = self._sessions.get(sid)
            turns = list(session.turns) if session else ()

        user_msg = {"role": "user", "content": user_clean}
        base_tokens = estimate_tokens(header) + estimate_tokens(user_clean)
        kept_start = len(turns)
        used_tokens = base_tokens
        # Walk newest -> oldest, keeping turns while the prompt budget allows.
        for index in range(len(turns) - 1, -1, -1):
            turn = turns[index]
            turn_tokens = estimate_tokens(turn.content) + 6
            if used_tokens + turn_tokens > budget:
                break
            used_tokens += turn_tokens
            kept_start = index
        # Ensure the summary of dropped turns also fits the budget.
        summary = self._summarize(turns[:kept_start]) if kept_start > 0 else ""
        while kept_start > 0 and kept_start < len(turns):
            summary_msg = f"Earlier conversation summary: {summary}"
            if used_tokens + estimate_tokens(summary_msg) + 6 <= budget:
                break
            used_tokens -= estimate_tokens(turns[kept_start].content) + 6
            kept_start += 1
            summary = self._summarize(turns[:kept_start])
        if kept_start > 0:
            summary_msg = f"Earlier conversation summary: {summary}"
            if used_tokens + estimate_tokens(summary_msg) + 6 > budget:
                summary = ""
        kept_turns = turns[kept_start:]
        messages: list[dict[str, str]] = [{"role": "system", "content": header}]
        if summary:
            messages.append(
                {"role": "system", "content": f"Earlier conversation summary: {summary}"}
            )
            used_tokens += estimate_tokens(f"Earlier conversation summary: {summary}") + 6
        for turn in kept_turns:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append(user_msg)
        return ContextSnapshot(
            session_id=sid,
            messages=tuple(messages),
            language=language,
            included_turns=len(kept_turns),
            dropped_turns=kept_start,
            summary=summary,
            visual_items_included=visual_included,
            stale_visual_items=stale_count,
            estimated_tokens=used_tokens,
            max_prompt_tokens=budget,
        )
