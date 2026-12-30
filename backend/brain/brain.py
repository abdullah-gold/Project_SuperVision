"""Personal AI brain orchestrator (Phase 8).

Combines a deterministic decision engine, a session context manager, a whitelisted tool
router, the local visual memory service and a loopback-only local LLM. The LLM never
receives raw frames and never invents visual facts: every visual answer is grounded in
supplied observations or saved observations returned by whitelisted read-only tools, and
every reply carries structured sources/uncertainty metadata.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Self

from backend.context_manager import (
    SYSTEM_RULES,
    ContextManager,
    VisualContextItem,
    ensure_utc,
    utc_iso,
)
from backend.decision_engine import decide, detect_language, no_visual_reply
from backend.decision_engine.engine import BENGALI_RE
from backend.llm import LLMError, OllamaLLM
from backend.tool_router import ToolError, ToolRouter, register_builtin_tools
from backend.visual_memory import VisualMemoryService

from .lexicon import translate_bengali_query
from .types import BrainConfig, BrainReply

TRANSLATE_SYSTEM = (
    "You translate Bengali words or short phrases into simple English nouns for an image "
    "search engine. Output ONLY the English noun/phrase in lowercase, no quotes, no "
    "explanation.\n"
    "Examples:\n"
    "বিমান -> airplane\n"
    "ট্রেন -> train\n"
    "নৌকা -> boat\n"
    "ঘোড়া -> horse\n"
    "হাতি -> elephant\n"
    "আপেল -> apple\n"
    "পিজ্জা -> pizza\n"
    "টেবিল -> dining table\n"
    "ঘড়ি -> clock\n"
    "ফ্রিজ -> refrigerator"
)

TOOL_CALL_SYSTEM = (
    "You are Super Vision AI's local tool router. The user is asking about their saved "
    "visual observations. Call the memory_search tool with query set to the exact object "
    "words the user mentioned, in English, and omit top_k. Do not add words that are not "
    "in the user's request. Do not write any other text."
)

SIMILARITY_NOT_PROBABILITY = (
    "Cosine similarity is not a calibrated probability; timestamps and confidence are "
    "observation metadata, not guarantees."
)


def _llm_record(purpose: str, response: Any) -> dict[str, Any]:
    if hasattr(response, "to_dict") and callable(response.to_dict):
        payload = dict(response.to_dict())
    else:
        payload = {
            "text": getattr(response, "text", ""),
            "model": getattr(response, "model", ""),
            "latency_ms": getattr(response, "latency_ms", 0.0),
            "prompt_tokens": getattr(response, "prompt_tokens", 0),
            "completion_tokens": getattr(response, "completion_tokens", 0),
            "total_tokens": getattr(response, "total_tokens", 0),
        }
    payload["purpose"] = purpose
    return payload


def _clean_translation(raw: str) -> str:
    text = (raw or "").strip().splitlines()[0] if (raw or "").strip() else ""
    text = text.strip().strip("\"'`").strip()
    lowered = text.lower()
    for prefix in ("english:", "translation:", "output:"):
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            lowered = text.lower()
    text = re.sub(r"[.!?,;:।]+$", "", text).strip().lower()
    if not text or len(text) > 80 or not re.search(r"[a-z]", text):
        return ""
    if BENGALI_RE.search(text):
        return ""
    if len(text.split()) > 6:
        return ""
    return text


def _context_summary(snapshot: Any, *, include_messages: bool = False) -> dict[str, Any]:
    payload = {
        "session_id": snapshot.session_id,
        "language": snapshot.language,
        "included_turns": snapshot.included_turns,
        "dropped_turns": snapshot.dropped_turns,
        "summary": snapshot.summary,
        "visual_items_included": snapshot.visual_items_included,
        "stale_visual_items": snapshot.stale_visual_items,
        "estimated_tokens": snapshot.estimated_tokens,
        "max_prompt_tokens": snapshot.max_prompt_tokens,
        "message_count": len(snapshot.messages),
    }
    if include_messages:
        payload["messages"] = [dict(message) for message in snapshot.messages]
    return payload


class Brain:
    """Local-first orchestrator: decision -> context -> tools/LLM -> grounded reply."""

    def __init__(
        self,
        llm: Any | None = None,
        *,
        memory: VisualMemoryService | None = None,
        router: ToolRouter | None = None,
        context: ContextManager | None = None,
        config: BrainConfig | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config or BrainConfig()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._owns_llm = llm is None
        self.llm = (
            llm
            if llm is not None
            else OllamaLLM(
                model=self.config.model,
                base_url=self.config.base_url,
                timeout_s=self.config.timeout_s,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                context_tokens=self.config.context_tokens,
                seed=self.config.seed,
            )
        )
        self.memory = memory
        self.context = context or ContextManager(
            max_history_turns=self.config.max_history_turns,
            max_prompt_tokens=self.config.max_prompt_tokens,
            visual_ttl_s=self.config.visual_ttl_s,
            clock=self._clock,
        )
        if router is None:
            router = ToolRouter(allowed_permissions=("read",))
            register_builtin_tools(router, memory=memory, clock=self._clock)
        self.router = router

    # ------------------------------------------------------------------ lifecycle/info
    def close(self) -> None:
        if self._owns_llm and hasattr(self.llm, "close"):
            self.llm.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def info(self) -> dict[str, Any]:
        llm_info: dict[str, Any] = {}
        if hasattr(self.llm, "info"):
            try:
                llm_info = dict(self.llm.info())
            except Exception:  # noqa: BLE001 - info should never break health reporting
                llm_info = {}
        return {
            "config": {
                "model": self.config.model,
                "base_url": self.config.base_url,
                "top_k": self.config.top_k,
                "max_prompt_tokens": self.config.max_prompt_tokens,
                "visual_ttl_s": self.config.visual_ttl_s,
            },
            "llm": llm_info,
            "tools": self.router.list_tools(),
            "allowed_permissions": self.router.allowed_permissions(),
            "context": self.context.stats(),
            "memory_configured": self.memory is not None,
        }

    # ------------------------------------------------------------------ LLM helpers
    def _call_llm(
        self,
        messages: Sequence[dict[str, str]],
        *,
        purpose: str,
        max_tokens: int,
        temperature: float,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[Any | None, dict[str, Any], str | None]:
        if self.llm is None:
            return None, {"purpose": purpose, "error": "llm_unavailable"}, "llm_unavailable"
        try:
            response = self.llm.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
            )
            return response, _llm_record(purpose, response), None
        except LLMError as exc:
            return (
                None,
                {"purpose": purpose, "error": str(exc), "error_type": type(exc).__name__},
                str(exc),
            )
        except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash chat
            return (
                None,
                {"purpose": purpose, "error": type(exc).__name__, "error_type": type(exc).__name__},
                f"{type(exc).__name__}: {exc}",
            )

    def _translate_query(
        self, query: str
    ) -> tuple[str, bool, list[dict[str, Any]], str | None]:
        records: list[dict[str, Any]] = []
        messages = [
            {"role": "system", "content": TRANSLATE_SYSTEM},
            {"role": "user", "content": query},
        ]
        response, record, error = self._call_llm(
            messages,
            purpose="translation",
            max_tokens=self.config.translation_max_tokens,
            temperature=0.0,
        )
        records.append(record)
        if response is None:
            return query, False, records, error or "translation_failed"
        translated = _clean_translation(str(getattr(response, "text", "") or ""))
        if not translated:
            return query, False, records, "invalid_translation_output"
        return translated, True, records, None

    def _try_llm_tool_call(
        self,
        user_text: str,
        allowed_names: tuple[str, ...],
    ) -> tuple[tuple[str, dict[str, Any]] | None, list[dict[str, Any]], str | None]:
        records: list[dict[str, Any]] = []
        tools = self.router.to_ollama_tools(allowed_names=allowed_names)
        if not tools or self.llm is None:
            return None, records, "tool_calling_unavailable"
        messages = [
            {"role": "system", "content": TOOL_CALL_SYSTEM},
            {"role": "user", "content": user_text},
        ]
        response, record, error = self._call_llm(
            messages,
            purpose="tool_call",
            max_tokens=160,
            temperature=0.0,
            tools=tools,
        )
        records.append(record)
        if response is None:
            return None, records, error or "tool_call_llm_failed"
        tool_calls = getattr(response, "tool_calls", ()) or ()
        for call in tool_calls:
            if isinstance(call, dict):
                name = str(call.get("name") or "")
                arguments = call.get("arguments")
            else:
                name = str(getattr(call, "name", "") or "")
                arguments = getattr(call, "arguments", {})
            if name in allowed_names and isinstance(arguments, dict):
                return (name, dict(arguments)), records, None
        return None, records, "no_matching_tool_call"

    # ------------------------------------------------------------------ composers
    @staticmethod
    def _is_bengali(language: str) -> bool:
        return language in ("bn", "mixed")

    @staticmethod
    def _sources_from_matches(matches: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
        sources = []
        for match in matches:
            sources.append(
                {
                    "id": match.get("id"),
                    "timestamp": match.get("timestamp"),
                    "confidence": match.get("confidence"),
                    "score": match.get("score"),
                    "low_similarity": match.get("low_similarity"),
                    "description": match.get("description"),
                    "source": match.get("source"),
                }
            )
        return tuple(sources)

    def _compose_memory_search(
        self,
        data: dict[str, Any],
        *,
        language: str,
        query_used: str,
        query_original: str,
        translated: bool,
    ) -> tuple[str, tuple[dict[str, Any], ...], dict[str, Any]]:
        bn = self._is_bengali(language)
        matches = list(data.get("matches") or [])
        uncertain = bool(data.get("uncertain"))
        best = data.get("best_score")
        threshold = data.get("match_threshold")
        note = str(data.get("note") or SIMILARITY_NOT_PROBABILITY)
        query_note = (
            " (বাংলা প্রশ্ন স্থানীয় LLM দিয়ে অনুবাদ করা হয়েছে: "
            f"{query_used})"
            if bn and translated
            else ""
        )
        lines: list[str] = []
        if not matches:
            if bn:
                lines.append(
                    f'আপনার সেভ করা অবজারভেশনে "{query_used}" এর সাথে মেলে এমন কিছু পাইনি।'
                    f"{query_note} আমি নিশ্চিত নই; অন্য শব্দে খুঁজে দেখতে পারেন।"
                )
            else:
                lines.append(
                    f'I found no saved observations matching "{query_used}".'
                    " I am not certain; try a different query."
                )
        else:
            if uncertain:
                if bn:
                    lines.append(
                        f"আমি নিশ্চিত নই — সর্বোচ্চ মিল {best} থ্রেশহোল্ড {threshold}-এর নিচে।"
                        f"{query_note}"
                    )
                else:
                    lines.append(
                        f"I am not certain — the best similarity {best} is below the "
                        f"match threshold {threshold}."
                    )
            else:
                if bn:
                    lines.append(
                        f'"{query_used}" এর সাথে সেভ করা অবজারভেশন থেকে মিল পাওয়া গেছে '
                        f"(সর্বোচ্চ মিল {best}, থ্রেশহোল্ড {threshold})।{query_note}"
                    )
                else:
                    lines.append(
                        f'Matches from saved observations for "{query_used}" '
                        f"(best similarity {best}, threshold {threshold}):"
                    )
            for index, match in enumerate(matches[:3], start=1):
                confidence = float(match.get("confidence") or 0.0)
                score = float(match.get("score") or 0.0)
                low = bool(match.get("low_similarity"))
                desc = match.get("description") or "(কোনো বর্ণনা নেই)"
                ts = match.get("timestamp")
                tags = match.get("tags") or []
                tag_text = f", ট্যাগ: {', '.join(map(str, tags[:3]))}" if bn and tags else ""
                if not bn and tags:
                    tag_text = f", tags: {', '.join(map(str, tags[:3]))}"
                if bn:
                    low_text = " (কম মিল)" if low else ""
                    lines.append(
                        f"{index}. {desc} — সময়: {ts}, কনফিডেন্স: {confidence:.2f}, "
                        f"মিল: {score:.3f}{low_text}{tag_text}"
                    )
                else:
                    low_text = " (low similarity)" if low else ""
                    lines.append(
                        f"{index}. {desc} — time: {ts}, confidence: {confidence:.2f}, "
                        f"similarity: {score:.3f}{low_text}{tag_text}"
                    )
            footer = (
                "সাদৃশ্য স্কোর ক্যালিব্রেটেড সম্ভাব্যতা নয়; সেভ করা ছবি/বিবরণ যাচাই করে নিশ্চিত হন।"
                if bn
                else "Similarity scores are not calibrated probabilities; verify the saved "
                "image/description before relying on them."
            )
            lines.append(footer)
        uncertainty = {
            "kind": "memory_search",
            "uncertain": bool(uncertain or not matches),
            "best_score": best,
            "match_threshold": threshold,
            "note": note,
            "translated_query": translated,
            "query_used": query_used,
            "query_original": query_original,
        }
        return "\n".join(lines), self._sources_from_matches(matches), uncertainty

    def _compose_memory_recent(
        self, data: dict[str, Any], *, language: str
    ) -> tuple[str, tuple[dict[str, Any], ...], dict[str, Any]]:
        bn = self._is_bengali(language)
        observations = list(data.get("observations") or [])
        if not observations:
            text = (
                "এখনো কোনো সেভ করা ভিজ্যুয়াল অবজারভেশন নেই।"
                if bn
                else "There are no saved visual observations yet."
            )
            return text, (), {"kind": "memory_recent", "uncertain": False, "count": 0}
        lines = [
            f"সর্বশেষ {len(observations)}টি সেভ করা অবজারভেশন:"
            if bn
            else f"Latest {len(observations)} saved observation(s):"
        ]
        sources = []
        for index, obs in enumerate(observations, start=1):
            confidence = float(obs.get("confidence") or 0.0)
            desc = obs.get("description") or "(কোনো বর্ণনা নেই)"
            ts = obs.get("timestamp")
            if bn:
                lines.append(f"{index}. {desc} — সময়: {ts}, কনফিডেন্স: {confidence:.2f}")
            else:
                lines.append(f"{index}. {desc} — time: {ts}, confidence: {confidence:.2f}")
            sources.append(
                {
                    "id": obs.get("id"),
                    "timestamp": ts,
                    "confidence": obs.get("confidence"),
                    "description": obs.get("description"),
                    "source": obs.get("source"),
                }
            )
        lines.append(
            "এগুলো সেভ করা অবজারভেশনের সময় ও মডেল কনফিডেন্স; বর্তমান ক্যামেরার দৃশ্য নয়।"
            if bn
            else "These are saved observation timestamps and model confidence, not the "
            "current camera view."
        )
        uncertainty = {
            "kind": "memory_recent",
            "uncertain": False,
            "note": "Saved observations only; timestamps/confidence are model metadata, not "
            "the live camera view.",
        }
        return "\n".join(lines), tuple(sources), uncertainty

    def _compose_memory_stats(
        self, data: dict[str, Any], *, language: str
    ) -> tuple[str, tuple[dict[str, Any], ...]]:
        bn = self._is_bengali(language)
        count = data.get("count")
        image_mb = float(data.get("image_bytes") or 0) / (1024 * 1024)
        db_kb = float(data.get("db_bytes") or 0) / 1024.0
        model_info = data.get("embedding_model") or {}
        model_name = (
            f"{model_info.get('engine', 'clip')}:{model_info.get('model', 'ViT-B/32')}"
            if isinstance(model_info, dict)
            else str(model_info)
        )
        threshold = data.get("match_threshold")
        if bn:
            text = (
                f"লোকাল ভিজ্যুয়াল মেমরিতে {count}টি সেভ করা অবজারভেশন আছে "
                f"({int(data.get('image_files') or 0)}টি ছবি ফাইল, {image_mb:.1f} MB; "
                f"DB {db_kb:.0f} KB)। এমবেডিং মডেল: {model_name}, ম্যাচ থ্রেশহোল্ড: {threshold}। "
                "সাদৃশ্য স্কোর ক্যালিব্রেটেড সম্ভাব্যতা নয়।"
            )
        else:
            text = (
                f"Local visual memory has {count} saved observation(s) "
                f"({int(data.get('image_files') or 0)} image files, {image_mb:.1f} MB; "
                f"DB {db_kb:.0f} KB). Embedding model: {model_name}, match threshold: "
                f"{threshold}. Similarity scores are not calibrated probabilities."
            )
        return text, ()

    # ------------------------------------------------------------------ history
    def _record_turns(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        *,
        timestamp: datetime,
        language: str,
        intent: str,
        route: str,
    ) -> None:
        if not user_text.strip() or not assistant_text.strip():
            return
        self.context.add_turn(
            session_id, "user", user_text, timestamp=timestamp, meta={"language": language}
        )
        self.context.add_turn(
            session_id,
            "assistant",
            assistant_text,
            timestamp=timestamp,
            meta={"intent": intent, "route": route},
        )

    # ------------------------------------------------------------------ main entry
    def handle(
        self,
        text: str,
        *,
        session_id: str = "default",
        visual_context: Sequence[VisualContextItem] | None = None,
        now: datetime | None = None,
        debug: bool = False,
    ) -> BrainReply:
        started = time.perf_counter()
        now_dt = ensure_utc(now) if now is not None else ensure_utc(self._clock())
        decision = decide(text)
        language = decision.language
        llm_calls: list[dict[str, Any]] = []
        tools_used: list[str] = []
        tool_results: list[dict[str, Any]] = []
        sources: tuple[dict[str, Any], ...] = ()
        uncertainty: dict[str, Any] | None = None
        context_info: dict[str, Any] = {}
        error: str | None = None
        query_original: str | None = None
        query_used: str | None = None
        translated = False
        translation_source: str | None = None
        routing_source: str | None = None
        reply_text = ""
        llm_used = False

        def finish() -> BrainReply:
            latency_ms = (time.perf_counter() - started) * 1000.0
            if text.strip() and reply_text.strip():
                self._record_turns(
                    session_id,
                    text,
                    reply_text,
                    timestamp=now_dt,
                    language=language,
                    intent=decision.intent,
                    route=decision.route,
                )
            return BrainReply(
                text=reply_text,
                session_id=session_id,
                intent=decision.intent,
                route=decision.route,
                language=language,
                llm_used=llm_used,
                tools_used=tuple(tools_used),
                tool_results=tuple(tool_results),
                sources=sources,
                uncertainty=uncertainty,
                query_original=query_original,
                query_used=query_used,
                translated=translated,
                translation_source=translation_source,
                routing_source=routing_source,
                llm_calls=tuple(llm_calls),
                latency_ms=latency_ms,
                decision=decision.to_dict(),
                context=context_info,
                error=error,
            )

        # 1) Deterministic quick replies and policy refusals (no LLM, no tools).
        if decision.route in ("quick_reply", "refuse"):
            reply_text = decision.direct_reply or ""
            return finish()

        # 2) Visual-memory routes via whitelisted read-only tools.
        if decision.route in ("memory_search", "memory_recent", "memory_stats"):
            assert decision.tool_name is not None
            allowed = decision.allowed_tools or (decision.tool_name,)
            try:
                if decision.route == "memory_search":
                    query_original = (decision.query_text or text).strip()
                    query_used = query_original
                    translation_error: str | None = None
                    tool_call_error: str | None = None
                    needs_translation = bool(BENGALI_RE.search(query_original))
                    tool_name = decision.tool_name
                    routing_source = "deterministic"
                    if needs_translation:
                        gloss = translate_bengali_query(query_original)
                        if gloss is not None:
                            query_used = gloss
                            translated = True
                            translation_source = "lexicon"
                            routing_source = "deterministic_lexicon"
                        elif self.llm is None:
                            translation_error = "llm_unavailable"
                        else:
                            query_used, translated, records, translation_error = (
                                self._translate_query(query_original)
                            )
                            llm_calls.extend(records)
                            if translated:
                                llm_used = True
                                translation_source = "llm"
                                routing_source = "deterministic_translated"
                    tool_args: dict[str, Any] = {
                        "query": query_used,
                        "top_k": self.config.top_k,
                    }
                    if not needs_translation and self.llm is not None:
                        call, records, tool_call_error = self._try_llm_tool_call(text, allowed)
                        llm_calls.extend(records)
                        if records and "error" not in records[-1]:
                            llm_used = True
                        if call is not None:
                            name, llm_args = call
                            try:
                                result = self.router.execute(
                                    name,
                                    llm_args,
                                    allowed_names=allowed,
                                    session_id=session_id,
                                )
                                tool_name = name
                                tool_args = dict(llm_args)
                                routing_source = "llm_tool_call"
                            except ToolError:
                                routing_source = "deterministic_fallback"
                                result = self.router.execute(
                                    tool_name,
                                    tool_args,
                                    allowed_names=allowed,
                                    session_id=session_id,
                                )
                        else:
                            routing_source = "deterministic_fallback"
                            result = self.router.execute(
                                tool_name,
                                tool_args,
                                allowed_names=allowed,
                                session_id=session_id,
                            )
                    else:
                        result = self.router.execute(
                            tool_name,
                            tool_args,
                            allowed_names=allowed,
                            session_id=session_id,
                        )
                    tools_used.append(tool_name)
                    tool_results.append(result.to_dict())
                    data = result.data if isinstance(result.data, dict) else {}
                    if "query" in data:
                        query_used = str(data["query"])
                    reply_text, sources, uncertainty = self._compose_memory_search(
                        data,
                        language=language,
                        query_used=query_used or query_original,
                        query_original=query_original,
                        translated=translated,
                    )
                    uncertainty["translation_error"] = translation_error
                    uncertainty["translation_source"] = translation_source
                    uncertainty["tool_call_error"] = tool_call_error
                    return finish()
                if decision.route == "memory_recent":
                    result = self.router.execute(
                        "memory_recent",
                        {"limit": 5},
                        allowed_names=allowed,
                        session_id=session_id,
                    )
                    tools_used.append("memory_recent")
                    tool_results.append(result.to_dict())
                    reply_text, sources, uncertainty = self._compose_memory_recent(
                        result.data if isinstance(result.data, dict) else {}, language=language
                    )
                    return finish()
                result = self.router.execute(
                    "memory_stats",
                    {},
                    allowed_names=allowed,
                    session_id=session_id,
                )
                tools_used.append("memory_stats")
                tool_results.append(result.to_dict())
                reply_text, sources = self._compose_memory_stats(
                    result.data if isinstance(result.data, dict) else {}, language=language
                )
                uncertainty = {
                    "kind": "memory_stats",
                    "uncertain": False,
                    "note": SIMILARITY_NOT_PROBABILITY,
                }
                return finish()
            except ToolError as exc:
                error = f"{exc.code}: {exc}"
                reply_text = (
                    "দুঃখিত, স্থানীয় ভিজ্যুয়াল মেমরি টুলটি এখন ব্যর্থ হয়েছে; আমি অনুমান করে কিছু "
                    "বলব না।"
                    if self._is_bengali(language)
                    else "Sorry, the local visual-memory tool failed; I will not guess."
                )
                uncertainty = {
                    "kind": "tool_error",
                    "uncertain": True,
                    "note": "Tool execution failed; no visual claim was made.",
                }
                return finish()

        # 3) Current visual-context question: deterministic, grounded in fresh supplied
        #    observations only. The local 0.8B model was measured to deny/misstate supplied
        #    visual context, so the brain never lets it paraphrase visual observations.
        if decision.route == "visual_answer":
            items = list(visual_context or [])
            cutoff = now_dt - timedelta(seconds=self.config.visual_ttl_s)
            fresh = [item for item in items if ensure_utc(item.timestamp) >= cutoff]
            context_info = {
                "visual_items_supplied": len(items),
                "fresh_visual_items": len(fresh),
                "stale_visual_items": len(items) - len(fresh),
            }
            if not fresh:
                reply_text = no_visual_reply(language)
                uncertainty = {
                    "kind": "no_visual",
                    "uncertain": True,
                    "note": "No fresh visual observation was supplied; no visual claim was made.",
                }
                return finish()
            reply_text, sources, uncertainty = self._compose_visual_answer(
                fresh, language=language
            )
            return finish()

        # 4) General chat via local LLM with budgeted context + honesty rules.
        snapshot = self.context.build_messages(
            session_id,
            text,
            system_prompt=SYSTEM_RULES,
            visual_context=visual_context,
            language=language,
            now=now_dt,
        )
        context_info = _context_summary(snapshot, include_messages=debug)
        response, record, call_error = self._call_llm(
            snapshot.messages,
            purpose="chat",
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        llm_calls.append(record)
        if response is not None and str(getattr(response, "text", "") or "").strip():
            llm_used = True
            reply_text = str(response.text).strip()
            reply_language = detect_language(reply_text)
            if language == "en":
                language_mismatch = reply_language != "en"
            elif language == "bn":
                language_mismatch = reply_language == "en"
            else:
                language_mismatch = False
            if visual_context:
                sources = tuple(
                    {
                        "id": item.observation_id,
                        "timestamp": utc_iso(item.timestamp),
                        "confidence": round(float(item.confidence), 6),
                        "description": item.description,
                        "source": item.source,
                    }
                    for item in visual_context
                )
                uncertainty = {
                    "kind": "general_chat_with_visual_context",
                    "uncertain": True,
                    "note": "Answers may reference only the supplied visual observations; model "
                    "confidence is not a calibrated probability.",
                    "reply_language": reply_language,
                    "language_mismatch": language_mismatch,
                }
            else:
                uncertainty = {
                    "kind": "general_chat",
                    "uncertain": False,
                    "visual_grounding": False,
                    "note": "No live visual input was supplied; this is general local-LLM output, "
                    "not visual evidence.",
                    "reply_language": reply_language,
                    "language_mismatch": language_mismatch,
                }
        else:
            error = call_error or "llm_failed"
            reply_text = (
                "দুঃখিত, স্থানীয় LLM থেকে এখন উত্তর পাচ্ছি না। কোনো ভিজ্যুয়াল দাবি করছি না; "
                "পরে আবার চেষ্টা করুন।"
                if self._is_bengali(language)
                else "Sorry, the local LLM did not answer. I am not making any visual claim; "
                "please try again."
            )
            uncertainty = {
                "kind": "llm_error",
                "uncertain": True,
                "note": "The local LLM failed; no visual claim was made.",
            }
        return finish()

    # ------------------------------------------------------------------ visual helpers
    def _compose_visual_answer(
        self, fresh: Sequence[VisualContextItem], *, language: str
    ) -> tuple[str, tuple[dict[str, Any], ...], dict[str, Any]]:
        bn = self._is_bengali(language)
        ordered = sorted(fresh, key=lambda it: ensure_utc(it.timestamp), reverse=True)
        lines = [
            "বর্তমান ভিজ্যুয়াল পর্যবেক্ষণ (প্রদত্ত, নতুন আগে):"
            if bn
            else "Current visual observation(s) supplied (newest first):"
        ]
        for index, item in enumerate(ordered[:5], start=1):
            confidence = float(item.confidence)
            ts = utc_iso(item.timestamp)
            if item.description:
                desc = item.description
            else:
                desc = "(কোনো বর্ণনা দেওয়া হয়নি)" if bn else "(no description supplied)"
            source = f", সোর্স: {item.source}" if bn and item.source else ""
            if not bn and item.source:
                source = f", source: {item.source}"
            if bn:
                lines.append(
                    f"{index}. {desc} — আইডি: {item.observation_id}, সময়: {ts}, "
                    f"কনফিডেন্স: {confidence:.2f}{source}"
                )
            else:
                lines.append(
                    f"{index}. {desc} — id: {item.observation_id}, time: {ts}, "
                    f"confidence: {confidence:.2f}{source}"
                )
        lines.append(
            (
                "এগুলো শুধু সরবরাহ করা বর্তমান পর্যবেক্ষণ; কনফিডেন্স মডেলের আত্মবিশ্বাস, "
                "ক্যালিব্রেটেড সম্ভাব্যতা নয় এবং বর্ণনা অসম্পূর্ণ হতে পারে।"
            )
            if bn
            else (
                "These are only the supplied current observations; confidence is model "
                "confidence, not a calibrated probability, and descriptions may be incomplete."
            )
        )
        sources = tuple(
            {
                "id": item.observation_id,
                "timestamp": utc_iso(item.timestamp),
                "confidence": round(float(item.confidence), 6),
                "description": item.description,
                "source": item.source,
            }
            for item in ordered
        )
        uncertainty = {
            "kind": "visual_context",
            "uncertain": True,
            "note": "Model confidence is not a calibrated probability; answers are based "
            "only on the supplied timestamped observations.",
            "visual_items": len(ordered),
        }
        return "\n".join(lines), sources, uncertainty
