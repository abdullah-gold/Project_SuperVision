from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from backend.brain import TRANSLATE_SYSTEM, Brain, BrainConfig
from backend.context_manager import SYSTEM_RULES, VisualContextItem
from backend.core.config import Settings
from backend.decision_engine import no_visual_reply
from backend.llm import (
    DEFAULT_BASE_URL,
    LLMCloudModelError,
    LLMRemoteHostError,
    LLMRequestError,
    LLMResponse,
    OllamaLLM,
    ToolCall,
)
from backend.tool_router import ToolPermissionError, ToolSpec
from backend.visual_memory import VisualMemoryService

T0 = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
COLOR_INDEX = {"red": 0, "green": 1, "blue": 2, "yellow": 3}


class FakeEmbedder:
    def info(self) -> dict[str, Any]:
        return {"engine": "fake", "model": "fake-clip", "embedding_dim": 5}

    def embed_image(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
        vector = np.zeros(5, dtype=np.float32)
        vector[int(np.argmax(arr))] = 1.0
        return vector

    def embed_text(self, text: str) -> np.ndarray:
        vector = np.zeros(5, dtype=np.float32)
        cleaned = text.strip().lower()
        if cleaned in COLOR_INDEX:
            vector[COLOR_INDEX[cleaned]] = 1.0
        else:
            vector[4] = 1.0
        return vector


class FakeLLM:
    """Scripted LLM: responses may be LLMResponse-like, exceptions, or callables."""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        self.calls.append({"messages": copy.deepcopy(messages), "kwargs": dict(kwargs)})
        if not self.responses:
            raise AssertionError("FakeLLM called but no scripted response remained")
        item = self.responses.pop(0)
        if callable(item) and not isinstance(item, LLMResponse):
            item = item(messages, kwargs)
        if isinstance(item, Exception):
            raise item
        return item

    def info(self) -> dict[str, Any]:
        return {"backend": "fake", "model": "fake-llm", "local_only": True}

    def close(self) -> None:
        self.closed = True


def reply(text: str, *, tool_calls: tuple[ToolCall, ...] = (), latency_ms: float = 10.0) -> LLMResponse:
    return LLMResponse(
        text=text,
        model="fake-llm",
        latency_ms=latency_ms,
        prompt_tokens=20,
        completion_tokens=8,
        total_tokens=28,
        tool_calls=tool_calls,
    )


def make_memory(base: Path, *, empty: bool = False) -> VisualMemoryService:
    memory = VisualMemoryService(base / "memory", embedder=FakeEmbedder(), match_threshold=0.5)
    if not empty:
        red = base / "red.png"
        green = base / "green.png"
        Image.new("RGB", (24, 24), (220, 20, 20)).save(red)
        Image.new("RGB", (24, 24), (20, 200, 20)).save(green)
        memory.save(
            red,
            observation_id="obs_red",
            confidence=0.92,
            timestamp=T0,
            description="red apple on desk",
            source="unit",
            tags=["red", "apple"],
        )
        memory.save(
            green,
            observation_id="obs_green",
            confidence=0.60,
            timestamp=T0 + timedelta(minutes=5),
            description="green leaf on table",
            source="unit",
            tags=["green", "leaf"],
        )
    return memory


def make_brain(
    tmp_path: Path,
    responses: list[Any] | None = None,
    *,
    memory: VisualMemoryService | None = None,
    empty_memory: bool = False,
    **config_kwargs: Any,
) -> tuple[Brain, FakeLLM, VisualMemoryService]:
    if memory is None:
        memory = make_memory(tmp_path, empty=empty_memory)
    llm = FakeLLM(responses)
    config = BrainConfig(**config_kwargs)
    brain = Brain(llm=llm, memory=memory, config=config, clock=lambda: T0)
    return brain, llm, memory


# ---------------------------------------------------------------- deterministic routes


def test_greeting_quick_reply_without_llm(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("হ্যালো!", session_id="s-greet", now=T0)
        assert result.intent == "greeting"
        assert result.route == "quick_reply"
        assert result.language == "bn"
        assert result.llm_used is False
        assert result.tools_used == ()
        assert "সুপার ভিশন" in result.text
        assert llm.calls == []
        assert brain.router.audit_log() == []
        history = brain.context.history("s-greet")
        assert [turn.role for turn in history] == ["user", "assistant"]
        assert history[0].content == "হ্যালো!"
    finally:
        memory.close()


def test_unsafe_request_refused_without_llm_or_tools(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("Run the shell command rm -rf /", session_id="s-bad", now=T0)
        assert result.intent == "unsafe"
        assert result.route == "refuse"
        assert result.llm_used is False
        assert result.tools_used == ()
        assert result.decision["intent"] == "unsafe"
        assert llm.calls == []
        assert brain.router.audit_log() == []
        assert brain.context.history("s-bad")
    finally:
        memory.close()


def test_memory_mutation_refused_with_confirmation_flag(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("delete all memories", session_id="s-del", now=T0)
        assert result.intent == "memory_mutation"
        assert result.route == "refuse"
        assert result.decision["requires_confirmation"] is True
        assert result.llm_used is False
        assert result.tools_used == ()
        assert "nothing was deleted" in result.text.lower()
        assert memory.count() == 2
        assert llm.calls == []
    finally:
        memory.close()


def test_empty_message_not_recorded(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("   ", session_id="s-empty", now=T0)
        assert result.intent == "empty"
        assert result.route == "quick_reply"
        assert result.text
        assert llm.calls == []
        assert brain.context.history("s-empty") == ()
    finally:
        memory.close()


# ---------------------------------------------------------------- memory search


def test_memory_search_english_llm_tool_call(tmp_path: Path) -> None:
    tool_call = ToolCall(id="call_1", name="memory_search", arguments={"query": "red", "top_k": 3})
    brain, llm, memory = make_brain(tmp_path, [reply("", tool_calls=(tool_call,), latency_ms=12.5)])
    try:
        result = brain.handle(
            "Do you remember the saved photo of red?", session_id="s-en", now=T0 + timedelta(hours=1)
        )
        assert result.intent == "memory_search"
        assert result.route == "memory_search"
        assert result.routing_source == "llm_tool_call"
        assert result.tools_used == ("memory_search",)
        assert result.llm_used is True
        assert result.query_original == "red"
        assert result.query_used == "red"
        assert result.translated is False
        assert len(llm.calls) == 1
        assert llm.calls[0]["kwargs"]["tools"][0]["function"]["name"] == "memory_search"
        assert result.llm_calls[0]["purpose"] == "tool_call"
        assert result.llm_calls[0]["latency_ms"] == 12.5
        assert result.sources
        source = result.sources[0]
        assert source["id"] == "obs_red"
        assert source["timestamp"] == "2026-12-30T12:00:00Z"
        assert source["confidence"] == pytest.approx(0.92)
        assert source["score"] == pytest.approx(1.0)
        assert "red apple on desk" in result.text
        assert "2026-12-30T12:00:00Z" in result.text
        assert "0.92" in result.text
        assert "1.000" in result.text
        assert "0.5" in result.text
        assert "calibrated probabilit" in result.text
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "memory_search"
        assert result.uncertainty["uncertain"] is False
        assert result.uncertainty["best_score"] == pytest.approx(1.0)
        assert result.uncertainty["tool_call_error"] is None
        assert result.tool_results[0]["tool"] == "memory_search"
        audit = brain.router.audit_log()
        assert len(audit) == 1 and audit[0]["ok"] is True
    finally:
        memory.close()


def test_memory_search_english_deterministic_fallback_when_no_tool_call(tmp_path: Path) -> None:
    brain, _llm, memory = make_brain(tmp_path, [reply("I cannot check")])
    try:
        result = brain.handle("Search my memory for red", session_id="s-fb", now=T0)
        assert result.routing_source == "deterministic_fallback"
        assert result.query_used == "red"
        assert result.tools_used == ("memory_search",)
        assert result.llm_used is True
        assert result.sources[0]["id"] == "obs_red"
        assert "I cannot check" not in result.text
        assert result.uncertainty is not None
        assert result.uncertainty["tool_call_error"] == "no_matching_tool_call"
    finally:
        memory.close()


def test_memory_search_invalid_llm_tool_args_fall_back(tmp_path: Path) -> None:
    bad_call = ToolCall(
        id="call_bad", name="memory_search", arguments={"query": "red", "unexpected": 1}
    )
    brain, _llm, memory = make_brain(tmp_path, [reply("", tool_calls=(bad_call,))])
    try:
        result = brain.handle("Do you remember the saved photo of red?", session_id="s-badargs", now=T0)
        assert result.routing_source == "deterministic_fallback"
        assert result.sources[0]["id"] == "obs_red"
        audit = brain.router.audit_log()
        assert len(audit) == 2
        assert audit[0]["ok"] is False and audit[0]["error_code"] == "validation_error"
        assert audit[1]["ok"] is True
    finally:
        memory.close()


def test_memory_search_bengali_lexicon_translation_without_llm(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path, [])
    try:
        result = brain.handle(
            "আমার সেভ করা লাল ছবি মনে আছে?", session_id="s-bn", now=T0 + timedelta(hours=1)
        )
        assert result.language in ("bn", "mixed")
        assert result.routing_source == "deterministic_lexicon"
        assert result.translated is True
        assert result.translation_source == "lexicon"
        assert result.query_original == "লাল"
        assert result.query_used == "red"
        assert result.llm_used is False
        assert result.tools_used == ("memory_search",)
        assert result.sources[0]["id"] == "obs_red"
        assert llm.calls == []
        assert result.llm_calls == ()
        assert "red apple on desk" in result.text
        assert "2026-12-30T12:00:00Z" in result.text
        assert "0.92" in result.text
        assert "অনুবাদ" in result.text
        assert "ক্যালিব্রেটেড সম্ভাব্যতা নয়" in result.text
        assert result.uncertainty is not None
        assert result.uncertainty["translated_query"] is True
        assert result.uncertainty["translation_error"] is None
        assert result.uncertainty["translation_source"] == "lexicon"
    finally:
        memory.close()


def test_memory_search_bengali_lexicon_suffix_stripping(tmp_path: Path) -> None:
    memory = VisualMemoryService(
        tmp_path / "mem2", embedder=FakeEmbedder(), match_threshold=0.5
    )
    dog = tmp_path / "dog.png"
    Image.new("RGB", (24, 24), (220, 20, 20)).save(dog)
    try:
        # FakeEmbedder maps "dog" to an unmatched slot; use "red" via a color noun.
        memory.save(
            dog,
            observation_id="obs_dog",
            confidence=0.8,
            timestamp=T0,
            description="dog photo",
        )
        brain = Brain(llm=FakeLLM([]), memory=memory, config=BrainConfig(), clock=lambda: T0)
        result = brain.handle("আমার সেভ করা কুকুরের ছবি মনে আছে?", session_id="s-dog", now=T0)
        assert result.query_original == "কুকুরের"
        assert result.query_used == "dog"
        assert result.translated is True
        assert result.translation_source == "lexicon"
        assert result.routing_source == "deterministic_lexicon"
        assert result.llm_used is False
    finally:
        memory.close()


def test_memory_search_bengali_llm_translation_fallback(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path, [reply("red")])
    try:
        # টমেটো is not in the local lexicon, so the LLM translation path is used.
        result = brain.handle(
            "আমার সেভ করা টমেটোর ছবি মনে আছে?", session_id="s-bn-llm", now=T0 + timedelta(hours=1)
        )
        assert result.routing_source == "deterministic_translated"
        assert result.translated is True
        assert result.translation_source == "llm"
        assert result.query_original == "টমেটোর"
        assert result.query_used == "red"
        assert result.llm_used is True
        assert result.tools_used == ("memory_search",)
        assert result.sources[0]["id"] == "obs_red"
        assert len(llm.calls) == 1
        assert llm.calls[0]["messages"][0]["content"] == TRANSLATE_SYSTEM
        assert llm.calls[0]["messages"][1]["content"] == "টমেটোর"
        assert llm.calls[0]["kwargs"]["temperature"] == 0.0
        assert "red apple on desk" in result.text
        assert "অনুবাদ" in result.text
        assert "ক্যালিব্রেটেড সম্ভাব্যতা নয়" in result.text
        assert result.uncertainty is not None
        assert result.uncertainty["translated_query"] is True
        assert result.uncertainty["translation_error"] is None
        assert result.uncertainty["translation_source"] == "llm"
        assert result.llm_calls[0]["purpose"] == "translation"
    finally:
        memory.close()


def test_memory_search_bengali_invalid_translation_falls_back(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path, [reply("টমেটো")])
    try:
        result = brain.handle(
            "আমার সেভ করা টমেটোর ছবি মনে আছে?", session_id="s-bn-bad", now=T0
        )
        assert result.translated is False
        assert result.translation_source is None
        assert result.query_original == "টমেটোর"
        assert result.query_used == "টমেটোর"
        assert result.routing_source == "deterministic"
        assert result.tools_used == ("memory_search",)
        assert result.uncertainty is not None
        assert result.uncertainty["translation_error"] == "invalid_translation_output"
        assert result.uncertainty["uncertain"] is True  # fake embedder has no match for Bengali
        assert "নিশ্চিত নই" in result.text
        assert len(llm.calls) == 1
    finally:
        memory.close()


def test_lexicon_translation_rules() -> None:
    from backend.brain import translate_bengali_query

    assert translate_bengali_query("লাল") == "red"
    assert translate_bengali_query("কুকুরের") == "dog"
    assert translate_bengali_query("লাল গাড়ি") == "red car"
    assert translate_bengali_query("বিড়ালের ছবি") is None  # unknown token ছবি
    assert translate_bengali_query("টমেটো") is None
    assert translate_bengali_query("") is None
    assert translate_bengali_query("a b c d") is None


def test_memory_search_empty_store_states_uncertainty(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path, empty_memory=True)
    # Empty English query route requires an LLM; use Bengali-free path with llm call:
    llm.responses.append(reply("", tool_calls=(ToolCall(id="c", name="memory_search", arguments={"query": "dog"}),)))
    try:
        result = brain.handle("Do you remember the saved photo of dog?", session_id="s-empty-mem", now=T0)
        assert result.sources == ()
        assert result.uncertainty is not None
        assert result.uncertainty["uncertain"] is True
        assert "matching" in result.text.lower() or "মেলে এমন কিছু পাইনি" in result.text
        assert "not certain" in result.text.lower() or "নিশ্চিত নই" in result.text
    finally:
        memory.close()


def test_memory_recent_without_llm(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("Show me recent observations", session_id="s-recent", now=T0 + timedelta(hours=1))
        assert result.route == "memory_recent"
        assert result.llm_used is False
        assert result.tools_used == ("memory_recent",)
        assert len(result.sources) == 2
        assert result.sources[0]["id"] == "obs_green"  # newest first
        assert result.sources[1]["id"] == "obs_red"
        assert "red apple on desk" in result.text
        assert "green leaf on table" in result.text
        assert "2026-12-30T12:05:00Z" in result.text
        assert "0.60" in result.text
        assert "not the current camera view" in result.text.lower()
        assert llm.calls == []
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "memory_recent"
    finally:
        memory.close()


def test_memory_stats_without_llm(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("How many photos are saved?", session_id="s-stats", now=T0)
        assert result.route == "memory_stats"
        assert result.llm_used is False
        assert result.tools_used == ("memory_stats",)
        assert "2" in result.text
        assert "fake:fake-clip" in result.text
        assert "0.5" in result.text
        assert "store_dir" not in result.tool_results[0]["data"]
        assert llm.calls == []
        assert result.sources == ()
    finally:
        memory.close()


def test_memory_tool_error_is_handled_without_guessing(tmp_path: Path) -> None:
    llm = FakeLLM([])
    brain = Brain(llm=llm, memory=None, config=BrainConfig(), clock=lambda: T0)
    result = brain.handle("How many photos are saved?", session_id="s-toolerr", now=T0)
    assert result.route == "memory_stats"
    assert result.error and result.error.startswith("execution_error:")
    assert result.llm_used is False
    assert result.tools_used == ()
    assert result.uncertainty is not None
    assert result.uncertainty["uncertain"] is True
    assert "অনুমান" in result.text or "guess" in result.text.lower()
    assert llm.calls == []
    assert brain.router.audit_log()[0]["ok"] is False


# ---------------------------------------------------------------- visual context


def test_visual_answer_requires_fresh_context(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    try:
        result = brain.handle("সামনে কী আছে?", session_id="s-vis", now=T0)
        assert result.route == "visual_answer"
        assert result.llm_used is False
        assert result.tools_used == ()
        assert result.text == no_visual_reply("bn")
        assert result.sources == ()
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "no_visual"
        assert result.uncertainty["uncertain"] is True
        assert llm.calls == []
        assert brain.router.audit_log() == []
        assert len(brain.context.history("s-vis")) == 2
    finally:
        memory.close()


def test_visual_answer_rejects_stale_context(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path)
    stale = VisualContextItem(
        observation_id="stale_frame",
        description="old scene",
        timestamp=T0 - timedelta(minutes=10),
        confidence=0.9,
    )
    try:
        result = brain.handle("What do you see?", session_id="s-stale", visual_context=[stale], now=T0)
        assert result.text == no_visual_reply("en")
        assert result.llm_used is False
        assert llm.calls == []
        assert result.sources == ()
    finally:
        memory.close()


def test_visual_answer_fresh_context_is_deterministic_and_grounded(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path, [])
    item = VisualContextItem(
        observation_id="frame_1",
        description="red apple on desk",
        timestamp=T0 - timedelta(seconds=10),
        confidence=0.86,
        tags=("apple",),
        source="yolo",
    )
    second = VisualContextItem(
        observation_id="frame_2",
        description="blue chair by window",
        timestamp=T0 - timedelta(seconds=30),
        confidence=0.74,
        source="owlvit",
    )
    try:
        result = brain.handle(
            "সামনে কী আছে?",
            session_id="s-fresh",
            visual_context=[second, item],
            now=T0,
            debug=True,
        )
        assert result.route == "visual_answer"
        assert result.llm_used is False
        assert result.llm_calls == ()
        assert result.tools_used == ()
        assert llm.calls == []
        assert "red apple on desk" in result.text
        assert "blue chair by window" in result.text
        assert "frame_1" in result.text
        assert "frame_2" in result.text
        assert "2026-12-30T11:59:50Z" in result.text
        assert "0.86" in result.text
        assert "yolo" in result.text
        assert "ক্যালিব্রেটেড সম্ভাব্যতা নয়" in result.text
        # Newest observation is listed first.
        assert result.text.index("red apple on desk") < result.text.index("blue chair by window")
        assert [source["id"] for source in result.sources] == ["frame_1", "frame_2"]
        assert result.sources[0]["timestamp"] == "2026-12-30T11:59:50Z"
        assert result.sources[0]["confidence"] == pytest.approx(0.86)
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "visual_context"
        assert result.uncertainty["uncertain"] is True
        assert result.uncertainty["visual_items"] == 2
        assert result.context == {
            "visual_items_supplied": 2,
            "fresh_visual_items": 2,
            "stale_visual_items": 0,
        }
        assert brain.context.history("s-fresh")[0].content == "সামনে কী আছে?"
    finally:
        memory.close()


def test_visual_answer_never_calls_llm_even_if_llm_would_fail(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(tmp_path, [LLMRequestError("ollama down")])
    item = VisualContextItem(
        observation_id="frame_2",
        description="blue chair by window",
        timestamp=T0 - timedelta(seconds=5),
        confidence=0.74,
    )
    try:
        result = brain.handle("What do you see?", session_id="s-vis-fail", visual_context=[item], now=T0)
        assert result.llm_used is False
        assert result.error is None
        assert llm.calls == []
        assert "Current visual observation(s) supplied" in result.text
        assert "blue chair by window" in result.text
        assert "frame_2" in result.text
        assert "0.74" in result.text
        assert "calibrated probability" in result.text
        assert result.sources[0]["id"] == "frame_2"
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "visual_context"
    finally:
        memory.close()


# ---------------------------------------------------------------- general chat / context


def test_general_chat_context_retention_across_turns(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(
        tmp_path, [reply("আপনার নাম রহিম।"), reply("আপনার নাম রহিম, আমি মনে রেখেছি।")]
    )
    try:
        first = brain.handle("আমার নাম রহিম।", session_id="s-chat", now=T0)
        assert first.route == "llm_chat"
        assert first.llm_used is True
        assert first.text == "আপনার নাম রহিম।"
        assert first.uncertainty is not None
        assert first.uncertainty["kind"] == "general_chat"
        assert first.uncertainty["visual_grounding"] is False
        assert "messages" not in first.context
        system_prompt = llm.calls[0]["messages"][0]["content"]
        assert SYSTEM_RULES in system_prompt
        assert "Current visual observations: NONE" in system_prompt
        assert "Response language: Bengali" in system_prompt
        assert first.context["included_turns"] == 0

        second = brain.handle("আমার নাম কী?", session_id="s-chat", now=T0 + timedelta(seconds=30))
        assert second.text == "আপনার নাম রহিম, আমি মনে রেখেছি।"
        assert second.context["included_turns"] == 2
        messages = llm.calls[1]["messages"]
        contents = [message["content"] for message in messages[1:]]
        assert contents == ["আমার নাম রহিম।", "আপনার নাম রহিম।", "আমার নাম কী?"]
        roles = [message["role"] for message in messages[1:]]
        assert roles == ["user", "assistant", "user"]
        assert len(brain.context.history("s-chat")) == 4

        # debug=True exposes messages for diagnostics without affecting history.
        third_brain_responses = [reply("ঠিক আছে।")]
        llm.responses.extend(third_brain_responses)
        third = brain.handle("ধন্যবাদ", session_id="s-chat", now=T0 + timedelta(seconds=60), debug=True)
        assert "messages" in third.context
        assert len(third.context["messages"]) == len(llm.calls[2]["messages"])
    finally:
        memory.close()


def test_general_chat_with_visual_context_attaches_sources(tmp_path: Path) -> None:
    brain, llm, memory = make_brain(
        tmp_path, [reply("Cameras capture light to form images.")]
    )
    item = VisualContextItem(
        observation_id="frame_3",
        description="red apple on desk",
        timestamp=T0 - timedelta(seconds=2),
        confidence=0.8,
    )
    try:
        result = brain.handle(
            "Tell me something interesting about cameras.",
            session_id="s-chat-vis",
            visual_context=[item],
            now=T0,
        )
        assert result.route == "llm_chat"
        assert result.llm_used is True
        assert "id=frame_3" in llm.calls[0]["messages"][0]["content"]
        assert result.sources[0]["id"] == "frame_3"
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "general_chat_with_visual_context"
        assert result.uncertainty["uncertain"] is True
        assert result.uncertainty["language_mismatch"] is False
    finally:
        memory.close()


def test_general_chat_flags_language_mismatch(tmp_path: Path) -> None:
    brain, _llm, memory = make_brain(
        tmp_path, [reply("কিন্তু কীভাবে এটি কাজ করে?"), reply("My name is Rahim.")]
    )
    try:
        english = brain.handle("Tell me a short joke.", session_id="s-mismatch", now=T0)
        assert english.route == "llm_chat"
        assert english.uncertainty is not None
        assert english.uncertainty["reply_language"] in ("bn", "mixed")
        assert english.uncertainty["language_mismatch"] is True
        bengali = brain.handle("আমার নাম কী?", session_id="s-mismatch", now=T0)
        assert bengali.uncertainty is not None
        assert bengali.uncertainty["reply_language"] == "en"
        assert bengali.uncertainty["language_mismatch"] is True
    finally:
        memory.close()


def test_general_chat_llm_failure_is_graceful(tmp_path: Path) -> None:
    brain, _llm, memory = make_brain(tmp_path, [LLMRequestError("timeout")])
    try:
        result = brain.handle("tell me a joke", session_id="s-llm-fail", now=T0)
        assert result.route == "llm_chat"
        assert result.llm_used is False
        assert result.error == "timeout"
        assert "local LLM" in result.text or "স্থানীয় LLM" in result.text
        assert result.uncertainty is not None
        assert result.uncertainty["kind"] == "llm_error"
        assert result.uncertainty["uncertain"] is True
        assert len(brain.context.history("s-llm-fail")) == 2
    finally:
        memory.close()


def test_brain_info_and_config_from_settings(tmp_path: Path) -> None:
    brain, _llm, memory = make_brain(tmp_path)
    try:
        info = brain.info()
        assert info["tools"] == ["clock_now", "memory_recent", "memory_search", "memory_stats"]
        assert info["allowed_permissions"] == ["read"]
        assert info["memory_configured"] is True
        assert info["llm"]["backend"] == "fake"
        config = BrainConfig.from_settings(Settings())
        assert config.model == "qwen3.5:0.8b"
        assert config.base_url == "http://127.0.0.1:11434"
        assert config.top_k == 3
        assert config.max_prompt_tokens == 1536
        assert config.visual_ttl_s == 300.0
        assert Settings().llm_model == "qwen3.5:0.8b"
        assert Settings().brain_max_history_turns == 40
    finally:
        memory.close()


def test_brain_rejects_remote_and_cloud_llm_config() -> None:
    with pytest.raises(LLMRemoteHostError):
        Brain(config=BrainConfig(base_url="https://api.openai.com"))
    with pytest.raises(LLMCloudModelError):
        Brain(config=BrainConfig(model="deepseek-v4.1-flash:cloud"))


def test_brain_router_blocks_non_read_tools(tmp_path: Path) -> None:
    brain, _llm, memory = make_brain(tmp_path)
    try:
        brain.router.register(
            ToolSpec(
                name="delete_memory",
                description="should never be callable from chat",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=lambda _args: {"deleted": True},
                permission="dangerous",
            )
        )
        with pytest.raises(ToolPermissionError):
            brain.router.execute("delete_memory", {})
        assert "delete_memory" not in brain.router.list_tools()
        assert memory.count() == 2
    finally:
        memory.close()


# ---------------------------------------------------------------- live local smoke


def _ollama_has_model(model: str) -> bool:
    try:
        response = httpx.get(f"{DEFAULT_BASE_URL}/api/tags", timeout=1.5)
        if response.status_code != 200:
            return False
        return model in {item.get("name") for item in response.json().get("models", [])}
    except (httpx.HTTPError, ValueError):
        return False


@pytest.mark.skipif(
    not _ollama_has_model("qwen3.5:0.8b"),
    reason="local Ollama with qwen3.5:0.8b not available",
)
def test_local_brain_smoke_with_real_ollama(tmp_path: Path) -> None:
    memory = make_memory(tmp_path)
    llm = OllamaLLM(model="qwen3.5:0.8b", max_tokens=128, timeout_s=90.0)
    brain = Brain(llm=llm, memory=memory, config=BrainConfig(max_tokens=128), clock=lambda: T0)
    try:
        info = llm.check_model()
        assert info["name"] == "qwen3.5:0.8b"
        result = brain.handle("Do you remember the saved photo of red?", session_id="smoke", now=T0)
        assert result.route == "memory_search"
        assert result.tools_used == ("memory_search",)
        assert result.sources and result.sources[0]["id"] == "obs_red"
        assert "2026-12-30T12:00:00Z" in result.text
        assert "0.92" in result.text
        assert result.llm_used is True
        # The reply is grounded and must never echo the scripted ungrounded fallback text.
        assert result.routing_source in ("llm_tool_call", "deterministic_fallback")
    finally:
        llm.unload()
        llm.close()
        memory.close()
