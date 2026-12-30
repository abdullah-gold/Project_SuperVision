from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.context_manager import (
    SYSTEM_RULES,
    ContextManager,
    VisualContextItem,
    estimate_tokens,
)

T0 = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)


def make_manager(**kwargs: object) -> ContextManager:
    defaults: dict[str, object] = {"clock": lambda: T0}
    defaults.update(kwargs)
    return ContextManager(**defaults)  # type: ignore[arg-type]


def test_estimate_tokens_is_positive_and_script_aware() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") > 0
    ascii_tokens = estimate_tokens("a" * 100)
    bengali_tokens = estimate_tokens("ক" * 100)
    assert bengali_tokens > ascii_tokens
    assert estimate_tokens("hello " * 10) >= estimate_tokens("hello " * 5)


def test_turn_validation_and_session_management() -> None:
    manager = make_manager()
    with pytest.raises(ValueError):
        manager.add_turn("default", "system", "x")
    with pytest.raises(ValueError):
        manager.add_turn("default", "user", "   ")
    with pytest.raises(ValueError):
        manager.add_turn("default", "user", "x" * 4001)
    with pytest.raises(ValueError):
        manager.add_turn("bad session!", "user", "hi")

    t1 = manager.add_turn("s1", "user", "hello", timestamp=T0)
    t2 = manager.add_turn("s1", "assistant", "hi there", timestamp=T0 + timedelta(seconds=1))
    assert t1.timestamp == T0
    assert t2.role == "assistant"
    assert [turn.content for turn in manager.history("s1")] == ["hello", "hi there"]
    assert manager.session_ids() == ["s1"]
    stats = manager.stats()
    assert stats["sessions"] == 1
    assert stats["turns"] == 2
    assert manager.reset("s1") is True
    assert manager.reset("s1") is False
    assert manager.history("s1") == ()
    manager.add_turn("s2", "user", "bye")
    manager.add_turn("s3", "user", "ok")
    assert manager.clear_all() == 2
    assert manager.session_ids() == []


def test_history_cap_drops_oldest_turns() -> None:
    manager = make_manager(max_history_turns=4)
    for index in range(6):
        manager.add_turn("s", "user", f"turn {index}")
    assert [turn.content for turn in manager.history("s")] == [
        "turn 2",
        "turn 3",
        "turn 4",
        "turn 5",
    ]


def test_build_messages_no_visual_rules_and_language() -> None:
    manager = make_manager()
    snapshot = manager.build_messages("s1", "তুমি কেমন আছ?", language="bn", now=T0)
    assert snapshot.session_id == "s1"
    assert snapshot.language == "bn"
    assert snapshot.included_turns == 0
    assert snapshot.dropped_turns == 0
    assert snapshot.visual_items_included == 0
    assert snapshot.messages[0]["role"] == "system"
    system_text = snapshot.messages[0]["content"]
    assert SYSTEM_RULES in system_text
    assert "Current visual observations: NONE" in system_text
    assert "Response language: Bengali" in system_text
    assert "2026-12-30T12:00:00Z" in system_text
    assert snapshot.messages[-1] == {"role": "user", "content": "তুমি কেমন আছ?"}
    assert snapshot.estimated_tokens > 0
    assert snapshot.estimated_tokens <= snapshot.max_prompt_tokens

    english = manager.build_messages("s2", "hello", language="en", now=T0)
    assert "Response language: English." in english.messages[0]["content"]
    mixed = manager.build_messages("s3", "hello কী খবর", language="mixed", now=T0)
    assert "mixed Bengali/English" in mixed.messages[0]["content"]


def test_build_messages_validation() -> None:
    manager = make_manager()
    with pytest.raises(ValueError):
        manager.build_messages("s", "  ")
    with pytest.raises(ValueError):
        manager.build_messages("s", "x" * 4001)
    with pytest.raises(ValueError):
        manager.build_messages("s", "hi", language="fr")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        manager.build_messages("bad id", "hi")
    with pytest.raises(ValueError):
        manager.build_messages("s", "hi", max_prompt_tokens=100)


def test_visual_context_fresh_stale_ordering_and_limit() -> None:
    manager = make_manager(max_visual_items=2, visual_ttl_s=60)
    context = [
        VisualContextItem(
            observation_id="old",
            description="old dog",
            timestamp=T0 - timedelta(minutes=5),
            confidence=0.9,
        ),
        VisualContextItem(
            observation_id="fresh1",
            description="red cup on table",
            timestamp=T0 - timedelta(seconds=10),
            confidence=0.8,
            tags=("cup", "table"),
            source="yolo",
        ),
        VisualContextItem(
            observation_id="fresh2",
            description="blue chair",
            timestamp=T0 - timedelta(seconds=20),
            confidence=0.7,
        ),
    ]
    snapshot = manager.build_messages(
        "s", "সামনে কী আছে?", visual_context=context, language="bn", now=T0
    )
    assert snapshot.visual_items_included == 2
    assert snapshot.stale_visual_items == 0  # stale item sorted out by max_visual_items
    text = snapshot.messages[0]["content"]
    assert "id=fresh1" in text
    assert "id=fresh2" in text
    assert "id=old" not in text
    assert "red cup on table" in text
    assert "confidence=0.80" in text
    assert "tags=cup,table" in text
    # Newest first
    assert text.index("id=fresh1") < text.index("id=fresh2")

    snapshot_stale = manager.build_messages(
        "s2", "what do you see?", visual_context=context[:1], language="en", now=T0
    )
    assert snapshot_stale.visual_items_included == 1
    assert snapshot_stale.stale_visual_items == 1
    assert "stale=yes" in snapshot_stale.messages[0]["content"]


def test_token_budget_prunes_history_and_summarizes_dropped_turns() -> None:
    manager = make_manager(max_prompt_tokens=420, max_history_turns=20, summary_max_chars=120)
    for index in range(8):
        manager.add_turn("s", "user", f"user message number {index} " + "x" * 60)
        manager.add_turn("s", "assistant", f"assistant reply number {index} " + "y" * 60)
    snapshot = manager.build_messages("s", "current question", language="en", now=T0)
    assert snapshot.dropped_turns > 0
    assert snapshot.included_turns > 0
    assert snapshot.included_turns + snapshot.dropped_turns == 16
    assert snapshot.summary
    assert len(snapshot.summary) <= 120
    assert snapshot.estimated_tokens <= snapshot.max_prompt_tokens
    roles = [message["role"] for message in snapshot.messages]
    assert roles[0] == "system"
    assert roles[-1] == "user"
    assert snapshot.messages[-1]["content"] == "current question"
    assert any(
        message["content"].startswith("Earlier conversation summary: ")
        for message in snapshot.messages[1:]
    )
    # Kept history is chronological and ends with the newest stored turn.
    history = [
        message
        for message in snapshot.messages[1:-1]
        if message["role"] in ("user", "assistant")
    ]
    assert history[-1]["content"].endswith("y" * 60)
    assert len(history) == snapshot.included_turns


def test_build_messages_does_not_mutate_history() -> None:
    manager = make_manager()
    manager.add_turn("s", "user", "first question")
    manager.add_turn("s", "assistant", "first answer")
    snapshot = manager.build_messages("s", "second question", language="en", now=T0)
    assert len(manager.history("s")) == 2
    assert [m["content"] for m in snapshot.messages[1:]] == [
        "first question",
        "first answer",
        "second question",
    ]
    assert snapshot.included_turns == 2
