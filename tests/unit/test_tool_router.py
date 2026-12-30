from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.tool_router import (
    ToolDisabledError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolRouter,
    ToolSpec,
    ToolValidationError,
    register_builtin_tools,
    validate_arguments,
)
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


def echo_tool(name: str = "echo", permission: str = "read", **kwargs: Any) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="Echo arguments back.",
        parameters=kwargs.pop(
            "parameters",
            {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "minLength": 1, "maxLength": 20},
                    "count": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        ),
        handler=lambda args: {"echo": args},
        permission=permission,  # type: ignore[arg-type]
        **kwargs,
    )


def test_validate_arguments_strict_subset() -> None:
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 2, "maxLength": 5},
            "k": {"type": "integer", "minimum": 1, "maximum": 3},
            "ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "flag": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["a", "b"]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    validate_arguments({"query": "abc", "k": 2, "ratio": 0.5, "flag": True, "mode": "a"}, schema)
    bad_values = [
        {},
        {"query": "abc", "extra": 1},
        {"query": "a"},
        {"query": "abcdef"},
        {"query": "abc", "k": "2"},
        {"query": "abc", "k": True},
        {"query": "abc", "k": 0},
        {"query": "abc", "k": 4},
        {"query": "abc", "ratio": 1.5},
        {"query": "abc", "flag": 1},
        {"query": "abc", "mode": "c"},
        {"query": "ab\x00c"},
        {"query": "abc", "k": 1.5},
    ]
    for value in bad_values:
        with pytest.raises(ToolValidationError):
            validate_arguments(value, schema)
    with pytest.raises(ToolValidationError):
        validate_arguments({"query": "abc", "ratio": float("nan")}, schema)


def test_register_validation() -> None:
    router = ToolRouter()
    for bad_name in ["A", "a", "1tool", "bad-name", "x" * 60]:
        with pytest.raises(ValueError):
            router.register(echo_tool(name=bad_name))
    with pytest.raises(TypeError):
        router.register(echo_tool(parameters="not a dict"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        router.register(echo_tool(parameters={"type": "array"}))
    with pytest.raises(ValueError):
        router.register(
            ToolSpec(name="ok", description=" ", parameters={"type": "object"}, handler=lambda a: a)
        )
    with pytest.raises(TypeError):
        router.register(
            ToolSpec(
                name="ok",
                description="x",
                parameters={"type": "object"},
                handler="not callable",  # type: ignore[arg-type]
            )
        )
    router.register(echo_tool())
    with pytest.raises(ValueError):
        router.register(echo_tool())
    assert router.list_tools() == ["echo"]
    assert router.unregister("echo") is True
    assert router.unregister("echo") is False


def test_execute_success_and_audit() -> None:
    router = ToolRouter()
    router.register(echo_tool())
    result = router.execute("echo", {"text": "hello", "count": 2}, session_id="s1")
    assert result.ok is True
    assert result.tool == "echo"
    assert result.permission == "read"
    assert result.data == {"echo": {"text": "hello", "count": 2}}
    assert result.latency_ms >= 0
    log = router.audit_log()
    assert len(log) == 1
    record = log[0]
    assert record["tool"] == "echo"
    assert record["ok"] is True
    assert record["arguments"] == {"text": "hello", "count": 2}
    assert record["session_id"] == "s1"
    assert record["error"] is None
    tools = router.to_ollama_tools()
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "echo"
    assert tools[0]["function"]["parameters"]["required"] == ["text"]


def test_unknown_disabled_permission_and_allow_list() -> None:
    router = ToolRouter()
    router.register(echo_tool("reader", "read"))
    router.register(echo_tool("writer", "write"))
    router.register(echo_tool("danger", "dangerous"))
    router.register(echo_tool("off", "read", enabled=False))
    assert router.list_tools() == ["reader"]
    assert [t["function"]["name"] for t in router.to_ollama_tools()] == ["reader"]

    with pytest.raises(ToolNotFoundError):
        router.execute("missing", {})
    with pytest.raises(ToolDisabledError):
        router.execute("off", {})
    with pytest.raises(ToolPermissionError):
        router.execute("writer", {})
    with pytest.raises(ToolPermissionError):
        router.execute("danger", {})
    with pytest.raises(ToolPermissionError):
        router.execute("reader", {"text": "ok"}, allowed_names=("other",))

    router.set_allowed_permissions(("read", "write"))
    assert router.list_tools() == ["reader", "writer"]
    assert router.execute("writer", {"text": "ok"}).ok is True
    with pytest.raises(ValueError):
        router.set_allowed_permissions(("superuser",))  # type: ignore[arg-type]

    log = router.audit_log()
    assert {item["error_code"] for item in log} >= {
        "not_found",
        "disabled",
        "permission_denied",
    }
    assert all(not item["ok"] for item in log[:-1])


def test_validation_failures_do_not_run_handler() -> None:
    router = ToolRouter()
    called = {"count": 0}

    def handler(args: dict[str, Any]) -> dict[str, Any]:
        called["count"] += 1
        return args

    router.register(
        ToolSpec(
            name="strict",
            description="strict tool",
            parameters={
                "type": "object",
                "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 3}},
                "required": ["n"],
                "additionalProperties": False,
            },
            handler=handler,
        )
    )
    for args in [[], {"n": "1"}, {"n": 0}, {"n": 4}, {"n": 1, "extra": True}, {"n": 1.5}]:
        with pytest.raises(ToolValidationError):
            router.execute("strict", args)  # type: ignore[arg-type]
    assert called["count"] == 0
    assert all(item["error_code"] == "validation_error" for item in router.audit_log())


def test_handler_errors_and_non_json_output() -> None:
    router = ToolRouter()

    def boom(_args: dict[str, Any]) -> Any:
        raise RuntimeError("secret detail should not leak")

    router.register(
        ToolSpec(
            name="boom",
            description="fails",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=boom,
        )
    )
    router.register(
        ToolSpec(
            name="bad_output",
            description="returns a set",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda _args: {1, 2, 3},
        )
    )
    with pytest.raises(ToolExecutionError) as exc_info:
        router.execute("boom", {})
    assert "secret detail" not in str(exc_info.value)
    assert exc_info.value.code == "execution_error"
    with pytest.raises(ToolExecutionError):
        router.execute("bad_output", {})
    log = router.audit_log()
    assert [item["error_code"] for item in log] == ["execution_error", "execution_error"]


def test_audit_log_bounded_and_clearable() -> None:
    router = ToolRouter(max_audit_records=3)
    router.register(echo_tool())
    for index in range(5):
        router.execute("echo", {"text": f"hi{index}"})
    log = router.audit_log(limit=10)
    assert len(log) == 3
    assert [item["arguments"]["text"] for item in log] == ["hi2", "hi3", "hi4"]
    assert len(router.audit_log(limit=1)) == 1
    router.clear_audit()
    assert router.audit_log() == []


def test_builtin_tools_against_visual_memory(tmp_path: Path) -> None:
    image_path = tmp_path / "red_box.png"
    Image.new("RGB", (24, 24), (220, 20, 20)).save(image_path)
    memory = VisualMemoryService(tmp_path / "memory", embedder=FakeEmbedder(), match_threshold=0.5)
    try:
        observation = memory.save(
            image_path,
            confidence=0.91,
            timestamp=T0,
            description="red box on table",
            source="unit",
            tags=["red", "box"],
        )
        router = ToolRouter()
        register_builtin_tools(router, memory=memory, clock=lambda: T0)
        assert router.list_tools() == [
            "clock_now",
            "memory_recent",
            "memory_search",
            "memory_stats",
        ]
        # All built-in tools are read-only schemas for the LLM.
        names = {tool["function"]["name"] for tool in router.to_ollama_tools()}
        assert names == {"clock_now", "memory_recent", "memory_search", "memory_stats"}

        search = router.execute("memory_search", {"query": "red", "top_k": 2})
        data = search.data
        assert data["query"] == "red"
        assert data["uncertain"] is False
        assert data["best_score"] == pytest.approx(1.0)
        assert data["match_threshold"] == 0.5
        assert "calibrated probability" in data["note"]
        match = data["matches"][0]
        assert match["id"] == observation.id
        assert match["timestamp"] == "2026-12-30T12:00:00Z"
        assert match["confidence"] == pytest.approx(0.91)
        assert match["description"] == "red box on table"
        assert match["tags"] == ["red", "box"]
        assert match["low_similarity"] is False
        assert match["has_image"] is True

        weak = router.execute("memory_search", {"query": "dog"}).data
        assert weak["uncertain"] is True
        assert weak["best_score"] == pytest.approx(0.0)
        assert weak["matches"][0]["low_similarity"] is True

        recent = router.execute("memory_recent", {"limit": 5}).data
        assert recent["count"] == 1
        assert recent["observations"][0]["id"] == observation.id

        stats = router.execute("memory_stats", {}).data
        assert stats["count"] == 1
        assert stats["image_files"] == 1
        assert stats["embedding_model"]["engine"] == "fake"
        assert "store_dir" not in stats

        clock = router.execute("clock_now", {}).data
        assert clock == {"utc": "2026-12-30T12:00:00Z"}

        with pytest.raises(ToolValidationError):
            router.execute("memory_search", {"query": ""})
        with pytest.raises(ToolValidationError):
            router.execute("memory_search", {"query": "red", "top_k": 0})
        with pytest.raises(ToolValidationError):
            router.execute("memory_search", {"query": "red", "extra": 1})
        with pytest.raises(ToolValidationError):
            router.execute("memory_recent", {"limit": 99})
    finally:
        memory.close()


def test_builtin_memory_without_service_fails_cleanly() -> None:
    router = ToolRouter()
    register_builtin_tools(router, memory=None)
    with pytest.raises(ToolExecutionError):
        router.execute("memory_search", {"query": "dog"})
