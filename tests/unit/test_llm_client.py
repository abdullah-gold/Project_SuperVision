from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from backend.llm import (
    DEFAULT_BASE_URL,
    LLMCloudModelError,
    LLMConfigError,
    LLMModelNotFound,
    LLMRemoteHostError,
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
    OllamaLLM,
    normalize_local_base_url,
    validate_model_name,
)


def make_llm(handler: Any, **kwargs: Any) -> OllamaLLM:
    client = httpx.Client(
        base_url=DEFAULT_BASE_URL,
        transport=httpx.MockTransport(handler),
        timeout=5.0,
    )
    return OllamaLLM(client=client, **kwargs)


def test_loopback_url_validation() -> None:
    assert normalize_local_base_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert normalize_local_base_url("http://localhost:11434/") == "http://localhost:11434"
    assert normalize_local_base_url("http://[::1]:11434") == "http://[::1]:11434"
    assert normalize_local_base_url("HTTP://LOCALHOST:11434/api/") == "http://localhost:11434/api"
    for bad in [
        "",
        "https://api.openai.com",
        "http://192.168.1.50:11434",
        "http://ollama.example.com:11434",
        "ftp://127.0.0.1:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:11434/?x=1",
        "http://127.0.0.1:11434/other",
    ]:
        with pytest.raises(LLMRemoteHostError):
            normalize_local_base_url(bad)


def test_model_name_validation() -> None:
    assert validate_model_name("qwen3.5:0.8b") == "qwen3.5:0.8b"
    assert validate_model_name("deepseek-r1:1.5b") == "deepseek-r1:1.5b"
    for bad in ["", "qwen3.5:cloud", "deepseek-v4.1-flash:cloud", "foo-cloud", "a b", "http://x"]:
        with pytest.raises(LLMConfigError):
            validate_model_name(bad)
    with pytest.raises(LLMCloudModelError):
        validate_model_name("deepseek-v4.1-flash:cloud")


def test_ollama_constructor_rejects_remote_and_cloud() -> None:
    with pytest.raises(LLMRemoteHostError):
        OllamaLLM(base_url="https://api.openai.com")
    with pytest.raises(LLMCloudModelError):
        OllamaLLM(model="deepseek-v4.1-flash:cloud")
    with pytest.raises(LLMConfigError):
        OllamaLLM(timeout_s=0)
    with pytest.raises(LLMConfigError):
        OllamaLLM(temperature=3.0)
    with pytest.raises(LLMConfigError):
        OllamaLLM(max_tokens=0)
    with pytest.raises(LLMConfigError):
        OllamaLLM(context_tokens=100)


def test_chat_payload_and_response_parsing() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:0.8b",
                "message": {"role": "assistant", "content": "  হ্যালো!  "},
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 4,
                "load_duration": 1_500_000,
                "eval_duration": 100_000_000,
                "total_duration": 200_000_000,
            },
        )

    llm = make_llm(handler, max_tokens=64, temperature=0.1, seed=7, keep_alive="2m")
    response = llm.chat(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        max_tokens=32,
        temperature=0.0,
    )
    assert captured["model"] == "qwen3.5:0.8b"
    assert captured["stream"] is False
    assert captured["think"] is False
    assert captured["keep_alive"] == "2m"
    assert captured["options"] == {
        "temperature": 0.0,
        "seed": 7,
        "num_predict": 32,
        "num_ctx": 4096,
    }
    assert "tools" not in captured
    assert response.text == "হ্যালো!"
    assert response.model == "qwen3.5:0.8b"
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 4
    assert response.total_tokens == 16
    assert response.done_reason == "stop"
    assert response.load_duration_ms == 1.5
    assert response.eval_duration_ms == 100.0
    assert response.tokens_per_second == 40.0
    assert response.tool_calls == ()
    payload = response.to_dict()
    assert payload["text"] == "হ্যালো!"
    assert payload["tokens_per_second"] == 40.0


def test_chat_tool_calls_parsed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "memory_search"
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:0.8b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "index": 0,
                                "name": "memory_search",
                                "arguments": {"query": "dog", "top_k": 3},
                            },
                        }
                    ],
                },
            },
        )

    llm = make_llm(handler)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "memory_search",
                "description": "search",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    response = llm.chat([{"role": "user", "content": "dog?"}], tools=tools)
    assert response.text == ""
    assert len(response.tool_calls) == 1
    call = response.tool_calls[0]
    assert call.id == "call_1"
    assert call.name == "memory_search"
    assert call.arguments == {"query": "dog", "top_k": 3}
    assert response.to_dict()["tool_calls"][0]["arguments"] == {"query": "dog", "top_k": 3}


def test_chat_errors_and_empty_answers() -> None:
    def raise_timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMTimeoutError):
        make_llm(raise_timeout).chat([{"role": "user", "content": "hi"}])

    def raise_connect(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMRequestError):
        make_llm(raise_connect).chat([{"role": "user", "content": "hi"}])

    with pytest.raises(LLMModelNotFound):
        make_llm(lambda _r: httpx.Response(404, json={})).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMRequestError):
        make_llm(lambda _r: httpx.Response(500, text="err")).chat(
            [{"role": "user", "content": "hi"}]
        )
    with pytest.raises(LLMResponseError):
        make_llm(lambda _r: httpx.Response(200, content=b"not json")).chat(
            [{"role": "user", "content": "hi"}]
        )
    with pytest.raises(LLMResponseError):
        make_llm(
            lambda _r: httpx.Response(200, json={"message": {"role": "assistant", "content": ""}})
        ).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMResponseError):
        make_llm(
            lambda _r: httpx.Response(
                200, json={"message": {"role": "assistant", "content": "", "thinking": "hmm"}}
            )
        ).chat([{"role": "user", "content": "hi"}])


def test_chat_message_validation() -> None:
    llm = make_llm(lambda _r: httpx.Response(500))
    with pytest.raises(ValueError):
        llm.chat([])
    with pytest.raises(ValueError):
        llm.chat([{"role": "tool", "content": "x"}])
    with pytest.raises(ValueError):
        llm.chat([{"role": "user", "content": "   "}])
    with pytest.raises(ValueError):
        llm.chat([{"role": "user", "content": "x" * 40_001}])
    with pytest.raises(ValueError):
        llm.chat([{"role": "user", "content": "x"}] * 65)


def test_list_models_check_model_and_cloud_rejection() -> None:
    tags_payload = {
        "models": [
            {
                "name": "qwen3.5:0.8b",
                "model": "qwen3.5:0.8b",
                "size": 1_322_069_277,
                "digest": "abc",
                "details": {"family": "qwen35", "quantization_level": "Q8_0"},
                "capabilities": ["tools", "completion"],
            },
            {
                "name": "deepseek-v4.1-flash:cloud",
                "model": "deepseek-v4.1-flash:cloud",
                "remote_host": "https://ollama.com",
                "remote_model": "deepseek-v4.1-flash:1017",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=tags_payload)
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:0.8b"}]})
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            assert body == {"model": "qwen3.5:0.8b", "keep_alive": 0}
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    llm = make_llm(handler)
    models = llm.list_models()
    assert [item["name"] for item in models] == ["qwen3.5:0.8b", "deepseek-v4.1-flash:cloud"]
    info = llm.check_model()
    assert info["name"] == "qwen3.5:0.8b"
    assert info["size_mb"] == pytest.approx(1260.8, abs=0.2)
    assert llm.info()["available"] is True
    assert llm.info()["cloud_models_allowed"] is False
    assert llm.loaded_models() == [{"name": "qwen3.5:0.8b"}]
    assert llm.unload() is True
    assert llm.info()["available"] is False


def test_cloud_model_rejection_in_constructor() -> None:
    with pytest.raises(LLMCloudModelError):
        make_llm(lambda _r: httpx.Response(500), model="deepseek-v4.1-flash:cloud")


def test_remote_host_entry_in_tags_rejected() -> None:
    # Even a non-":cloud" tag name is rejected if the daemon says it is remote.
    payload = {
        "models": [
            {"name": "local:1b", "model": "local:1b", "remote_host": "https://ollama.com"}
        ]
    }
    llm = make_llm(lambda _r: httpx.Response(200, json=payload), model="local:1b")
    with pytest.raises(LLMCloudModelError):
        llm.check_model()


def test_missing_model_and_bad_tags() -> None:
    llm = make_llm(lambda _r: httpx.Response(200, json={"models": []}), model="qwen3.5:0.8b")
    with pytest.raises(LLMModelNotFound):
        llm.check_model()
    bad_json = make_llm(lambda _r: httpx.Response(200, content=b"{"))
    with pytest.raises(LLMResponseError):
        bad_json.list_models()
    no_models = make_llm(lambda _r: httpx.Response(200, json={"foo": 1}))
    with pytest.raises(LLMResponseError):
        no_models.list_models()
    http_err = make_llm(lambda _r: httpx.Response(503))
    with pytest.raises(LLMRequestError):
        http_err.list_models()


def _ollama_has_model(model: str) -> bool:
    try:
        response = httpx.get(f"{DEFAULT_BASE_URL}/api/tags", timeout=1.5)
        if response.status_code != 200:
            return False
        names = {item.get("name") for item in response.json().get("models", [])}
        return model in names
    except (httpx.HTTPError, ValueError):
        return False


@pytest.mark.skipif(
    not _ollama_has_model("qwen3.5:0.8b"),
    reason="local Ollama with qwen3.5:0.8b not available",
)
def test_local_ollama_smoke() -> None:
    llm = OllamaLLM(model="qwen3.5:0.8b", max_tokens=16, timeout_s=60.0)
    try:
        info = llm.check_model()
        assert info["name"] == "qwen3.5:0.8b"
        response = llm.chat(
            [{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=16,
            temperature=0.0,
        )
        assert response.text.strip() != ""
        assert response.model.startswith("qwen3.5:0.8b")
        assert response.latency_ms > 0
    finally:
        llm.unload()
        llm.close()
