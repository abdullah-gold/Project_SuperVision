"""Local-only Ollama LLM client for the Super Vision AI brain (Phase 8).

Only a loopback Ollama server (127.0.0.1 / localhost / ::1) is accepted, and Ollama
cloud/remote models (e.g. ``:cloud`` tags or entries with ``remote_host``) are rejected
before any request is made. The client never sends user content anywhere except the
local Ollama daemon.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any, Self
from urllib.parse import urlsplit, urlunsplit

import httpx

from .types import ChatMessage, LLMResponse, ToolCall

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:0.8b"
MAX_MESSAGES = 64
MAX_MESSAGE_CHARS = 40_000


class LLMError(RuntimeError):
    """Base class for local LLM errors."""


class LLMConfigError(LLMError, ValueError):
    """Invalid LLM configuration."""


class LLMRemoteHostError(LLMConfigError):
    """The configured base URL is not a loopback address (cloud/remote blocked)."""


class LLMCloudModelError(LLMConfigError):
    """The requested model is an Ollama cloud/remote model (blocked)."""


class LLMModelNotFound(LLMError):
    """The requested model is not present in the local Ollama daemon."""


class LLMRequestError(LLMError):
    """The local Ollama request failed or returned an unexpected status."""


class LLMTimeoutError(LLMRequestError):
    """The local Ollama request timed out."""


class LLMResponseError(LLMError):
    """The local Ollama response could not be parsed."""


def normalize_local_base_url(base_url: str) -> str:
    """Validate that ``base_url`` is a loopback HTTP(S) URL and return it normalized."""
    raw = str(base_url or "").strip()
    if not raw:
        raise LLMRemoteHostError("LLM base_url must be a loopback URL (got empty value)")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise LLMRemoteHostError("LLM base_url must use http or https")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise LLMRemoteHostError(
            f"LLM base_url host {host!r} is not loopback; local-only mode allows "
            f"{sorted(LOOPBACK_HOSTS)} only"
        )
    if parsed.username or parsed.password:
        raise LLMRemoteHostError("LLM base_url must not include credentials")
    if parsed.query or parsed.fragment:
        raise LLMRemoteHostError("LLM base_url must not include query/fragment")
    path = parsed.path.rstrip("/")
    if path not in ("", "/api"):
        raise LLMRemoteHostError("LLM base_url must not include an extra path")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise LLMRemoteHostError("LLM base_url has an invalid port")
    netloc = parsed.netloc.lower()
    return urlunsplit((parsed.scheme, netloc, path, "", ""))


def validate_model_name(model: str) -> str:
    """Validate a local model name and reject Ollama cloud/remote model names."""
    name = str(model or "").strip()
    if not name:
        raise LLMConfigError("LLM model name is empty")
    if len(name) > 128:
        raise LLMConfigError("LLM model name is too long")
    if "://" in name or any(ch.isspace() for ch in name):
        raise LLMConfigError("LLM model name must be a local Ollama model tag")
    lowered = name.lower()
    tag = lowered.rsplit(":", 1)[-1] if ":" in lowered else ""
    if tag == "cloud" or lowered.endswith((":cloud", "-cloud")):
        raise LLMCloudModelError(
            f"Model {name!r} is an Ollama cloud model; cloud models are blocked for "
            "private data. Use a local model."
        )
    return name


def _ms_from_ns(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value) / 1_000_000.0, 3)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _parse_tool_calls(raw: Any) -> tuple[ToolCall, ...]:
    """Parse Ollama ``message.tool_calls`` into validated ToolCall objects."""
    if not isinstance(raw, list):
        return ()
    calls: list[ToolCall] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue
        function = entry.get("function")
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "").strip()
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        if not name:
            continue
        call_id = str(entry.get("id") or f"call_{index}")
        calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
    return tuple(calls)


class OllamaLLM:
    """HTTP client for a local Ollama daemon (non-streaming chat, deterministic options)."""

    backend = "ollama"

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: float = 120.0,
        temperature: float = 0.2,
        max_tokens: int = 256,
        context_tokens: int = 4096,
        seed: int = 42,
        think: bool = False,
        keep_alive: str | int = "5m",
        client: httpx.Client | None = None,
    ) -> None:
        self.model = validate_model_name(model)
        self.base_url = normalize_local_base_url(base_url)
        if not 1.0 <= float(timeout_s) <= 900.0:
            raise LLMConfigError("timeout_s must be between 1 and 900 seconds")
        if not 0.0 <= float(temperature) <= 2.0:
            raise LLMConfigError("temperature must be between 0 and 2")
        if not 1 <= int(max_tokens) <= 4096:
            raise LLMConfigError("max_tokens must be between 1 and 4096")
        if not 512 <= int(context_tokens) <= 131_072:
            raise LLMConfigError("context_tokens must be between 512 and 131072")
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.context_tokens = int(context_tokens)
        self.seed = int(seed)
        self.think = bool(think)
        self.keep_alive = keep_alive
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout_s, connect=min(5.0, self.timeout_s)),
            trust_env=False,
        )
        self._owns_client = client is None
        self._model_info: dict[str, Any] | None = None
        self._loaded = False

    # ------------------------------------------------------------------ metadata
    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "base_url": self.base_url,
            "local_only": True,
            "cloud_models_allowed": False,
            "timeout_s": self.timeout_s,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "context_tokens": self.context_tokens,
            "seed": self.seed,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "available": self._loaded,
            "model_info": self._model_info,
        }

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ discovery
    def list_models(self) -> list[dict[str, Any]]:
        try:
            response = self._client.get("/api/tags")
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("timed out listing local Ollama models") from exc
        except httpx.RequestError as exc:
            raise LLMRequestError(f"could not reach local Ollama at {self.base_url}") from exc
        if response.status_code != 200:
            raise LLMRequestError(
                f"local Ollama /api/tags returned HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMResponseError("local Ollama /api/tags returned invalid JSON") from exc
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise LLMResponseError("local Ollama /api/tags response has no models list")
        result: list[dict[str, Any]] = []
        for entry in models:
            if not isinstance(entry, dict):
                continue
            result.append(
                {
                    "name": str(entry.get("name") or entry.get("model") or ""),
                    "model": str(entry.get("model") or entry.get("name") or ""),
                    "size_bytes": _as_int(entry.get("size")),
                    "digest": entry.get("digest"),
                    "modified_at": entry.get("modified_at"),
                    "details": entry.get("details") if isinstance(entry.get("details"), dict) else {},
                    "capabilities": entry.get("capabilities")
                    if isinstance(entry.get("capabilities"), list)
                    else [],
                    "remote_host": entry.get("remote_host"),
                    "remote_model": entry.get("remote_model"),
                }
            )
        return result

    def check_model(self) -> dict[str, Any]:
        """Verify the model exists locally and is not an Ollama cloud/remote model."""
        models = self.list_models()
        match = None
        for entry in models:
            if self.model in (entry.get("name"), entry.get("model")):
                match = entry
                break
        if match is None:
            raise LLMModelNotFound(
                f"Local Ollama model {self.model!r} is not present; pull it locally first"
            )
        if match.get("remote_host") or match.get("remote_model"):
            raise LLMCloudModelError(
                f"Model {self.model!r} is backed by a remote host; cloud models are blocked"
            )
        lowered = self.model.lower()
        if lowered.endswith((":cloud", "-cloud")):
            raise LLMCloudModelError(f"Model {self.model!r} is a cloud model; blocked")
        self._model_info = {
            "name": match.get("name"),
            "size_bytes": match.get("size_bytes"),
            "size_mb": round(int(match.get("size_bytes") or 0) / (1024 * 1024), 1),
            "digest": match.get("digest"),
            "details": match.get("details") or {},
            "capabilities": match.get("capabilities") or [],
        }
        self._loaded = True
        return dict(self._model_info)

    def load(self) -> dict[str, Any]:
        self.check_model()
        return self.info()

    # ------------------------------------------------------------------ chat
    def _prepare_messages(
        self, messages: Sequence[ChatMessage | dict[str, Any]]
    ) -> list[dict[str, str]]:
        if not messages:
            raise ValueError("messages must not be empty")
        prepared: list[dict[str, str]] = []
        for item in messages:
            if isinstance(item, ChatMessage):
                role, content = item.role, item.content
            elif isinstance(item, dict):
                role, content = item.get("role"), item.get("content")
            else:
                raise TypeError("messages must contain ChatMessage objects or dicts")
            if role not in ("system", "user", "assistant"):
                raise ValueError(f"unsupported chat role: {role!r}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("chat message content must be a non-empty string")
            if len(content) > MAX_MESSAGE_CHARS:
                raise ValueError("chat message content is too long")
            prepared.append({"role": role, "content": content})
        if len(prepared) > MAX_MESSAGES:
            raise ValueError("too many chat messages")
        return prepared

    def chat(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        think: bool | None = None,
        seed: int | None = None,
        keep_alive: str | int | None = None,
        timeout_s: float | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        prepared = self._prepare_messages(messages)
        temp = self.temperature if temperature is None else float(temperature)
        num_predict = self.max_tokens if max_tokens is None else int(max_tokens)
        use_think = self.think if think is None else bool(think)
        use_seed = self.seed if seed is None else int(seed)
        keep = self.keep_alive if keep_alive is None else keep_alive
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": prepared,
            "stream": False,
            "think": use_think,
            "keep_alive": keep,
            "options": {
                "temperature": temp,
                "seed": use_seed,
                "num_predict": num_predict,
                "num_ctx": self.context_tokens,
            },
        }
        if tools:
            tool_list = [dict(tool) for tool in tools if isinstance(tool, dict)]
            if tool_list:
                payload["tools"] = tool_list
        started = time.perf_counter()
        try:
            response = self._client.post(
                "/api/chat",
                json=payload,
                timeout=httpx.Timeout(
                    float(timeout_s or self.timeout_s),
                    connect=min(5.0, float(timeout_s or self.timeout_s)),
                ),
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"local Ollama chat timed out after {timeout_s or self.timeout_s:.1f}s"
            ) from exc
        except httpx.RequestError as exc:
            raise LLMRequestError(
                f"could not reach local Ollama at {self.base_url}"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code == 404:
            raise LLMModelNotFound(
                f"Local Ollama model {self.model!r} was not found by the daemon"
            )
        if response.status_code != 200:
            raise LLMRequestError(
                f"local Ollama chat returned HTTP {response.status_code}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError("local Ollama chat returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise LLMResponseError("local Ollama chat returned a non-object response")
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise LLMResponseError("local Ollama chat response has no message content")
        text = message["content"].strip()
        thinking = message.get("thinking")
        thinking_text = thinking.strip() if isinstance(thinking, str) and thinking.strip() else None
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        if not text and not tool_calls:
            if thinking_text:
                raise LLMResponseError(
                    "local Ollama chat returned only thinking content and no final answer"
                )
            raise LLMResponseError("local Ollama chat returned an empty answer")
        prompt_tokens = _as_int(data.get("prompt_eval_count"))
        completion_tokens = _as_int(data.get("eval_count"))
        meta: dict[str, Any] = {}
        if data.get("model"):
            meta["model"] = str(data.get("model"))
        if data.get("created_at"):
            meta["created_at"] = str(data.get("created_at"))
        return LLMResponse(
            text=text,
            model=str(data.get("model") or self.model),
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            done_reason=str(data["done_reason"]) if data.get("done_reason") else None,
            load_duration_ms=_ms_from_ns(data.get("load_duration")),
            eval_duration_ms=_ms_from_ns(data.get("eval_duration")),
            total_duration_ms=_ms_from_ns(data.get("total_duration")),
            thinking=thinking_text,
            tool_calls=tool_calls,
            meta=meta,
        )

    def unload(self) -> bool:
        """Best-effort unload of the local model to release GPU/RAM."""
        try:
            response = self._client.post(
                "/api/generate",
                json={"model": self.model, "keep_alive": 0},
                timeout=httpx.Timeout(15.0, connect=5.0),
            )
            ok = response.status_code == 200
        except httpx.HTTPError:
            ok = False
        if ok:
            self._loaded = False
        return ok

    def loaded_models(self) -> list[dict[str, Any]]:
        """Return currently loaded Ollama models from /api/ps (for resource accounting)."""
        try:
            response = self._client.get("/api/ps")
        except httpx.HTTPError as exc:
            raise LLMRequestError("could not query local Ollama /api/ps") from exc
        if response.status_code != 200:
            raise LLMRequestError(
                f"local Ollama /api/ps returned HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMResponseError("local Ollama /api/ps returned invalid JSON") from exc
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return []
        return [entry for entry in models if isinstance(entry, dict)]
