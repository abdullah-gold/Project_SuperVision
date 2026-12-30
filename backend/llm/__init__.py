"""Local LLM client (Phase 8): loopback Ollama only, cloud models blocked."""

from .ollama import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMCloudModelError,
    LLMConfigError,
    LLMError,
    LLMModelNotFound,
    LLMRemoteHostError,
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
    OllamaLLM,
    normalize_local_base_url,
    validate_model_name,
)
from .types import ChatMessage, LLMResponse, ToolCall

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "ChatMessage",
    "LLMCloudModelError",
    "LLMConfigError",
    "LLMError",
    "LLMModelNotFound",
    "LLMRemoteHostError",
    "LLMRequestError",
    "LLMResponse",
    "LLMResponseError",
    "LLMTimeoutError",
    "OllamaLLM",
    "ToolCall",
    "normalize_local_base_url",
    "validate_model_name",
]
