"""WebSocket message schemas (Phase 9)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import TypeAdapter

from .chat import ChatRequest


class WsChatMessage(ChatRequest):
    """A chat message delivered over the WebSocket (`type` field is the envelope)."""


WsMessageType = Literal["chat", "ping", "status"]
_WS_TYPE_ADAPTER = TypeAdapter(WsMessageType)


def parse_ws_type(value: Any) -> WsMessageType | None:
    try:
        return _WS_TYPE_ADAPTER.validate_python(value)
    except Exception:  # noqa: BLE001 - callers convert to a structured error
        return None


__all__ = ["WsChatMessage", "WsMessageType", "parse_ws_type"]
