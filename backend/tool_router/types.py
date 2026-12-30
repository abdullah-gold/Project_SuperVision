"""Types for the whitelisted structured tool router (Phase 8)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

ToolPermission = Literal["read", "write", "dangerous"]
JSONDict = dict[str, Any]
ToolHandler = Callable[[JSONDict], Any]


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool with a strict JSON-schema-like parameter contract."""

    name: str
    description: str
    parameters: JSONDict
    handler: ToolHandler
    permission: ToolPermission = "read"
    enabled: bool = True

    def to_ollama_tool(self) -> JSONDict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    data: Any
    latency_ms: float
    permission: ToolPermission

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "data": self.data,
            "latency_ms": round(self.latency_ms, 3),
            "permission": self.permission,
        }


@dataclass(frozen=True)
class AuditRecord:
    timestamp: str
    tool: str
    arguments: JSONDict
    ok: bool
    latency_ms: float
    error: str | None = None
    error_code: str | None = None
    session_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "tool": self.tool,
            "arguments": self.arguments,
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 3),
            "error": self.error,
            "error_code": self.error_code,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class ToolPolicy:
    """Per-session tool allow-list policy (default: read-only, no tools)."""

    allowed_tools: tuple[str, ...] = ()
    allowed_permissions: tuple[ToolPermission, ...] = ("read",)
    extra: dict[str, Any] = field(default_factory=dict)
