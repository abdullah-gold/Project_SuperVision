"""Whitelisted structured tool router (Phase 8).

Only registered tools can run; every call is validated against a strict parameter
schema, checked against permissions + the per-call allow-list, and recorded in an
in-memory audit log. No shell, filesystem, network, or dynamic-import tools exist here.
"""

from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from .types import AuditRecord, JSONDict, ToolPermission, ToolResult, ToolSpec

TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
TOOL_PERMISSIONS = ("read", "write", "dangerous")
MAX_AUDIT_RECORDS = 1000
MAX_ARGUMENT_STRING_CHARS = 1000


class ToolError(RuntimeError):
    """Base class for tool-router failures."""

    code = "tool_error"

    def __init__(self, message: str, *, tool: str | None = None) -> None:
        self.tool = tool
        super().__init__(message)


class ToolNotFoundError(ToolError):
    code = "not_found"


class ToolDisabledError(ToolError):
    code = "disabled"


class ToolPermissionError(ToolError):
    code = "permission_denied"


class ToolValidationError(ToolError):
    code = "validation_error"


class ToolExecutionError(ToolError):
    code = "execution_error"


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return False


def validate_arguments(
    value: Any,
    schema: JSONDict,
    *,
    path: str = "arguments",
    tool: str | None = None,
) -> None:
    """Validate a JSON value against the supported strict schema subset."""
    if not isinstance(schema, dict):
        raise ToolValidationError(f"{path}: invalid schema", tool=tool)
    expected = schema.get("type")
    if expected is not None:
        allowed_types = expected if isinstance(expected, list) else [expected]
        if not any(_type_matches(value, str(item)) for item in allowed_types):
            raise ToolValidationError(
                f"{path}: expected {expected}, got {type(value).__name__}", tool=tool
            )
    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list) or value not in enum:
            raise ToolValidationError(f"{path}: value is not in the allowed enum", tool=tool)
    if isinstance(value, str):
        if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in value):
            raise ToolValidationError(f"{path}: control characters are not allowed", tool=tool)
        if len(value) > MAX_ARGUMENT_STRING_CHARS:
            raise ToolValidationError(f"{path}: string is too long", tool=tool)
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise ToolValidationError(
                f"{path}: string shorter than {schema['minLength']}", tool=tool
            )
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise ToolValidationError(f"{path}: string longer than {schema['maxLength']}", tool=tool)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ToolValidationError(f"{path}: number must be finite", tool=tool)
        if "minimum" in schema and float(value) < float(schema["minimum"]):
            raise ToolValidationError(f"{path}: number below minimum", tool=tool)
        if "maximum" in schema and float(value) > float(schema["maximum"]):
            raise ToolValidationError(f"{path}: number above maximum", tool=tool)
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise ToolValidationError(f"{path}: too few items", tool=tool)
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise ToolValidationError(f"{path}: too many items", tool=tool)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                validate_arguments(item, item_schema, path=f"{path}[{index}]", tool=tool)
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ToolValidationError(f"{path}: invalid properties schema", tool=tool)
        required = schema.get("required", [])
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    raise ToolValidationError(f"{path}: missing required argument {key!r}", tool=tool)
        additional = schema.get("additionalProperties", False)
        for key, item in value.items():
            if not isinstance(key, str):
                raise ToolValidationError(f"{path}: object keys must be strings", tool=tool)
            if key in properties:
                validate_arguments(item, properties[key], path=f"{path}.{key}", tool=tool)
            elif additional is False:
                raise ToolValidationError(f"{path}: unexpected argument {key!r}", tool=tool)
            elif isinstance(additional, dict):
                validate_arguments(item, additional, path=f"{path}.{key}", tool=tool)


def _json_safe(value: Any) -> Any:
    """Verify the tool output is JSON-serializable and return a detached copy."""
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        return copy.deepcopy(json.loads(text))
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError("tool output is not JSON-serializable") from exc


class ToolRouter:
    """Registry + strict validator + executor + audit trail for whitelisted tools."""

    def __init__(
        self,
        *,
        allowed_permissions: Iterable[ToolPermission] = ("read",),
        max_audit_records: int = MAX_AUDIT_RECORDS,
    ) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._allowed_permissions = {str(item) for item in allowed_permissions}
        bad = self._allowed_permissions - set(TOOL_PERMISSIONS)
        if bad:
            raise ValueError(f"unknown tool permission: {sorted(bad)}")
        self._audit: deque[AuditRecord] = deque(maxlen=max(1, int(max_audit_records)))
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ registry
    def register(self, spec: ToolSpec) -> None:
        if not isinstance(spec, ToolSpec):
            raise TypeError("spec must be a ToolSpec")
        if not TOOL_NAME_RE.fullmatch(spec.name):
            raise ValueError(
                "tool name must be 2-49 chars: lowercase letters, digits, underscore"
            )
        if spec.permission not in TOOL_PERMISSIONS:
            raise ValueError(f"unknown permission {spec.permission!r}")
        if not isinstance(spec.description, str):
            raise TypeError("tool description must be a string")
        if not spec.description.strip():
            raise ValueError("tool description must be a non-empty string")
        if not isinstance(spec.parameters, dict):
            raise TypeError("tool parameters must be an object JSON schema")
        if spec.parameters.get("type") != "object":
            raise ValueError("tool parameters must be an object JSON schema")
        if not callable(spec.handler):
            raise TypeError("tool handler must be callable")
        with self._lock:
            if spec.name in self._tools:
                raise ValueError(f"tool {spec.name!r} is already registered")
            self._tools[spec.name] = spec

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._tools.pop(name, None) is not None

    def set_allowed_permissions(self, permissions: Iterable[ToolPermission]) -> None:
        allowed = {str(item) for item in permissions}
        bad = allowed - set(TOOL_PERMISSIONS)
        if bad:
            raise ValueError(f"unknown tool permission: {sorted(bad)}")
        with self._lock:
            self._allowed_permissions = allowed

    def allowed_permissions(self) -> list[str]:
        with self._lock:
            return sorted(self._allowed_permissions)

    def _permitted_tools(self, allowed_names: Iterable[str] | None = None) -> list[ToolSpec]:
        names = None if allowed_names is None else set(allowed_names)
        with self._lock:
            specs = [
                spec
                for spec in self._tools.values()
                if spec.enabled
                and spec.permission in self._allowed_permissions
                and (names is None or spec.name in names)
            ]
        return sorted(specs, key=lambda item: item.name)

    def list_tools(self, *, allowed_names: Iterable[str] | None = None) -> list[str]:
        return [spec.name for spec in self._permitted_tools(allowed_names)]

    def get_spec(self, name: str) -> ToolSpec:
        with self._lock:
            spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFoundError(f"tool {name!r} is not registered", tool=name)
        if not spec.enabled:
            raise ToolDisabledError(f"tool {name!r} is disabled", tool=name)
        if spec.permission not in self._allowed_permissions:
            raise ToolPermissionError(
                f"tool {name!r} needs permission {spec.permission!r}, "
                f"router allows {sorted(self._allowed_permissions)}",
                tool=name,
            )
        return spec

    def validate_call(
        self,
        name: str,
        arguments: Any,
        *,
        allowed_names: Iterable[str] | None = None,
    ) -> ToolSpec:
        spec = self.get_spec(name)
        if allowed_names is not None and name not in set(allowed_names):
            raise ToolPermissionError(
                f"tool {name!r} is not allowed in this routing context", tool=name
            )
        if not isinstance(arguments, dict):
            raise ToolValidationError("tool arguments must be a JSON object", tool=name)
        validate_arguments(arguments, spec.parameters, tool=name)
        return spec

    # ------------------------------------------------------------------ execution
    def execute(
        self,
        name: str,
        arguments: JSONDict | None = None,
        *,
        allowed_names: Iterable[str] | None = None,
        session_id: str | None = None,
    ) -> ToolResult:
        started = time.perf_counter()
        args = {} if arguments is None else arguments
        sanitized_args: JSONDict = {}
        permission: ToolPermission = "read"
        try:
            spec = self.validate_call(name, args, allowed_names=allowed_names)
            permission = spec.permission
            sanitized_args = _json_safe(args)
            try:
                raw = spec.handler(sanitized_args)
            except ToolError:
                raise
            except Exception as exc:
                raise ToolExecutionError(
                    f"tool {name!r} failed: {type(exc).__name__}", tool=name
                ) from exc
            data = _json_safe(raw)
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._record(
                AuditRecord(
                    timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    tool=name,
                    arguments=sanitized_args,
                    ok=True,
                    latency_ms=latency_ms,
                    session_id=session_id,
                )
            )
            return ToolResult(
                tool=name,
                ok=True,
                data=data,
                latency_ms=latency_ms,
                permission=permission,
            )
        except ToolError as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._record(
                AuditRecord(
                    timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    tool=name,
                    arguments=sanitized_args,
                    ok=False,
                    latency_ms=latency_ms,
                    error=str(exc),
                    error_code=exc.code,
                    session_id=session_id,
                )
            )
            raise
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._record(
                AuditRecord(
                    timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    tool=name,
                    arguments={},
                    ok=False,
                    latency_ms=latency_ms,
                    error=f"{type(exc).__name__}",
                    error_code="internal_error",
                    session_id=session_id,
                )
            )
            raise ToolValidationError("tool arguments must be JSON-serializable", tool=name) from exc

    def _record(self, record: AuditRecord) -> None:
        with self._lock:
            self._audit.append(record)

    def audit_log(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._audit)[-max(1, int(limit)) :]
        return [record.to_dict() for record in records]

    def clear_audit(self) -> None:
        with self._lock:
            self._audit.clear()

    # ------------------------------------------------------------------ LLM schemas
    def to_ollama_tools(self, *, allowed_names: Iterable[str] | None = None) -> list[JSONDict]:
        return [spec.to_ollama_tool() for spec in self._permitted_tools(allowed_names)]
