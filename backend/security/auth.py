"""Static bearer-token authentication and local-loopback policy (Phase 9).

The server has one local API token configured via ``SUPERVISION_API_TOKEN``. Comparing
SHA-256 digests with ``hmac.compare_digest`` avoids timing leaks and length leaks. The
helpers are framework-agnostic so both HTTP dependencies/middleware and the WebSocket
route use the exact same policy and never log or echo the presented token.

Policy (fail closed):
- Token configured: every protected request/WebSocket must present the token via
  ``Authorization: Bearer <token>`` or ``X-API-Token: <token>`` (or ``?token=`` for the
  WebSocket handshake); loopback clients are not exempt.
- Token empty: protected routes are available only to loopback clients for local
  development. Non-loopback/LAN clients are rejected with 403 until a token is set.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

AuthStatus = Literal["ok", "missing", "invalid", "not_configured"]
AuthReason = Literal[
    "ok",
    "token_not_configured_loopback",
    "missing_token",
    "invalid_token",
    "token_not_configured",
]
AuthMode = Literal["token", "loopback_dev", "denied"]

AUTH_MESSAGES: dict[str, str] = {
    "missing_token": "Authentication required: send a bearer token.",
    "invalid_token": "Authentication failed: invalid token.",
    "token_not_configured": (
        "API token is not configured; protected routes are unavailable to non-loopback clients."
    ),
}
GENERIC_AUTH_ERROR = "Authentication is required for this route."
_QUERY_TOKEN_RE = re.compile(r"(?i)([?&]token=)[^&\s\"'<>]+")


def redact_query_token(text: str) -> str:
    """Redact ``?token=``/``&token=`` values from log text (e.g. WS handshake URLs)."""
    return _QUERY_TOKEN_RE.sub(r"\1[REDACTED]", str(text))


class QueryTokenRedactingFilter(logging.Filter):
    """Logging filter that redacts query-string API tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - never drop a log record due to formatting
            message = str(record.msg)
        redacted = redact_query_token(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def install_log_redaction(*logger_names: str) -> None:
    """Attach the query-token redaction filter to server loggers (idempotent)."""
    targets = logger_names or ("uvicorn", "uvicorn.error", "uvicorn.access", "supervision")
    for name in targets:
        logger = logging.getLogger(name)
        if not any(isinstance(item, QueryTokenRedactingFilter) for item in logger.filters):
            logger.addFilter(QueryTokenRedactingFilter())


def _header(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target:
            return str(value) if value is not None else None
    return None


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def tokens_equal(presented: str, expected: str) -> bool:
    """Constant-time comparison of a presented token and the configured token."""
    if not presented or not expected:
        return False
    return hmac.compare_digest(_digest(presented), _digest(expected))


def extract_presented_token(headers: Mapping[str, str]) -> str | None:
    """Return the token from ``Authorization: Bearer`` or ``X-API-Token``.

    Malformed Authorization headers are rejected rather than falling through to a second
    header, so a confused client cannot accidentally bypass its own explicit credential.
    """
    authorization = _header(headers, "authorization")
    if authorization is not None:
        scheme, separator, value = authorization.strip().partition(" ")
        if not separator or scheme.lower() != "bearer":
            return None
        token = value.strip()
        return token or None
    alt = _header(headers, "x-api-token")
    if alt is None:
        return None
    token = alt.strip()
    return token or None


def auth_status(headers: Mapping[str, str], expected_token: str) -> AuthStatus:
    """Classify a request's authentication state without exposing the expected token."""
    expected = str(expected_token or "")
    if not expected:
        return "not_configured"
    presented = extract_presented_token(headers)
    if presented is None:
        return "missing"
    return "ok" if tokens_equal(presented, expected) else "invalid"


def public_auth_status(expected_token: str) -> dict[str, bool]:
    """Non-secret auth configuration summary safe for status endpoints."""
    return {"token_configured": bool(str(expected_token or ""))}


def is_loopback_host(host: str | None) -> bool:
    """Return True for loopback client addresses (127.0.0.0/8, ::1, localhost)."""
    if not host:
        return False
    value = str(host).strip().lower()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    if value == "localhost":
        return True
    # Strip an IPv6 zone identifier (e.g. fe80::1%eth0) before parsing.
    value = value.split("%", 1)[0]
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return bool(address.is_loopback)


@dataclass(frozen=True)
class AuthResult:
    """Outcome of applying the auth/loopback policy to one request."""

    allowed: bool
    reason: AuthReason
    status_code: int
    mode: AuthMode

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "status_code": self.status_code,
            "mode": self.mode,
        }

    def error_detail(self) -> dict[str, str]:
        code = self.reason if self.reason != "ok" else "ok"
        message = AUTH_MESSAGES.get(code, GENERIC_AUTH_ERROR)
        return {"code": code, "message": message}


def evaluate_auth(
    headers: Mapping[str, str],
    expected_token: str,
    client_host: str | None,
) -> AuthResult:
    """Apply the token/loopback policy to HTTP headers and a client address."""
    expected = str(expected_token or "")
    if expected:
        status = auth_status(headers, expected)
        if status == "ok":
            return AuthResult(True, "ok", 200, "token")
        if status == "missing":
            return AuthResult(False, "missing_token", 401, "denied")
        return AuthResult(False, "invalid_token", 401, "denied")
    if is_loopback_host(client_host):
        return AuthResult(True, "token_not_configured_loopback", 200, "loopback_dev")
    return AuthResult(False, "token_not_configured", 403, "denied")


def evaluate_ws_auth(
    headers: Mapping[str, str],
    query_token: str | None,
    expected_token: str,
    client_host: str | None,
) -> AuthResult:
    """Apply the policy to a WebSocket handshake.

    Header credentials take precedence; a non-empty ``token`` query parameter is only
    considered when no Authorization/X-API-Token header is present. The token is never
    included in logs or error messages.
    """
    has_header = (
        _header(headers, "authorization") is not None
        or _header(headers, "x-api-token") is not None
    )
    if query_token and not has_header:
        merged = dict(headers)
        merged["authorization"] = f"Bearer {query_token}"
        return evaluate_auth(merged, expected_token, client_host)
    return evaluate_auth(headers, expected_token, client_host)


__all__ = [
    "AUTH_MESSAGES",
    "AuthMode",
    "AuthReason",
    "AuthResult",
    "AuthStatus",
    "QueryTokenRedactingFilter",
    "auth_status",
    "evaluate_auth",
    "evaluate_ws_auth",
    "extract_presented_token",
    "install_log_redaction",
    "is_loopback_host",
    "public_auth_status",
    "redact_query_token",
    "tokens_equal",
]
