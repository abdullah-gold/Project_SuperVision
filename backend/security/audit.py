"""Throttled, secret-free security audit events (Phase 14).

Authentication failures and rate-limit rejections are recorded in the local SQLite
audit log so the owner can inspect suspicious local-LAN activity with
``python -m backend.database audit --event-type security.auth_failed``. Writes are
throttled per client/event and best-effort: auditing must never block or break a
request, and presented tokens are never included in the event detail.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("supervision.security")

SECURITY_AUDIT_LIMIT = 10
SECURITY_AUDIT_WINDOW_S = 60.0


def record_security_audit(
    app_state: Any,
    event_type: str,
    *,
    client_host: str,
    detail: dict[str, Any] | None = None,
) -> bool:
    """Record one throttled audit event; return True only when a row was written."""
    database = getattr(app_state, "database", None)
    throttle = getattr(app_state, "security_audit_limiter", None)
    if database is None or throttle is None:
        return False
    host = str(client_host or "unknown")[:64]
    try:
        allowed, _retry = throttle.check(f"{event_type}:{host}")
        if not allowed:
            return False
        database.record_audit(
            event_type,
            actor="security",
            subject=host,
            detail=dict(detail or {}),
        )
        return True
    except Exception as exc:  # noqa: BLE001 - auditing must never break requests
        logger.warning("security_audit_failed error_type=%s", type(exc).__name__)
        return False


__all__ = [
    "SECURITY_AUDIT_LIMIT",
    "SECURITY_AUDIT_WINDOW_S",
    "record_security_audit",
]
