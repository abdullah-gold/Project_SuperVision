"""Repository layer for chat history, job history, settings and audit events (Phase 10)."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from .models import (
    AppSettingRow,
    AuditEventRow,
    ChatMessageRow,
    ChatSessionRow,
    JobRow,
)

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Database

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
SETTING_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
EVENT_TYPE_RE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "cancelled"})
TERMINAL_JOB_STATUSES = ("succeeded", "failed", "cancelled")
SECRET_KEY_PARTS = ("token", "secret", "password", "api_key", "private_key", "credential")
MAX_CHAT_CONTENT_CHARS = 100_000
MAX_SETTING_BYTES = 64_000
MAX_AUDIT_BYTES = 16_000


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _naive_utc(value: datetime | str | None, *, default: datetime | None = None) -> datetime | None:
    if value is None:
        return default.replace(tzinfo=None) if default and default.tzinfo else default
    if isinstance(value, str):
        text_value = value.strip()
        if not text_value:
            return default.replace(tzinfo=None) if default and default.tzinfo else default
        if text_value.endswith("Z"):
            text_value = text_value[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(text_value)
        except ValueError as exc:
            raise ValueError(f"invalid ISO timestamp: {value!r}") from exc
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime or ISO string")
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


def _iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    aware = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return aware.isoformat().replace("+00:00", "Z")


def _json_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("value is not finite JSON") from exc
    return encoded.encode("utf-8")


def _json_clone(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _redact_detail(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if any(part in name.lower() for part in SECRET_KEY_PARTS):
                cleaned[name] = "[REDACTED]"
            else:
                cleaned[name] = _redact_detail(item)
        return cleaned
    if isinstance(value, list):
        return [_redact_detail(item) for item in value[:100]]
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return str(value)


class ChatRepository:
    """Persist chat session/message history in the local central DB."""

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        value = str(session_id).strip()
        if not SESSION_ID_RE.fullmatch(value):
            raise ValueError("session_id must be 1-64 letters/digits/_.:- characters")
        return value

    @staticmethod
    def _session_dict(row: ChatSessionRow) -> dict[str, Any]:
        return {
            "session_id": row.id,
            "title": row.title,
            "language": row.language,
            "created_at": _iso_utc(row.created_at),
            "updated_at": _iso_utc(row.updated_at),
            "message_count": int(row.message_count),
        }

    @staticmethod
    def _message_dict(row: ChatMessageRow) -> dict[str, Any]:
        return {
            "id": int(row.id),
            "session_id": row.session_id,
            "role": row.role,
            "content": row.content,
            "created_at": _iso_utc(row.created_at),
            "route": row.route,
            "language": row.language,
            "llm_used": bool(row.llm_used),
            "tools_used": list(row.tools_used or []),
            "sources": list(row.sources or []),
            "uncertainty": row.uncertainty,
            "latency_ms": row.latency_ms,
            "meta": dict(row.meta or {}),
        }

    def _get_or_create_session(
        self,
        session: Session,
        session_id: str,
        *,
        now: datetime,
        language: str | None = None,
        title: str | None = None,
    ) -> ChatSessionRow:
        row = session.get(ChatSessionRow, session_id)
        if row is None:
            row = ChatSessionRow(
                id=session_id,
                title=(title[:200] if title else None),
                language=(language or "unknown")[:16],
                created_at=now,
                updated_at=now,
                message_count=0,
                extra={},
            )
            session.add(row)
            session.flush()
        else:
            if language:
                row.language = str(language)[:16]
            if row.title is None and title:
                row.title = title[:200]
        return row

    def record_turn(
        self,
        session_id: str,
        user_text: str,
        reply: dict[str, Any],
        *,
        created_at: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist one user message and its grounded assistant reply."""
        sid = self._validate_session_id(session_id)
        text = str(user_text or "").strip()
        if not text:
            raise ValueError("user_text must not be blank")
        if len(text) > MAX_CHAT_CONTENT_CHARS:
            raise ValueError("user_text is too long")
        if not isinstance(reply, dict):
            raise TypeError("reply must be a dict")
        reply_text = str(reply.get("text") or "").strip()
        if not reply_text:
            raise ValueError("reply text must not be blank")
        if len(reply_text) > MAX_CHAT_CONTENT_CHARS:
            reply_text = reply_text[:MAX_CHAT_CONTENT_CHARS]
        now = _naive_utc(created_at, default=_utc_now())
        assert now is not None
        language = str(reply.get("language") or "unknown")[:16]
        tools_used = [str(item) for item in (reply.get("tools_used") or [])][:64]
        sources = _json_clone(list(reply.get("sources") or [])[:64])
        uncertainty = _json_clone(reply.get("uncertainty"))
        latency_ms = reply.get("latency_ms")
        try:
            latency = float(latency_ms) if latency_ms is not None else None
        except (TypeError, ValueError):
            latency = None
        if latency is not None and not math.isfinite(latency):
            latency = None
        meta = {
            key: reply.get(key)
            for key in (
                "intent",
                "translated",
                "translation_source",
                "routing_source",
                "query_used",
            )
            if key in reply
        }
        with self.database.session() as session:
            row = self._get_or_create_session(
                session,
                sid,
                now=now,
                language=language,
                title=" ".join(text.split())[:120],
            )
            user_row = ChatMessageRow(
                session_id=sid,
                role="user",
                content=text,
                created_at=now,
                llm_used=False,
                tools_used=[],
                sources=[],
                uncertainty=None,
                latency_ms=None,
                meta={},
            )
            assistant_row = ChatMessageRow(
                session_id=sid,
                role="assistant",
                content=reply_text,
                created_at=now,
                route=(str(reply.get("route"))[:64] if reply.get("route") else None),
                language=language,
                llm_used=bool(reply.get("llm_used", False)),
                tools_used=tools_used,
                sources=sources,
                uncertainty=uncertainty,
                latency_ms=latency,
                meta=_json_clone(meta),
            )
            session.add_all([user_row, assistant_row])
            row.message_count = int(row.message_count) + 2
            row.updated_at = now
            session.flush()
            return {
                "session": self._session_dict(row),
                "user_message": self._message_dict(user_row),
                "assistant_message": self._message_dict(assistant_row),
            }

    def get_session(
        self, session_id: str, *, include_messages: bool = False, limit: int = 100
    ) -> dict[str, Any] | None:
        sid = self._validate_session_id(session_id)
        with self.database.session() as session:
            row = session.get(ChatSessionRow, sid)
            if row is None:
                return None
            payload = self._session_dict(row)
            if include_messages:
                payload["messages"] = self._messages(session, sid, limit=limit)
            return payload

    def _messages(
        self, session: Session, session_id: str, *, limit: int = 100
    ) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 500))
        rows = list(
            session.scalars(
                select(ChatMessageRow)
                .where(ChatMessageRow.session_id == session_id)
                .order_by(ChatMessageRow.id.desc())
                .limit(cap)
            ).all()
        )
        rows.reverse()
        return [self._message_dict(row) for row in rows]

    def list_messages(self, session_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        sid = self._validate_session_id(session_id)
        with self.database.session() as session:
            return self._messages(session, sid, limit=limit)

    def list_sessions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 200))
        with self.database.session() as session:
            rows = session.scalars(
                select(ChatSessionRow)
                .order_by(ChatSessionRow.updated_at.desc(), ChatSessionRow.id.desc())
                .limit(cap)
            ).all()
            return [self._session_dict(row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        sid = self._validate_session_id(session_id)
        with self.database.session() as session:
            row = session.get(ChatSessionRow, sid)
            if row is None:
                return False
            session.delete(row)
            return True

    def prune_before(self, cutoff: datetime) -> dict[str, int]:
        cutoff_naive = _naive_utc(cutoff)
        assert cutoff_naive is not None
        with self.database.session() as session:
            deleted_messages = int(
                session.execute(
                    delete(ChatMessageRow).where(ChatMessageRow.created_at < cutoff_naive)
                ).rowcount
                or 0
            )
            count_subquery = (
                select(func.count(ChatMessageRow.id))
                .where(ChatMessageRow.session_id == ChatSessionRow.id)
                .correlate(ChatSessionRow)
                .scalar_subquery()
            )
            session.execute(update(ChatSessionRow).values(message_count=count_subquery))
            deleted_sessions = int(
                session.execute(
                    delete(ChatSessionRow).where(
                        ChatSessionRow.message_count == 0,
                        ChatSessionRow.updated_at < cutoff_naive,
                    )
                ).rowcount
                or 0
            )
            return {"messages": deleted_messages, "sessions": deleted_sessions}

    def stats(self) -> dict[str, int]:
        with self.database.session() as session:
            sessions = int(session.scalar(select(func.count()).select_from(ChatSessionRow)) or 0)
            messages = int(session.scalar(select(func.count()).select_from(ChatMessageRow)) or 0)
            return {"sessions": sessions, "messages": messages}


class JobRepository:
    """Persist bounded job snapshots so job history survives restarts (Phase 10)."""

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _row_dict(row: JobRow, *, include_result: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": row.id,
            "kind": row.kind,
            "status": row.status,
            "created_at": _iso_utc(row.created_at),
            "started_at": _iso_utc(row.started_at),
            "finished_at": _iso_utc(row.finished_at),
            "queue_wait_ms": row.queue_wait_ms,
            "duration_ms": row.duration_ms,
        }
        if include_result and row.status == "succeeded" and row.result is not None:
            payload["result"] = _json_clone(row.result)
        payload["error"] = _json_clone(row.error) if row.error is not None else None
        if row.meta:
            payload["meta"] = _json_clone(row.meta)
        return payload

    def upsert(
        self,
        snapshot: dict[str, Any],
        *,
        max_result_bytes: int = 2_000_000,
        stored_at: datetime | None = None,
    ) -> dict[str, Any]:
        job_id = str(snapshot.get("job_id") or "").strip()
        if not job_id or len(job_id) > 64:
            raise ValueError("job snapshot is missing a valid job_id")
        kind = str(snapshot.get("kind") or "").strip()
        status = str(snapshot.get("status") or "").strip()
        if not kind or len(kind) > 64:
            raise ValueError("job snapshot is missing a valid kind")
        if status not in JOB_STATUSES:
            raise ValueError(f"invalid job status: {status!r}")
        now = _naive_utc(stored_at, default=_utc_now())
        assert now is not None
        created_at = _naive_utc(snapshot.get("created_at"), default=now)
        started_at = _naive_utc(snapshot.get("started_at"))
        finished_at = _naive_utc(snapshot.get("finished_at"))
        updated_at = finished_at or started_at or created_at or now

        result_value: Any | None = None
        result_bytes: int | None = None
        meta = dict(snapshot.get("meta") or {})
        if status == "succeeded" and snapshot.get("result") is not None:
            raw = _json_bytes(snapshot["result"])
            result_bytes = len(raw)
            if result_bytes <= int(max_result_bytes):
                result_value = _json_clone(snapshot["result"])
            else:
                meta["persisted_result_omitted"] = True
        error = snapshot.get("error")
        error_value = _json_clone(error) if error is not None else None
        meta_value = _json_clone(meta) if meta else {}

        with self.database.session() as session:
            row = session.get(JobRow, job_id)
            if row is None:
                row = JobRow(id=job_id, created_at=created_at or now)
                session.add(row)
            row.kind = kind
            row.status = status
            row.created_at = created_at or now
            row.started_at = started_at
            row.finished_at = finished_at
            row.queue_wait_ms = (
                float(snapshot["queue_wait_ms"])
                if snapshot.get("queue_wait_ms") is not None
                else None
            )
            row.duration_ms = (
                float(snapshot["duration_ms"]) if snapshot.get("duration_ms") is not None else None
            )
            row.result = result_value
            row.result_bytes = result_bytes
            row.error = error_value
            row.meta = meta_value
            row.updated_at = updated_at
        return {
            "job_id": job_id,
            "kind": kind,
            "status": status,
            "result_omitted": bool(result_bytes is not None and result_value is None),
        }

    def get(self, job_id: str, *, include_result: bool = True) -> dict[str, Any] | None:
        with self.database.session() as session:
            row = session.get(JobRow, str(job_id))
            if row is None:
                return None
            return self._row_dict(row, include_result=include_result)

    def list_jobs(
        self,
        *,
        limit: int = 20,
        include_result: bool = False,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 500))
        stmt = select(JobRow)
        if status is not None:
            if status not in JOB_STATUSES:
                raise ValueError(f"invalid job status: {status!r}")
            stmt = stmt.where(JobRow.status == status)
        stmt = stmt.order_by(JobRow.created_at.desc(), JobRow.id.desc()).limit(cap)
        with self.database.session() as session:
            rows = session.scalars(stmt).all()
            return [self._row_dict(row, include_result=include_result) for row in rows]

    def count(self, *, status: str | None = None) -> int:
        stmt = select(func.count()).select_from(JobRow)
        if status is not None:
            if status not in JOB_STATUSES:
                raise ValueError(f"invalid job status: {status!r}")
            stmt = stmt.where(JobRow.status == status)
        with self.database.session() as session:
            return int(session.scalar(stmt) or 0)

    def prune_finished_before(self, cutoff: datetime) -> int:
        cutoff_naive = _naive_utc(cutoff)
        assert cutoff_naive is not None
        with self.database.session() as session:
            terminal = list(TERMINAL_JOB_STATUSES)
            result = session.execute(
                delete(JobRow).where(
                    JobRow.status.in_(terminal),
                    func.coalesce(JobRow.finished_at, JobRow.updated_at, JobRow.created_at)
                    < cutoff_naive,
                )
            )
            return int(result.rowcount or 0)

    def mark_interrupted(
        self,
        *,
        now: datetime | None = None,
        code: str = "server_restarted",
        message: str = "Server restarted before the job finished.",
    ) -> int:
        """Mark queued/running rows left by a previous process as failed on startup."""
        now_naive = _naive_utc(now, default=_utc_now())
        assert now_naive is not None
        with self.database.session() as session:
            rows = list(
                session.scalars(
                    select(JobRow).where(JobRow.status.in_(("queued", "running")))
                ).all()
            )
            for row in rows:
                row.status = "failed"
                row.finished_at = now_naive
                row.updated_at = now_naive
                row.error = {"code": code, "message": message, "status_code": 503}
                if row.started_at is not None:
                    row.duration_ms = round(
                        max(0.0, (now_naive - row.started_at).total_seconds() * 1000.0), 3
                    )
            return len(rows)


class SettingRepository:
    """Small JSON key/value application settings store (never for secrets)."""

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _validate_key(key: str) -> str:
        name = str(key).strip()
        if not SETTING_KEY_RE.fullmatch(name):
            raise ValueError("setting key must be 1-128 letters/digits/_.:- characters")
        if any(part in name.lower() for part in SECRET_KEY_PARTS):
            raise ValueError("secret-like settings keys are not allowed in the database")
        return name

    def set(self, key: str, value: Any, *, now: datetime | None = None) -> dict[str, Any]:
        name = self._validate_key(key)
        raw = _json_bytes(value)
        if len(raw) > MAX_SETTING_BYTES:
            raise ValueError("setting value is too large")
        cloned = _json_clone(value)
        stamp = _naive_utc(now, default=_utc_now())
        assert stamp is not None
        with self.database.session() as session:
            row = session.get(AppSettingRow, name)
            if row is None:
                row = AppSettingRow(key=name, value=cloned, updated_at=stamp)
                session.add(row)
            else:
                row.value = cloned
                row.updated_at = stamp
        return {"key": name, "value": cloned, "updated_at": _iso_utc(stamp)}

    def get(self, key: str, default: Any = None) -> Any:
        name = self._validate_key(key)
        with self.database.session() as session:
            row = session.get(AppSettingRow, name)
            return _json_clone(row.value) if row is not None else default

    def all(self) -> dict[str, Any]:
        with self.database.session() as session:
            rows = session.scalars(select(AppSettingRow).order_by(AppSettingRow.key)).all()
            return {row.key: _json_clone(row.value) for row in rows}

    def delete(self, key: str) -> bool:
        name = self._validate_key(key)
        with self.database.session() as session:
            row = session.get(AppSettingRow, name)
            if row is None:
                return False
            session.delete(row)
            return True


class AuditRepository:
    """Append-only local audit events with secret-like keys redacted."""

    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _row_dict(row: AuditEventRow) -> dict[str, Any]:
        return {
            "id": int(row.id),
            "event_type": row.event_type,
            "actor": row.actor,
            "subject": row.subject,
            "detail": dict(row.detail or {}),
            "created_at": _iso_utc(row.created_at),
        }

    def record(
        self,
        event_type: str,
        *,
        actor: str | None = None,
        subject: str | None = None,
        detail: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        kind = str(event_type).strip()
        if not EVENT_TYPE_RE.fullmatch(kind):
            raise ValueError("event_type must be 2-64 lowercase letters/digits/_.:-")
        cleaned = _redact_detail(dict(detail or {}))
        raw = _json_bytes(cleaned)
        if len(raw) > MAX_AUDIT_BYTES:
            raise ValueError("audit detail is too large")
        stamp = _naive_utc(now, default=_utc_now())
        assert stamp is not None
        with self.database.session() as session:
            row = AuditEventRow(
                event_type=kind,
                actor=(str(actor)[:64] if actor else None),
                subject=(str(subject)[:128] if subject else None),
                detail=_json_clone(cleaned),
                created_at=stamp,
            )
            session.add(row)
            session.flush()
            return self._row_dict(row)

    def list(self, *, limit: int = 100, event_type: str | None = None) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 500))
        stmt = select(AuditEventRow)
        if event_type is not None:
            stmt = stmt.where(AuditEventRow.event_type == event_type)
        stmt = stmt.order_by(AuditEventRow.id.desc()).limit(cap)
        with self.database.session() as session:
            rows = session.scalars(stmt).all()
            return [self._row_dict(row) for row in rows]


__all__ = [
    "SESSION_ID_RE",
    "AuditRepository",
    "ChatRepository",
    "JobRepository",
    "SettingRepository",
]
