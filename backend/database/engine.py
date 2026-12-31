"""SQLite engine/session lifecycle and schema versioning for the local app DB."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from sqlalchemy import create_engine, event, func, inspect, select, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import Settings

from . import migrations
from .models import AppSettingRow, AuditEventRow, ChatMessageRow, ChatSessionRow, JobRow
from .repositories import (
    AuditRepository,
    ChatRepository,
    JobRepository,
    SettingRepository,
)

logger = logging.getLogger("supervision.database")


def _sqlite_path_from_url(url: str) -> Path | None:
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite":
        return None
    database = parsed.database
    if not database or database == ":memory:":
        return None
    return Path(database)


class Database:
    """Lazy SQLite database wrapper with embedded Alembic migrations.

    Constructing ``Database`` has no filesystem side effects; ``initialize()`` (called by
    the FastAPI lifespan, CLI commands or the first repository access) creates parent
    directories, runs ``alembic upgrade head`` and opens the engine with WAL/foreign-key
    pragmas. Only local SQLite files are supported by the Phase 10 application schema.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        url: str | None = None,
        auto_migrate: bool = True,
        echo: bool | None = None,
    ) -> None:
        self.settings = settings
        if url is None:
            if settings is not None:
                url = settings.database_url
            else:
                url = Settings().database_url
        self.url = str(url)
        self.auto_migrate = bool(auto_migrate)
        self.echo = (
            bool(settings.database_echo) if (settings is not None and echo is None) else bool(echo)
        )
        self._lock = threading.RLock()
        self._engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None
        self._initialized = False
        self.chat = ChatRepository(self)
        self.jobs = JobRepository(self)
        self.settings_repo = SettingRepository(self)
        self.audit = AuditRepository(self)

    # ------------------------------------------------------------------ lifecycle
    @property
    def sqlite_path(self) -> Path | None:
        return _sqlite_path_from_url(self.url)

    def _ensure_parent(self) -> None:
        path = self.sqlite_path
        if path is not None:
            parent = path.parent
            parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass

    def initialize(self) -> Database:
        """Create layout, migrate to head and open engine once (thread-safe)."""
        with self._lock:
            if self._initialized and self._engine is not None:
                return self
            self._ensure_parent()
            if self.auto_migrate:
                migrations.upgrade(self.url)
            parsed = make_url(self.url)
            connect_args: dict[str, Any] = {}
            if parsed.get_backend_name() == "sqlite":
                connect_args = {"check_same_thread": False, "timeout": 30}
            engine = create_engine(
                self.url,
                future=True,
                echo=self.echo,
                connect_args=connect_args,
            )

            @event.listens_for(engine, "connect")
            def _pragmas(dbapi_connection: Any, _record: Any) -> None:  # pragma: no cover
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA synchronous=NORMAL")
                    cursor.execute("PRAGMA foreign_keys=ON")
                    cursor.execute("PRAGMA busy_timeout=30000")
                finally:
                    cursor.close()

            self._engine = engine
            self._session_factory = sessionmaker(bind=engine, expire_on_commit=False)
            self._initialized = True
            return self

    def _factory(self) -> sessionmaker[Session]:
        if self._session_factory is None or self._engine is None:
            self.initialize()
        assert self._session_factory is not None
        return self._session_factory

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Transactional session: commit on success, rollback on exception."""
        factory = self._factory()
        session = factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def close(self) -> None:
        with self._lock:
            engine, self._engine = self._engine, None
            self._session_factory = None
            self._initialized = False
        if engine is not None:
            engine.dispose()

    def __enter__(self) -> Self:
        return self.initialize()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ inspection
    def _file_sizes(self) -> dict[str, int | None]:
        path = self.sqlite_path
        if path is None:
            return {"database_bytes": None, "wal_bytes": None, "shm_bytes": None}
        wal = Path(str(path) + "-wal")
        shm = Path(str(path) + "-shm")

        def size(candidate: Path) -> int | None:
            try:
                return candidate.stat().st_size
            except OSError:
                return None

        return {
            "database_bytes": size(path),
            "wal_bytes": size(wal),
            "shm_bytes": size(shm),
        }

    def health(self) -> dict[str, Any]:
        """Sanitized DB health/schema/count summary (no filesystem paths/secrets)."""
        self.initialize()
        try:
            with self.session() as session:
                session.execute(text("SELECT 1"))
                inspector = inspect(session.get_bind())
                tables = sorted(inspector.get_table_names())
                alembic_version = None
                if "alembic_version" in tables:
                    row = session.execute(text("SELECT version_num FROM alembic_version")).first()
                    alembic_version = str(row[0]) if row else None
                journal_mode = None
                if make_url(self.url).get_backend_name() == "sqlite":
                    journal_mode = str(session.execute(text("PRAGMA journal_mode")).scalar_one())
                counts = {
                    "chat_sessions": int(
                        session.scalar(select(func.count()).select_from(ChatSessionRow)) or 0
                    ),
                    "chat_messages": int(
                        session.scalar(select(func.count()).select_from(ChatMessageRow)) or 0
                    ),
                    "jobs": int(session.scalar(select(func.count()).select_from(JobRow)) or 0),
                    "settings": int(
                        session.scalar(select(func.count()).select_from(AppSettingRow)) or 0
                    ),
                    "audit_events": int(
                        session.scalar(select(func.count()).select_from(AuditEventRow)) or 0
                    ),
                }
            head = migrations.head_revision()
            sizes = self._file_sizes()
            return {
                "ok": True,
                "backend": "sqlite",
                "revision": alembic_version,
                "head_revision": head,
                "schema_current": alembic_version == head,
                "journal_mode": journal_mode.lower() if journal_mode else None,
                "tables": tables,
                "counts": counts,
                **sizes,
            }
        except Exception as exc:  # noqa: BLE001 - monitoring must never crash the server
            logger.warning("database_health_failed error_type=%s", type(exc).__name__)
            return {
                "ok": False,
                "backend": "sqlite",
                "error": "Database health check failed.",
                "revision": None,
                "head_revision": migrations.head_revision(),
                "schema_current": False,
                "tables": [],
                "counts": {},
            }

    def record_audit(
        self,
        event_type: str,
        *,
        actor: str | None = None,
        subject: str | None = None,
        detail: dict[str, Any] | None = None,
        now: Any | None = None,
    ) -> dict[str, Any]:
        return self.audit.record(event_type, actor=actor, subject=subject, detail=detail, now=now)


__all__ = ["Database"]
