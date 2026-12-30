"""SQLite persistence for visual memory observations and embeddings.

Images are stored as files under ``<base_dir>/images/`` and embeddings are stored as
normalised little-endian float32 blobs in SQLite. All user data stays on the local data
disk; no cloud/database server is involved.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
    delete,
    event,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .types import Observation, ensure_utc


class ObservationExistsError(ValueError):
    """An observation with the same id already exists."""


class Base(DeclarativeBase):
    pass


class ObservationRow(Base):
    __tablename__ = "observations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=False), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), index=True)
    confidence: Mapped[float] = mapped_column(Float, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    image_file: Mapped[str] = mapped_column(String(255))
    image_sha256: Mapped[str] = mapped_column(String(64), default="")
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    embedding_model: Mapped[str] = mapped_column(String(128), default="")
    embedding_dim: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    extra: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


def _naive_utc(value: datetime) -> datetime:
    return ensure_utc(value).replace(tzinfo=None)


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def normalize_embedding(vector: Any) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or infinite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Embedding vector has zero norm")
    return (arr / norm).astype(np.float32)


def encode_embedding(vector: Any) -> bytes:
    arr = normalize_embedding(vector)
    return arr.astype("<f4", copy=False).tobytes()


def decode_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)


class MemoryStore:
    """SQLite-backed observation store (thread-safe per-operation sessions)."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._harden_dir(self.base_dir)
        self.images_dir = self.base_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._harden_dir(self.images_dir)
        self.db_path = self.base_dir / "visual_memory.sqlite3"
        self._engine: Engine = create_engine(
            f"sqlite:///{self.db_path}",
            future=True,
            connect_args={"check_same_thread": False, "timeout": 30},
        )

        @event.listens_for(self._engine, "connect")
        def _set_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

    @staticmethod
    def _harden_dir(path: Path) -> None:
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass

    def close(self) -> None:
        self._engine.dispose()

    def _row_to_observation(self, row: ObservationRow) -> Observation:
        return Observation(
            id=row.id,
            timestamp=_aware_utc(row.timestamp),
            confidence=float(row.confidence),
            image_path=str((self.images_dir / row.image_file).resolve()),
            description=row.description,
            source=row.source,
            tags=tuple(row.tags or ()),
            width=int(row.width),
            height=int(row.height),
            image_sha256=row.image_sha256,
            embedding_model=row.embedding_model,
            created_at=_aware_utc(row.created_at),
            extra=dict(row.extra or {}),
        )

    def add(self, observation: Observation, embedding: Any, *, image_file: str) -> Observation:
        blob = encode_embedding(embedding)
        row = ObservationRow(
            id=observation.id,
            timestamp=_naive_utc(observation.timestamp),
            created_at=_naive_utc(observation.created_at or observation.timestamp),
            confidence=float(observation.confidence),
            description=observation.description,
            source=observation.source,
            tags=list(observation.tags),
            image_file=image_file,
            image_sha256=observation.image_sha256,
            width=int(observation.width),
            height=int(observation.height),
            embedding_model=observation.embedding_model,
            embedding_dim=int(decode_embedding(blob).size),
            embedding=blob,
            extra=dict(observation.extra or {}),
        )
        with self._session_factory() as session:
            try:
                session.add(row)
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise ObservationExistsError(
                    f"Observation id already exists: {observation.id!r}"
                ) from exc
            session.refresh(row)
            return self._row_to_observation(row)

    def get(self, observation_id: str) -> Observation | None:
        with self._session_factory() as session:
            row = session.get(ObservationRow, observation_id)
            return self._row_to_observation(row) if row is not None else None

    def list(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        limit: int | None = None,
    ) -> list[Observation]:
        stmt = select(ObservationRow)
        if start_time is not None:
            stmt = stmt.where(ObservationRow.timestamp >= _naive_utc(start_time))
        if end_time is not None:
            stmt = stmt.where(ObservationRow.timestamp <= _naive_utc(end_time))
        if min_confidence is not None:
            stmt = stmt.where(ObservationRow.confidence >= float(min_confidence))
        if source is not None:
            stmt = stmt.where(ObservationRow.source == source)
        stmt = stmt.order_by(ObservationRow.timestamp.desc(), ObservationRow.id.desc())
        if limit is not None:
            stmt = stmt.limit(int(limit))
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
            return [self._row_to_observation(row) for row in rows]

    def candidates(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
    ) -> list[tuple[Observation, np.ndarray]]:
        stmt = select(ObservationRow)
        if start_time is not None:
            stmt = stmt.where(ObservationRow.timestamp >= _naive_utc(start_time))
        if end_time is not None:
            stmt = stmt.where(ObservationRow.timestamp <= _naive_utc(end_time))
        if min_confidence is not None:
            stmt = stmt.where(ObservationRow.confidence >= float(min_confidence))
        if source is not None:
            stmt = stmt.where(ObservationRow.source == source)
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
            return [(self._row_to_observation(row), decode_embedding(row.embedding)) for row in rows]

    def delete(self, observation_id: str) -> Observation | None:
        with self._session_factory() as session:
            row = session.get(ObservationRow, observation_id)
            if row is None:
                return None
            observation = self._row_to_observation(row)
            session.delete(row)
            session.commit()
            return observation

    def delete_all(self) -> list[Observation]:
        with self._session_factory() as session:
            rows = session.scalars(select(ObservationRow)).all()
            observations = [self._row_to_observation(row) for row in rows]
            session.execute(delete(ObservationRow))
            session.commit()
            return observations

    def delete_before(self, cutoff: datetime) -> list[Observation]:
        cutoff_naive = _naive_utc(cutoff)
        with self._session_factory() as session:
            rows = session.scalars(
                select(ObservationRow).where(ObservationRow.timestamp < cutoff_naive)
            ).all()
            observations = [self._row_to_observation(row) for row in rows]
            if observations:
                session.execute(
                    delete(ObservationRow).where(ObservationRow.timestamp < cutoff_naive)
                )
                session.commit()
            return observations

    def count(self) -> int:
        from sqlalchemy import func

        with self._session_factory() as session:
            return int(session.scalar(select(func.count()).select_from(ObservationRow)) or 0)

    def embedding_models(self) -> set[str]:
        with self._session_factory() as session:
            rows = session.scalars(select(ObservationRow.embedding_model).distinct()).all()
            return {str(row) for row in rows if row}


__all__ = [
    "MemoryStore",
    "ObservationExistsError",
    "ObservationRow",
    "decode_embedding",
    "encode_embedding",
    "normalize_embedding",
]
