"""Retention policies for local job/chat history and explicit visual-memory pruning.

Defaults are conservative: job history 7 days, chat history 30 days, visual memory
disabled (0 days, user-controlled) and backups rotated by count on creation. Visual
memory pruning is only performed when retention days > 0, ``include_visual_memory=True``
and the explicit confirmation phrase ``PRUNE VISUAL MEMORY`` is provided; the real user
store is never opened or created otherwise.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.core.config import Settings

from .engine import Database

VISUAL_MEMORY_CONFIRMATION = "PRUNE VISUAL MEMORY"


class RetentionConfirmationError(ValueError):
    """Visual-memory pruning was requested without the explicit confirmation phrase."""


class RetentionService:
    """Preview/apply retention for the central DB and (explicitly) visual memory."""

    def __init__(self, settings: Settings, database: Database | None = None) -> None:
        self.settings = settings
        self.database = database or Database(settings)

    @staticmethod
    def _cutoff(now: datetime, days: float) -> datetime | None:
        value = int(days)
        if value <= 0:
            return None
        return (now - timedelta(days=value)).astimezone(UTC)

    def _visual_items(self, cutoff: datetime | None) -> dict[str, Any]:
        store_dir = Path(self.settings.visual_memory_dir)
        db_path = store_dir / "visual_memory.sqlite3"
        days = int(self.settings.visual_memory_retention_days or 0)
        if days <= 0 or cutoff is None:
            return {
                "configured_days": days,
                "enabled": False,
                "exists": db_path.is_file(),
                "eligible": 0,
            }
        if not db_path.is_file():
            # Never create the user store just to check retention.
            return {
                "configured_days": days,
                "enabled": True,
                "exists": False,
                "eligible": 0,
            }
        try:
            connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
            try:
                row = connection.execute(
                    "SELECT COUNT(*) FROM observations WHERE timestamp < ?",
                    (cutoff.replace(tzinfo=None).isoformat(sep=" ", timespec="microseconds"),),
                ).fetchone()
                eligible = int(row[0]) if row else 0
            finally:
                connection.close()
        except sqlite3.Error:
            eligible = 0
        return {
            "configured_days": days,
            "enabled": True,
            "exists": True,
            "eligible": eligible,
        }

    def _prune_visual(self, cutoff: datetime) -> dict[str, int]:
        store_dir = Path(self.settings.visual_memory_dir)
        db_path = store_dir / "visual_memory.sqlite3"
        if not db_path.is_file():
            return {"observations": 0, "images": 0}
        # Import lazily so the CLI does not import numpy/SQLAlchemy model code unless asked.
        from backend.visual_memory.store import MemoryStore

        store = MemoryStore(store_dir)
        try:
            removed = store.delete_before(cutoff)
            images_dir = store.images_dir.resolve()
            images_deleted = 0
            for observation in removed:
                try:
                    target = Path(observation.image_path).resolve()
                    if target.parent == images_dir and target.is_file():
                        target.unlink()
                        images_deleted += 1
                except OSError:
                    continue
            return {"observations": len(removed), "images": images_deleted}
        finally:
            store.close()

    def preview(self, *, now: datetime | None = None) -> dict[str, Any]:
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        job_cutoff = self._cutoff(moment, self.settings.job_history_retention_days)
        chat_cutoff = self._cutoff(moment, self.settings.chat_history_retention_days)
        visual_cutoff = self._cutoff(moment, self.settings.visual_memory_retention_days)
        self.database.initialize()
        jobs_eligible = self._count_jobs_before(job_cutoff) if job_cutoff is not None else 0
        chat_eligible = self._count_chat_before(chat_cutoff) if chat_cutoff is not None else 0
        return {
            "now": moment.isoformat().replace("+00:00", "Z"),
            "policy": {
                "job_history_retention_days": int(self.settings.job_history_retention_days),
                "chat_history_retention_days": int(self.settings.chat_history_retention_days),
                "visual_memory_retention_days": int(self.settings.visual_memory_retention_days),
                "backup_keep": int(self.settings.backup_keep),
            },
            "jobs_eligible": jobs_eligible,
            "chat_messages_eligible": chat_eligible,
            "visual_memory": self._visual_items(visual_cutoff),
            "backup_count": len(self._backup_names()),
        }

    def _count_jobs_before(self, cutoff: datetime) -> int:
        from sqlalchemy import func, select

        from .models import JobRow

        cutoff_naive = cutoff.replace(tzinfo=None)
        with self.database.session() as session:
            stmt = (
                select(func.count())
                .select_from(JobRow)
                .where(
                    JobRow.status.in_(("succeeded", "failed", "cancelled")),
                    func.coalesce(JobRow.finished_at, JobRow.updated_at, JobRow.created_at)
                    < cutoff_naive,
                )
            )
            return int(session.scalar(stmt) or 0)

    def _count_chat_before(self, cutoff: datetime) -> int:
        from sqlalchemy import func, select

        from .models import ChatMessageRow

        cutoff_naive = cutoff.replace(tzinfo=None)
        with self.database.session() as session:
            stmt = (
                select(func.count())
                .select_from(ChatMessageRow)
                .where(ChatMessageRow.created_at < cutoff_naive)
            )
            return int(session.scalar(stmt) or 0)

    def _backup_names(self) -> list[str]:
        backups_dir = Path(self.settings.backups_dir)
        if not backups_dir.is_dir():
            return []
        return sorted(
            entry.name
            for entry in backups_dir.iterdir()
            if entry.is_dir()
            and not entry.is_symlink()
            and not entry.name.startswith(".")
            and (entry / "manifest.json").is_file()
        )

    def prune(
        self,
        *,
        apply: bool = False,
        now: datetime | None = None,
        include_visual_memory: bool = False,
        confirm_visual_memory: str | None = None,
        actor: str = "local_cli",
    ) -> dict[str, Any]:
        moment = (now or datetime.now(UTC)).astimezone(UTC)
        job_cutoff = self._cutoff(moment, self.settings.job_history_retention_days)
        chat_cutoff = self._cutoff(moment, self.settings.chat_history_retention_days)
        visual_cutoff = self._cutoff(moment, self.settings.visual_memory_retention_days)
        if (
            include_visual_memory
            and visual_cutoff is not None
            and apply
            and confirm_visual_memory != VISUAL_MEMORY_CONFIRMATION
        ):
            raise RetentionConfirmationError(
                "visual-memory pruning requires the exact confirmation phrase "
                f"{VISUAL_MEMORY_CONFIRMATION!r}"
            )
        preview = self.preview(now=moment)
        report: dict[str, Any] = {
            "applied": bool(apply),
            **preview,
            "deleted": {
                "jobs": 0,
                "chat_messages": 0,
                "chat_sessions": 0,
                "visual_memory_observations": 0,
                "visual_memory_images": 0,
            },
            "visual_memory_included": bool(
                include_visual_memory
                and visual_cutoff is not None
                and preview["visual_memory"].get("exists")
            ),
        }
        if not apply:
            return report
        deleted = report["deleted"]
        if job_cutoff is not None:
            deleted["jobs"] = self.database.jobs.prune_finished_before(job_cutoff)
        if chat_cutoff is not None:
            chat_result = self.database.chat.prune_before(chat_cutoff)
            deleted["chat_messages"] = chat_result["messages"]
            deleted["chat_sessions"] = chat_result["sessions"]
        if (
            include_visual_memory
            and visual_cutoff is not None
            and preview["visual_memory"].get("exists")
        ):
            visual_result = self._prune_visual(visual_cutoff)
            deleted["visual_memory_observations"] = visual_result["observations"]
            deleted["visual_memory_images"] = visual_result["images"]
        self.database.record_audit(
            "retention.pruned",
            actor=actor,
            detail={
                "jobs": deleted["jobs"],
                "chat_messages": deleted["chat_messages"],
                "chat_sessions": deleted["chat_sessions"],
                "visual_memory_observations": deleted["visual_memory_observations"],
                "visual_memory_images": deleted["visual_memory_images"],
            },
            now=moment,
        )
        return report


__all__ = [
    "VISUAL_MEMORY_CONFIRMATION",
    "RetentionConfirmationError",
    "RetentionService",
]
