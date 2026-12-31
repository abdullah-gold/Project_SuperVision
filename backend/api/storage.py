"""Local storage, backup, verification and retention routes (Phase 10)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from backend.database import (
    BackupError,
    BackupManager,
    RetentionConfirmationError,
    RetentionService,
    StorageError,
    StorageManager,
)
from backend.schemas import RetentionApplyRequest

from .deps import (
    confirmation_error,
    get_database,
    get_settings,
    require_auth,
)

logger = logging.getLogger("supervision.storage")
router = APIRouter(prefix="/api/v1", tags=["storage"], dependencies=[Depends(require_auth)])

_BACKUP_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"
_LABEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$"


def _policy(settings: Any) -> dict[str, Any]:
    return {
        "job_history_retention_days": int(settings.job_history_retention_days),
        "chat_history_retention_days": int(settings.chat_history_retention_days),
        "visual_memory_retention_days": int(settings.visual_memory_retention_days),
        "backup_keep": int(settings.backup_keep),
        "storage_quota_gb": float(settings.storage_quota_gb),
        "job_persist_result_max_bytes": int(settings.job_persist_result_max_bytes),
    }


@router.get("/storage")
def storage_status(request: Request) -> dict[str, Any]:
    """Sanitized local storage accounting, database health and backup summaries."""
    settings = get_settings(request)
    database = get_database(request)
    backups = BackupManager(settings).list_backups()
    return {
        "ok": True,
        "database": database.health(),
        "storage": StorageManager(settings).stats(),
        "backups": backups,
        "backup_count": len(backups),
        "policy": _policy(settings),
    }


@router.get("/storage/backups")
def list_backups(request: Request) -> dict[str, Any]:
    """List local backups newest first (manifest summaries only)."""
    settings = get_settings(request)
    backups = BackupManager(settings).list_backups()
    return {"backups": backups, "count": len(backups)}


@router.post("/storage/backups")
def create_backup(
    request: Request,
    label: str | None = Query(default=None, pattern=_LABEL_PATTERN),
    keep: int | None = Query(default=None, ge=1, le=100),
) -> dict[str, Any]:
    """Create and verify one local backup, then rotate old backups by count."""
    settings = get_settings(request)
    database = get_database(request)
    try:
        database.initialize()
        summary = BackupManager(settings).create_backup(label=label, keep=keep)
    except (BackupError, ValueError) as exc:
        logger.warning("backup_create_failed error_type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=400,
            detail={"code": "backup_failed", "message": str(exc)[:240]},
        ) from exc
    except (OSError, StorageError) as exc:
        logger.warning("backup_create_failed error_type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail={"code": "backup_failed", "message": "Local backup could not be created."},
        ) from exc
    try:
        database.record_audit(
            "backup.created",
            actor="api",
            subject=str(summary.get("name")),
            detail={
                "file_count": int(summary.get("file_count") or 0),
                "total_bytes": int(summary.get("total_bytes") or 0),
                "visual_memory_included": bool(
                    (summary.get("visual_memory") or {}).get("included")
                ),
            },
        )
    except Exception as exc:  # noqa: BLE001 - audit failure must not hide a good backup
        logger.warning("backup_audit_failed error_type=%s", type(exc).__name__)
    return {"ok": True, "backup": summary}


@router.post("/storage/backups/{name}/verify")
def verify_backup(
    request: Request,
    name: str = Path(..., pattern=_BACKUP_NAME_PATTERN),
) -> dict[str, Any]:
    """Verify manifest hashes, SQLite integrity and required tables for a backup."""
    settings = get_settings(request)
    try:
        result = BackupManager(settings).verify_backup(name)
    except BackupError as exc:
        message = str(exc)
        status = 404 if "not found" in message.lower() else 400
        raise HTTPException(
            status_code=status,
            detail={"code": "backup_invalid", "message": message[:240]},
        ) from exc
    manifest = result.pop("manifest", None) or {}
    result["manifest_summary"] = {
        "schema": manifest.get("schema"),
        "created_at": manifest.get("created_at"),
        "label": manifest.get("label"),
        "file_count": len(manifest.get("files") or {}),
        "visual_memory_included": bool((manifest.get("visual_memory") or {}).get("included")),
    }
    return result


@router.get("/storage/retention")
def retention_preview(request: Request) -> dict[str, Any]:
    """Preview how many local records/observations are eligible for retention (dry run)."""
    settings = get_settings(request)
    database = get_database(request)
    database.initialize()
    return RetentionService(settings, database).preview()


@router.post("/storage/retention")
def retention_apply(
    request: Request,
    body: RetentionApplyRequest,
) -> dict[str, Any]:
    """Apply local retention policies after an explicit ``confirm=true``."""
    if not body.confirm:
        raise confirmation_error("Applying retention requires confirm=true.")
    settings = get_settings(request)
    database = get_database(request)
    database.initialize()
    try:
        report = RetentionService(settings, database).prune(
            apply=True,
            include_visual_memory=bool(body.include_visual_memory),
            confirm_visual_memory=body.confirm_visual_memory,
            actor="api",
        )
    except RetentionConfirmationError as exc:
        raise confirmation_error(str(exc)) from exc
    return report


__all__ = ["router"]
