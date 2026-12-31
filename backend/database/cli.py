"""Local database/storage operations CLI (Phase 10).

Run with ``uv run python -m backend.database <command>``. Every command reads config
from ``SUPERVISION_*`` env vars / ``.env`` (or ``--data-dir``) and prints JSON. All
operations are local-only; backups/restores never touch cloud services.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from backend.core.config import Settings, get_settings

from . import migrations
from .backup import BackupError, BackupManager
from .engine import Database
from .retention import RetentionConfirmationError, RetentionService
from .storage import StorageManager


def _settings(args: argparse.Namespace) -> Settings:
    data_dir = getattr(args, "data_dir", None)
    if data_dir:
        return Settings(data_dir=Path(data_dir).expanduser())
    return get_settings()


def _emit(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def cmd_init(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    layout = StorageManager(settings).ensure_layout()
    database = Database(settings)
    try:
        database.initialize()
        return {
            "ok": True,
            "layout": layout,
            "database": database.health(),
            "storage": StorageManager(settings).stats(),
        }
    finally:
        database.close()


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    database = Database(settings)
    try:
        database.initialize()
        return {
            "ok": True,
            "database": database.health(),
            "storage": StorageManager(settings).stats(),
            "backups": BackupManager(settings).list_backups(),
            "revisions": {
                "current": migrations.current_revision(database.url),
                "head": migrations.head_revision(),
                "known": migrations.revisions(),
            },
        }
    finally:
        database.close()


def cmd_backup(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    StorageManager(settings).ensure_layout()
    database = Database(settings)
    try:
        database.initialize()
        manager = BackupManager(settings)
        summary = manager.create_backup(label=args.label, keep=args.keep)
        return {"ok": True, "backup": summary}
    finally:
        database.close()


def cmd_backups(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    return {"ok": True, "backups": BackupManager(settings).list_backups()}


def cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    result = BackupManager(settings).verify_backup(args.backup)
    # Never dump the entire manifest file map in CLI output.
    manifest = result.pop("manifest", None) or {}
    result["manifest_summary"] = {
        "schema": manifest.get("schema"),
        "created_at": manifest.get("created_at"),
        "label": manifest.get("label"),
        "file_count": len(manifest.get("files") or {}),
        "visual_memory_included": bool((manifest.get("visual_memory") or {}).get("included")),
    }
    return {"ok": bool(result.get("ok")), **result}


def cmd_restore(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    manager = BackupManager(settings)
    result = manager.restore_backup(
        args.backup,
        target_data_dir=args.target,
        force=bool(args.force),
    )
    # Confirm restored DB health using the target settings.
    target_settings = Settings(_env_file=None, data_dir=Path(args.target).expanduser())
    database = Database(target_settings)
    try:
        result["restored_database"] = database.health()
    finally:
        database.close()
    return result


def cmd_prune(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    database = Database(settings)
    try:
        if args.apply:
            StorageManager(settings).ensure_layout()
            database.initialize()
        service = RetentionService(settings, database)
        return service.prune(
            apply=bool(args.apply),
            include_visual_memory=bool(args.include_visual_memory),
            confirm_visual_memory=args.confirm_visual_memory,
        )
    finally:
        database.close()


def cmd_audit(args: argparse.Namespace) -> dict[str, Any]:
    settings = _settings(args)
    database = Database(settings)
    try:
        database.initialize()
        return {
            "ok": True,
            "events": database.audit.list(limit=args.limit, event_type=args.event_type),
        }
    finally:
        database.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.database",
        description="Super Vision AI local database/storage operations (Phase 10).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override data_dir (defaults to SUPERVISION_DATA_DIR / Settings).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Create local storage layout and migrate DB to head.").set_defaults(
        func=cmd_init
    )
    sub.add_parser(
        "status", help="Show DB health, migration revision, storage and backups."
    ).set_defaults(func=cmd_status)
    backup = sub.add_parser("backup", help="Create a verified local backup.")
    backup.add_argument("--label", default=None, help="Optional 1-32 char label.")
    backup.add_argument("--keep", type=int, default=None, help="Backups to keep after rotation.")
    backup.set_defaults(func=cmd_backup)
    sub.add_parser("backups", help="List local backups.").set_defaults(func=cmd_backups)
    verify = sub.add_parser("verify", help="Verify a backup by name or path.")
    verify.add_argument("backup", help="Backup directory name or path.")
    verify.set_defaults(func=cmd_verify)
    restore = sub.add_parser("restore", help="Verify and restore a backup into an explicit target.")
    restore.add_argument("backup", help="Backup directory name or path.")
    restore.add_argument(
        "--target", required=True, help="Explicit target data_dir (never implicit)."
    )
    restore.add_argument("--force", action="store_true", help="Overwrite existing target data.")
    restore.set_defaults(func=cmd_restore)
    prune = sub.add_parser("prune", help="Preview or apply retention (dry-run by default).")
    prune.add_argument("--apply", action="store_true", help="Actually delete eligible data.")
    prune.add_argument(
        "--include-visual-memory",
        action="store_true",
        help="Also include visual memory (requires days > 0 and confirmation phrase).",
    )
    prune.add_argument(
        "--confirm-visual-memory",
        default=None,
        help="Exact phrase 'PRUNE VISUAL MEMORY' required to delete visual-memory rows.",
    )
    prune.set_defaults(func=cmd_prune)
    audit = sub.add_parser("audit", help="List recent local audit events.")
    audit.add_argument("--limit", type=int, default=100)
    audit.add_argument("--event-type", default=None)
    audit.set_defaults(func=cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = args.func(args)
    except RetentionConfirmationError as exc:
        _emit({"ok": False, "error": "confirmation_required", "message": str(exc)})
        return 2
    except (BackupError, ValueError, OSError) as exc:
        _emit({"ok": False, "error": type(exc).__name__, "message": str(exc)})
        return 1
    _emit(payload)
    return 0 if payload.get("ok", True) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["build_parser", "main"]
