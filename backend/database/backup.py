"""Consistent local SQLite backups, verification, rotation and restore (Phase 10).

Backups are plain local directories under ``<data_dir>/backups`` containing:

- ``supervision.db`` — online SQLite backup of the central app database (WAL-safe);
- ``visual_memory/visual_memory.sqlite3`` + ``visual_memory/images/*`` — only when the
  visual-memory store exists (the manager never creates it);
- ``manifest.json`` — schema version, counts/tables/revisions, SHA-256 + sizes for every
  backed-up file, and explicit scope/exclusions.

No secrets, ``.env`` files, models, datasets or cloud credentials are included. Restore
requires an explicit target data directory and refuses to overwrite existing data unless
``force=True``; every restore is verified before any write.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings

BACKUP_SCHEMA = "supervision.backup.v1"
MAX_EXCLUDED_ROOTS = ("models", "datasets", "experiments", "logs", ".env")
_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_REQUIRED_CENTRAL_TABLES = {
    "chat_sessions",
    "chat_messages",
    "jobs",
    "app_settings",
    "alembic_version",
}


class BackupError(RuntimeError):
    """Base class for backup/restore failures."""


class BackupVerificationError(BackupError):
    """A backup failed manifest/hash/integrity verification."""


class RestoreConflictError(BackupError):
    """Restore target already has data and force was not requested."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _utc_iso(value: datetime | None = None) -> str:
    moment = value or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _sqlite_backup(source: Path, destination: Path) -> None:
    """Use SQLite's online backup API so committed WAL pages are included consistently."""
    if not source.is_file():
        raise BackupError(f"SQLite source database not found: {source.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(destination.parent, 0o700)
    except OSError:
        pass
    if destination.exists():
        raise BackupError(f"backup destination already exists: {destination.name}")
    src = sqlite3.connect(str(source), timeout=30.0)
    try:
        src.execute("PRAGMA busy_timeout=30000")
        dst = sqlite3.connect(str(destination), timeout=30.0)
        try:
            src.backup(dst)
            dst.commit()
            # Normalize the backup copy to DELETE journal mode so the backup directory
            # contains a single self-contained .db file (no -wal/-shm sidecars).
            dst.execute("PRAGMA journal_mode=DELETE")
            dst.commit()
            integrity = dst.execute("PRAGMA integrity_check").fetchone()
            if not integrity or str(integrity[0]).lower() != "ok":
                raise BackupError("SQLite backup integrity check failed")
        finally:
            dst.close()
    finally:
        src.close()
    for suffix in ("-wal", "-shm", "-journal"):
        leftover = Path(str(destination) + suffix)
        if leftover.exists():
            leftover.unlink()
    try:
        os.chmod(destination, 0o600)
    except OSError:
        pass


def _sqlite_metadata(path: Path, *, required_tables: set[str] | None = None) -> dict[str, Any]:
    if not path.is_file():
        raise BackupError(f"SQLite database missing: {path.name}")
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error as exc:
        raise BackupError("cannot open SQLite database for verification") from exc
    try:
        integrity_row = connection.execute("PRAGMA integrity_check").fetchone()
        integrity = str(integrity_row[0]) if integrity_row else "unknown"
        tables = sorted(
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )
        revision = None
        if "alembic_version" in tables:
            row = connection.execute("SELECT version_num FROM alembic_version").fetchone()
            revision = str(row[0]) if row else None
        counts: dict[str, int] = {}
        count_queries = {
            "chat_sessions": "SELECT COUNT(*) FROM chat_sessions",
            "chat_messages": "SELECT COUNT(*) FROM chat_messages",
            "jobs": "SELECT COUNT(*) FROM jobs",
            "app_settings": "SELECT COUNT(*) FROM app_settings",
            "observations": "SELECT COUNT(*) FROM observations",
        }
        for table, query in count_queries.items():
            if table in tables:
                counts[table] = int(connection.execute(query).fetchone()[0])
        if integrity.lower() != "ok":
            raise BackupError(f"SQLite integrity check failed for {path.name}")
        if required_tables and not required_tables.issubset(set(tables)):
            missing = sorted(required_tables - set(tables))
            raise BackupError(f"SQLite backup missing tables: {missing}")
        return {
            "integrity_check": "ok",
            "tables": tables,
            "schema_revision": revision,
            "counts": counts,
        }
    except sqlite3.Error as exc:
        raise BackupError("SQLite verification failed") from exc
    finally:
        connection.close()


class BackupManager:
    """Create, verify, list, rotate and restore local backups."""

    def __init__(self, settings: Settings, *, clock: Any | None = None) -> None:
        self.settings = settings
        self.backups_dir = Path(settings.backups_dir)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _safe_relative(backup_dir: Path, relative: str) -> Path:
        if not isinstance(relative, str) or not relative or relative.startswith("/"):
            raise BackupError("invalid manifest file path")
        candidate = (backup_dir / relative).resolve()
        root = backup_dir.resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise BackupError("manifest file path escapes the backup directory") from exc
        if candidate == root:
            raise BackupError("invalid manifest file path")
        return candidate

    def _resolve_backup(self, name_or_path: str | Path) -> Path:
        raw = Path(name_or_path)
        if not raw.is_absolute():
            if len(raw.parts) != 1 or raw.name in (".", ".."):
                raise BackupError("backup must be a single directory name or absolute path")
            root = self.backups_dir.resolve()
            candidate = (self.backups_dir / raw.name).resolve()
            if candidate.parent != root:
                raise BackupError("backup name escapes the backups directory")
        else:
            candidate = raw.resolve()
        if not candidate.is_dir():
            raise BackupError("backup directory not found")
        if not (candidate / "manifest.json").is_file():
            raise BackupError("backup manifest not found")
        return candidate

    def _backup_dirs(self) -> list[Path]:
        if not self.backups_dir.is_dir():
            return []
        found: list[Path] = []
        for entry in self.backups_dir.iterdir():
            if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                continue
            if (entry / "manifest.json").is_file():
                found.append(entry)
        return sorted(found, key=lambda path: path.name, reverse=True)

    def _summary_from_manifest(self, directory: Path, manifest: dict[str, Any]) -> dict[str, Any]:
        central = manifest.get("central_database") or {}
        visual = manifest.get("visual_memory") or {}
        return {
            "name": directory.name,
            "schema": manifest.get("schema"),
            "created_at": manifest.get("created_at"),
            "label": manifest.get("label"),
            "app_version": manifest.get("app_version"),
            "total_bytes": manifest.get("total_bytes", 0),
            "file_count": len(manifest.get("files") or {}),
            "central_database": {
                "included": bool(central.get("included")),
                "schema_revision": central.get("schema_revision"),
                "size_bytes": central.get("size_bytes"),
                "sha256": central.get("sha256"),
                "tables": list(central.get("tables") or []),
            },
            "visual_memory": {
                "included": bool(visual.get("included")),
                "image_count": int(visual.get("image_count") or 0),
                "image_bytes": int(visual.get("image_bytes") or 0),
                "schema_revision": visual.get("schema_revision"),
                "tables": list(visual.get("tables") or []),
            },
        }

    @staticmethod
    def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
        temp = path.with_name(f".{path.name}.tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)

    # ------------------------------------------------------------------ create
    def create_backup(self, *, label: str | None = None, keep: int | None = None) -> dict[str, Any]:
        if label is not None and not _LABEL_RE.fullmatch(str(label)):
            raise BackupError("label must be 1-32 letters/digits/_/- characters")
        central_source = Path(self.settings.database_path)
        if not central_source.is_file():
            raise BackupError("central database is not initialized")
        keep_count = max(1, int(self.settings.backup_keep if keep is None else keep))
        with self._lock:
            self.backups_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.backups_dir, 0o700)
            except OSError:
                pass
            stamp = self._clock().astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            base_name = f"backup_{stamp}" + (f"_{label}" if label else "")
            name = base_name
            counter = 1
            while (self.backups_dir / name).exists():
                counter += 1
                name = f"{base_name}_{counter}"
            final_dir = self.backups_dir / name
            temp_dir = self.backups_dir / f".tmp-{uuid.uuid4().hex}"
            temp_dir.mkdir(mode=0o700, parents=False)
            try:
                central_dest = temp_dir / "supervision.db"
                _sqlite_backup(central_source, central_dest)
                central_meta = _sqlite_metadata(
                    central_dest, required_tables=_REQUIRED_CENTRAL_TABLES
                )

                visual_source_dir = Path(self.settings.visual_memory_dir)
                visual_db = visual_source_dir / "visual_memory.sqlite3"
                visual_meta: dict[str, Any] = {"included": False}
                copied_visual_files: list[dict[str, Any]] = []
                if visual_db.is_file():
                    visual_dest_dir = temp_dir / "visual_memory"
                    visual_dest_dir.mkdir(mode=0o700)
                    visual_db_dest = visual_dest_dir / "visual_memory.sqlite3"
                    _sqlite_backup(visual_db, visual_db_dest)
                    db_meta = _sqlite_metadata(visual_db_dest)
                    images_source = visual_source_dir / "images"
                    images_dest = visual_dest_dir / "images"
                    image_names: list[str] = []
                    image_bytes = 0
                    if images_source.is_dir():
                        for entry in sorted(images_source.iterdir(), key=lambda item: item.name):
                            if entry.is_symlink() or not entry.is_file():
                                continue
                            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,255}", entry.name):
                                continue
                            images_dest.mkdir(mode=0o700, parents=True, exist_ok=True)
                            target = images_dest / entry.name
                            shutil.copy2(entry, target)
                            os.chmod(target, 0o600)
                            size = target.stat().st_size
                            image_names.append(entry.name)
                            image_bytes += size
                            copied_visual_files.append(
                                {
                                    "relative": f"visual_memory/images/{entry.name}",
                                    "size_bytes": size,
                                }
                            )
                    visual_meta = {
                        "included": True,
                        "database": "visual_memory/visual_memory.sqlite3",
                        "schema_revision": db_meta["schema_revision"],
                        "tables": db_meta["tables"],
                        "counts": db_meta["counts"],
                        "image_count": len(image_names),
                        "image_bytes": image_bytes,
                        "images": image_names,
                    }

                files: dict[str, dict[str, Any]] = {}
                for path in sorted(temp_dir.rglob("*")):
                    if not path.is_file() or path.name == "manifest.json":
                        continue
                    if path.name.endswith(("-wal", "-shm", "-journal")):
                        continue
                    relative = path.relative_to(temp_dir).as_posix()
                    files[relative] = {
                        "sha256": sha256_file(path),
                        "size_bytes": path.stat().st_size,
                    }
                total_bytes = sum(int(item["size_bytes"]) for item in files.values())
                manifest: dict[str, Any] = {
                    "schema": BACKUP_SCHEMA,
                    "created_at": _utc_iso(self._clock()),
                    "app_version": self.settings.app_version,
                    "label": label,
                    "scope": ["central_database", "visual_memory_if_present"],
                    "excludes": list(MAX_EXCLUDED_ROOTS) + [".env", "backups", "secrets"],
                    "central_database": {
                        "included": True,
                        "path": "supervision.db",
                        **central_meta,
                        "size_bytes": files["supervision.db"]["size_bytes"],
                        "sha256": files["supervision.db"]["sha256"],
                    },
                    "visual_memory": visual_meta,
                    "files": files,
                    "total_bytes": total_bytes,
                }
                self._write_manifest(temp_dir / "manifest.json", manifest)
                os.replace(temp_dir, final_dir)
                try:
                    os.chmod(final_dir, 0o700)
                except OSError:
                    pass
                removed = self.prune_backups(keep=keep_count, _locked=True)
                summary = self._summary_from_manifest(final_dir, manifest)
                summary["rotated_out"] = removed
                return summary
            except Exception:
                shutil.rmtree(temp_dir, ignore_errors=True)
                raise

    # ------------------------------------------------------------------ list/verify
    def list_backups(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for directory in self._backup_dirs():
            try:
                manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    raise BackupError("manifest is not an object")
                summaries.append(self._summary_from_manifest(directory, manifest))
            except Exception:  # noqa: BLE001 - corrupt backup reported, not crashing listing
                summaries.append(
                    {
                        "name": directory.name,
                        "schema": None,
                        "created_at": None,
                        "label": None,
                        "error": "invalid manifest",
                    }
                )
        summaries.sort(
            key=lambda item: str(item.get("created_at") or item.get("name") or ""), reverse=True
        )
        return summaries

    def verify_backup(self, name_or_path: str | Path) -> dict[str, Any]:
        backup_dir = self._resolve_backup(name_or_path)
        errors: list[str] = []
        warnings: list[str] = []
        manifest_raw = (backup_dir / "manifest.json").read_text(encoding="utf-8")
        try:
            manifest = json.loads(manifest_raw)
        except ValueError as exc:
            raise BackupError("backup manifest is not valid JSON") from exc
        if not isinstance(manifest, dict):
            raise BackupError("backup manifest is not a JSON object")
        if manifest.get("schema") != BACKUP_SCHEMA:
            errors.append("unsupported backup schema")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            errors.append("manifest has no file checksums")
            files = {}
        checked = 0
        disk_files: set[str] = set()
        for path in backup_dir.rglob("*"):
            if path.is_file() and path.name != "manifest.json":
                disk_files.add(path.relative_to(backup_dir).as_posix())
        for relative, meta in sorted(files.items()):
            try:
                target = self._safe_relative(backup_dir, relative)
            except BackupError as exc:
                errors.append(f"invalid path in manifest: {relative!r} ({exc})")
                continue
            if not target.is_file():
                errors.append(f"missing file: {relative}")
                continue
            size = target.stat().st_size
            expected_size = int(meta.get("size_bytes", -1)) if isinstance(meta, dict) else -1
            if size != expected_size:
                errors.append(f"size mismatch: {relative}")
            expected_hash = str(meta.get("sha256", "")) if isinstance(meta, dict) else ""
            actual_hash = sha256_file(target)
            if actual_hash != expected_hash:
                errors.append(f"sha256 mismatch: {relative}")
            checked += 1
        extra = sorted(disk_files - set(files))
        if extra:
            warnings.append(f"unlisted files in backup: {extra[:5]}")
        central_meta = manifest.get("central_database") or {}
        central_info: dict[str, Any] = {"included": False}
        if central_meta.get("included"):
            try:
                path = self._safe_relative(
                    backup_dir, str(central_meta.get("path") or "supervision.db")
                )
                central_info = {
                    "included": True,
                    "path": "supervision.db",
                    **_sqlite_metadata(path, required_tables=_REQUIRED_CENTRAL_TABLES),
                }
                if central_info["schema_revision"] != central_meta.get("schema_revision"):
                    errors.append("central database schema revision differs from manifest")
                if sha256_file(path) != central_meta.get("sha256"):
                    errors.append("central database hash differs from manifest")
            except BackupError as exc:
                errors.append(f"central database verification failed: {exc}")
        else:
            errors.append("central database missing from manifest")

        visual_meta = manifest.get("visual_memory") or {}
        visual_info: dict[str, Any] = {"included": False}
        if visual_meta.get("included"):
            try:
                db_rel = str(visual_meta.get("database") or "visual_memory/visual_memory.sqlite3")
                db_path = self._safe_relative(backup_dir, db_rel)
                visual_info = {
                    "included": True,
                    "database": db_rel,
                    **_sqlite_metadata(db_path),
                }
                listed_images = visual_meta.get("images") or []
                for image_name in listed_images:
                    image_rel = f"visual_memory/images/{image_name}"
                    if image_rel not in files:
                        errors.append(
                            f"visual-memory image missing from manifest files: {image_name}"
                        )
                    elif not self._safe_relative(backup_dir, image_rel).is_file():
                        errors.append(f"visual-memory image file missing: {image_name}")
                if len(listed_images) != int(visual_meta.get("image_count") or 0):
                    errors.append("visual-memory image count mismatch")
            except BackupError as exc:
                errors.append(f"visual memory verification failed: {exc}")

        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "checked_files": checked,
            "backup": self._summary_from_manifest(backup_dir, manifest),
            "manifest": manifest,
            "central_database": central_info,
            "visual_memory": visual_info,
        }

    # ------------------------------------------------------------------ restore
    def restore_backup(
        self,
        name_or_path: str | Path,
        *,
        target_data_dir: str | Path,
        force: bool = False,
    ) -> dict[str, Any]:
        backup_dir = self._resolve_backup(name_or_path)
        target_root = Path(target_data_dir).expanduser().resolve()
        if target_root == Path("/") or target_root == Path.home().resolve():
            raise BackupError("refusing to restore into a system/home root directory")
        verification = self.verify_backup(backup_dir)
        if not verification["ok"]:
            raise BackupVerificationError(
                "backup verification failed: " + "; ".join(verification["errors"][:5])
            )
        manifest = verification["manifest"]
        central_rel = "supervision.db"
        central_source = self._safe_relative(backup_dir, central_rel)
        storage_dir = target_root / "storage"
        db_dir = storage_dir / "database"
        db_target = db_dir / "supervision.db"
        vm_meta = manifest.get("visual_memory") or {}
        vm_included = bool(vm_meta.get("included"))
        vm_target_dir = storage_dir / "visual_memory"

        central_exists = db_target.exists()
        vm_has_files = vm_target_dir.exists() and any(vm_target_dir.iterdir())
        if (central_exists or (vm_included and vm_has_files)) and not force:
            raise RestoreConflictError(
                "restore target already contains data; pass force=True to overwrite"
            )
        if force:
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(db_target) + suffix)
                if candidate.exists() and candidate.is_file():
                    candidate.unlink()
            if vm_included and vm_target_dir.exists() and vm_target_dir.is_dir():
                shutil.rmtree(vm_target_dir)

        restored_files = 0
        db_dir.mkdir(parents=True, exist_ok=True)
        for directory in (storage_dir, db_dir):
            try:
                os.chmod(directory, 0o700)
            except OSError:
                pass
        temp_db = db_dir / f".restore-{uuid.uuid4().hex}.tmp"
        try:
            shutil.copy2(central_source, temp_db)
            os.chmod(temp_db, 0o600)
            if sha256_file(temp_db) != manifest["files"][central_rel]["sha256"]:
                raise BackupError("central database hash changed during restore")
            os.replace(temp_db, db_target)
            restored_files += 1
        finally:
            if temp_db.exists():
                temp_db.unlink()

        restored_visual = False
        if vm_included:
            vm_db_rel = str(vm_meta.get("database") or "visual_memory/visual_memory.sqlite3")
            vm_db_source = self._safe_relative(backup_dir, vm_db_rel)
            vm_db_target = vm_target_dir / "visual_memory.sqlite3"
            vm_target_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(vm_target_dir, 0o700)
            except OSError:
                pass
            temp_vm = vm_target_dir / f".restore-{uuid.uuid4().hex}.tmp"
            try:
                shutil.copy2(vm_db_source, temp_vm)
                os.chmod(temp_vm, 0o600)
                if sha256_file(temp_vm) != manifest["files"][vm_db_rel]["sha256"]:
                    raise BackupError("visual memory database hash changed during restore")
                os.replace(temp_vm, vm_db_target)
                restored_files += 1
            finally:
                if temp_vm.exists():
                    temp_vm.unlink()
            images = vm_meta.get("images") or []
            if images:
                images_dir = vm_target_dir / "images"
                images_dir.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(images_dir, 0o700)
                except OSError:
                    pass
                for image_name in images:
                    if not isinstance(image_name, str) or "/" in image_name or ".." in image_name:
                        raise BackupError("invalid visual-memory image name in manifest")
                    rel = f"visual_memory/images/{image_name}"
                    source = self._safe_relative(backup_dir, rel)
                    dest = images_dir / image_name
                    shutil.copy2(source, dest)
                    os.chmod(dest, 0o600)
                    restored_files += 1
            restored_visual = True

        return {
            "ok": True,
            "target_data_dir": str(target_root),
            "central_database_restored": True,
            "visual_memory_restored": restored_visual,
            "files_restored": restored_files,
            "backup": verification["backup"],
        }

    # ------------------------------------------------------------------ rotation
    def prune_backups(self, *, keep: int | None = None, _locked: bool = False) -> list[str]:
        keep_count = max(1, int(self.settings.backup_keep if keep is None else keep))
        if not _locked:
            with self._lock:
                return self._prune_locked(keep_count)
        return self._prune_locked(keep_count)

    def _prune_locked(self, keep_count: int) -> list[str]:
        directories = self._backup_dirs()
        removed: list[str] = []
        if len(directories) <= keep_count:
            return removed
        for directory in directories[keep_count:]:
            if directory.parent.resolve() != self.backups_dir.resolve():
                continue
            if directory.is_symlink():
                continue
            shutil.rmtree(directory)
            removed.append(directory.name)
        return removed


__all__ = [
    "BACKUP_SCHEMA",
    "BackupError",
    "BackupManager",
    "BackupVerificationError",
    "RestoreConflictError",
    "sha256_file",
]
