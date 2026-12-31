"""Local storage layout, safe paths, atomic writes, accounting and quota checks (Phase 10).

All application data stays under the local ``data_dir`` on the NVMe disk. ``visual_memory``
is deliberately *not* created by ``ensure_layout``: the user-controlled visual-memory
store stays absent until the user saves an observation or explicitly initializes it, and
tests/evaluation never create it in the real data directory.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from backend.core.config import Settings


class StorageError(RuntimeError):
    """Base class for local storage operation failures."""


class StorageQuotaError(StorageError):
    """Requested write would exceed the configured storage quota."""


class InvalidStoragePathError(StorageError):
    """A relative path attempted to escape the storage root."""


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _dir_stats(path: Path) -> dict[str, Any]:
    """Size/count regular files without following symlinks; absent paths report 0."""
    if not path.exists() or not path.is_dir():
        return {"exists": False, "files": 0, "directories": 0, "bytes": 0}
    files = 0
    directories = 0
    total = 0
    for root, dirs, names in os.walk(path, followlinks=False):
        root_path = Path(root)
        # Never follow directory symlinks (models/datasets may be symlinked elsewhere).
        kept_dirs = []
        for name in dirs:
            candidate = root_path / name
            if candidate.is_symlink():
                continue
            kept_dirs.append(name)
            directories += 1
        dirs[:] = kept_dirs
        for name in names:
            candidate = root_path / name
            if candidate.is_symlink():
                continue
            try:
                info = candidate.stat()
            except OSError:
                continue
            if candidate.is_file():
                files += 1
                total += int(info.st_size)
    return {"exists": True, "files": files, "directories": directories, "bytes": total}


class StorageManager:
    """Owns local storage directories, safe file writes and storage accounting."""

    SUBDIRS = ("database", "audio", "documents", "observations", "embeddings")

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = Path(settings.storage_dir)
        self.backups_dir = Path(settings.backups_dir)
        self.database_dir = Path(settings.database_dir)
        self.visual_memory_dir = Path(settings.visual_memory_dir)

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _mkdir_private(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass

    def ensure_layout(self) -> dict[str, Any]:
        """Create app-managed storage/backup directories (never visual_memory)."""
        self._mkdir_private(self.root)
        for name in self.SUBDIRS:
            self._mkdir_private(self.root / name)
        self._mkdir_private(self.backups_dir)
        return {"ok": True, "storage_dir": "storage", "backups_dir": "backups"}

    # ------------------------------------------------------------------ paths
    def safe_path(self, relative: str | os.PathLike[str], *, base: Path | None = None) -> Path:
        """Resolve a relative path under ``base`` (default storage root), rejecting escapes."""
        root = Path(base or self.root).resolve()
        raw = Path(relative)
        if raw.is_absolute():
            raise InvalidStoragePathError("storage path must be relative")
        if any(part in ("..", "") for part in raw.parts) or "\x00" in str(relative):
            raise InvalidStoragePathError("storage path contains an invalid component")
        if str(relative).strip() in ("", "."):
            raise InvalidStoragePathError("storage path must not be empty")
        candidate = (root / raw).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise InvalidStoragePathError("storage path escapes the storage root") from exc
        return candidate

    def atomic_write(
        self,
        relative: str | os.PathLike[str],
        data: bytes,
        *,
        mode: int = 0o600,
        base: Path | None = None,
    ) -> Path:
        """Atomically write bytes using a same-directory temp file + fsync + replace."""
        target = self.safe_path(relative, base=base)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(target.parent, 0o700)
        except OSError:
            pass
        descriptor, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(bytes(data))
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temp_path, mode)
            except OSError:
                pass
            os.replace(temp_path, target)
        except Exception:
            try:
                temp_path.unlink()
            except OSError:
                pass
            raise
        return target

    # ------------------------------------------------------------------ accounting
    def _quota_bytes(self) -> int | None:
        quota_gb = float(self.settings.storage_quota_gb or 0.0)
        if quota_gb <= 0:
            return None
        return int(quota_gb * 1024 * 1024 * 1024)

    def free_bytes(self) -> int | None:
        probe = self.root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            return int(shutil.disk_usage(probe).free)
        except OSError:
            return None

    def stats(self) -> dict[str, Any]:
        """Sanitized storage accounting summary (no absolute filesystem paths)."""
        storage_stats = _dir_stats(self.root)
        buckets: dict[str, dict[str, Any]] = {}
        for name in (
            "database",
            "visual_memory",
            "audio",
            "documents",
            "observations",
            "embeddings",
        ):
            buckets[name] = _dir_stats(self.root / name)
        db_path = Path(self.settings.database_path)

        def _size(path: Path) -> int | None:
            try:
                return int(path.stat().st_size)
            except OSError:
                return None

        database_files = {
            "database_bytes": _size(db_path),
            "wal_bytes": _size(Path(str(db_path) + "-wal")),
            "shm_bytes": _size(Path(str(db_path) + "-shm")),
        }
        quota = self._quota_bytes()
        used = int(storage_stats["bytes"])
        backups_stats = _dir_stats(self.backups_dir)
        return {
            "storage": storage_stats,
            "buckets": buckets,
            "database_files": database_files,
            "backups": backups_stats,
            "quota_bytes": quota,
            "quota_enabled": quota is not None,
            "quota_ok": True if quota is None else used <= quota,
            "free_bytes": self.free_bytes(),
            "visual_memory_present": bool(buckets["visual_memory"]["exists"]),
        }

    def check_capacity(self, required_bytes: int) -> dict[str, Any]:
        """Raise StorageQuotaError when a write would exceed the configured quota."""
        try:
            required = int(required_bytes)
        except (TypeError, ValueError) as exc:
            raise StorageError("required_bytes must be an integer") from exc
        if required < 0:
            raise StorageError("required_bytes must be >= 0")
        used = int(_dir_stats(self.root)["bytes"])
        quota = self._quota_bytes()
        if quota is not None and used + required > quota:
            raise StorageQuotaError("storage quota exceeded")
        free = self.free_bytes()
        return {
            "ok": True,
            "required_bytes": required,
            "used_bytes": used,
            "quota_bytes": quota,
            "free_bytes": free,
            "sufficient_for_quota": True if quota is None else used + required <= quota,
        }


__all__ = [
    "InvalidStoragePathError",
    "StorageError",
    "StorageManager",
    "StorageQuotaError",
]
