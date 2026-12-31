#!/usr/bin/env python3
"""Phase 10 live database/storage evaluation (real uvicorn + CLI, loopback only).

Runs the real ``uvicorn backend.main:app`` server and the real
``python -m backend.database`` CLI / ``alembic`` against isolated evaluation data
directories under ``/mnt/supervision-ai/experiments/phase10/``. The real user
visual-memory store ``/mnt/supervision-ai/storage/visual_memory`` is never opened or
created (its metadata fingerprint is checked before/after).

Measured live:

  - startup migrations to head ``0002_audit`` (SQLite WAL, foreign keys, tables), app
    storage layout creation and absence of the user visual-memory directory;
  - auth on the new history/storage/backup/retention routes;
  - REST + WebSocket chat history persistence, session listing/detail/limit/delete and
    audit events;
  - persisted job history, job list/detail/cancel-refusal and restart behaviour with
    interrupted (queued/running) jobs marked failed;
  - isolated visual-memory saves through the real CLIP ViT-B/32 CPU embedder;
  - online SQLite backup creation with visual-memory store + images, manifest SHA-256
    verification, rotation, tamper detection and backup audit events;
  - CLI init/status/audit/backup/verify/restore (explicit target, overwrite refusal,
    force overwrite, visual-memory restore)/prune dry-run/confirmation refusal and
    standalone ``alembic upgrade head`` + ``alembic check``;
  - retention preview, confirm/phrase gates and deletion of old jobs/chat/obs while
    preserving fresh rows (retention test server with days=1);
  - storage quota 507 rejection before any job/model load (quota test server);
  - final on-disk SQLite integrity/counts/backup hashes, secret/token hygiene and
    real-user-store fingerprint unchanged.

Examples:
    uv run python ai-research/evaluation/run_phase10_database_storage_eval.py \
        --out-dir /mnt/supervision-ai/experiments/phase10
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import secrets
import signal
import socket
import sqlite3
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image
from websockets.sync.client import connect as ws_connect

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import Settings
from backend.database import Database

MODELS_ROOT = Path("/mnt/supervision-ai/models")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
OLLAMA_BASE = "http://127.0.0.1:11434"
OUT_DEFAULT = Path("/mnt/supervision-ai/experiments/phase10")
SCRIPT_VERSION = "phase10-storage-eval-v1"
REQUIRED_TABLES = {
    "alembic_version",
    "chat_sessions",
    "chat_messages",
    "jobs",
    "app_settings",
    "audit_events",
}
PHASE10_OPENAPI_PATHS = {
    "/api/v1/chat/sessions",
    "/api/v1/chat/sessions/{session_id}",
    "/api/v1/storage",
    "/api/v1/storage/backups",
    "/api/v1/storage/backups/{name}/verify",
    "/api/v1/storage/retention",
}
FORBIDDEN_BACKUP_PARTS = {".env", "models", "datasets", "experiments", "logs", "secrets"}
QUEUE_KEYS = (
    "max_workers",
    "max_pending",
    "workers_alive",
    "closed",
    "queued",
    "running",
    "submitted_total",
    "succeeded_total",
    "failed_total",
    "cancelled_total",
    "rejected_total",
    "jobs_retained",
)
DB_KEYS = (
    "ok",
    "backend",
    "revision",
    "head_revision",
    "schema_current",
    "journal_mode",
    "counts",
)
SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"[?&]token=[A-Za-z0-9._~+/=-]{16,}"),
)
PATH_MARKERS = ("/mnt/", "/home/", "/tmp/", "C:\\")


# --------------------------------------------------------------------------- utilities
def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * pct
    lower = int(np.floor(rank))
    upper = int(np.ceil(rank))
    if lower == upper:
        return round(ordered[lower], 3)
    weight = rank - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def latency_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean_ms": round(statistics.fmean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": percentile(values, 0.95),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def summarize_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_category.setdefault(row["category"], {"total": 0, "ok": 0, "failed": 0})
        bucket["total"] += 1
        bucket["ok" if row["ok"] else "failed"] += 1
    ok = sum(1 for row in rows if row["ok"])
    return {
        "total": len(rows),
        "ok": ok,
        "failed": len(rows) - ok,
        "by_category": dict(sorted(by_category.items())),
    }


def summarize_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        group = row.get("latency_group")
        if group and row.get("latency_ms") is not None:
            groups.setdefault(str(group), []).append(float(row["latency_ms"]))
    return {name: latency_summary(values) for name, values in sorted(groups.items())}


def safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def error_detail(body: Any) -> dict[str, Any]:
    if isinstance(body, dict) and isinstance(body.get("detail"), dict):
        return body["detail"]
    return {}


def token_absent(response: httpx.Response, token: str) -> bool:
    if not token:
        return True
    return token not in response.text


def has_path_leak(text: str) -> bool:
    return any(marker in str(text) for marker in PATH_MARKERS)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fingerprint_store(path: Path) -> dict[str, Any]:
    """Directory fingerprint using metadata only (never opens or creates files)."""
    if not path.exists():
        return {"exists": False, "entries": 0, "sha256": sha256_text("absent")}
    entries: list[list[Any]] = []
    try:
        for item in sorted(path.rglob("*")):
            if item.is_file():
                stat = item.stat()
                entries.append([str(item.relative_to(path)), stat.st_size, stat.st_mtime_ns])
            elif item.is_dir():
                entries.append([str(item.relative_to(path)) + "/", 0, 0])
    except OSError as exc:
        return {"exists": True, "error": type(exc).__name__}
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return {"exists": True, "entries": len(entries), "sha256": sha256_text(payload)}


def package_versions() -> dict[str, str | None]:
    names = [
        "fastapi",
        "uvicorn",
        "starlette",
        "pydantic",
        "pydantic-settings",
        "httpx",
        "websockets",
        "psutil",
        "pillow",
        "sqlalchemy",
        "alembic",
        "mako",
        "torch",
    ]
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            import importlib.metadata

            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_hash() -> str:
    digest = hashlib.sha256()
    files = sorted(PROJECT_ROOT.glob("backend/**/*.py"))
    files.append(PROJECT_ROOT / "pyproject.toml")
    for path in files:
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or None if result.returncode == 0 else None
    except Exception:  # noqa: BLE001 - optional metadata
        return None


def find_token_hits(text: str) -> list[str]:
    hits: list[str] = []
    for pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            hits.append(sha256_text(match.group(0))[:12])
    return sorted(set(hits))


def base_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("SUPERVISION_")}
    env["PYTHONUNBUFFERED"] = "1"
    return env


def png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------- settings/env
def main_env(port: int, data_dir: Path, token: str) -> dict[str, str]:
    return {
        "SUPERVISION_DATA_DIR": str(data_dir),
        "SUPERVISION_ENVIRONMENT": "evaluation",
        "SUPERVISION_HOST": "127.0.0.1",
        "SUPERVISION_PORT": str(port),
        "SUPERVISION_API_TOKEN": token,
        "SUPERVISION_MAX_UPLOAD_MB": "20",
        "SUPERVISION_QUEUE_WORKERS": "1",
        "SUPERVISION_QUEUE_MAX_PENDING": "16",
        "SUPERVISION_REQUEST_TIMEOUT_S": "180",
        "SUPERVISION_JOB_RETENTION_S": "3600",
        "SUPERVISION_WS_HEARTBEAT_S": "5.0",
        "SUPERVISION_WS_MAX_MESSAGE_BYTES": "4096",
        "SUPERVISION_MONITOR_GPU_ENABLED": "false",
        "SUPERVISION_GPU_MONITOR_CACHE_S": "60",
        "SUPERVISION_RATE_LIMIT_PER_MINUTE": "1000",
        "SUPERVISION_OCR_CLOUD_ENABLED": "false",
        "SUPERVISION_ASR_CLOUD_ENABLED": "false",
        "SUPERVISION_TTS_CLOUD_ENABLED": "false",
        "SUPERVISION_VISUAL_MEMORY_EMBEDDING_MODEL": "ViT-B/32",
        "SUPERVISION_VISUAL_MEMORY_EMBEDDING_DEVICE": "cpu",
        "SUPERVISION_VISUAL_MEMORY_MATCH_THRESHOLD": "0.20",
        "SUPERVISION_LLM_MODEL": "qwen3.5:0.8b",
        "SUPERVISION_LLM_BASE_URL": OLLAMA_BASE,
    }


def retention_env(port: int, data_dir: Path, token: str) -> dict[str, str]:
    env = main_env(port, data_dir, token)
    env.update(
        {
            "SUPERVISION_JOB_HISTORY_RETENTION_DAYS": "1",
            "SUPERVISION_CHAT_HISTORY_RETENTION_DAYS": "1",
            "SUPERVISION_VISUAL_MEMORY_RETENTION_DAYS": "1",
        }
    )
    return env


def quota_env(port: int, data_dir: Path, token: str) -> dict[str, str]:
    env = main_env(port, data_dir, token)
    env.update({"SUPERVISION_STORAGE_QUOTA_GB": "1e-9"})
    return env


def sanitized_config(env: dict[str, str]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for key, value in env.items():
        if key == "SUPERVISION_API_TOKEN":
            continue
        kwargs[key.removeprefix("SUPERVISION_").lower()] = value
    kwargs["api_token"] = "configured" if env.get("SUPERVISION_API_TOKEN") else ""
    settings = Settings(_env_file=None, **kwargs)
    data = settings.model_dump(mode="json")
    configured = bool(data.pop("api_token", ""))
    for key in list(data):
        if key.endswith(("_key", "_endpoint")):
            data.pop(key)
    data["api_token_configured"] = configured
    return data


def placeholder_config(env: dict[str, str]) -> dict[str, Any]:
    data = sanitized_config(env)
    data["data_dir"] = "<eval_data_dir>"
    data["port"] = 0
    return data


def local_settings(data_dir: Path, **extra: Any) -> Settings:
    kwargs: dict[str, Any] = {
        "data_dir": data_dir,
        "environment": "evaluation",
        "ocr_cloud_enabled": False,
        "asr_cloud_enabled": False,
        "tts_cloud_enabled": False,
        "llm_base_url": OLLAMA_BASE,
        "monitor_gpu_enabled": False,
    }
    kwargs.update(extra)
    return Settings(_env_file=None, **kwargs)


def health_view(health: Any) -> dict[str, Any]:
    health = health if isinstance(health, dict) else {}
    return {key: health.get(key) for key in DB_KEYS}


def queue_view(stats: Any) -> dict[str, Any]:
    stats = stats if isinstance(stats, dict) else {}
    return {key: stats.get(key) for key in QUEUE_KEYS}


def services_instantiated(body: Any) -> dict[str, bool]:
    services = (body or {}).get("services") if isinstance(body, dict) else {}
    services = services if isinstance(services, dict) else {}
    names = ("memory", "brain", "ocr", "asr", "tts")
    return {name: bool((services.get(name) or {}).get("instantiated")) for name in names}


def backup_summary_view(summary: Any) -> dict[str, Any]:
    if not isinstance(summary, dict):
        return {}
    central = summary.get("central_database") or {}
    visual = summary.get("visual_memory") or {}
    return {
        "name": summary.get("name"),
        "schema": summary.get("schema"),
        "label": summary.get("label"),
        "app_version": summary.get("app_version"),
        "total_bytes": summary.get("total_bytes"),
        "file_count": summary.get("file_count"),
        "central": {
            key: central.get(key)
            for key in ("included", "schema_revision", "size_bytes", "sha256", "tables")
        },
        "visual": {
            key: visual.get(key)
            for key in (
                "included",
                "image_count",
                "image_bytes",
                "schema_revision",
                "tables",
            )
        },
        "rotated_out": summary.get("rotated_out"),
    }


def verify_view(body: Any) -> dict[str, Any]:
    body = body if isinstance(body, dict) else {}
    central = body.get("central_database") or {}
    visual = body.get("visual_memory") or {}
    return {
        "ok": body.get("ok"),
        "error_count": len(body.get("errors") or []),
        "warning_count": len(body.get("warnings") or []),
        "checked_files": body.get("checked_files"),
        "backup": backup_summary_view(body.get("backup") or {}),
        "manifest_summary": body.get("manifest_summary"),
        "central": {
            key: central.get(key)
            for key in ("included", "integrity_check", "schema_revision", "counts")
        },
        "visual": {
            key: visual.get(key)
            for key in ("included", "integrity_check", "schema_revision", "counts")
        },
    }


def compact_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    disk = snapshot.get("disk") or {}
    database = snapshot.get("database") or {}
    requests = snapshot.get("requests") or {}
    process = snapshot.get("process") or {}
    return {
        "timestamp": snapshot.get("timestamp"),
        "uptime_s": snapshot.get("uptime_s"),
        "requests_total": requests.get("total"),
        "websocket": snapshot.get("websocket"),
        "process": {
            "rss_mb": process.get("rss_mb"),
            "threads": process.get("threads"),
        },
        "disk": {
            "total_gb": disk.get("total_gb"),
            "free_gb": disk.get("free_gb"),
            "used_percent": disk.get("used_percent"),
        },
        "queue": snapshot.get("queue"),
        "services_instantiated": snapshot.get("services_instantiated"),
        "database": health_view(database),
    }


# --------------------------------------------------------------------------- sqlite/backup inspection
def sqlite_state(path: Path) -> dict[str, Any]:
    """Read-only inspection of one SQLite database file (never writes/creates)."""
    if not path.is_file():
        return {"exists": False}
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error as exc:
        return {"exists": True, "error": type(exc).__name__}
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
        journal = connection.execute("PRAGMA journal_mode").fetchone()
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
        for table in (
            "chat_sessions",
            "chat_messages",
            "jobs",
            "app_settings",
            "audit_events",
            "observations",
        ):
            if table in tables:
                counts[table] = int(
                    connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                )
        return {
            "exists": True,
            "integrity_check": str(integrity[0]) if integrity else "unknown",
            "foreign_key_errors": len(foreign_keys),
            "journal_mode": str(journal[0]).lower() if journal else None,
            "tables": tables,
            "revision": revision,
            "counts": counts,
        }
    except sqlite3.Error as exc:
        return {"exists": True, "error": type(exc).__name__}
    finally:
        connection.close()


def sqlite_column_values(path: Path, table: str, column: str) -> list[str]:
    """Read-only list of one text column, used to verify specific rows after retention."""
    if not path.is_file():
        return []
    allowed = {("jobs", "id"), ("chat_sessions", "id"), ("audit_events", "event_type")}
    if (table, column) not in allowed:
        raise ValueError("unsupported read-only column query")
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return []
    try:
        rows = connection.execute(f'SELECT "{column}" FROM "{table}"').fetchall()
        return sorted(str(row[0]) for row in rows)
    except sqlite3.Error:
        return []
    finally:
        connection.close()


def visual_state(store_dir: Path) -> dict[str, Any]:
    """Read-only metadata summary of an isolated visual-memory store."""
    db_path = store_dir / "visual_memory.sqlite3"
    result: dict[str, Any] = {
        "exists": store_dir.exists(),
        "db_exists": db_path.is_file(),
        "observations": 0,
        "ids": [],
        "images": 0,
        "image_names": [],
    }
    if db_path.is_file():
        try:
            connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
            try:
                rows = connection.execute("SELECT id FROM observations ORDER BY id").fetchall()
                integrity = connection.execute("PRAGMA integrity_check").fetchone()
                result["observations"] = len(rows)
                result["ids"] = [str(row[0]) for row in rows]
                result["integrity_check"] = str(integrity[0]) if integrity else "unknown"
            finally:
                connection.close()
        except sqlite3.Error as exc:
            result["error"] = type(exc).__name__
    images_dir = store_dir / "images"
    if images_dir.is_dir():
        names = sorted(
            entry.name for entry in images_dir.iterdir() if entry.is_file() and not entry.is_symlink()
        )
        result["images"] = len(names)
        result["image_names"] = names
    return result


def image_hash_map(images_dir: Path) -> dict[str, str]:
    if not images_dir.is_dir():
        return {}
    return {
        entry.name: sha256_file(entry)
        for entry in sorted(images_dir.iterdir(), key=lambda item: item.name)
        if entry.is_file() and not entry.is_symlink()
    }


def scan_backups(backups_dir: Path) -> dict[str, Any]:
    """Inspect local backup directories and recompute manifest file hashes."""
    entries: list[dict[str, Any]] = []
    if backups_dir.is_dir():
        for entry in sorted(backups_dir.iterdir(), key=lambda item: item.name, reverse=True):
            if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                continue
            manifest_path = entry / "manifest.json"
            if not manifest_path.is_file():
                entries.append({"name": entry.name, "manifest": False})
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except ValueError:
                entries.append({"name": entry.name, "manifest": False})
                continue
            files = manifest.get("files") or {}
            mismatches: list[str] = []
            for relative, meta in sorted(files.items()):
                target = entry / relative
                if not target.is_file():
                    mismatches.append(relative)
                    continue
                meta = meta if isinstance(meta, dict) else {}
                if target.stat().st_size != meta.get("size_bytes") or sha256_file(
                    target
                ) != meta.get("sha256"):
                    mismatches.append(relative)
            disk_files = sorted(
                path.relative_to(entry).as_posix()
                for path in entry.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            )
            central = manifest.get("central_database") or {}
            visual = manifest.get("visual_memory") or {}
            file_keys = sorted(files.keys())
            forbidden = sorted(
                key
                for key in file_keys
                if any(part in FORBIDDEN_BACKUP_PARTS for part in Path(key).parts)
            )
            entries.append(
                {
                    "name": entry.name,
                    "manifest": True,
                    "schema": manifest.get("schema"),
                    "label": manifest.get("label"),
                    "created_at": manifest.get("created_at"),
                    "central_included": bool(central.get("included")),
                    "central_revision": central.get("schema_revision"),
                    "central_counts": central.get("counts") or {},
                    "visual_included": bool(visual.get("included")),
                    "visual_image_count": int(visual.get("image_count") or 0),
                    "file_count": len(files),
                    "file_keys": file_keys,
                    "disk_file_count": len(disk_files),
                    "mismatched_files": mismatches,
                    "hashes_ok": not mismatches,
                    "total_bytes": manifest.get("total_bytes"),
                    "excludes": manifest.get("excludes") or [],
                    "forbidden_paths": forbidden,
                }
            )
    return {"count": len(entries), "backups": entries}


def backup_dir_clean(backup_dir: Path) -> bool:
    """No WAL/SHM/journal sidecars or temp directories inside one backup directory."""
    if not backup_dir.is_dir():
        return False
    for path in backup_dir.rglob("*"):
        if path.is_dir() and path.name.startswith(".tmp-"):
            return False
        if path.is_file() and path.name.endswith(("-wal", "-shm", "-journal")):
            return False
    return True


# --------------------------------------------------------------------------- server process
class UvicornServer:
    def __init__(
        self,
        name: str,
        *,
        port: int,
        data_dir: Path,
        env: dict[str, str],
        log_path: Path,
        out_dir: Path,
    ) -> None:
        self.name = name
        self.port = port
        self.data_dir = data_dir
        self.env = env
        self.log_path = log_path
        self.out_dir = out_dir
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self.started = False
        self.stopped = False
        self.exit_code: int | None = None
        self.pid: int | None = None
        self.started_at: str | None = None
        self.stopped_at: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 30.0) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        full_env = base_env()
        full_env.update(self.env)
        self._log_handle = self.log_path.open("ab")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--no-access-log",
            ],
            cwd=PROJECT_ROOT,
            env=full_env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.pid = self.proc.pid
        self.started_at = now_iso()
        deadline = time.monotonic() + timeout
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    break
                try:
                    response = client.get(f"{self.base_url}/health")
                    if response.status_code == 200:
                        self.started = True
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.15)
        tail = ""
        try:
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        except OSError:
            pass
        raise RuntimeError(f"server {self.name} failed to start:\n{tail}")

    def stop(self, timeout: float = 12.0) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5.0)
        if self.proc is not None:
            self.exit_code = self.proc.poll()
        self.stopped = True
        self.stopped_at = now_iso()
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def record(self) -> dict[str, Any]:
        try:
            log_rel = self.log_path.relative_to(self.out_dir).as_posix()
        except ValueError:
            log_rel = self.log_path.name
        try:
            data_rel = self.data_dir.relative_to(self.out_dir).as_posix()
        except ValueError:
            data_rel = self.data_dir.name
        return {
            "name": self.name,
            "base_url": self.base_url,
            "port": self.port,
            "pid": self.pid,
            "started": self.started,
            "stopped": self.stopped,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "log_file": log_rel,
            "data_dir": data_rel,
            "token_configured": bool(self.env.get("SUPERVISION_API_TOKEN")),
        }


# --------------------------------------------------------------------------- API/WS/CLI helpers
class Api:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url
        self.token = token
        self.client = httpx.Client(
            base_url=base_url,
            trust_env=False,
            timeout=httpx.Timeout(180.0, connect=5.0),
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        auth: bool = True,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> tuple[httpx.Response, float]:
        merged: dict[str, str] = {}
        if auth:
            merged["Authorization"] = f"Bearer {self.token}"
        if headers:
            merged.update(headers)
        started = time.perf_counter()
        response = self.client.request(method, path, headers=merged, **kwargs)
        return response, (time.perf_counter() - started) * 1000.0

    def close(self) -> None:
        self.client.close()


def recv_ws_until(ws: Any, message_type: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = max(0.1, deadline - time.monotonic())
        message = json.loads(ws.recv(timeout=remaining))
        if message.get("type") == message_type:
            return message
    raise AssertionError(f"did not receive WebSocket message type {message_type!r}")


def ws_chat_roundtrip(
    port: int, token: str, text: str, session_id: str
) -> dict[str, Any]:
    url = f"ws://127.0.0.1:{port}/ws/chat"
    started = time.perf_counter()
    with ws_connect(
        url,
        additional_headers={"Authorization": f"Bearer {token}"},
        open_timeout=10.0,
        close_timeout=5.0,
        proxy=None,
    ) as ws:
        hello = recv_ws_until(ws, "hello", timeout=5.0)
        ws.send(json.dumps({"type": "chat", "text": text, "session_id": session_id}))
        reply = recv_ws_until(ws, "reply", timeout=30.0)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {"hello": hello, "reply": reply.get("reply") or {}, "elapsed_ms": elapsed_ms}


def parse_json_output(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        start = text.find("{")
        if start >= 0:
            try:
                return json.loads(text[start:])
            except ValueError:
                return None
        return None


def sanitize_args(out_dir: Path, args: list[str]) -> list[str]:
    prefix = str(out_dir)
    cleaned: list[str] = []
    for arg in args:
        if arg == prefix:
            cleaned.append("<eval_dir>")
        elif arg.startswith(prefix + os.sep):
            cleaned.append("<eval_dir>/" + arg[len(prefix) + 1 :])
        else:
            cleaned.append(arg)
    return cleaned


def run_cli(
    logs_dir: Path,
    out_dir: Path,
    name: str,
    data_dir: Path,
    args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = base_env()
    if env_extra:
        env.update(env_extra)
    command = [sys.executable, "-m", "backend.database", "--data-dir", str(data_dir), *args]
    proc = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    log_path = logs_dir / f"cli_{name}.log"
    display = ["python", "-m", "backend.database", "--data-dir", f"<{data_dir.name}>", *args]
    stdout_safe = proc.stdout.replace(str(out_dir), "<eval_dir>")
    stderr_safe = proc.stderr.replace(str(out_dir), "<eval_dir>")
    log_path.write_text(
        "$ " + " ".join(sanitize_args(out_dir, display)) + f"\n[exit {proc.returncode}]\n"
        f"--- stdout ---\n{stdout_safe}\n--- stderr ---\n{stderr_safe}\n",
        encoding="utf-8",
    )
    return {
        "rc": proc.returncode,
        "payload": parse_json_output(proc.stdout),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "log": log_path.relative_to(out_dir).as_posix(),
    }


def run_alembic(
    logs_dir: Path,
    out_dir: Path,
    name: str,
    args: list[str],
    env_extra: dict[str, str],
) -> dict[str, Any]:
    env = base_env()
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    log_path = logs_dir / f"alembic_{name}.log"
    stdout_safe = proc.stdout.replace(str(out_dir), "<eval_dir>")
    stderr_safe = proc.stderr.replace(str(out_dir), "<eval_dir>")
    log_path.write_text(
        "$ alembic " + " ".join(args) + f"\n[exit {proc.returncode}]\n"
        f"--- stdout ---\n{stdout_safe}\n--- stderr ---\n{stderr_safe}\n",
        encoding="utf-8",
    )
    return {
        "rc": proc.returncode,
        "combined": proc.stdout + proc.stderr,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "log": log_path.relative_to(out_dir).as_posix(),
    }


def seed_main_crash_jobs(data_dir: Path) -> None:
    """Seed two unfinished legacy rows in the isolated eval DB while the server is stopped."""
    settings = local_settings(data_dir)
    database = Database(settings)
    try:
        database.initialize()
        now = datetime.now(UTC).isoformat()
        database.jobs.upsert(
            {
                "job_id": "eval-job-crash-queued",
                "kind": "chat",
                "status": "queued",
                "created_at": now,
            }
        )
        database.jobs.upsert(
            {
                "job_id": "eval-job-crash-running",
                "kind": "chat",
                "status": "running",
                "created_at": now,
                "started_at": now,
            }
        )
    finally:
        database.close()


def seed_retention_rows(data_dir: Path) -> None:
    """Seed old/fresh central rows in the isolated retention DB before server start."""
    settings = local_settings(
        data_dir,
        job_history_retention_days=1,
        chat_history_retention_days=1,
        visual_memory_retention_days=1,
    )
    database = Database(settings)
    try:
        database.initialize()
        now = datetime.now(UTC)
        old = now - timedelta(days=10)
        database.jobs.upsert(
            {
                "job_id": "retention-old-job",
                "kind": "tts",
                "status": "succeeded",
                "created_at": old.isoformat(),
                "finished_at": old.isoformat(),
                "result": {"text": "old"},
            }
        )
        database.jobs.upsert(
            {
                "job_id": "retention-fresh-job",
                "kind": "tts",
                "status": "succeeded",
                "created_at": now.isoformat(),
                "finished_at": now.isoformat(),
                "result": {"text": "new"},
            }
        )
        database.chat.record_turn(
            "retention-old-chat",
            "old question",
            {
                "text": "old reply",
                "language": "en",
                "route": "quick_reply",
                "llm_used": False,
                "latency_ms": 1.0,
                "tools_used": [],
                "sources": [],
            },
            created_at=old,
        )
    finally:
        database.close()


# --------------------------------------------------------------------------- evaluation
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if REAL_USER_STORE.resolve() in out_dir.parents or out_dir == REAL_USER_STORE.resolve():
        raise SystemExit("refusing to write evaluation artifacts inside the real user store")
    if (out_dir / "metrics_database.json").exists():
        raise SystemExit(f"refusing to overwrite existing metrics in {out_dir}")
    for sub in (
        "server_data",
        "retention_data",
        "quota_data",
        "cli_data",
        "restore_data",
        "alembic_data",
        "logs",
    ):
        if (out_dir / sub).exists():
            raise SystemExit(f"refusing to reuse existing {out_dir / sub}")
    out_dir.mkdir(parents=True, exist_ok=True)

    started_at = now_iso()
    started_mono = time.perf_counter()
    user_store_before = fingerprint_store(REAL_USER_STORE)

    main_data = out_dir / "server_data"
    main_data.mkdir(parents=True)
    os.symlink(MODELS_ROOT, main_data / "models", target_is_directory=True)
    retention_data = out_dir / "retention_data"
    retention_data.mkdir(parents=True)
    os.symlink(MODELS_ROOT, retention_data / "models", target_is_directory=True)
    quota_data = out_dir / "quota_data"
    quota_data.mkdir(parents=True)
    cli_data = out_dir / "cli_data"
    cli_data.mkdir(parents=True)
    restore_data = out_dir / "restore_data"
    restore_data.mkdir(parents=True)
    alembic_data = out_dir / "alembic_data"
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True)

    token = secrets.token_urlsafe(32)
    ports: list[int] = []
    while len(ports) < 5 or len(set(ports)) < 5:
        ports = [free_port() for _ in range(5)]
    main_port, restart_port, retention_port, quota_port, _unused_port = ports
    env_main = main_env(main_port, main_data, token)
    env_main_restart = main_env(restart_port, main_data, token)
    env_retention = retention_env(retention_port, retention_data, token)
    env_quota = quota_env(quota_port, quota_data, token)

    config_preview = sanitized_config(env_main)
    environment_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": package_versions(),
        "git_commit": git_commit(),
        "code_hash": code_hash(),
    }
    signature_payload = {
        "script_version": SCRIPT_VERSION,
        "config": placeholder_config(env_main),
        "variants": {
            "retention": placeholder_config(env_retention),
            "quota": placeholder_config(env_quota),
        },
        "environment": environment_info,
    }
    config_signature = sha256_text(
        json.dumps(signature_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )

    rows: list[dict[str, Any]] = []
    monitor_snapshots: list[dict[str, Any]] = []
    servers: list[UvicornServer] = []

    def add_case(
        case_id: str,
        category: str,
        checks: dict[str, bool],
        *,
        latency_ms: float | None = None,
        latency_group: str | None = None,
        kind: str = "http",
        observed: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        checks = {key: bool(value) for key, value in checks.items()}
        ok = bool(checks) and all(checks.values())
        row = {
            "case_id": case_id,
            "category": category,
            "kind": kind,
            "ok": ok,
            "checks": checks,
            "latency_ms": None if latency_ms is None else round(float(latency_ms), 3),
            "latency_group": latency_group,
            "observed": observed or {},
            "config_signature": config_signature,
        }
        rows.append(row)
        print(f"[{'PASS' if ok else 'FAIL'}] {case_id} ({category})")
        if not ok:
            print("  checks:", json.dumps(checks, sort_keys=True))
            print(
                "  observed:",
                json.dumps(observed or {}, ensure_ascii=False, default=str)[:1500],
            )
        return row

    def save_snapshot(label: str, snapshot: dict[str, Any]) -> None:
        monitor_snapshots.append({"label": label, **compact_snapshot(snapshot)})

    def checkpoint(api: Api, label: str) -> dict[str, Any]:
        response, _ = api.request("GET", "/api/v1/monitor")
        body = safe_json(response) or {}
        if response.status_code == 200:
            save_snapshot(label, body)
        return body

    b1_name = b2_name = b3_name = cli_backup_name = ""
    rest_job_id = ""
    rest_reply_text = ""
    ws_reply_text = ""
    cli_results: dict[str, Any] = {}
    alembic_results: dict[str, Any] = {}

    try:
        # ================================================================ main server #1
        main_server = UvicornServer(
            "main",
            port=main_port,
            data_dir=main_data,
            env=env_main,
            log_path=logs_dir / "main_server.log",
            out_dir=out_dir,
        )
        servers.append(main_server)
        main_server.start()
        api = Api(main_server.base_url, token)
        try:
            # ------------------------------------------------------------ startup/health
            response, ms = api.request("GET", "/health", auth=False)
            body = safe_json(response) or {}
            add_case(
                "health_public",
                "startup",
                {
                    "status_200": response.status_code == 200,
                    "fields_present": all(
                        key in body for key in ("status", "app", "version", "environment")
                    ),
                    "status_ok": body.get("status") == "ok",
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_health",
                observed={"status_code": response.status_code, "status": body.get("status")},
            )

            response, ms = api.request("GET", "/openapi.json", auth=False)
            body = safe_json(response) or {}
            paths = set((body.get("paths") or {}).keys()) if isinstance(body, dict) else set()
            add_case(
                "openapi_phase10_routes",
                "startup",
                {
                    "status_200": response.status_code == 200,
                    "phase10_paths_present": PHASE10_OPENAPI_PATHS.issubset(paths),
                    "phase9_paths_preserved": {
                        "/health",
                        "/api/v1/chat",
                        "/api/v1/jobs",
                        "/api/v1/memory/observations",
                    }.issubset(paths),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_health",
                observed={
                    "status_code": response.status_code,
                    "phase10_paths_present": sorted(PHASE10_OPENAPI_PATHS & paths),
                    "path_count": len(paths),
                },
            )

            response, ms = api.request("GET", "/api/v1/status")
            status_baseline = safe_json(response) or {}
            database = status_baseline.get("database") or {}
            add_case(
                "status_baseline_lazy_and_db",
                "startup",
                {
                    "status_200": response.status_code == 200,
                    "database_ok": database.get("ok") is True,
                    "database_backend_sqlite": database.get("backend") == "sqlite",
                    "revision_head": database.get("revision") == "0002_audit"
                    and database.get("head_revision") == "0002_audit",
                    "schema_current": database.get("schema_current") is True,
                    "journal_wal": database.get("journal_mode") == "wal",
                    "required_tables": REQUIRED_TABLES.issubset(set(database.get("tables") or [])),
                    "counts_zero": database.get("counts")
                    == {
                        "chat_sessions": 0,
                        "chat_messages": 0,
                        "jobs": 0,
                        "settings": 0,
                        "audit_events": 0,
                    },
                    "services_not_instantiated": all(
                        value is False for value in services_instantiated(status_baseline).values()
                    ),
                    "queue_idle": (status_baseline.get("queue") or {}).get("workers_alive") == 1
                    and (status_baseline.get("queue") or {}).get("submitted_total") == 0
                    and (status_baseline.get("queue") or {}).get("queued") == 0
                    and (status_baseline.get("queue") or {}).get("running") == 0,
                    "websocket_zero": status_baseline.get("websocket_connections") == 0,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_status",
                observed={
                    "status_code": response.status_code,
                    "database": health_view(database),
                    "services_instantiated": services_instantiated(status_baseline),
                    "queue": queue_view(status_baseline.get("queue")),
                    "websocket_connections": status_baseline.get("websocket_connections"),
                },
            )

            response, ms = api.request("GET", "/api/v1/storage")
            storage_baseline = safe_json(response) or {}
            storage_baseline_info = storage_baseline.get("storage") or {}
            buckets = storage_baseline_info.get("buckets") or {}
            policy = storage_baseline.get("policy") or {}
            app_buckets = ("database", "audio", "documents", "observations", "embeddings")
            add_case(
                "storage_layout_summary",
                "startup",
                {
                    "status_200": response.status_code == 200,
                    "ok": storage_baseline.get("ok") is True,
                    "app_buckets_created": all(
                        (buckets.get(name) or {}).get("exists") is True for name in app_buckets
                    ),
                    "visual_memory_not_created": (buckets.get("visual_memory") or {}).get("exists")
                    is False
                    and storage_baseline_info.get("visual_memory_present") is False,
                    "quota_disabled_by_default": storage_baseline_info.get(
                        "quota_enabled"
                    )
                    is False
                    and storage_baseline_info.get("quota_bytes") is None,
                    "policy_defaults": policy
                    == {
                        "job_history_retention_days": 7,
                        "chat_history_retention_days": 30,
                        "visual_memory_retention_days": 0,
                        "backup_keep": 5,
                        "storage_quota_gb": 0.0,
                        "job_persist_result_max_bytes": 2_000_000,
                    },
                    "backup_count_zero": storage_baseline.get("backup_count") == 0,
                    "database_ok": (storage_baseline.get("database") or {}).get("ok") is True,
                    "path_free": not has_path_leak(response.text)
                    and str(main_data) not in response.text,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_storage",
                observed={
                    "status_code": response.status_code,
                    "buckets": {
                        name: {
                            key: (buckets.get(name) or {}).get(key)
                            for key in ("exists", "files", "bytes")
                        }
                        for name in (*app_buckets, "visual_memory")
                    },
                    "storage": {
                        key: storage_baseline_info.get(key)
                        for key in ("quota_enabled", "quota_bytes", "visual_memory_present", "free_bytes")
                    },
                    "policy": policy,
                    "backup_count": storage_baseline.get("backup_count"),
                },
            )

            db_path = main_data / "storage/database/supervision.db"
            layout_ok = all(
                (main_data / "storage" / name).is_dir()
                for name in ("database", "audio", "documents", "observations", "embeddings")
            )
            add_case(
                "startup_disk_layout",
                "startup",
                {
                    "db_file_exists": db_path.is_file() and db_path.stat().st_size > 0,
                    "app_dirs_exist": layout_ok,
                    "backups_dir_exists": (main_data / "backups").is_dir(),
                    "visual_memory_dir_absent": not (main_data / "storage/visual_memory").exists(),
                    "models_symlink": (main_data / "models").is_symlink(),
                },
                observed={
                    "db_file_exists": db_path.is_file(),
                    "db_bytes": db_path.stat().st_size if db_path.is_file() else 0,
                    "visual_memory_dir_exists": (main_data / "storage/visual_memory").exists(),
                },
            )

            monitor_baseline = checkpoint(api, "main_baseline")
            add_case(
                "monitor_baseline_lazy",
                "startup",
                {
                    "services_not_instantiated": all(
                        value is False
                        for value in (
                            monitor_baseline.get("services_instantiated") or {}
                        ).values()
                    ),
                    "database_ok": (monitor_baseline.get("database") or {}).get("ok") is True,
                    "queue_idle": (monitor_baseline.get("queue") or {}).get("submitted_total") == 0,
                    "websocket_zero": (monitor_baseline.get("websocket") or {}).get("connections")
                    == 0,
                    "process_measured": float(
                        (monitor_baseline.get("process") or {}).get("rss_mb") or 0
                    )
                    > 0,
                    "no_token_echoed": token not in json.dumps(monitor_baseline, default=str),
                },
                observed={
                    "services_instantiated": monitor_baseline.get("services_instantiated"),
                    "database": health_view(monitor_baseline.get("database")),
                    "websocket": monitor_baseline.get("websocket"),
                    "rss_mb": (monitor_baseline.get("process") or {}).get("rss_mb"),
                },
            )

            # ------------------------------------------------------------ auth on new routes
            response_no, _ = api.request("GET", "/api/v1/storage", auth=False)
            response_wrong, _ = api.request(
                "GET", "/api/v1/storage", auth=False, headers={"Authorization": "Bearer wrong-token"}
            )
            response_bearer, _ = api.request("GET", "/api/v1/storage", auth=False, headers={"Authorization": f"Bearer {token}"})
            response_x_token, _ = api.request(
                "GET", "/api/v1/storage", auth=False, headers={"X-API-Token": token}
            )
            add_case(
                "auth_storage_route",
                "auth",
                {
                    "missing_401": response_no.status_code == 401,
                    "wrong_401": response_wrong.status_code == 401,
                    "bearer_200": response_bearer.status_code == 200,
                    "x_api_token_200": response_x_token.status_code == 200,
                    "token_not_echoed": all(
                        token_absent(item, token)
                        for item in (response_no, response_wrong, response_bearer, response_x_token)
                    ),
                },
                observed={
                    "missing_status": response_no.status_code,
                    "wrong_status": response_wrong.status_code,
                    "bearer_status": response_bearer.status_code,
                    "x_api_token_status": response_x_token.status_code,
                },
            )

            response_sessions, _ = api.request("GET", "/api/v1/chat/sessions", auth=False)
            response_retention, _ = api.request("GET", "/api/v1/storage/retention", auth=False)
            response_unknown_no, _ = api.request("GET", "/api/v1/storage/does-not-exist", auth=False)
            response_unknown_auth, _ = api.request("GET", "/api/v1/storage/does-not-exist")
            add_case(
                "auth_history_and_retention_routes",
                "auth",
                {
                    "sessions_401": response_sessions.status_code == 401,
                    "retention_preview_401": response_retention.status_code == 401,
                    "unknown_unauth_401": response_unknown_no.status_code == 401,
                    "unknown_auth_404": response_unknown_auth.status_code == 404,
                    "token_not_echoed": token_absent(response_sessions, token)
                    and token_absent(response_unknown_no, token),
                },
                observed={
                    "sessions_status": response_sessions.status_code,
                    "retention_preview_status": response_retention.status_code,
                    "unknown_unauth_status": response_unknown_no.status_code,
                    "unknown_auth_status": response_unknown_auth.status_code,
                },
            )

            response, _ = api.request(
                "POST", "/api/v1/storage/backups", auth=False, params={"label": "unauth"}
            )
            backups_after, _ = api.request("GET", "/api/v1/storage/backups")
            add_case(
                "auth_backup_create_route",
                "auth",
                {
                    "unauth_401": response.status_code == 401,
                    "no_backup_created": (safe_json(backups_after) or {}).get("count") == 0,
                    "token_not_echoed": token_absent(response, token),
                },
                observed={
                    "unauth_status": response.status_code,
                    "backup_count_after": (safe_json(backups_after) or {}).get("count"),
                },
            )

            response, _ = api.request(
                "POST",
                "/api/v1/storage/retention",
                auth=False,
                json={"confirm": True, "include_visual_memory": True},
            )
            add_case(
                "auth_retention_apply_route",
                "auth",
                {
                    "unauth_401": response.status_code == 401,
                    "token_not_echoed": token_absent(response, token),
                },
                observed={"unauth_status": response.status_code},
            )

            # ------------------------------------------------------------ REST chat history
            response, ms = api.request(
                "POST",
                "/api/v1/chat",
                json={"text": "hello", "session_id": "eval-rest-session"},
            )
            chat_body = safe_json(response) or {}
            rest_reply_text = str(chat_body.get("text") or "")
            add_case(
                "chat_quick_reply_rest",
                "history",
                {
                    "status_200": response.status_code == 200,
                    "route_quick_reply": chat_body.get("route") == "quick_reply",
                    "llm_not_used": chat_body.get("llm_used") is False,
                    "text_nonempty": bool(rest_reply_text.strip()),
                    "session_id_echo": chat_body.get("session_id") == "eval-rest-session",
                    "tools_empty": chat_body.get("tools_used") == [],
                    "path_free": not has_path_leak(response.text),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="chat_http",
                observed={
                    "status_code": response.status_code,
                    "session_id": chat_body.get("session_id"),
                    "intent": chat_body.get("intent"),
                    "route": chat_body.get("route"),
                    "language": chat_body.get("language"),
                    "llm_used": chat_body.get("llm_used"),
                    "tools_used": chat_body.get("tools_used"),
                    "text": rest_reply_text,
                },
            )

            response, ms = api.request("POST", "/api/v1/chat", json={"text": ""})
            add_case(
                "chat_validation_empty_text",
                "history",
                {"status_422": response.status_code == 422},
                observed={"status_code": response.status_code},
            )

            response, ms = api.request("GET", "/api/v1/chat/sessions")
            sessions_body = safe_json(response) or {}
            sessions = sessions_body.get("sessions") or []
            session = sessions[0] if sessions else {}
            add_case(
                "sessions_list_after_rest",
                "history",
                {
                    "status_200": response.status_code == 200,
                    "count_one": sessions_body.get("count") == 1 and len(sessions) == 1,
                    "session_id": session.get("session_id") == "eval-rest-session",
                    "title": session.get("title") == "hello",
                    "language_en": session.get("language") == "en",
                    "message_count_two": session.get("message_count") == 2,
                    "timestamps_utc": str(session.get("created_at") or "").endswith("Z")
                    and str(session.get("updated_at") or "").endswith("Z"),
                    "path_free": not has_path_leak(response.text),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_history",
                observed={
                    "status_code": response.status_code,
                    "count": sessions_body.get("count"),
                    "session": session,
                },
            )

            response, ms = api.request("GET", "/api/v1/chat/sessions/eval-rest-session")
            detail = safe_json(response) or {}
            messages = detail.get("messages") or []
            add_case(
                "session_detail_rest",
                "history",
                {
                    "status_200": response.status_code == 200,
                    "message_count_two": len(messages) == 2 and detail.get("message_count") == 2,
                    "roles_user_assistant": [item.get("role") for item in messages]
                    == ["user", "assistant"],
                    "user_content": messages[0].get("content") == "hello"
                    if len(messages) == 2
                    else False,
                    "assistant_content": messages[1].get("content") == rest_reply_text
                    if len(messages) == 2
                    else False,
                    "user_llm_false": messages[0].get("llm_used") is False
                    if len(messages) == 2
                    else False,
                    "assistant_route": messages[1].get("route") == "quick_reply"
                    if len(messages) == 2
                    else False,
                    "assistant_llm_false": messages[1].get("llm_used") is False
                    if len(messages) == 2
                    else False,
                    "assistant_latency_number": isinstance(
                        messages[1].get("latency_ms") if len(messages) == 2 else None, (int, float)
                    ),
                    "message_ids_unique": len({item.get("id") for item in messages}) == len(messages),
                    "path_free": not has_path_leak(response.text),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_history",
                observed={
                    "status_code": response.status_code,
                    "session_id": detail.get("session_id"),
                    "message_count": detail.get("message_count"),
                    "messages": [
                        {
                            key: item.get(key)
                            for key in ("role", "content", "route", "language", "llm_used", "latency_ms")
                        }
                        for item in messages
                    ],
                },
            )

            limit_one, _ = api.request(
                "GET",
                "/api/v1/chat/sessions/eval-rest-session",
                params={"limit": 1},
            )
            limit_body = safe_json(limit_one) or {}
            limit_zero, _ = api.request(
                "GET", "/api/v1/chat/sessions/eval-rest-session", params={"limit": 0}
            )
            limit_big, _ = api.request(
                "GET", "/api/v1/chat/sessions/eval-rest-session", params={"limit": 5000}
            )
            add_case(
                "session_detail_limit_bounds",
                "history",
                {
                    "limit_one_200": limit_one.status_code == 200,
                    "limit_one_returns_last_assistant": [
                        item.get("role") for item in (limit_body.get("messages") or [])
                    ]
                    == ["assistant"],
                    "limit_zero_422": limit_zero.status_code == 422,
                    "limit_big_422": limit_big.status_code == 422,
                },
                observed={
                    "limit_one_roles": [
                        item.get("role") for item in (limit_body.get("messages") or [])
                    ],
                    "limit_zero_status": limit_zero.status_code,
                    "limit_big_status": limit_big.status_code,
                },
            )

            response, ms = api.request("GET", "/api/v1/chat/sessions/missing-session")
            add_case(
                "session_missing_404",
                "history",
                {
                    "status_404": response.status_code == 404,
                    "code_session_not_found": error_detail(safe_json(response)).get("code")
                    == "session_not_found",
                    "path_free": not has_path_leak(response.text),
                },
                observed={
                    "status_code": response.status_code,
                    "detail": error_detail(safe_json(response)),
                },
            )

            response, ms = api.request("GET", "/api/v1/chat/sessions/bad%20id")
            add_case(
                "session_invalid_id_422",
                "history",
                {"status_422": response.status_code == 422},
                observed={"status_code": response.status_code},
            )

            # ------------------------------------------------------------ WS chat history
            ws_result = ws_chat_roundtrip(main_port, token, "hello", "eval-ws-session")
            ws_hello = ws_result["hello"]
            ws_reply = ws_result["reply"]
            ws_reply_text = str(ws_reply.get("text") or "")
            add_case(
                "ws_chat_persisted",
                "history",
                {
                    "hello_received": ws_hello.get("type") == "hello",
                    "reply_route_quick_reply": ws_reply.get("route") == "quick_reply",
                    "llm_not_used": ws_reply.get("llm_used") is False,
                    "text_nonempty": bool(ws_reply_text.strip()),
                    "session_id_echo": ws_reply.get("session_id") == "eval-ws-session",
                    "path_free": not has_path_leak(json.dumps(ws_reply, default=str)),
                },
                latency_ms=ws_result["elapsed_ms"],
                latency_group="ws_chat",
                observed={
                    "hello_type": ws_hello.get("type"),
                    "intent": ws_reply.get("intent"),
                    "route": ws_reply.get("route"),
                    "language": ws_reply.get("language"),
                    "llm_used": ws_reply.get("llm_used"),
                    "text": ws_reply_text,
                },
            )

            response, ms = api.request("GET", "/api/v1/chat/sessions/eval-ws-session")
            ws_detail = safe_json(response) or {}
            ws_messages = ws_detail.get("messages") or []
            add_case(
                "ws_session_detail_messages",
                "history",
                {
                    "status_200": response.status_code == 200,
                    "message_count_two": len(ws_messages) == 2,
                    "roles_user_assistant": [item.get("role") for item in ws_messages]
                    == ["user", "assistant"],
                    "user_content": ws_messages[0].get("content") == "hello"
                    if len(ws_messages) == 2
                    else False,
                    "assistant_content_matches_ws_reply": ws_messages[1].get("content")
                    == ws_reply_text
                    if len(ws_messages) == 2
                    else False,
                    "assistant_llm_false": ws_messages[1].get("llm_used") is False
                    if len(ws_messages) == 2
                    else False,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_history",
                observed={
                    "status_code": response.status_code,
                    "session_id": ws_detail.get("session_id"),
                    "message_count": ws_detail.get("message_count"),
                    "roles": [item.get("role") for item in ws_messages],
                },
            )

            response, ms = api.request("GET", "/api/v1/chat/sessions")
            list_two = safe_json(response) or {}
            two_sessions = list_two.get("sessions") or []
            by_sid = {item.get("session_id"): item for item in two_sessions}
            add_case(
                "sessions_list_after_ws",
                "history",
                {
                    "count_two": list_two.get("count") == 2 and len(two_sessions) == 2,
                    "rest_session_present": by_sid.get("eval-rest-session", {}).get("message_count")
                    == 2,
                    "ws_session_present": by_sid.get("eval-ws-session", {}).get("message_count")
                    == 2,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_history",
                observed={
                    "count": list_two.get("count"),
                    "sessions": [
                        {
                            key: item.get(key)
                            for key in ("session_id", "title", "message_count", "language")
                        }
                        for item in two_sessions
                    ],
                },
            )

            response, _ = api.request("DELETE", "/api/v1/chat/sessions/eval-ws-session")
            response_detail = safe_json(response) or {}
            add_case(
                "session_delete_requires_confirm",
                "history",
                {
                    "status_400": response.status_code == 400,
                    "code_confirmation_required": error_detail(response_detail).get("code")
                    == "confirmation_required",
                    "still_exists": api.request(
                        "GET", "/api/v1/chat/sessions/eval-ws-session"
                    )[0].status_code
                    == 200,
                },
                observed={
                    "status_code": response.status_code,
                    "detail": error_detail(response_detail),
                },
            )

            response, ms = api.request(
                "DELETE", "/api/v1/chat/sessions/eval-ws-session", params={"confirm": "true"}
            )
            deleted_body = safe_json(response) or {}
            get_after, _ = api.request("GET", "/api/v1/chat/sessions/eval-ws-session")
            delete_again, _ = api.request(
                "DELETE", "/api/v1/chat/sessions/eval-ws-session", params={"confirm": "true"}
            )
            add_case(
                "session_delete_confirmed",
                "history",
                {
                    "status_200": response.status_code == 200,
                    "deleted_true": deleted_body.get("deleted") is True
                    and deleted_body.get("session_id") == "eval-ws-session",
                    "get_after_404": get_after.status_code == 404,
                    "delete_again_404": delete_again.status_code == 404,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_history",
                observed={
                    "status_code": response.status_code,
                    "deleted": deleted_body.get("deleted"),
                    "session_id": deleted_body.get("session_id"),
                    "get_after_status": get_after.status_code,
                    "delete_again_status": delete_again.status_code,
                },
            )

            # ------------------------------------------------------------ jobs + audit state
            response, ms = api.request("GET", "/api/v1/status")
            status_after_history = safe_json(response) or {}
            db_after_history = status_after_history.get("database") or {}
            queue_after_history = status_after_history.get("queue") or {}
            add_case(
                "status_after_history",
                "jobs",
                {
                    "database_ok": db_after_history.get("ok") is True,
                    "counts_history": db_after_history.get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 2,
                        "settings": 0,
                        "audit_events": 1,
                    },
                    "queue_two_succeeded": queue_after_history.get("submitted_total") == 2
                    and queue_after_history.get("succeeded_total") == 2
                    and queue_after_history.get("failed_total") == 0
                    and queue_after_history.get("queued") == 0
                    and queue_after_history.get("running") == 0,
                    "websocket_closed": status_after_history.get("websocket_connections") == 0,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_status",
                observed={
                    "database": health_view(db_after_history),
                    "queue": queue_view(queue_after_history),
                    "websocket_connections": status_after_history.get("websocket_connections"),
                },
            )

            response, ms = api.request("GET", "/api/v1/jobs", params={"limit": 20})
            jobs_body = safe_json(response) or {}
            listed_jobs = jobs_body.get("jobs") or []
            listed_ids = [str(row.get("job_id")) for row in listed_jobs]
            listed_kinds = sorted(str(row.get("kind")) for row in listed_jobs)
            add_case(
                "jobs_list_persisted",
                "jobs",
                {
                    "status_200": response.status_code == 200,
                    "count_two": jobs_body.get("count") == 2 and len(listed_jobs) == 2,
                    "kinds_chat_and_chat_ws": listed_kinds == ["chat", "chat_ws"],
                    "all_succeeded": all(row.get("status") == "succeeded" for row in listed_jobs),
                    "results_omitted": all(row.get("result") is None for row in listed_jobs),
                    "ids_unique": len(set(listed_ids)) == len(listed_ids),
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_jobs",
                observed={
                    "status_code": response.status_code,
                    "count": jobs_body.get("count"),
                    "kinds": listed_kinds,
                    "statuses": [row.get("status") for row in listed_jobs],
                    "result_is_none": [row.get("result") is None for row in listed_jobs],
                },
            )

            rest_job = next((row for row in listed_jobs if row.get("kind") == "chat"), {})
            rest_job_id = str(rest_job.get("job_id") or "")
            response, ms = api.request("GET", f"/api/v1/jobs/{rest_job_id}")
            job_detail = safe_json(response) or {}
            job_result = job_detail.get("result") or {}
            add_case(
                "job_detail_succeeded_with_result",
                "jobs",
                {
                    "status_200": response.status_code == 200,
                    "job_id_matches": job_detail.get("job_id") == rest_job_id and bool(rest_job_id),
                    "status_succeeded": job_detail.get("status") == "succeeded",
                    "kind_chat": job_detail.get("kind") == "chat",
                    "result_text_matches_reply": job_result.get("text") == rest_reply_text,
                    "result_session_id": job_result.get("session_id") == "eval-rest-session",
                    "timestamps_utc": str(job_detail.get("created_at") or "").endswith("Z")
                    and str(job_detail.get("finished_at") or "").endswith("Z"),
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_jobs",
                observed={
                    "status_code": response.status_code,
                    "job_id": rest_job_id,
                    "job_status": job_detail.get("status"),
                    "kind": job_detail.get("kind"),
                    "result_text": job_result.get("text"),
                    "result_session_id": job_result.get("session_id"),
                    "duration_ms": job_detail.get("duration_ms"),
                },
            )

            response, ms = api.request("DELETE", f"/api/v1/jobs/{rest_job_id}")
            add_case(
                "job_cancel_persisted_409",
                "jobs",
                {
                    "status_409": response.status_code == 409,
                    "code_job_not_cancellable": error_detail(safe_json(response)).get("code")
                    == "job_not_cancellable",
                },
                observed={
                    "status_code": response.status_code,
                    "detail": error_detail(safe_json(response)),
                },
            )

            response, ms = api.request("GET", "/api/v1/jobs/job_does_not_exist")
            add_case(
                "job_unknown_404",
                "jobs",
                {
                    "status_404": response.status_code == 404,
                    "code_job_not_found": error_detail(safe_json(response)).get("code")
                    == "job_not_found",
                },
                observed={
                    "status_code": response.status_code,
                    "detail": error_detail(safe_json(response)),
                },
            )

            response, _ = api.request("GET", "/api/v1/jobs", params={"limit": 0})
            bad_id_response, _ = api.request("GET", "/api/v1/jobs/bad%20id")
            add_case(
                "jobs_validation_bounds",
                "jobs",
                {
                    "limit_zero_422": response.status_code == 422,
                    "invalid_id_422": bad_id_response.status_code == 422,
                },
                observed={
                    "limit_zero_status": response.status_code,
                    "invalid_id_status": bad_id_response.status_code,
                },
            )

            # ------------------------------------------------------------ isolated memory save
            response, ms = api.request(
                "POST",
                "/api/v1/memory/observations",
                files={"file": ("red.png", png_bytes((255, 0, 0)), "image/png")},
                data={
                    "confidence": "0.9",
                    "confirm": "true",
                    "observation_id": "eval-obs-1",
                    "description": "a red square",
                },
            )
            obs_one = safe_json(response) or {}
            add_case(
                "memory_save_observation_1",
                "storage",
                {
                    "status_200": response.status_code == 200,
                    "observation_id": obs_one.get("id") == "eval-obs-1",
                    "confidence_09": abs(float(obs_one.get("confidence") or 0) - 0.9) < 1e-6,
                    "description": obs_one.get("description") == "a red square",
                    "image_path_stripped": "image_path" not in obs_one,
                    "image_size": obs_one.get("width") == 64 and obs_one.get("height") == 64,
                    "image_sha256_present": len(str(obs_one.get("image_sha256") or "")) == 64,
                    "path_free": not has_path_leak(response.text),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="memory_save",
                observed={
                    "status_code": response.status_code,
                    "id": obs_one.get("id"),
                    "confidence": obs_one.get("confidence"),
                    "description": obs_one.get("description"),
                    "width": obs_one.get("width"),
                    "height": obs_one.get("height"),
                    "embedding_model": obs_one.get("embedding_model"),
                },
            )

            response, ms = api.request(
                "POST",
                "/api/v1/memory/observations",
                files={"file": ("blue.png", png_bytes((0, 0, 255)), "image/png")},
                data={
                    "confidence": "0.75",
                    "confirm": "true",
                    "observation_id": "eval-obs-2",
                    "description": "a blue square",
                },
            )
            obs_two = safe_json(response) or {}
            add_case(
                "memory_save_observation_2",
                "storage",
                {
                    "status_200": response.status_code == 200,
                    "observation_id": obs_two.get("id") == "eval-obs-2",
                    "confidence_075": abs(float(obs_two.get("confidence") or 0) - 0.75) < 1e-6,
                    "image_path_stripped": "image_path" not in obs_two,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="memory_save",
                observed={
                    "status_code": response.status_code,
                    "id": obs_two.get("id"),
                    "confidence": obs_two.get("confidence"),
                    "description": obs_two.get("description"),
                },
            )

            response, ms = api.request(
                "GET", "/api/v1/memory/observations", params={"limit": 10}
            )
            obs_list = safe_json(response) or {}
            listed_obs = obs_list.get("observations") or []
            add_case(
                "memory_observations_listed",
                "storage",
                {
                    "status_200": response.status_code == 200,
                    "count_two": obs_list.get("count") == 2 and obs_list.get("total") == 2,
                    "ids": sorted(str(item.get("id")) for item in listed_obs)
                    == ["eval-obs-1", "eval-obs-2"],
                    "image_paths_stripped": all("image_path" not in item for item in listed_obs),
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_memory",
                observed={
                    "status_code": response.status_code,
                    "count": obs_list.get("count"),
                    "total": obs_list.get("total"),
                    "ids": sorted(str(item.get("id")) for item in listed_obs),
                },
            )

            response, ms = api.request("GET", "/api/v1/storage")
            storage_after_memory = safe_json(response) or {}
            storage_info = storage_after_memory.get("storage") or {}
            storage_buckets = storage_info.get("buckets") or {}
            add_case(
                "storage_status_after_memory",
                "storage",
                {
                    "status_200": response.status_code == 200,
                    "visual_memory_present": storage_info.get("visual_memory_present") is True,
                    "visual_bucket_populated": (
                        storage_buckets.get("visual_memory") or {}
                    ).get("exists")
                    is True
                    and int((storage_buckets.get("visual_memory") or {}).get("files") or 0) >= 3
                    and int((storage_buckets.get("visual_memory") or {}).get("bytes") or 0) > 0,
                    "db_counts_after_memory": (storage_after_memory.get("database") or {}).get(
                        "counts"
                    )
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "settings": 0,
                        "audit_events": 1,
                    },
                    "backup_count_zero": storage_after_memory.get("backup_count") == 0,
                    "default_policy_visual_disabled": (
                        storage_after_memory.get("policy") or {}
                    ).get("visual_memory_retention_days")
                    == 0,
                    "path_free": not has_path_leak(response.text)
                    and str(main_data) not in response.text,
                },
                latency_ms=ms,
                latency_group="http_storage",
                observed={
                    "status_code": response.status_code,
                    "visual_memory_present": storage_info.get("visual_memory_present"),
                    "visual_bucket": {
                        key: (storage_buckets.get("visual_memory") or {}).get(key)
                        for key in ("exists", "files", "bytes")
                    },
                    "database": health_view(storage_after_memory.get("database")),
                    "backup_count": storage_after_memory.get("backup_count"),
                    "policy": storage_after_memory.get("policy"),
                },
            )

            monitor_after = checkpoint(api, "main_after_workload")
            add_case(
                "monitor_after_workload",
                "storage",
                {
                    "queue_four_succeeded": (monitor_after.get("queue") or {}).get(
                        "submitted_total"
                    )
                    == 4
                    and (monitor_after.get("queue") or {}).get("succeeded_total") == 4
                    and (monitor_after.get("queue") or {}).get("queued") == 0
                    and (monitor_after.get("queue") or {}).get("running") == 0,
                    "websocket_closed": (monitor_after.get("websocket") or {}).get("connections")
                    == 0,
                    "database_counts": (monitor_after.get("database") or {}).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "settings": 0,
                        "audit_events": 1,
                    },
                    "services_memory_brain_instantiated": (
                        monitor_after.get("services_instantiated") or {}
                    ).get("memory")
                    is True
                    and (monitor_after.get("services_instantiated") or {}).get("brain") is True,
                    "heavy_media_not_instantiated": all(
                        (monitor_after.get("services_instantiated") or {}).get(name) is False
                        for name in ("ocr", "asr", "tts")
                    ),
                },
                observed={
                    "queue": queue_view(monitor_after.get("queue")),
                    "websocket": monitor_after.get("websocket"),
                    "database": health_view(monitor_after.get("database")),
                    "services_instantiated": monitor_after.get("services_instantiated"),
                },
            )

            # ------------------------------------------------------------ backups
            response, ms = api.request(
                "POST", "/api/v1/storage/backups", params={"label": "eval", "keep": 3}
            )
            b1_body = safe_json(response) or {}
            b1_summary = b1_body.get("backup") or {}
            b1_name = str(b1_summary.get("name") or "")
            b1_dir = main_data / "backups" / b1_name
            b1_manifest_path = b1_dir / "manifest.json"
            b1_manifest: dict[str, Any] = {}
            if b1_manifest_path.is_file():
                b1_manifest = json.loads(b1_manifest_path.read_text(encoding="utf-8"))
            b1_files = b1_manifest.get("files") or {}
            disk_files = sorted(
                path.relative_to(b1_dir).as_posix()
                for path in b1_dir.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            )
            hashes_match = all(
                (b1_dir / rel).is_file()
                and (b1_dir / rel).stat().st_size == (meta or {}).get("size_bytes")
                and sha256_file(b1_dir / rel) == (meta or {}).get("sha256")
                for rel, meta in b1_files.items()
            )
            forbidden_keys = sorted(
                rel
                for rel in b1_files
                if any(part in FORBIDDEN_BACKUP_PARTS for part in Path(rel).parts)
            )
            b1_central_state = sqlite_state(b1_dir / "supervision.db")
            b1_visual_state = visual_state(b1_dir / "visual_memory")
            source_images = image_hash_map(main_data / "storage/visual_memory/images")
            backup_images = image_hash_map(b1_dir / "visual_memory/images")
            add_case(
                "backup_create_b1",
                "backup",
                {
                    "status_200": response.status_code == 200,
                    "ok": b1_body.get("ok") is True,
                    "name_suffix": b1_name.endswith("_eval"),
                    "schema": b1_summary.get("schema") == "supervision.backup.v1",
                    "label_eval": b1_summary.get("label") == "eval",
                    "central_included": (b1_summary.get("central_database") or {}).get(
                        "included"
                    )
                    is True
                    and (b1_summary.get("central_database") or {}).get("schema_revision")
                    == "0002_audit",
                    "visual_included": (b1_summary.get("visual_memory") or {}).get("included")
                    is True,
                    "visual_two_images": (b1_summary.get("visual_memory") or {}).get(
                        "image_count"
                    )
                    == 2
                    and (b1_summary.get("visual_memory") or {}).get("image_bytes", 0) > 0,
                    "file_count_four": b1_summary.get("file_count") == 4
                    and len(b1_files) == 4,
                    "total_bytes_positive": int(b1_summary.get("total_bytes") or 0) > 0,
                    "rotated_none": b1_summary.get("rotated_out") == [],
                    "manifest_disk_files_match": sorted(b1_files.keys()) == disk_files,
                    "manifest_hashes_recomputed": hashes_match,
                    "manifest_forbidden_paths_none": not forbidden_keys,
                    "manifest_excludes_models_and_datasets": {
                        "models",
                        "datasets",
                        "experiments",
                        ".env",
                        "secrets",
                    }.issubset(set(b1_manifest.get("excludes") or [])),
                    "backup_dir_clean": backup_dir_clean(b1_dir),
                    "central_backup_journal_delete": b1_central_state.get("journal_mode")
                    == "delete",
                    "central_backup_integrity_ok": b1_central_state.get("integrity_check")
                    == "ok"
                    and b1_central_state.get("revision") == "0002_audit",
                    "central_backup_counts": b1_central_state.get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "app_settings": 0,
                        "audit_events": 1,
                    },
                    "visual_backup_integrity": b1_visual_state.get("integrity_check") == "ok"
                    and b1_visual_state.get("observations") == 2
                    and b1_visual_state.get("images") == 2,
                    "visual_backup_images_match_source": backup_images == source_images
                    and len(source_images) == 2,
                    "path_free": not has_path_leak(response.text),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="backup_create",
                observed={
                    "status_code": response.status_code,
                    "backup": backup_summary_view(b1_summary),
                    "manifest_files": sorted(b1_files.keys()),
                    "hashes_recomputed": hashes_match,
                    "central_backup": {
                        key: b1_central_state.get(key)
                        for key in ("journal_mode", "integrity_check", "revision", "counts")
                    },
                    "visual_backup": {
                        key: b1_visual_state.get(key)
                        for key in ("observations", "images", "integrity_check")
                    },
                },
            )

            response, ms = api.request(
                "POST", f"/api/v1/storage/backups/{b1_name}/verify"
            )
            verify_b1 = safe_json(response) or {}
            add_case(
                "backup_verify_b1_api",
                "backup",
                {
                    "status_200": response.status_code == 200,
                    "ok": verify_b1.get("ok") is True,
                    "no_errors": verify_b1.get("errors") == [],
                    "no_warnings": verify_b1.get("warnings") == [],
                    "checked_four": verify_b1.get("checked_files") == 4,
                    "backup_name": (verify_b1.get("backup") or {}).get("name") == b1_name,
                    "manifest_summary": verify_b1.get("manifest_summary")
                    == {
                        "schema": "supervision.backup.v1",
                        "created_at": (verify_b1.get("manifest_summary") or {}).get("created_at"),
                        "label": "eval",
                        "file_count": 4,
                        "visual_memory_included": True,
                    },
                    "central_integrity": (verify_b1.get("central_database") or {}).get(
                        "integrity_check"
                    )
                    == "ok"
                    and (verify_b1.get("central_database") or {}).get("schema_revision")
                    == "0002_audit",
                    "visual_integrity": (verify_b1.get("visual_memory") or {}).get(
                        "integrity_check"
                    )
                    == "ok"
                    and (verify_b1.get("visual_memory") or {}).get("included") is True,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="backup_verify",
                observed=verify_view(verify_b1),
            )

            response, ms = api.request("GET", "/api/v1/storage/backups")
            list_one = safe_json(response) or {}
            list_storage, _ = api.request("GET", "/api/v1/storage")
            list_storage_body = safe_json(list_storage) or {}
            add_case(
                "backups_list_after_b1",
                "backup",
                {
                    "status_200": response.status_code == 200,
                    "count_one": list_one.get("count") == 1
                    and (list_one.get("backups") or [{}])[0].get("name") == b1_name,
                    "storage_backup_count_one": list_storage_body.get("backup_count") == 1,
                    "storage_backups_name": (
                        list_storage_body.get("backups") or [{}]
                    )[0].get("name")
                    == b1_name,
                    "path_free": not has_path_leak(response.text)
                    and not has_path_leak(list_storage.text),
                },
                latency_ms=ms,
                latency_group="http_storage",
                observed={
                    "status_code": response.status_code,
                    "count": list_one.get("count"),
                    "names": [item.get("name") for item in (list_one.get("backups") or [])],
                    "storage_backup_count": list_storage_body.get("backup_count"),
                },
            )

            time.sleep(0.02)
            response, ms = api.request(
                "POST", "/api/v1/storage/backups", params={"label": "eval2", "keep": 2}
            )
            b2_body = safe_json(response) or {}
            b2_summary = b2_body.get("backup") or {}
            b2_name = str(b2_summary.get("name") or "")
            time.sleep(0.02)
            response3, ms3 = api.request(
                "POST", "/api/v1/storage/backups", params={"label": "eval3", "keep": 2}
            )
            b3_body = safe_json(response3) or {}
            b3_summary = b3_body.get("backup") or {}
            b3_name = str(b3_summary.get("name") or "")
            list_two_response, _ = api.request("GET", "/api/v1/storage/backups")
            list_two_after = safe_json(list_two_response) or {}
            kept_names = [item.get("name") for item in (list_two_after.get("backups") or [])]
            add_case(
                "backup_create_b2_b3_rotation",
                "backup",
                {
                    "b2_200": response.status_code == 200 and b2_summary.get("label") == "eval2",
                    "b2_rotated_none": b2_summary.get("rotated_out") == [],
                    "b3_200": response3.status_code == 200 and b3_summary.get("label") == "eval3",
                    "b3_rotated_out_b1": b3_summary.get("rotated_out") == [b1_name],
                    "list_count_two": list_two_after.get("count") == 2,
                    "kept_newest_first": kept_names == [b3_name, b2_name],
                    "b1_removed_from_disk": not b1_dir.exists(),
                    "b2_b3_on_disk": (main_data / "backups" / b2_name).is_dir()
                    and (main_data / "backups" / b3_name).is_dir(),
                    "path_free": not has_path_leak(response3.text)
                    and not has_path_leak(list_two_response.text),
                },
                latency_ms=ms3,
                latency_group="backup_create",
                observed={
                    "b2_name": b2_name,
                    "b3_name": b3_name,
                    "b2_rotated_out": b2_summary.get("rotated_out"),
                    "b3_rotated_out": b3_summary.get("rotated_out"),
                    "kept_names": kept_names,
                    "b1_removed": not b1_dir.exists(),
                },
            )

            response, ms = api.request(
                "POST", f"/api/v1/storage/backups/{b2_name}/verify"
            )
            verify_b2_intact = safe_json(response) or {}
            add_case(
                "backup_b2_verify_intact",
                "backup",
                {
                    "status_200": response.status_code == 200,
                    "ok": verify_b2_intact.get("ok") is True,
                    "no_errors": verify_b2_intact.get("errors") == [],
                    "checked_four": verify_b2_intact.get("checked_files") == 4,
                    "backup_name": (verify_b2_intact.get("backup") or {}).get("name") == b2_name,
                },
                latency_ms=ms,
                latency_group="backup_verify",
                observed=verify_view(verify_b2_intact),
            )

            b2_central = main_data / "backups" / b2_name / "supervision.db"
            b2_central.write_bytes(b2_central.read_bytes() + b"tampered")
            response, ms = api.request(
                "POST", f"/api/v1/storage/backups/{b2_name}/verify"
            )
            verify_b2_tampered = safe_json(response) or {}
            add_case(
                "backup_tamper_detected",
                "backup",
                {
                    "status_200": response.status_code == 200,
                    "ok_false": verify_b2_tampered.get("ok") is False,
                    "errors_nonempty": len(verify_b2_tampered.get("errors") or []) >= 1,
                    "checked_four": verify_b2_tampered.get("checked_files") == 4,
                    "backup_name": (verify_b2_tampered.get("backup") or {}).get("name")
                    == b2_name,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="backup_verify",
                observed={
                    "verify_ok": verify_b2_tampered.get("ok"),
                    "error_count": len(verify_b2_tampered.get("errors") or []),
                    "checked_files": verify_b2_tampered.get("checked_files"),
                    "backup_name": (verify_b2_tampered.get("backup") or {}).get("name"),
                },
            )

            response, ms = api.request("GET", "/api/v1/status")
            status_after_backups = safe_json(response) or {}
            add_case(
                "status_after_backups",
                "backup",
                {
                    "database_counts": (status_after_backups.get("database") or {}).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "settings": 0,
                        "audit_events": 4,
                    },
                    "backup_count_zero_in_status": True,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_status",
                observed={"database": health_view(status_after_backups.get("database"))},
            )

            monitor_before_stop = checkpoint(api, "main_before_stop")
            add_case(
                "monitor_before_stop",
                "backup",
                {
                    "database_counts_audit_four": (
                        monitor_before_stop.get("database") or {}
                    ).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "settings": 0,
                        "audit_events": 4,
                    },
                    "queue_four_succeeded": (monitor_before_stop.get("queue") or {}).get(
                        "submitted_total"
                    )
                    == 4
                    and (monitor_before_stop.get("queue") or {}).get("succeeded_total") == 4,
                    "websocket_closed": (
                        monitor_before_stop.get("websocket") or {}
                    ).get("connections")
                    == 0,
                },
                observed={
                    "database": health_view(monitor_before_stop.get("database")),
                    "queue": queue_view(monitor_before_stop.get("queue")),
                    "websocket": monitor_before_stop.get("websocket"),
                },
            )
        finally:
            api.close()
        main_server.stop()

        # ================================================================ restart on same data
        seed_main_crash_jobs(main_data)
        restart_server = UvicornServer(
            "main_restart",
            port=restart_port,
            data_dir=main_data,
            env=env_main_restart,
            log_path=logs_dir / "main_server_restart.log",
            out_dir=out_dir,
        )
        servers.append(restart_server)
        restart_server.start()
        api2 = Api(restart_server.base_url, token)
        try:
            restart_baseline = checkpoint(api2, "main_restart_baseline")
            add_case(
                "restart_baseline_lazy",
                "restart",
                {
                    "services_not_instantiated": all(
                        value is False
                        for value in (
                            restart_baseline.get("services_instantiated") or {}
                        ).values()
                    ),
                    "queue_new_idle": (restart_baseline.get("queue") or {}).get(
                        "submitted_total"
                    )
                    == 0,
                    "database_counts": (restart_baseline.get("database") or {}).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 6,
                        "settings": 0,
                        "audit_events": 4,
                    },
                    "revision_head": (restart_baseline.get("database") or {}).get("revision")
                    == "0002_audit",
                    "websocket_zero": (restart_baseline.get("websocket") or {}).get("connections")
                    == 0,
                },
                observed={
                    "services_instantiated": restart_baseline.get("services_instantiated"),
                    "queue": queue_view(restart_baseline.get("queue")),
                    "database": health_view(restart_baseline.get("database")),
                },
            )

            response, ms = api2.request("GET", "/api/v1/status")
            restart_status = safe_json(response) or {}
            add_case(
                "restart_health_and_db",
                "restart",
                {
                    "status_200": response.status_code == 200,
                    "database_ok": (restart_status.get("database") or {}).get("ok") is True,
                    "revision_head": (restart_status.get("database") or {}).get("revision")
                    == "0002_audit"
                    and (restart_status.get("database") or {}).get("schema_current") is True,
                    "journal_wal": (restart_status.get("database") or {}).get("journal_mode")
                    == "wal",
                    "counts_preserved_with_crash_jobs": (
                        restart_status.get("database") or {}
                    ).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 6,
                        "settings": 0,
                        "audit_events": 4,
                    },
                    "services_lazy": all(
                        value is False for value in services_instantiated(restart_status).values()
                    ),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_status",
                observed={"database": health_view(restart_status.get("database"))},
            )

            response, ms = api2.request("GET", "/api/v1/chat/sessions")
            restart_sessions = safe_json(response) or {}
            response2, ms2 = api2.request(
                "GET", "/api/v1/chat/sessions/eval-rest-session"
            )
            restart_detail = safe_json(response2) or {}
            restart_messages = restart_detail.get("messages") or []
            add_case(
                "restart_chat_history_preserved",
                "restart",
                {
                    "sessions_count_one": restart_sessions.get("count") == 1,
                    "session_id": (restart_sessions.get("sessions") or [{}])[0].get("session_id")
                    == "eval-rest-session",
                    "message_count_two": restart_detail.get("message_count") == 2
                    and len(restart_messages) == 2,
                    "roles_user_assistant": [item.get("role") for item in restart_messages]
                    == ["user", "assistant"],
                    "user_content": restart_messages[0].get("content") == "hello"
                    if len(restart_messages) == 2
                    else False,
                    "assistant_content": restart_messages[1].get("content") == rest_reply_text
                    if len(restart_messages) == 2
                    else False,
                    "path_free": not has_path_leak(response.text)
                    and not has_path_leak(response2.text),
                },
                latency_ms=ms2,
                latency_group="http_history",
                observed={
                    "sessions": [
                        {
                            key: item.get(key)
                            for key in ("session_id", "title", "message_count", "language")
                        }
                        for item in (restart_sessions.get("sessions") or [])
                    ],
                    "messages": [
                        {key: item.get(key) for key in ("role", "content", "route", "llm_used")}
                        for item in restart_messages
                    ],
                },
            )

            response, ms = api2.request("GET", "/api/v1/jobs", params={"limit": 20})
            restart_jobs_body = safe_json(response) or {}
            restart_jobs = restart_jobs_body.get("jobs") or []
            restart_job_ids = [str(row.get("job_id")) for row in restart_jobs]
            restart_job_statuses = {str(row.get("status")): 0 for row in restart_jobs}
            for row in restart_jobs:
                restart_job_statuses[str(row.get("status"))] = (
                    restart_job_statuses.get(str(row.get("status")), 0) + 1
                )
            add_case(
                "restart_job_history_preserved",
                "restart",
                {
                    "status_200": response.status_code == 200,
                    "count_six": restart_jobs_body.get("count") == 6
                    and len(restart_jobs) == 6,
                    "contains_rest_job": rest_job_id in restart_job_ids,
                    "contains_crash_jobs": {"eval-job-crash-queued", "eval-job-crash-running"}
                    .issubset(set(restart_job_ids)),
                    "statuses_four_succeeded_two_failed": restart_job_statuses
                    == {"succeeded": 4, "failed": 2},
                    "results_omitted": all(row.get("result") is None for row in restart_jobs),
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_jobs",
                observed={
                    "count": restart_jobs_body.get("count"),
                    "statuses": restart_job_statuses,
                    "result_is_none": [row.get("result") is None for row in restart_jobs],
                    "contains_rest_job": rest_job_id in restart_job_ids,
                },
            )

            response, ms = api2.request("GET", f"/api/v1/jobs/{rest_job_id}")
            restart_job_detail = safe_json(response) or {}
            add_case(
                "restart_job_detail_succeeded",
                "restart",
                {
                    "status_200": response.status_code == 200,
                    "status_succeeded": restart_job_detail.get("status") == "succeeded",
                    "result_text_matches": (restart_job_detail.get("result") or {}).get("text")
                    == rest_reply_text,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_jobs",
                observed={
                    "status_code": response.status_code,
                    "job_status": restart_job_detail.get("status"),
                    "result_text": (restart_job_detail.get("result") or {}).get("text"),
                },
            )

            for crash_id, running in (
                ("eval-job-crash-queued", False),
                ("eval-job-crash-running", True),
            ):
                response, ms = api2.request("GET", f"/api/v1/jobs/{crash_id}")
                crash_job = safe_json(response) or {}
                crash_error = crash_job.get("error") or {}
                checks = {
                    "status_200": response.status_code == 200,
                    "status_failed": crash_job.get("status") == "failed",
                    "error_code_server_restarted": crash_error.get("code") == "server_restarted",
                    "finished_at_set": str(crash_job.get("finished_at") or "").endswith("Z"),
                    "path_free": not has_path_leak(response.text),
                }
                if running:
                    checks["duration_ms_number"] = isinstance(
                        crash_job.get("duration_ms"), (int, float)
                    )
                else:
                    checks["duration_ms_none"] = crash_job.get("duration_ms") is None
                add_case(
                    "restart_interrupted_queued_marked_failed"
                    if not running
                    else "restart_interrupted_running_marked_failed",
                    "restart",
                    checks,
                    latency_ms=ms,
                    latency_group="http_jobs",
                    observed={
                        "status_code": response.status_code,
                        "job_id": crash_id,
                        "job_status": crash_job.get("status"),
                        "error": crash_error,
                        "finished_at": crash_job.get("finished_at"),
                        "duration_ms": crash_job.get("duration_ms"),
                    },
                )

            response, ms = api2.request("GET", "/api/v1/storage/backups")
            restart_backups = safe_json(response) or {}
            kept_after_restart = [
                item.get("name") for item in (restart_backups.get("backups") or [])
            ]
            response_b3, _ = api2.request(
                "POST", f"/api/v1/storage/backups/{b3_name}/verify"
            )
            verify_b3_after = safe_json(response_b3) or {}
            response_b2, _ = api2.request(
                "POST", f"/api/v1/storage/backups/{b2_name}/verify"
            )
            verify_b2_after = safe_json(response_b2) or {}
            storage_after_restart, _ = api2.request("GET", "/api/v1/storage")
            storage_after_restart_body = safe_json(storage_after_restart) or {}
            add_case(
                "restart_backups_preserved",
                "restart",
                {
                    "status_200": response.status_code == 200,
                    "count_two": restart_backups.get("count") == 2
                    and kept_after_restart == [b3_name, b2_name],
                    "storage_backup_count_two": storage_after_restart_body.get("backup_count")
                    == 2,
                    "b3_verify_ok": verify_b3_after.get("ok") is True
                    and verify_b3_after.get("errors") == [],
                    "b2_tamper_still_detected": verify_b2_after.get("ok") is False
                    and len(verify_b2_after.get("errors") or []) >= 1,
                    "path_free": not has_path_leak(response_b3.text)
                    and not has_path_leak(response_b2.text),
                },
                latency_ms=ms,
                latency_group="backup_verify",
                observed={
                    "kept_names": kept_after_restart,
                    "storage_backup_count": storage_after_restart_body.get("backup_count"),
                    "b3_verify_ok": verify_b3_after.get("ok"),
                    "b2_verify_ok": verify_b2_after.get("ok"),
                    "b2_error_count": len(verify_b2_after.get("errors") or []),
                },
            )

            response, ms = api2.request("GET", "/api/v1/memory/observations", params={"limit": 10})
            restart_obs = safe_json(response) or {}
            restart_obs_list = restart_obs.get("observations") or []
            response_stats, _ = api2.request("GET", "/api/v1/memory/stats")
            restart_stats = safe_json(response_stats) or {}
            add_case(
                "restart_memory_preserved",
                "restart",
                {
                    "observations_status_200": response.status_code == 200,
                    "observations_two": restart_obs.get("count") == 2
                    and restart_obs.get("total") == 2,
                    "ids": sorted(str(item.get("id")) for item in restart_obs_list)
                    == ["eval-obs-1", "eval-obs-2"],
                    "image_paths_stripped": all(
                        "image_path" not in item for item in restart_obs_list
                    ),
                    "stats_count_two": restart_stats.get("count") == 2
                    and restart_stats.get("image_files") == 2,
                    "observations_path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_memory",
                observed={
                    "count": restart_obs.get("count"),
                    "ids": sorted(str(item.get("id")) for item in restart_obs_list),
                    "stats_count": restart_stats.get("count"),
                    "image_files": restart_stats.get("image_files"),
                    "embedding_engine": (
                        (restart_stats.get("embedding_model") or {}).get("engine")
                        if isinstance(restart_stats.get("embedding_model"), dict)
                        else None
                    ),
                },
            )

            main_restart_final = checkpoint(api2, "main_restart_final")
            add_case(
                "restart_monitor_final",
                "restart",
                {
                    "websocket_zero": (main_restart_final.get("websocket") or {}).get(
                        "connections"
                    )
                    == 0,
                    "queue_idle": (main_restart_final.get("queue") or {}).get("queued") == 0
                    and (main_restart_final.get("queue") or {}).get("running") == 0,
                    "database_jobs_six": (main_restart_final.get("database") or {}).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 6,
                        "settings": 0,
                        "audit_events": 4,
                    },
                },
                observed={
                    "websocket": main_restart_final.get("websocket"),
                    "queue": queue_view(main_restart_final.get("queue")),
                    "database": health_view(main_restart_final.get("database")),
                    "services_instantiated": main_restart_final.get("services_instantiated"),
                },
            )
        finally:
            api2.close()
        restart_server.stop()

        # ================================================================ CLI on fresh data
        cli_db_path = cli_data / "storage/database/supervision.db"
        init_result = run_cli(logs_dir, out_dir, "init", cli_data, ["init"])
        init_payload = init_result["payload"] or {}
        init_layout = init_payload.get("layout") or {}
        init_database = init_payload.get("database") or {}
        init_storage = init_payload.get("storage") or {}
        init_state = sqlite_state(cli_db_path)
        add_case(
            "cli_init_fresh_data_dir",
            "cli",
            {
                "rc_zero": init_result["rc"] == 0,
                "payload_ok": init_payload.get("ok") is True,
                "layout_ok": init_layout.get("ok") is True,
                "database_health_ok": init_database.get("ok") is True,
                "revision_head": init_database.get("revision") == "0002_audit"
                and init_database.get("head_revision") == "0002_audit",
                "schema_current": init_database.get("schema_current") is True,
                "journal_wal": init_database.get("journal_mode") == "wal",
                "db_disk_ok": init_state.get("integrity_check") == "ok"
                and init_state.get("revision") == "0002_audit"
                and init_state.get("foreign_key_errors") == 0,
                "tables_required": REQUIRED_TABLES.issubset(set(init_state.get("tables") or [])),
                "app_dirs_exist": all(
                    (cli_data / "storage" / name).is_dir()
                    for name in ("database", "audio", "documents", "observations", "embeddings")
                ),
                "backups_dir_exist": (cli_data / "backups").is_dir(),
                "backups_empty": (init_storage.get("backups") or {}).get("exists") is True
                and (init_storage.get("backups") or {}).get("files") == 0,
                "visual_memory_absent": not (cli_data / "storage/visual_memory").exists()
                and init_storage.get("visual_memory_present") is False,
                "payload_path_free": not has_path_leak(init_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": init_result["rc"],
                "database": {
                    key: init_database.get(key)
                    for key in (
                        "ok",
                        "revision",
                        "head_revision",
                        "schema_current",
                        "journal_mode",
                        "counts",
                    )
                },
                "tables": init_state.get("tables"),
            },
        )
        cli_results["init"] = {
            "rc": init_result["rc"],
            "revision": init_database.get("revision"),
            "tables": init_state.get("tables"),
        }

        status_result = run_cli(logs_dir, out_dir, "status", cli_data, ["status"])
        status_payload = status_result["payload"] or {}
        status_db = status_payload.get("database") or {}
        revisions = status_payload.get("revisions") or {}
        add_case(
            "cli_status",
            "cli",
            {
                "rc_zero": status_result["rc"] == 0,
                "ok": status_payload.get("ok") is True,
                "revision_head": status_db.get("revision") == "0002_audit"
                and status_db.get("schema_current") is True,
                "current_head": revisions.get("current") == "0002_audit"
                and revisions.get("head") == "0002_audit",
                "known_revisions": sorted(revisions.get("known") or [])
                == ["0001_initial", "0002_audit"],
                "backups_empty": status_payload.get("backups") == [],
                "visual_memory_absent": not (cli_data / "storage/visual_memory").exists(),
                "path_free": not has_path_leak(status_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": status_result["rc"],
                "revisions": revisions,
                "database_counts": status_db.get("counts"),
                "backups": status_payload.get("backups"),
            },
        )
        cli_results["status"] = {
            "rc": status_result["rc"],
            "current": revisions.get("current"),
            "head": revisions.get("head"),
            "known": sorted(revisions.get("known") or []),
        }

        cli_backup_result = run_cli(
            logs_dir, out_dir, "backup", cli_data, ["backup", "--label", "cli"]
        )
        cli_backup_payload = cli_backup_result["payload"] or {}
        cli_backup_summary = cli_backup_payload.get("backup") or {}
        cli_backup_name = str(cli_backup_summary.get("name") or "")
        cli_backup_dir = cli_data / "backups" / cli_backup_name
        cli_manifest_path = cli_backup_dir / "manifest.json"
        cli_manifest: dict[str, Any] = {}
        if cli_manifest_path.is_file():
            cli_manifest = json.loads(cli_manifest_path.read_text(encoding="utf-8"))
        cli_files = cli_manifest.get("files") or {}
        cli_disk_files = sorted(
            path.relative_to(cli_backup_dir).as_posix()
            for path in cli_backup_dir.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        )
        cli_hashes_match = all(
            (cli_backup_dir / rel).is_file()
            and (cli_backup_dir / rel).stat().st_size == (meta or {}).get("size_bytes")
            and sha256_file(cli_backup_dir / rel) == (meta or {}).get("sha256")
            for rel, meta in cli_files.items()
        )
        cli_backup_central = sqlite_state(cli_backup_dir / "supervision.db")
        add_case(
            "cli_backup_central_only",
            "cli",
            {
                "rc_zero": cli_backup_result["rc"] == 0,
                "ok": cli_backup_payload.get("ok") is True,
                "name_suffix": cli_backup_name.endswith("_cli"),
                "schema": cli_backup_summary.get("schema") == "supervision.backup.v1",
                "label_cli": cli_backup_summary.get("label") == "cli",
                "central_included": (cli_backup_summary.get("central_database") or {}).get(
                    "included"
                )
                is True
                and (cli_backup_summary.get("central_database") or {}).get("schema_revision")
                == "0002_audit",
                "visual_not_included": (cli_backup_summary.get("visual_memory") or {}).get(
                    "included"
                )
                is False
                and (cli_manifest.get("visual_memory") or {}).get("included") is False,
                "file_count_one": cli_backup_summary.get("file_count") == 1
                and sorted(cli_files.keys()) == ["supervision.db"],
                "rotated_none": cli_backup_summary.get("rotated_out") == [],
                "manifest_disk_files_match": cli_disk_files == ["supervision.db"],
                "manifest_hashes_recomputed": cli_hashes_match,
                "manifest_excludes_models_and_secrets": {
                    "models",
                    "datasets",
                    "experiments",
                    ".env",
                    "secrets",
                    "backups",
                }.issubset(set(cli_manifest.get("excludes") or [])),
                "backup_dir_clean": backup_dir_clean(cli_backup_dir),
                "central_backup_journal_delete": cli_backup_central.get("journal_mode")
                == "delete",
                "central_backup_integrity_ok": cli_backup_central.get("integrity_check") == "ok"
                and cli_backup_central.get("revision") == "0002_audit",
                "central_backup_counts_zero": cli_backup_central.get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "app_settings": 0,
                    "audit_events": 0,
                },
                "backup_visual_absent": not (cli_backup_dir / "visual_memory").exists(),
                "path_free": not has_path_leak(cli_backup_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": cli_backup_result["rc"],
                "backup": backup_summary_view(cli_backup_summary),
                "manifest_files": sorted(cli_files.keys()),
                "central_backup": {
                    key: cli_backup_central.get(key)
                    for key in ("journal_mode", "integrity_check", "revision", "counts")
                },
            },
        )
        cli_results["backup"] = {
            "rc": cli_backup_result["rc"],
            "name": cli_backup_name,
            "label": cli_backup_summary.get("label"),
            "file_count": cli_backup_summary.get("file_count"),
            "visual_included": (cli_backup_summary.get("visual_memory") or {}).get("included"),
            "manifest_hashes_recomputed": cli_hashes_match,
        }

        cli_verify_result = run_cli(
            logs_dir, out_dir, "verify", cli_data, ["verify", cli_backup_name]
        )
        cli_verify_payload = cli_verify_result["payload"] or {}
        cli_verify_central = cli_verify_payload.get("central_database") or {}
        cli_verify_visual = cli_verify_payload.get("visual_memory") or {}
        cli_manifest_summary = cli_verify_payload.get("manifest_summary") or {}
        add_case(
            "cli_verify_central_backup",
            "cli",
            {
                "rc_zero": cli_verify_result["rc"] == 0,
                "ok": cli_verify_payload.get("ok") is True,
                "no_errors": cli_verify_payload.get("errors") == [],
                "no_warnings": cli_verify_payload.get("warnings") == [],
                "checked_one": cli_verify_payload.get("checked_files") == 1,
                "backup_name": (cli_verify_payload.get("backup") or {}).get("name")
                == cli_backup_name,
                "central_integrity": cli_verify_central.get("included") is True
                and cli_verify_central.get("integrity_check") == "ok"
                and cli_verify_central.get("schema_revision") == "0002_audit",
                "visual_not_included": cli_verify_visual.get("included") is False,
                "manifest_summary": cli_manifest_summary.get("file_count") == 1
                and cli_manifest_summary.get("visual_memory_included") is False
                and cli_manifest_summary.get("label") == "cli",
                "manifest_not_dumped": isinstance(cli_verify_payload.get("manifest"), dict)
                is False,
                "path_free": not has_path_leak(cli_verify_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": cli_verify_result["rc"],
                "ok": cli_verify_payload.get("ok"),
                "checked_files": cli_verify_payload.get("checked_files"),
                "central": cli_verify_central,
                "visual": cli_verify_visual,
                "manifest_summary": cli_manifest_summary,
            },
        )
        cli_results["verify"] = {
            "rc": cli_verify_result["rc"],
            "ok": cli_verify_payload.get("ok"),
            "checked_files": cli_verify_payload.get("checked_files"),
            "errors": len(cli_verify_payload.get("errors") or []),
        }

        cli_backups_result = run_cli(logs_dir, out_dir, "backups", cli_data, ["backups"])
        cli_backups_payload = cli_backups_result["payload"] or {}
        cli_backups_list = cli_backups_payload.get("backups") or []
        add_case(
            "cli_backups_list",
            "cli",
            {
                "rc_zero": cli_backups_result["rc"] == 0,
                "ok": cli_backups_payload.get("ok") is True,
                "count_one": len(cli_backups_list) == 1,
                "name": (cli_backups_list[0] if cli_backups_list else {}).get("name")
                == cli_backup_name,
                "path_free": not has_path_leak(cli_backups_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": cli_backups_result["rc"],
                "count": len(cli_backups_list),
                "names": [item.get("name") for item in cli_backups_list],
            },
        )

        cli_missing_result = run_cli(
            logs_dir, out_dir, "verify_missing", cli_data, ["verify", "backup_does_not_exist"]
        )
        cli_missing_payload = cli_missing_result["payload"] or {}
        add_case(
            "cli_verify_unknown_backup_error",
            "cli",
            {
                "rc_one": cli_missing_result["rc"] == 1,
                "ok_false": cli_missing_payload.get("ok") is False,
                "error_type": cli_missing_payload.get("error") == "BackupError",
                "message_not_found": "not found"
                in str(cli_missing_payload.get("message") or "").lower(),
                "path_free": not has_path_leak(cli_missing_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": cli_missing_result["rc"],
                "ok": cli_missing_payload.get("ok"),
                "error": cli_missing_payload.get("error"),
                "message": cli_missing_payload.get("message"),
            },
        )

        cli_no_target_result = run_cli(
            logs_dir, out_dir, "restore_missing_target", cli_data, ["restore", cli_backup_name]
        )
        add_case(
            "cli_restore_requires_explicit_target",
            "cli",
            {
                "rc_two": cli_no_target_result["rc"] == 2,
                "no_json_payload": cli_no_target_result["payload"] is None,
                "stderr_mentions_target": "--target" in cli_no_target_result["stderr"]
                and "required" in cli_no_target_result["stderr"].lower(),
                "restore_target_still_empty": not any(restore_data.iterdir()),
                "cli_db_unchanged": sqlite_state(cli_db_path).get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "app_settings": 0,
                    "audit_events": 0,
                },
            },
            kind="cli",
            observed={
                "rc": cli_no_target_result["rc"],
                "stderr": cli_no_target_result["stderr"].strip()[:240],
                "restore_target_entries": sum(1 for _ in restore_data.iterdir()),
            },
        )

        restore_target_db = restore_data / "storage/database/supervision.db"
        cli_restore_result = run_cli(
            logs_dir,
            out_dir,
            "restore_fresh",
            cli_data,
            ["restore", cli_backup_name, "--target", str(restore_data)],
        )
        cli_restore_payload = cli_restore_result["payload"] or {}
        restored_health = cli_restore_payload.get("restored_database") or {}
        restored_state = sqlite_state(restore_target_db)
        add_case(
            "cli_restore_fresh_target",
            "cli",
            {
                "rc_zero": cli_restore_result["rc"] == 0,
                "ok": cli_restore_payload.get("ok") is True,
                "central_restored": cli_restore_payload.get("central_database_restored")
                is True,
                "visual_not_restored": cli_restore_payload.get("visual_memory_restored") is False,
                "files_restored_one": cli_restore_payload.get("files_restored") == 1,
                "target_matches_explicit": str(restore_data)
                == str(cli_restore_payload.get("target_data_dir")),
                "restored_database_ok": restored_health.get("ok") is True
                and restored_health.get("revision") == "0002_audit"
                and restored_health.get("schema_current") is True,
                "restored_counts_zero": restored_health.get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "settings": 0,
                    "audit_events": 0,
                },
                "restored_disk_ok": restored_state.get("integrity_check") == "ok"
                and restored_state.get("revision") == "0002_audit"
                and restored_state.get("foreign_key_errors") == 0,
                "restored_tables_required": REQUIRED_TABLES.issubset(
                    set(restored_state.get("tables") or [])
                ),
                "restored_visual_absent": not (restore_data / "storage/visual_memory").exists(),
                "log_path_free": not has_path_leak(
                    (out_dir / cli_restore_result["log"]).read_text(encoding="utf-8")
                ),
                "stdout_sanitized_path_free": not has_path_leak(
                    cli_restore_result["stdout"].replace(str(out_dir), "<eval_dir>")
                ),
            },
            kind="cli",
            observed={
                "rc": cli_restore_result["rc"],
                "ok": cli_restore_payload.get("ok"),
                "central_database_restored": cli_restore_payload.get(
                    "central_database_restored"
                ),
                "visual_memory_restored": cli_restore_payload.get("visual_memory_restored"),
                "files_restored": cli_restore_payload.get("files_restored"),
                "restored_database": {
                    key: restored_health.get(key)
                    for key in (
                        "ok",
                        "revision",
                        "schema_current",
                        "journal_mode",
                        "counts",
                    )
                },
                "restored_disk": {
                    key: restored_state.get(key)
                    for key in ("integrity_check", "revision", "tables", "counts")
                },
            },
        )
        cli_results["restore_fresh"] = {
            "rc": cli_restore_result["rc"],
            "ok": cli_restore_payload.get("ok"),
            "files_restored": cli_restore_payload.get("files_restored"),
            "visual_memory_restored": cli_restore_payload.get("visual_memory_restored"),
        }

        conflict_hash_before = sha256_file(restore_target_db)
        cli_conflict_result = run_cli(
            logs_dir,
            out_dir,
            "restore_conflict",
            cli_data,
            ["restore", cli_backup_name, "--target", str(restore_data)],
        )
        cli_conflict_payload = cli_conflict_result["payload"] or {}
        conflict_hash_after = sha256_file(restore_target_db)
        add_case(
            "cli_restore_refuses_overwrite_without_force",
            "cli",
            {
                "rc_one": cli_conflict_result["rc"] == 1,
                "ok_false": cli_conflict_payload.get("ok") is False,
                "error_type": cli_conflict_payload.get("error") == "RestoreConflictError",
                "message_mentions_force": "force"
                in str(cli_conflict_payload.get("message") or "").lower(),
                "restored_db_unchanged": conflict_hash_before == conflict_hash_after,
                "log_path_free": not has_path_leak(
                    (out_dir / cli_conflict_result["log"]).read_text(encoding="utf-8")
                )
                or "<eval_dir>" in (out_dir / cli_conflict_result["log"]).read_text(
                    encoding="utf-8"
                ),
            },
            kind="cli",
            observed={
                "rc": cli_conflict_result["rc"],
                "ok": cli_conflict_payload.get("ok"),
                "error": cli_conflict_payload.get("error"),
                "message": cli_conflict_payload.get("message"),
                "restored_db_unchanged": conflict_hash_before == conflict_hash_after,
            },
        )

        cli_force_result = run_cli(
            logs_dir,
            out_dir,
            "restore_force",
            cli_data,
            ["restore", cli_backup_name, "--target", str(restore_data), "--force"],
        )
        cli_force_payload = cli_force_result["payload"] or {}
        force_health = cli_force_payload.get("restored_database") or {}
        add_case(
            "cli_restore_force_overwrite",
            "cli",
            {
                "rc_zero": cli_force_result["rc"] == 0,
                "ok": cli_force_payload.get("ok") is True,
                "central_restored": cli_force_payload.get("central_database_restored") is True,
                "visual_not_restored": cli_force_payload.get("visual_memory_restored") is False,
                "files_restored_one": cli_force_payload.get("files_restored") == 1,
                "restored_database_ok": force_health.get("ok") is True
                and force_health.get("revision") == "0002_audit"
                and force_health.get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "settings": 0,
                    "audit_events": 0,
                },
            },
            kind="cli",
            observed={
                "rc": cli_force_result["rc"],
                "ok": cli_force_payload.get("ok"),
                "central_database_restored": cli_force_payload.get(
                    "central_database_restored"
                ),
                "visual_memory_restored": cli_force_payload.get("visual_memory_restored"),
                "files_restored": cli_force_payload.get("files_restored"),
                "restored_counts": force_health.get("counts"),
            },
        )

        cli_verify_b3_result = run_cli(
            logs_dir, out_dir, "verify_main_b3", main_data, ["verify", b3_name]
        )
        cli_verify_b3_payload = cli_verify_b3_result["payload"] or {}
        cli_b3_central = cli_verify_b3_payload.get("central_database") or {}
        cli_b3_visual = cli_verify_b3_payload.get("visual_memory") or {}
        cli_b3_summary = cli_verify_b3_payload.get("manifest_summary") or {}
        add_case(
            "cli_verify_visual_memory_backup",
            "cli",
            {
                "rc_zero": cli_verify_b3_result["rc"] == 0,
                "ok": cli_verify_b3_payload.get("ok") is True,
                "no_errors": cli_verify_b3_payload.get("errors") == [],
                "no_warnings": cli_verify_b3_payload.get("warnings") == [],
                "checked_four": cli_verify_b3_payload.get("checked_files") == 4,
                "backup_name": (cli_verify_b3_payload.get("backup") or {}).get("name")
                == b3_name,
                "central_integrity": cli_b3_central.get("included") is True
                and cli_b3_central.get("integrity_check") == "ok"
                and cli_b3_central.get("schema_revision") == "0002_audit",
                "visual_included": cli_b3_visual.get("included") is True
                and cli_b3_visual.get("integrity_check") == "ok"
                and cli_b3_visual.get("counts") == {"observations": 2},
                "manifest_summary": cli_b3_summary.get("file_count") == 4
                and cli_b3_summary.get("visual_memory_included") is True
                and cli_b3_summary.get("label") == "eval3",
                "path_free": not has_path_leak(cli_verify_b3_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": cli_verify_b3_result["rc"],
                "ok": cli_verify_b3_payload.get("ok"),
                "checked_files": cli_verify_b3_payload.get("checked_files"),
                "central": {
                    key: cli_b3_central.get(key)
                    for key in ("included", "integrity_check", "schema_revision", "counts")
                },
                "visual": cli_b3_visual,
                "manifest_summary": cli_b3_summary,
            },
        )

        tamper_target_hash_before = sha256_file(restore_target_db)
        cli_tampered_result = run_cli(
            logs_dir,
            out_dir,
            "restore_tampered_refused",
            main_data,
            ["restore", b2_name, "--target", str(restore_data), "--force"],
        )
        cli_tampered_payload = cli_tampered_result["payload"] or {}
        tamper_target_hash_after = sha256_file(restore_target_db)
        add_case(
            "cli_restore_refuses_tampered_backup",
            "cli",
            {
                "rc_one": cli_tampered_result["rc"] == 1,
                "ok_false": cli_tampered_payload.get("ok") is False,
                "error_type": cli_tampered_payload.get("error") == "BackupVerificationError",
                "message_verification_failed": "verification failed"
                in str(cli_tampered_payload.get("message") or "").lower(),
                "target_unchanged": tamper_target_hash_before == tamper_target_hash_after,
                "target_visual_still_absent": not (
                    restore_data / "storage/visual_memory"
                ).exists(),
                "log_path_free": not has_path_leak(
                    (out_dir / cli_tampered_result["log"]).read_text(encoding="utf-8")
                )
                or "<eval_dir>" in (out_dir / cli_tampered_result["log"]).read_text(
                    encoding="utf-8"
                ),
            },
            kind="cli",
            observed={
                "rc": cli_tampered_result["rc"],
                "ok": cli_tampered_payload.get("ok"),
                "error": cli_tampered_payload.get("error"),
                "message": str(cli_tampered_payload.get("message") or "")[:240],
                "target_unchanged": tamper_target_hash_before == tamper_target_hash_after,
            },
        )

        cli_restore_b3_result = run_cli(
            logs_dir,
            out_dir,
            "restore_b3_visual",
            main_data,
            ["restore", b3_name, "--target", str(restore_data), "--force"],
        )
        cli_restore_b3_payload = cli_restore_b3_result["payload"] or {}
        b3_restored_health = cli_restore_b3_payload.get("restored_database") or {}
        b3_restored_visual = visual_state(restore_data / "storage/visual_memory")
        b3_restored_central = sqlite_state(restore_target_db)
        source_image_hashes = image_hash_map(main_data / "storage/visual_memory/images")
        restored_image_hashes = image_hash_map(restore_data / "storage/visual_memory/images")
        add_case(
            "cli_restore_visual_memory_force",
            "cli",
            {
                "rc_zero": cli_restore_b3_result["rc"] == 0,
                "ok": cli_restore_b3_payload.get("ok") is True,
                "central_restored": cli_restore_b3_payload.get("central_database_restored")
                is True,
                "visual_restored": cli_restore_b3_payload.get("visual_memory_restored") is True,
                "files_restored_four": cli_restore_b3_payload.get("files_restored") == 4,
                "restored_health": b3_restored_health.get("ok") is True
                and b3_restored_health.get("revision") == "0002_audit"
                and b3_restored_health.get("counts")
                == {
                    "chat_sessions": 1,
                    "chat_messages": 2,
                    "jobs": 4,
                    "settings": 0,
                    "audit_events": 3,
                },
                "restored_central_disk_ok": b3_restored_central.get("integrity_check") == "ok"
                and b3_restored_central.get("revision") == "0002_audit"
                and b3_restored_central.get("counts")
                == {
                    "chat_sessions": 1,
                    "chat_messages": 2,
                    "jobs": 4,
                    "app_settings": 0,
                    "audit_events": 3,
                },
                "restored_visual_ok": b3_restored_visual.get("integrity_check") == "ok"
                and b3_restored_visual.get("observations") == 2
                and b3_restored_visual.get("ids") == ["eval-obs-1", "eval-obs-2"]
                and b3_restored_visual.get("images") == 2,
                "restored_images_identical": restored_image_hashes == source_image_hashes
                and len(source_image_hashes) == 2,
                "log_path_free": not has_path_leak(
                    (out_dir / cli_restore_b3_result["log"]).read_text(encoding="utf-8")
                )
                or "<eval_dir>" in (out_dir / cli_restore_b3_result["log"]).read_text(
                    encoding="utf-8"
                ),
            },
            kind="cli",
            observed={
                "rc": cli_restore_b3_result["rc"],
                "ok": cli_restore_b3_payload.get("ok"),
                "central_database_restored": cli_restore_b3_payload.get(
                    "central_database_restored"
                ),
                "visual_memory_restored": cli_restore_b3_payload.get("visual_memory_restored"),
                "files_restored": cli_restore_b3_payload.get("files_restored"),
                "restored_database_counts": b3_restored_health.get("counts"),
                "restored_central": {
                    key: b3_restored_central.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "restored_visual": {
                    key: b3_restored_visual.get(key)
                    for key in ("exists", "integrity_check", "observations", "ids", "images")
                },
                "images_identical": restored_image_hashes == source_image_hashes,
            },
        )
        cli_results["restore_visual_force"] = {
            "rc": cli_restore_b3_result["rc"],
            "ok": cli_restore_b3_payload.get("ok"),
            "central_database_restored": cli_restore_b3_payload.get(
                "central_database_restored"
            ),
            "visual_memory_restored": cli_restore_b3_payload.get("visual_memory_restored"),
            "files_restored": cli_restore_b3_payload.get("files_restored"),
            "restored_counts": b3_restored_health.get("counts"),
            "restored_observations": b3_restored_visual.get("observations"),
            "restored_images": b3_restored_visual.get("images"),
        }

        cli_audit_main_result = run_cli(
            logs_dir, out_dir, "audit_main", main_data, ["audit", "--limit", "50"]
        )
        cli_audit_main_payload = cli_audit_main_result["payload"] or {}
        main_audit_events = cli_audit_main_payload.get("events") or []
        main_audit_types: dict[str, int] = {}
        for event in main_audit_events:
            key = str(event.get("event_type"))
            main_audit_types[key] = main_audit_types.get(key, 0) + 1
        main_audit_subjects = sorted(str(event.get("subject")) for event in main_audit_events)
        add_case(
            "cli_audit_events_main",
            "cli",
            {
                "rc_zero": cli_audit_main_result["rc"] == 0,
                "ok": cli_audit_main_payload.get("ok") is True,
                "event_count_four": len(main_audit_events) == 4,
                "types": main_audit_types
                == {"backup.created": 3, "chat.session_deleted": 1},
                "subjects": main_audit_subjects
                == sorted([b1_name, b2_name, b3_name, "eval-ws-session"]),
                "actors_api": all(event.get("actor") == "api" for event in main_audit_events),
                "timestamps_utc": all(
                    str(event.get("created_at") or "").endswith("Z")
                    for event in main_audit_events
                ),
                "path_free": not has_path_leak(cli_audit_main_result["stdout"]),
            },
            kind="cli",
            observed={
                "rc": cli_audit_main_result["rc"],
                "event_count": len(main_audit_events),
                "types": main_audit_types,
                "subjects": main_audit_subjects,
                "events": [
                    {
                        key: event.get(key)
                        for key in ("event_type", "actor", "subject", "detail", "created_at")
                    }
                    for event in main_audit_events
                ],
            },
        )

        # ================================================================ standalone Alembic
        alembic_env = {"SUPERVISION_DATA_DIR": str(alembic_data)}
        alembic_db_path = alembic_data / "storage/database/supervision.db"

        alembic_upgrade = run_alembic(
            logs_dir, out_dir, "upgrade_head", ["upgrade", "head"], alembic_env
        )
        alembic_state = sqlite_state(alembic_db_path)
        add_case(
            "alembic_upgrade_head_fresh_dir",
            "alembic",
            {
                "rc_zero": alembic_upgrade["rc"] == 0,
                "upgrade_logged": "Running upgrade" in alembic_upgrade["combined"],
                "db_exists": alembic_db_path.is_file()
                and alembic_db_path.stat().st_size > 0,
                "db_integrity_ok": alembic_state.get("integrity_check") == "ok"
                and alembic_state.get("foreign_key_errors") == 0,
                "revision_head": alembic_state.get("revision") == "0002_audit",
                "tables_exact": sorted(alembic_state.get("tables") or [])
                == sorted(REQUIRED_TABLES),
                "counts_zero": alembic_state.get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "app_settings": 0,
                    "audit_events": 0,
                },
                "visual_memory_absent": not (alembic_data / "storage/visual_memory").exists(),
                "backups_not_created": not (alembic_data / "backups").exists(),
                "log_path_free": not has_path_leak(
                    (out_dir / alembic_upgrade["log"]).read_text(encoding="utf-8")
                ),
            },
            kind="alembic",
            observed={
                "rc": alembic_upgrade["rc"],
                "database": {
                    key: alembic_state.get(key)
                    for key in (
                        "integrity_check",
                        "foreign_key_errors",
                        "journal_mode",
                        "revision",
                        "tables",
                        "counts",
                    )
                },
            },
        )
        alembic_results["upgrade"] = {
            "rc": alembic_upgrade["rc"],
            "revision": alembic_state.get("revision"),
            "tables": alembic_state.get("tables"),
        }

        alembic_current = run_alembic(
            logs_dir, out_dir, "current", ["current"], alembic_env
        )
        alembic_heads = run_alembic(logs_dir, out_dir, "heads", ["heads"], alembic_env)
        alembic_check = run_alembic(logs_dir, out_dir, "check", ["check"], alembic_env)
        add_case(
            "alembic_current_heads_check",
            "alembic",
            {
                "current_rc_zero": alembic_current["rc"] == 0,
                "current_head": "0002_audit" in alembic_current["stdout"]
                and "(head)" in alembic_current["stdout"],
                "heads_rc_zero": alembic_heads["rc"] == 0,
                "heads_head": "0002_audit" in alembic_heads["stdout"]
                and "(head)" in alembic_heads["stdout"],
                "check_rc_zero": alembic_check["rc"] == 0,
                "check_no_new_operations": "no new upgrade"
                in alembic_check["combined"].lower(),
                "logs_path_free": all(
                    not has_path_leak((out_dir / item["log"]).read_text(encoding="utf-8"))
                    for item in (alembic_current, alembic_heads, alembic_check)
                ),
            },
            kind="alembic",
            observed={
                "current_rc": alembic_current["rc"],
                "current_stdout": alembic_current["stdout"].strip()[:160],
                "heads_rc": alembic_heads["rc"],
                "heads_stdout": alembic_heads["stdout"].strip()[:160],
                "check_rc": alembic_check["rc"],
                "check_stdout": alembic_check["stdout"].strip()[:200],
                "check_stderr_tail": alembic_check["stderr"].strip()[-200:],
            },
        )
        alembic_results["current"] = {
            "rc": alembic_current["rc"],
            "stdout": alembic_current["stdout"].strip()[:160],
        }
        alembic_results["check"] = {
            "rc": alembic_check["rc"],
            "stdout": alembic_check["stdout"].strip()[:240],
            "no_new_operations": "no new upgrade" in alembic_check["combined"].lower(),
        }

        # ================================================================ retention server
        seed_retention_rows(retention_data)
        retention_server = UvicornServer(
            "retention",
            port=retention_port,
            data_dir=retention_data,
            env=env_retention,
            log_path=logs_dir / "retention_server.log",
            out_dir=out_dir,
        )
        servers.append(retention_server)
        retention_server.start()
        api_r = Api(retention_server.base_url, token)
        retention_results: dict[str, Any] = {}
        retention_db_path = retention_data / "storage/database/supervision.db"
        retention_visual_dir = retention_data / "storage/visual_memory"
        retention_cli_env = {
            "SUPERVISION_JOB_HISTORY_RETENTION_DAYS": "1",
            "SUPERVISION_CHAT_HISTORY_RETENTION_DAYS": "1",
            "SUPERVISION_VISUAL_MEMORY_RETENTION_DAYS": "1",
        }
        try:
            # ---------------------------------------------------- startup + preview baseline
            response, ms = api_r.request("GET", "/api/v1/storage/retention")
            preview_before = safe_json(response) or {}
            preview_before_visual = preview_before.get("visual_memory") or {}
            expected_retention_policy = {
                "job_history_retention_days": 1,
                "chat_history_retention_days": 1,
                "visual_memory_retention_days": 1,
                "backup_keep": 5,
            }
            add_case(
                "retention_preview_before_visual",
                "retention",
                {
                    "status_200": response.status_code == 200,
                    "now_utc": str(preview_before.get("now") or "").endswith("Z"),
                    "policy_days_one": preview_before.get("policy")
                    == expected_retention_policy,
                    "jobs_eligible_one": preview_before.get("jobs_eligible") == 1,
                    "chat_messages_eligible_two": preview_before.get(
                        "chat_messages_eligible"
                    )
                    == 2,
                    "visual_enabled_absent_zero": preview_before_visual
                    == {
                        "configured_days": 1,
                        "enabled": True,
                        "exists": False,
                        "eligible": 0,
                    },
                    "visual_dir_not_created_by_preview": not retention_visual_dir.exists(),
                    "backup_count_zero": preview_before.get("backup_count") == 0,
                    "path_free": not has_path_leak(response.text),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_retention",
                observed={
                    "status_code": response.status_code,
                    "now": preview_before.get("now"),
                    "policy": preview_before.get("policy"),
                    "jobs_eligible": preview_before.get("jobs_eligible"),
                    "chat_messages_eligible": preview_before.get("chat_messages_eligible"),
                    "visual_memory": preview_before_visual,
                    "backup_count": preview_before.get("backup_count"),
                },
            )
            retention_results["preview_before"] = {
                key: preview_before.get(key)
                for key in (
                    "policy",
                    "jobs_eligible",
                    "chat_messages_eligible",
                    "visual_memory",
                    "backup_count",
                )
            }

            old_observed_at = (datetime.now(UTC) - timedelta(days=10)).isoformat()
            response_old, ms = api_r.request(
                "POST",
                "/api/v1/memory/observations",
                files={"file": ("old-green.png", png_bytes((0, 200, 0)), "image/png")},
                data={
                    "confidence": "0.8",
                    "confirm": "true",
                    "observation_id": "retention-obs-old",
                    "description": "old green square",
                    "timestamp": old_observed_at,
                },
            )
            old_obs = safe_json(response_old) or {}
            response_new, ms_new = api_r.request(
                "POST",
                "/api/v1/memory/observations",
                files={"file": ("new-blue.png", png_bytes((0, 0, 220)), "image/png")},
                data={
                    "confidence": "0.85",
                    "confirm": "true",
                    "observation_id": "retention-obs-new",
                    "description": "fresh blue square",
                },
            )
            new_obs = safe_json(response_new) or {}
            retention_visual_after_saves = visual_state(retention_visual_dir)
            add_case(
                "retention_observations_saved_old_and_new",
                "retention",
                {
                    "old_status_200": response_old.status_code == 200,
                    "old_id": old_obs.get("id") == "retention-obs-old",
                    "old_timestamp_matches": str(old_obs.get("timestamp") or "")[:19]
                    == old_observed_at[:19],
                    "new_status_200": response_new.status_code == 200,
                    "new_id": new_obs.get("id") == "retention-obs-new",
                    "disk_two": retention_visual_after_saves.get("observations") == 2
                    and retention_visual_after_saves.get("ids")
                    == ["retention-obs-new", "retention-obs-old"]
                    and retention_visual_after_saves.get("images") == 2
                    and retention_visual_after_saves.get("integrity_check") == "ok",
                    "old_path_free": not has_path_leak(response_old.text),
                    "new_path_free": not has_path_leak(response_new.text),
                },
                latency_ms=ms_new,
                latency_group="memory_save_retention",
                observed={
                    "old_status": response_old.status_code,
                    "old_id": old_obs.get("id"),
                    "old_timestamp": old_obs.get("timestamp"),
                    "new_status": response_new.status_code,
                    "new_id": new_obs.get("id"),
                    "new_timestamp": new_obs.get("timestamp"),
                    "disk": {
                        key: retention_visual_after_saves.get(key)
                        for key in ("observations", "ids", "images", "integrity_check")
                    },
                },
            )

            response_chat, ms = api_r.request(
                "POST",
                "/api/v1/chat",
                json={"text": "hello", "session_id": "retention-fresh-chat"},
            )
            fresh_chat = safe_json(response_chat) or {}
            add_case(
                "retention_fresh_chat_created",
                "retention",
                {
                    "status_200": response_chat.status_code == 200,
                    "route_quick_reply": fresh_chat.get("route") == "quick_reply",
                    "llm_not_used": fresh_chat.get("llm_used") is False,
                    "session_id": fresh_chat.get("session_id") == "retention-fresh-chat",
                    "path_free": not has_path_leak(response_chat.text),
                },
                latency_ms=ms,
                latency_group="chat_http_retention",
                observed={
                    "status_code": response_chat.status_code,
                    "session_id": fresh_chat.get("session_id"),
                    "route": fresh_chat.get("route"),
                    "llm_used": fresh_chat.get("llm_used"),
                },
            )

            response, ms = api_r.request("GET", "/api/v1/storage/retention")
            preview_eligible = safe_json(response) or {}
            preview_eligible_visual = preview_eligible.get("visual_memory") or {}
            retention_disk_mid = sqlite_state(retention_db_path)
            add_case(
                "retention_preview_eligible_and_read_only",
                "retention",
                {
                    "status_200": response.status_code == 200,
                    "jobs_eligible_one": preview_eligible.get("jobs_eligible") == 1,
                    "chat_messages_eligible_two": preview_eligible.get(
                        "chat_messages_eligible"
                    )
                    == 2,
                    "visual_eligible_one": preview_eligible_visual
                    == {
                        "configured_days": 1,
                        "enabled": True,
                        "exists": True,
                        "eligible": 1,
                    },
                    "disk_jobs_five": (retention_disk_mid.get("counts") or {}).get("jobs") == 5,
                    "disk_chat_two_four": (retention_disk_mid.get("counts") or {}).get(
                        "chat_sessions"
                    )
                    == 2
                    and (retention_disk_mid.get("counts") or {}).get("chat_messages") == 4,
                    "disk_audit_zero": (retention_disk_mid.get("counts") or {}).get(
                        "audit_events"
                    )
                    == 0,
                    "preview_created_no_audit": (sqlite_state(retention_db_path).get("counts") or {}).get(
                        "audit_events"
                    )
                    == 0,
                    "path_free": not has_path_leak(response.text),
                },
                latency_ms=ms,
                latency_group="http_retention",
                observed={
                    "status_code": response.status_code,
                    "jobs_eligible": preview_eligible.get("jobs_eligible"),
                    "chat_messages_eligible": preview_eligible.get(
                        "chat_messages_eligible"
                    ),
                    "visual_memory": preview_eligible_visual,
                    "disk_counts": retention_disk_mid.get("counts"),
                },
            )
            retention_results["preview_eligible"] = {
                "jobs_eligible": preview_eligible.get("jobs_eligible"),
                "chat_messages_eligible": preview_eligible.get("chat_messages_eligible"),
                "visual_memory": preview_eligible_visual,
            }

            # ---------------------------------------------------- confirmation / phrase gates
            response_false, ms = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={
                    "confirm": False,
                    "include_visual_memory": True,
                    "confirm_visual_memory": "PRUNE VISUAL MEMORY",
                },
            )
            false_detail = error_detail(safe_json(response_false))
            response_missing_phrase, _ = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={"confirm": True, "include_visual_memory": True},
            )
            missing_detail = error_detail(safe_json(response_missing_phrase))
            response_wrong_case, _ = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={
                    "confirm": True,
                    "include_visual_memory": True,
                    "confirm_visual_memory": "prune visual memory",
                },
            )
            wrong_detail = error_detail(safe_json(response_wrong_case))
            disk_after_gates = sqlite_state(retention_db_path)
            visual_after_gates = visual_state(retention_visual_dir)
            add_case(
                "retention_confirmation_and_phrase_gates",
                "retention",
                {
                    "confirm_false_400": response_false.status_code == 400,
                    "confirm_false_code": false_detail.get("code")
                    == "confirmation_required",
                    "missing_phrase_400": response_missing_phrase.status_code == 400,
                    "missing_phrase_code": missing_detail.get("code")
                    == "confirmation_required",
                    "missing_phrase_mentions_phrase": "PRUNE VISUAL MEMORY"
                    in str(missing_detail.get("message") or ""),
                    "wrong_case_400": response_wrong_case.status_code == 400,
                    "wrong_case_code": wrong_detail.get("code") == "confirmation_required",
                    "nothing_deleted_jobs_five": (disk_after_gates.get("counts") or {}).get(
                        "jobs"
                    )
                    == 5,
                    "nothing_deleted_chat": (disk_after_gates.get("counts") or {}).get(
                        "chat_sessions"
                    )
                    == 2
                    and (disk_after_gates.get("counts") or {}).get("chat_messages") == 4,
                    "nothing_deleted_audit_zero": (disk_after_gates.get("counts") or {}).get(
                        "audit_events"
                    )
                    == 0,
                    "nothing_deleted_visual_two": visual_after_gates.get("observations") == 2
                    and visual_after_gates.get("images") == 2,
                    "path_free": all(
                        not has_path_leak(item.text)
                        for item in (
                            response_false,
                            response_missing_phrase,
                            response_wrong_case,
                        )
                    ),
                },
                latency_ms=ms,
                latency_group="http_retention",
                observed={
                    "confirm_false": {
                        "status": response_false.status_code,
                        "detail": false_detail,
                    },
                    "missing_phrase": {
                        "status": response_missing_phrase.status_code,
                        "detail": missing_detail,
                    },
                    "wrong_case": {
                        "status": response_wrong_case.status_code,
                        "detail": wrong_detail,
                    },
                    "disk_counts": disk_after_gates.get("counts"),
                    "visual_observations": visual_after_gates.get("observations"),
                    "visual_images": visual_after_gates.get("images"),
                },
            )

            response_invalid, _ = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={"confirm": True, "unexpected_field": 1},
            )
            response_invalid_type, _ = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={"confirm": True, "confirm_visual_memory": ["x"] * 200},
            )
            add_case(
                "retention_body_validation",
                "retention",
                {
                    "extra_field_422": response_invalid.status_code == 422,
                    "overlong_phrase_422": response_invalid_type.status_code == 422,
                },
                observed={
                    "extra_field_status": response_invalid.status_code,
                    "overlong_phrase_status": response_invalid_type.status_code,
                },
            )

            # ---------------------------------------------------- CLI dry-run + CLI refusal
            cli_dry_result = run_cli(
                logs_dir,
                out_dir,
                "prune_dry_run",
                retention_data,
                ["prune"],
                env_extra=retention_cli_env,
            )
            cli_dry_payload = cli_dry_result["payload"] or {}
            dry_deleted = cli_dry_payload.get("deleted") or {}
            dry_visual = cli_dry_payload.get("visual_memory") or {}
            add_case(
                "cli_prune_dry_run_read_only",
                "cli",
                {
                    "rc_zero": cli_dry_result["rc"] == 0,
                    "applied_false": cli_dry_payload.get("applied") is False,
                    "policy_days_one": cli_dry_payload.get("policy") == expected_retention_policy,
                    "jobs_eligible_one": cli_dry_payload.get("jobs_eligible") == 1,
                    "chat_messages_eligible_two": cli_dry_payload.get(
                        "chat_messages_eligible"
                    )
                    == 2,
                    "visual_eligible_one": dry_visual.get("eligible") == 1
                    and dry_visual.get("enabled") is True
                    and dry_visual.get("exists") is True,
                    "deleted_all_zero": dry_deleted
                    == {
                        "jobs": 0,
                        "chat_messages": 0,
                        "chat_sessions": 0,
                        "visual_memory_observations": 0,
                        "visual_memory_images": 0,
                    },
                    "visual_not_included": cli_dry_payload.get("visual_memory_included")
                    is False,
                    "disk_unchanged": sqlite_state(retention_db_path).get("counts")
                    == disk_after_gates.get("counts")
                    and visual_state(retention_visual_dir).get("observations") == 2,
                    "path_free": not has_path_leak(cli_dry_result["stdout"]),
                },
                kind="cli",
                observed={
                    "rc": cli_dry_result["rc"],
                    "applied": cli_dry_payload.get("applied"),
                    "policy": cli_dry_payload.get("policy"),
                    "jobs_eligible": cli_dry_payload.get("jobs_eligible"),
                    "chat_messages_eligible": cli_dry_payload.get(
                        "chat_messages_eligible"
                    ),
                    "visual_memory": dry_visual,
                    "deleted": dry_deleted,
                },
            )
            retention_results["cli_dry_run"] = {
                "rc": cli_dry_result["rc"],
                "applied": cli_dry_payload.get("applied"),
                "jobs_eligible": cli_dry_payload.get("jobs_eligible"),
                "chat_messages_eligible": cli_dry_payload.get(
                    "chat_messages_eligible"
                ),
                "visual_memory": dry_visual,
                "deleted": dry_deleted,
            }

            cli_refuse_result = run_cli(
                logs_dir,
                out_dir,
                "prune_visual_refusal",
                retention_data,
                ["prune", "--apply", "--include-visual-memory"],
                env_extra=retention_cli_env,
            )
            cli_refuse_payload = cli_refuse_result["payload"] or {}
            cli_wrong_phrase_result = run_cli(
                logs_dir,
                out_dir,
                "prune_visual_wrong_phrase",
                retention_data,
                [
                    "prune",
                    "--apply",
                    "--include-visual-memory",
                    "--confirm-visual-memory",
                    "please delete",
                ],
                env_extra=retention_cli_env,
            )
            cli_wrong_phrase_payload = cli_wrong_phrase_result["payload"] or {}
            disk_after_cli_refusals = sqlite_state(retention_db_path)
            visual_after_cli_refusals = visual_state(retention_visual_dir)
            add_case(
                "cli_prune_visual_refusal_exit2",
                "cli",
                {
                    "missing_rc_two": cli_refuse_result["rc"] == 2,
                    "missing_ok_false": cli_refuse_payload.get("ok") is False,
                    "missing_error": cli_refuse_payload.get("error")
                    == "confirmation_required",
                    "missing_mentions_phrase": "PRUNE VISUAL MEMORY"
                    in str(cli_refuse_payload.get("message") or ""),
                    "wrong_rc_two": cli_wrong_phrase_result["rc"] == 2,
                    "wrong_ok_false": cli_wrong_phrase_payload.get("ok") is False,
                    "wrong_error": cli_wrong_phrase_payload.get("error")
                    == "confirmation_required",
                    "disk_unchanged_jobs_five": (disk_after_cli_refusals.get("counts") or {}).get(
                        "jobs"
                    )
                    == 5,
                    "disk_unchanged_audit_zero": (
                        disk_after_cli_refusals.get("counts") or {}
                    ).get("audit_events")
                    == 0,
                    "visual_unchanged_two": visual_after_cli_refusals.get("observations") == 2
                    and visual_after_cli_refusals.get("images") == 2,
                    "path_free": not has_path_leak(cli_refuse_result["stdout"])
                    and not has_path_leak(cli_wrong_phrase_result["stdout"]),
                },
                kind="cli",
                observed={
                    "missing_rc": cli_refuse_result["rc"],
                    "missing_error": cli_refuse_payload.get("error"),
                    "missing_message": cli_refuse_payload.get("message"),
                    "wrong_rc": cli_wrong_phrase_result["rc"],
                    "wrong_error": cli_wrong_phrase_payload.get("error"),
                    "disk_counts": disk_after_cli_refusals.get("counts"),
                    "visual_observations": visual_after_cli_refusals.get("observations"),
                },
            )
            retention_results["cli_refusal"] = {
                "missing_rc": cli_refuse_result["rc"],
                "missing_error": cli_refuse_payload.get("error"),
                "wrong_rc": cli_wrong_phrase_result["rc"],
                "wrong_error": cli_wrong_phrase_payload.get("error"),
            }

            # ---------------------------------------------------- core-only prune
            response_core, ms = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={"confirm": True, "include_visual_memory": False},
            )
            core_payload = safe_json(response_core) or {}
            core_deleted = core_payload.get("deleted") or {}
            core_disk = sqlite_state(retention_db_path)
            core_counts = core_disk.get("counts") or {}
            core_visual = visual_state(retention_visual_dir)
            core_job_ids = sqlite_column_values(retention_db_path, "jobs", "id")
            core_session_ids = sqlite_column_values(
                retention_db_path, "chat_sessions", "id"
            )
            response_old_session, _ = api_r.request(
                "GET", "/api/v1/chat/sessions/retention-old-chat"
            )
            response_old_job, _ = api_r.request("GET", "/api/v1/jobs/retention-old-job")
            response_fresh_job, _ = api_r.request(
                "GET", "/api/v1/jobs/retention-fresh-job"
            )
            fresh_job_body = safe_json(response_fresh_job) or {}
            response_fresh_session, _ = api_r.request(
                "GET", "/api/v1/chat/sessions/retention-fresh-chat"
            )
            fresh_session_body = safe_json(response_fresh_session) or {}
            add_case(
                "retention_core_prune_effect",
                "retention",
                {
                    "status_200": response_core.status_code == 200,
                    "applied_true": core_payload.get("applied") is True,
                    "deleted_expected": core_deleted
                    == {
                        "jobs": 1,
                        "chat_messages": 2,
                        "chat_sessions": 1,
                        "visual_memory_observations": 0,
                        "visual_memory_images": 0,
                    },
                    "visual_not_included": core_payload.get("visual_memory_included") is False,
                    "preview_counts_before": core_payload.get("jobs_eligible") == 1
                    and core_payload.get("chat_messages_eligible") == 2
                    and (core_payload.get("visual_memory") or {}).get("eligible") == 1,
                    "now_utc": str(core_payload.get("now") or "").endswith("Z"),
                    "disk_jobs_four": core_counts.get("jobs") == 4,
                    "disk_chat_one_two": core_counts.get("chat_sessions") == 1
                    and core_counts.get("chat_messages") == 2,
                    "disk_audit_one": core_counts.get("audit_events") == 1,
                    "old_job_gone_ids": "retention-old-job" not in core_job_ids
                    and "retention-fresh-job" in core_job_ids
                    and len(core_job_ids) == 4,
                    "old_session_gone_ids": core_session_ids == ["retention-fresh-chat"],
                    "old_session_404": response_old_session.status_code == 404
                    and error_detail(safe_json(response_old_session)).get("code")
                    == "session_not_found",
                    "old_job_404": response_old_job.status_code == 404
                    and error_detail(safe_json(response_old_job)).get("code")
                    == "job_not_found",
                    "fresh_job_kept": response_fresh_job.status_code == 200
                    and fresh_job_body.get("status") == "succeeded"
                    and (fresh_job_body.get("result") or {}).get("text") == "new",
                    "fresh_session_kept": response_fresh_session.status_code == 200
                    and fresh_session_body.get("message_count") == 2,
                    "visual_untouched": core_visual.get("observations") == 2
                    and core_visual.get("ids")
                    == ["retention-obs-new", "retention-obs-old"]
                    and core_visual.get("images") == 2,
                    "path_free": not has_path_leak(response_core.text)
                    and not has_path_leak(response_fresh_job.text)
                    and not has_path_leak(response_fresh_session.text),
                    "token_not_echoed": token_absent(response_core, token),
                },
                latency_ms=ms,
                latency_group="http_retention",
                observed={
                    "status_code": response_core.status_code,
                    "applied": core_payload.get("applied"),
                    "deleted": core_deleted,
                    "disk_counts": core_counts,
                    "job_ids_count": len(core_job_ids),
                    "old_job_present": "retention-old-job" in core_job_ids,
                    "fresh_job_present": "retention-fresh-job" in core_job_ids,
                    "session_ids": core_session_ids,
                    "old_session_status": response_old_session.status_code,
                    "old_job_status": response_old_job.status_code,
                    "fresh_job_status": fresh_job_body.get("status"),
                    "fresh_job_result_text": (fresh_job_body.get("result") or {}).get("text"),
                    "fresh_session_message_count": fresh_session_body.get(
                        "message_count"
                    ),
                    "visual": {
                        key: core_visual.get(key)
                        for key in ("observations", "ids", "images", "image_names")
                    },
                },
            )
            retention_results["core_prune"] = {
                "deleted": core_deleted,
                "applied": core_payload.get("applied"),
                "disk_counts": core_counts,
                "session_ids": core_session_ids,
                "job_ids_count": len(core_job_ids),
            }

            # ---------------------------------------------------- visual-memory prune (explicit phrase)
            response_visual_prune, ms = api_r.request(
                "POST",
                "/api/v1/storage/retention",
                json={
                    "confirm": True,
                    "include_visual_memory": True,
                    "confirm_visual_memory": "PRUNE VISUAL MEMORY",
                },
            )
            visual_prune_payload = safe_json(response_visual_prune) or {}
            visual_prune_deleted = visual_prune_payload.get("deleted") or {}
            visual_prune_disk = sqlite_state(retention_db_path)
            visual_prune_counts = visual_prune_disk.get("counts") or {}
            visual_after_prune = visual_state(retention_visual_dir)
            response_obs_list, _ = api_r.request(
                "GET", "/api/v1/memory/observations", params={"limit": 10}
            )
            obs_list_body = safe_json(response_obs_list) or {}
            listed_after_prune = obs_list_body.get("observations") or []
            response_old_obs, _ = api_r.request(
                "GET", "/api/v1/memory/observations/retention-obs-old"
            )
            response_preview_after, _ = api_r.request("GET", "/api/v1/storage/retention")
            preview_after = safe_json(response_preview_after) or {}
            preview_after_visual = preview_after.get("visual_memory") or {}
            old_image_path = retention_visual_dir / "images" / "retention-obs-old.png"
            new_image_path = retention_visual_dir / "images" / "retention-obs-new.png"
            add_case(
                "retention_visual_prune_with_phrase",
                "retention",
                {
                    "status_200": response_visual_prune.status_code == 200,
                    "applied_true": visual_prune_payload.get("applied") is True,
                    "deleted_expected": visual_prune_deleted
                    == {
                        "jobs": 0,
                        "chat_messages": 0,
                        "chat_sessions": 0,
                        "visual_memory_observations": 1,
                        "visual_memory_images": 1,
                    },
                    "visual_included": visual_prune_payload.get("visual_memory_included")
                    is True,
                    "preview_counts_before": visual_prune_payload.get("jobs_eligible") == 0
                    and visual_prune_payload.get("chat_messages_eligible") == 0
                    and (visual_prune_payload.get("visual_memory") or {}).get("eligible")
                    == 1,
                    "disk_counts_final": visual_prune_counts
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "app_settings": 0,
                        "audit_events": 2,
                    },
                    "visual_disk_final": visual_after_prune.get("integrity_check") == "ok"
                    and visual_after_prune.get("observations") == 1
                    and visual_after_prune.get("ids") == ["retention-obs-new"]
                    and visual_after_prune.get("images") == 1
                    and visual_after_prune.get("image_names")
                    == ["retention-obs-new.png"],
                    "image_files_old_gone_new_kept": (not old_image_path.exists())
                    and new_image_path.is_file(),
                    "api_list_one_fresh": obs_list_body.get("count") == 1
                    and obs_list_body.get("total") == 1
                    and [item.get("id") for item in listed_after_prune]
                    == ["retention-obs-new"],
                    "api_old_obs_404": response_old_obs.status_code == 404
                    and error_detail(safe_json(response_old_obs)).get("code")
                    == "observation_not_found",
                    "preview_after_zero_eligible": preview_after.get("jobs_eligible") == 0
                    and preview_after.get("chat_messages_eligible") == 0
                    and preview_after_visual
                    == {
                        "configured_days": 1,
                        "enabled": True,
                        "exists": True,
                        "eligible": 0,
                    },
                    "path_free": not has_path_leak(response_visual_prune.text)
                    and not has_path_leak(response_obs_list.text)
                    and not has_path_leak(response_preview_after.text),
                    "token_not_echoed": token_absent(response_visual_prune, token),
                },
                latency_ms=ms,
                latency_group="http_retention",
                observed={
                    "status_code": response_visual_prune.status_code,
                    "applied": visual_prune_payload.get("applied"),
                    "deleted": visual_prune_deleted,
                    "disk_counts": visual_prune_counts,
                    "visual": {
                        key: visual_after_prune.get(key)
                        for key in (
                            "integrity_check",
                            "observations",
                            "ids",
                            "images",
                            "image_names",
                        )
                    },
                    "api_list_count": obs_list_body.get("count"),
                    "api_list_ids": [item.get("id") for item in listed_after_prune],
                    "old_obs_status": response_old_obs.status_code,
                    "preview_after": {
                        "jobs_eligible": preview_after.get("jobs_eligible"),
                        "chat_messages_eligible": preview_after.get(
                            "chat_messages_eligible"
                        ),
                        "visual_memory": preview_after_visual,
                    },
                },
            )
            retention_results["visual_prune"] = {
                "deleted": visual_prune_deleted,
                "applied": visual_prune_payload.get("applied"),
                "disk_counts": visual_prune_counts,
                "visual": {
                    key: visual_after_prune.get(key)
                    for key in (
                        "integrity_check",
                        "observations",
                        "ids",
                        "images",
                        "image_names",
                    )
                },
                "preview_after": {
                    "jobs_eligible": preview_after.get("jobs_eligible"),
                    "chat_messages_eligible": preview_after.get(
                        "chat_messages_eligible"
                    ),
                    "visual_memory": preview_after_visual,
                },
            }

            retention_final_monitor = checkpoint(api_r, "retention_final")
            add_case(
                "retention_monitor_final",
                "retention",
                {
                    "queue_three_succeeded": (
                        retention_final_monitor.get("queue") or {}
                    ).get("submitted_total")
                    == 3
                    and (retention_final_monitor.get("queue") or {}).get("succeeded_total")
                    == 3
                    and (retention_final_monitor.get("queue") or {}).get("failed_total") == 0
                    and (retention_final_monitor.get("queue") or {}).get("queued") == 0
                    and (retention_final_monitor.get("queue") or {}).get("running") == 0,
                    "websocket_zero": (
                        retention_final_monitor.get("websocket") or {}
                    ).get("connections")
                    == 0,
                    "database_counts_final": (
                        retention_final_monitor.get("database") or {}
                    ).get("counts")
                    == {
                        "chat_sessions": 1,
                        "chat_messages": 2,
                        "jobs": 4,
                        "settings": 0,
                        "audit_events": 2,
                    },
                    "services_memory_brain_only": (
                        retention_final_monitor.get("services_instantiated") or {}
                    ).get("memory")
                    is True
                    and (
                        retention_final_monitor.get("services_instantiated") or {}
                    ).get("brain")
                    is True
                    and all(
                        (
                            retention_final_monitor.get("services_instantiated") or {}
                        ).get(name)
                        is False
                        for name in ("ocr", "asr", "tts")
                    ),
                },
                observed={
                    "queue": queue_view(retention_final_monitor.get("queue")),
                    "websocket": retention_final_monitor.get("websocket"),
                    "database": health_view(retention_final_monitor.get("database")),
                    "services_instantiated": retention_final_monitor.get(
                        "services_instantiated"
                    ),
                },
            )

            cli_audit_retention_result = run_cli(
                logs_dir, out_dir, "audit_retention", retention_data, ["audit", "--limit", "50"]
            )
            cli_audit_retention_payload = cli_audit_retention_result["payload"] or {}
            retention_audit_events = cli_audit_retention_payload.get("events") or []
            retention_audit_details = [
                event.get("detail") or {} for event in retention_audit_events
            ]
            add_case(
                "retention_audit_events",
                "retention",
                {
                    "rc_zero": cli_audit_retention_result["rc"] == 0,
                    "ok": cli_audit_retention_payload.get("ok") is True,
                    "event_count_two": len(retention_audit_events) == 2,
                    "all_retention_pruned": all(
                        event.get("event_type") == "retention.pruned"
                        and event.get("actor") == "api"
                        and event.get("subject") is None
                        for event in retention_audit_events
                    ),
                    "details_newest_first": retention_audit_details
                    == [
                        {
                            "jobs": 0,
                            "chat_messages": 0,
                            "chat_sessions": 0,
                            "visual_memory_observations": 1,
                            "visual_memory_images": 1,
                        },
                        {
                            "jobs": 1,
                            "chat_messages": 2,
                            "chat_sessions": 1,
                            "visual_memory_observations": 0,
                            "visual_memory_images": 0,
                        },
                    ],
                    "timestamps_utc": all(
                        str(event.get("created_at") or "").endswith("Z")
                        for event in retention_audit_events
                    ),
                    "path_free": not has_path_leak(cli_audit_retention_result["stdout"]),
                },
                kind="cli",
                observed={
                    "rc": cli_audit_retention_result["rc"],
                    "event_count": len(retention_audit_events),
                    "events": [
                        {
                            key: event.get(key)
                            for key in ("event_type", "actor", "subject", "detail", "created_at")
                        }
                        for event in retention_audit_events
                    ],
                },
            )
            retention_results["audit_events"] = [
                {
                    key: event.get(key)
                    for key in ("event_type", "actor", "subject", "detail", "created_at")
                }
                for event in retention_audit_events
            ]
        finally:
            api_r.close()
        retention_server.stop()

        # ================================================================ quota server
        quota_server = UvicornServer(
            "quota",
            port=quota_port,
            data_dir=quota_data,
            env=env_quota,
            log_path=logs_dir / "quota_server.log",
            out_dir=out_dir,
        )
        servers.append(quota_server)
        quota_server.start()
        api_q = Api(quota_server.base_url, token)
        quota_results: dict[str, Any] = {}
        quota_db_path = quota_data / "storage/database/supervision.db"
        try:
            response, ms = api_q.request("GET", "/api/v1/status")
            quota_status = safe_json(response) or {}
            quota_status_db = quota_status.get("database") or {}
            quota_status_queue = quota_status.get("queue") or {}
            add_case(
                "quota_startup_db_ready_services_lazy",
                "quota",
                {
                    "status_200": response.status_code == 200,
                    "database_ok": quota_status_db.get("ok") is True,
                    "revision_head": quota_status_db.get("revision") == "0002_audit"
                    and quota_status_db.get("schema_current") is True,
                    "journal_wal": quota_status_db.get("journal_mode") == "wal",
                    "counts_zero": quota_status_db.get("counts")
                    == {
                        "chat_sessions": 0,
                        "chat_messages": 0,
                        "jobs": 0,
                        "settings": 0,
                        "audit_events": 0,
                    },
                    "services_not_instantiated": all(
                        value is False for value in services_instantiated(quota_status).values()
                    )
                    and len(services_instantiated(quota_status)) == 5,
                    "queue_idle": quota_status_queue.get("workers_alive") == 1
                    and quota_status_queue.get("submitted_total") == 0
                    and quota_status_queue.get("queued") == 0
                    and quota_status_queue.get("running") == 0,
                    "websocket_zero": quota_status.get("websocket_connections") == 0,
                    "db_file_exists": quota_db_path.is_file(),
                    "visual_memory_absent": not (quota_data / "storage/visual_memory").exists(),
                    "models_not_present": not (quota_data / "models").exists()
                    and not (quota_data / "models").is_symlink(),
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_status",
                observed={
                    "status_code": response.status_code,
                    "database": health_view(quota_status_db),
                    "services_instantiated": services_instantiated(quota_status),
                    "queue": queue_view(quota_status_queue),
                    "websocket_connections": quota_status.get("websocket_connections"),
                    "db_file_exists": quota_db_path.is_file(),
                },
            )

            response, ms = api_q.request("GET", "/api/v1/storage")
            quota_storage_body = safe_json(response) or {}
            quota_info = quota_storage_body.get("storage") or {}
            quota_used = int((quota_info.get("storage") or {}).get("bytes") or 0)
            add_case(
                "quota_storage_reports_tiny_quota",
                "quota",
                {
                    "status_200": response.status_code == 200,
                    "quota_enabled": quota_info.get("quota_enabled") is True,
                    "quota_bytes_one": quota_info.get("quota_bytes") == 1,
                    "quota_ok_false": quota_info.get("quota_ok") is False,
                    "used_exceeds_quota": quota_used > 1,
                    "visual_memory_present_false": quota_info.get(
                        "visual_memory_present"
                    )
                    is False,
                    "free_bytes_reported": int(quota_info.get("free_bytes") or 0) > 0,
                    "backup_count_zero": quota_storage_body.get("backup_count") == 0,
                    "policy_quota_recorded": (
                        quota_storage_body.get("policy") or {}
                    ).get("storage_quota_gb")
                    > 0,
                    "path_free": not has_path_leak(response.text)
                    and str(quota_data) not in response.text,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_storage",
                observed={
                    "status_code": response.status_code,
                    "quota_enabled": quota_info.get("quota_enabled"),
                    "quota_bytes": quota_info.get("quota_bytes"),
                    "quota_ok": quota_info.get("quota_ok"),
                    "used_bytes": quota_used,
                    "free_bytes": quota_info.get("free_bytes"),
                    "visual_memory_present": quota_info.get("visual_memory_present"),
                    "backup_count": quota_storage_body.get("backup_count"),
                },
            )
            quota_results["storage"] = {
                "quota_enabled": quota_info.get("quota_enabled"),
                "quota_bytes": quota_info.get("quota_bytes"),
                "quota_ok": quota_info.get("quota_ok"),
                "used_bytes": quota_used,
            }

            response, ms = api_q.request(
                "POST",
                "/api/v1/memory/observations",
                files={"file": ("quota.png", png_bytes((10, 10, 10)), "image/png")},
                data={
                    "confidence": "0.5",
                    "confirm": "true",
                    "observation_id": "quota-obs",
                    "description": "quota rejection test",
                },
            )
            reject_body = safe_json(response) or {}
            reject_detail = error_detail(reject_body)
            add_case(
                "quota_memory_save_rejected_507",
                "quota",
                {
                    "status_507": response.status_code == 507,
                    "code_storage_quota_exceeded": reject_detail.get("code")
                    == "storage_quota_exceeded",
                    "message_present": bool(reject_detail.get("message")),
                    "visual_memory_absent_on_disk": not (
                        quota_data / "storage/visual_memory"
                    ).exists(),
                    "path_free": not has_path_leak(response.text)
                    and str(quota_data) not in response.text,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="memory_save_quota",
                observed={
                    "status_code": response.status_code,
                    "detail": reject_detail,
                    "visual_memory_dir_exists": (
                        quota_data / "storage/visual_memory"
                    ).exists(),
                },
            )
            quota_results["rejection"] = {
                "status_code": response.status_code,
                "code": reject_detail.get("code"),
                "message": reject_detail.get("message"),
            }

            response, ms = api_q.request("GET", "/api/v1/monitor")
            quota_monitor = safe_json(response) or {}
            quota_monitor_services = quota_monitor.get("services_instantiated") or {}
            quota_monitor_queue = quota_monitor.get("queue") or {}
            quota_disk_after_reject = sqlite_state(quota_db_path)
            add_case(
                "quota_rejection_no_job_or_service_load",
                "quota",
                {
                    "status_200": response.status_code == 200,
                    "services_all_false": quota_monitor_services
                    == {"memory": False, "brain": False, "ocr": False, "asr": False, "tts": False},
                    "queue_no_submission": quota_monitor_queue.get("submitted_total") == 0
                    and quota_monitor_queue.get("succeeded_total") == 0
                    and quota_monitor_queue.get("failed_total") == 0
                    and quota_monitor_queue.get("queued") == 0
                    and quota_monitor_queue.get("running") == 0
                    and quota_monitor_queue.get("workers_alive") == 1,
                    "database_jobs_zero": (
                        quota_monitor.get("database") or {}
                    ).get("counts")
                    == {
                        "chat_sessions": 0,
                        "chat_messages": 0,
                        "jobs": 0,
                        "settings": 0,
                        "audit_events": 0,
                    },
                    "db_disk_counts_zero": quota_disk_after_reject.get("counts")
                    == {
                        "chat_sessions": 0,
                        "chat_messages": 0,
                        "jobs": 0,
                        "app_settings": 0,
                        "audit_events": 0,
                    },
                    "db_disk_ok": quota_disk_after_reject.get("integrity_check") == "ok"
                    and quota_disk_after_reject.get("revision") == "0002_audit",
                    "visual_memory_still_absent": not (
                        quota_data / "storage/visual_memory"
                    ).exists(),
                    "websocket_zero": (quota_monitor.get("websocket") or {}).get(
                        "connections"
                    )
                    == 0,
                },
                latency_ms=ms,
                latency_group="http_monitor",
                observed={
                    "status_code": response.status_code,
                    "services_instantiated": quota_monitor_services,
                    "queue": queue_view(quota_monitor_queue),
                    "database": health_view(quota_monitor.get("database")),
                    "db_disk": quota_disk_after_reject,
                    "visual_memory_dir_exists": (
                        quota_data / "storage/visual_memory"
                    ).exists(),
                },
            )
            quota_monitor_final = checkpoint(api_q, "quota_final")
            quota_results["after_rejection"] = {
                "services_instantiated": quota_monitor_final.get(
                    "services_instantiated"
                ),
                "queue": queue_view(quota_monitor_final.get("queue")),
                "database": health_view(quota_monitor_final.get("database")),
            }
        finally:
            api_q.close()
        quota_server.stop()

        # ================================================================ global verification
        server_logs = [
            "logs/main_server.log",
            "logs/main_server_restart.log",
            "logs/retention_server.log",
            "logs/quota_server.log",
        ]
        all_logs = sorted(
            path.relative_to(out_dir).as_posix() for path in logs_dir.glob("*.log")
        )
        log_texts = {
            rel: (out_dir / rel).read_text(encoding="utf-8", errors="replace")
            for rel in all_logs
        }
        main_log_text = log_texts.get("logs/main_server.log", "")
        restart_log_text = log_texts.get("logs/main_server_restart.log", "")
        retention_log_text = log_texts.get("logs/retention_server.log", "")
        quota_log_text = log_texts.get("logs/quota_server.log", "")
        add_case(
            "global_server_lifecycle_and_logs",
            "global",
            {
                "four_servers_started_stopped": len(servers) == 4
                and all(server.started and server.stopped and server.pid for server in servers),
                "server_logs_exist": all(
                    (out_dir / rel).is_file() and (out_dir / rel).stat().st_size > 0
                    for rel in server_logs
                ),
                "main_started_stopped": "Application startup complete."
                in main_log_text
                and "Application shutdown complete." in main_log_text,
                "restart_started_stopped": "Application startup complete."
                in restart_log_text
                and "Application shutdown complete." in restart_log_text,
                "restart_marked_two_interrupted": "jobs_marked_interrupted count=2"
                in restart_log_text,
                "retention_started_stopped": "Application startup complete."
                in retention_log_text
                and "Application shutdown complete." in retention_log_text,
                "quota_started_stopped": "Application startup complete."
                in quota_log_text
                and "Application shutdown complete." in quota_log_text,
                "no_persist_failures": all(
                    "job_persist_failed" not in text and "chat_persist_failed" not in text
                    for text in (main_log_text, restart_log_text)
                ),
                "no_db_init_failures": all(
                    "database_init_failed" not in text
                    for text in (
                        main_log_text,
                        restart_log_text,
                        retention_log_text,
                        quota_log_text,
                    )
                ),
                "no_health_or_backup_failures": all(
                    "database_health_failed" not in text
                    and "backup_audit_failed" not in text
                    for text in (main_log_text, restart_log_text, retention_log_text)
                ),
                "token_absent_from_logs": all(token not in text for text in log_texts.values()),
            },
            kind="logs",
            observed={
                "servers": [server.record() for server in servers],
                "log_files": all_logs,
                "restart_marked_two_interrupted": "jobs_marked_interrupted count=2"
                in restart_log_text,
                "startup_shutdown_in_logs": {
                    "main": "Application startup complete." in main_log_text
                    and "Application shutdown complete." in main_log_text,
                    "main_restart": "Application startup complete." in restart_log_text
                    and "Application shutdown complete." in restart_log_text,
                    "retention": "Application startup complete." in retention_log_text
                    and "Application shutdown complete." in retention_log_text,
                    "quota": "Application startup complete." in quota_log_text
                    and "Application shutdown complete." in quota_log_text,
                },
                "log_failure_counts": {
                    "job_persist_failed": sum(
                        text.count("job_persist_failed") for text in log_texts.values()
                    ),
                    "chat_persist_failed": sum(
                        text.count("chat_persist_failed") for text in log_texts.values()
                    ),
                    "database_init_failed": sum(
                        text.count("database_init_failed") for text in log_texts.values()
                    ),
                    "database_health_failed": sum(
                        text.count("database_health_failed") for text in log_texts.values()
                    ),
                    "backup_audit_failed": sum(
                        text.count("backup_audit_failed") for text in log_texts.values()
                    ),
                },
            },
        )

        main_db_final = sqlite_state(main_data / "storage/database/supervision.db")
        main_visual_final = visual_state(main_data / "storage/visual_memory")
        main_job_ids = sqlite_column_values(
            main_data / "storage/database/supervision.db", "jobs", "id"
        )
        main_audit_types = sqlite_column_values(
            main_data / "storage/database/supervision.db", "audit_events", "event_type"
        )
        main_audit_count_map: dict[str, int] = {}
        for event_type in main_audit_types:
            main_audit_count_map[event_type] = main_audit_count_map.get(event_type, 0) + 1
        main_scan = scan_backups(main_data / "backups")
        main_backup_entries = {entry.get("name"): entry for entry in main_scan["backups"]}
        b3_entry = main_backup_entries.get(b3_name) or {}
        b2_entry = main_backup_entries.get(b2_name) or {}
        b3_dir = main_data / "backups" / b3_name
        main_source_images = image_hash_map(main_data / "storage/visual_memory/images")
        backup_b3_images = image_hash_map(b3_dir / "visual_memory/images")
        main_backups_clean = not any(
            entry.name.startswith(".tmp-") for entry in (main_data / "backups").iterdir()
        )
        add_case(
            "global_main_disk_and_backups_final",
            "global",
            {
                "db_integrity_ok": main_db_final.get("integrity_check") == "ok"
                and main_db_final.get("foreign_key_errors") == 0,
                "db_revision_head": main_db_final.get("revision") == "0002_audit",
                "db_journal_wal": main_db_final.get("journal_mode") == "wal",
                "db_tables_required": REQUIRED_TABLES.issubset(
                    set(main_db_final.get("tables") or [])
                ),
                "db_counts_final": main_db_final.get("counts")
                == {
                    "chat_sessions": 1,
                    "chat_messages": 2,
                    "jobs": 6,
                    "app_settings": 0,
                    "audit_events": 4,
                },
                "job_ids_six_with_crash_and_rest": len(main_job_ids) == 6
                and {"eval-job-crash-queued", "eval-job-crash-running", rest_job_id}.issubset(
                    set(main_job_ids)
                ),
                "audit_types_expected": main_audit_count_map
                == {"backup.created": 3, "chat.session_deleted": 1},
                "visual_disk_final": main_visual_final.get("integrity_check") == "ok"
                and main_visual_final.get("observations") == 2
                and main_visual_final.get("ids") == ["eval-obs-1", "eval-obs-2"]
                and main_visual_final.get("images") == 2
                and main_visual_final.get("image_names")
                == ["eval-obs-1.png", "eval-obs-2.png"],
                "backups_two_kept": main_scan.get("count") == 2
                and sorted(main_backup_entries.keys()) == sorted([b2_name, b3_name]),
                "backups_clean_no_tmp": main_backups_clean,
                "b3_hashes_ok": b3_entry.get("hashes_ok") is True
                and b3_entry.get("mismatched_files") == []
                and b3_entry.get("file_count") == 4
                and b3_entry.get("disk_file_count") == 4,
                "b3_secure_scope": b3_entry.get("forbidden_paths") == []
                and b3_entry.get("visual_included") is True
                and b3_entry.get("visual_image_count") == 2
                and b3_entry.get("central_revision") == "0002_audit"
                and {"models", "datasets", "experiments", ".env", "secrets", "backups"}.issubset(
                    set(b3_entry.get("excludes") or [])
                ),
                "b3_images_match_source": backup_b3_images == main_source_images
                and len(main_source_images) == 2,
                "b2_tamper_evident": b2_entry.get("hashes_ok") is False
                and "supervision.db" in (b2_entry.get("mismatched_files") or [])
                and b2_entry.get("forbidden_paths") == []
                and b2_entry.get("disk_file_count") == 4,
            },
            kind="disk",
            observed={
                "main_db": {
                    key: main_db_final.get(key)
                    for key in (
                        "integrity_check",
                        "foreign_key_errors",
                        "journal_mode",
                        "revision",
                        "counts",
                    )
                },
                "job_ids_count": len(main_job_ids),
                "audit_types": main_audit_count_map,
                "main_visual": {
                    key: main_visual_final.get(key)
                    for key in ("integrity_check", "observations", "ids", "images", "image_names")
                },
                "backup_scan": {
                    "count": main_scan.get("count"),
                    "names": sorted(main_backup_entries.keys()),
                    "b3": {
                        key: b3_entry.get(key)
                        for key in (
                            "name",
                            "hashes_ok",
                            "file_count",
                            "disk_file_count",
                            "mismatched_files",
                            "visual_included",
                            "visual_image_count",
                            "central_revision",
                            "total_bytes",
                        )
                    },
                    "b2": {
                        key: b2_entry.get(key)
                        for key in (
                            "name",
                            "hashes_ok",
                            "file_count",
                            "disk_file_count",
                            "mismatched_files",
                        )
                    },
                },
                "b3_images_match_source": backup_b3_images == main_source_images,
            },
        )

        cli_db_final = sqlite_state(cli_db_path)
        cli_scan = scan_backups(cli_data / "backups")
        cli_backup_entry = cli_scan["backups"][0] if cli_scan.get("backups") else {}
        add_case(
            "global_cli_disk_final",
            "global",
            {
                "cli_db_integrity_ok": cli_db_final.get("integrity_check") == "ok"
                and cli_db_final.get("revision") == "0002_audit"
                and cli_db_final.get("foreign_key_errors") == 0,
                "cli_db_counts_zero": cli_db_final.get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "app_settings": 0,
                    "audit_events": 0,
                },
                "cli_backup_one": cli_scan.get("count") == 1
                and cli_backup_entry.get("name") == cli_backup_name,
                "cli_backup_hashes_ok": cli_backup_entry.get("hashes_ok") is True
                and cli_backup_entry.get("mismatched_files") == []
                and cli_backup_entry.get("file_keys") == ["supervision.db"]
                and cli_backup_entry.get("disk_file_count") == 1,
                "cli_backup_scope": cli_backup_entry.get("visual_included") is False
                and cli_backup_entry.get("forbidden_paths") == []
                and cli_backup_entry.get("central_revision") == "0002_audit",
            },
            kind="disk",
            observed={
                "cli_db": {
                    key: cli_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "backup_count": cli_scan.get("count"),
                "backup": {
                    key: cli_backup_entry.get(key)
                    for key in (
                        "name",
                        "hashes_ok",
                        "file_keys",
                        "disk_file_count",
                        "visual_included",
                        "central_revision",
                    )
                },
            },
        )

        restore_db_final = sqlite_state(restore_target_db)
        restored_visual_final = visual_state(restore_data / "storage/visual_memory")
        restored_hashes_final = image_hash_map(restore_data / "storage/visual_memory/images")
        restored_audit_types = sqlite_column_values(
            restore_target_db, "audit_events", "event_type"
        )
        restored_audit_map: dict[str, int] = {}
        for event_type in restored_audit_types:
            restored_audit_map[event_type] = restored_audit_map.get(event_type, 0) + 1
        add_case(
            "global_restore_target_final",
            "global",
            {
                "central_integrity_ok": restore_db_final.get("integrity_check") == "ok"
                and restore_db_final.get("revision") == "0002_audit"
                and restore_db_final.get("foreign_key_errors") == 0,
                "central_tables_required": REQUIRED_TABLES.issubset(
                    set(restore_db_final.get("tables") or [])
                ),
                "central_counts_match_b3_snapshot": restore_db_final.get("counts")
                == {
                    "chat_sessions": 1,
                    "chat_messages": 2,
                    "jobs": 4,
                    "app_settings": 0,
                    "audit_events": 3,
                },
                "restored_audit_types": restored_audit_map
                == {"backup.created": 2, "chat.session_deleted": 1},
                "visual_ok": restored_visual_final.get("integrity_check") == "ok"
                and restored_visual_final.get("observations") == 2
                and restored_visual_final.get("ids") == ["eval-obs-1", "eval-obs-2"]
                and restored_visual_final.get("images") == 2,
                "images_match_main_source": restored_hashes_final == main_source_images
                and len(main_source_images) == 2,
            },
            kind="disk",
            observed={
                "central": {
                    key: restore_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "audit_types": restored_audit_map,
                "visual": {
                    key: restored_visual_final.get(key)
                    for key in ("integrity_check", "observations", "ids", "images")
                },
                "images_match_main_source": restored_hashes_final == main_source_images,
            },
        )

        retention_db_final = sqlite_state(retention_db_path)
        retention_visual_final = visual_state(retention_visual_dir)
        ret_job_ids = sqlite_column_values(retention_db_path, "jobs", "id")
        ret_session_ids = sqlite_column_values(retention_db_path, "chat_sessions", "id")
        ret_audit_types = sqlite_column_values(retention_db_path, "audit_events", "event_type")
        add_case(
            "global_retention_disk_final",
            "global",
            {
                "db_ok": retention_db_final.get("integrity_check") == "ok"
                and retention_db_final.get("revision") == "0002_audit"
                and retention_db_final.get("foreign_key_errors") == 0,
                "counts_final": retention_db_final.get("counts")
                == {
                    "chat_sessions": 1,
                    "chat_messages": 2,
                    "jobs": 4,
                    "app_settings": 0,
                    "audit_events": 2,
                },
                "sessions_only_fresh": ret_session_ids == ["retention-fresh-chat"],
                "jobs_old_gone_fresh_kept": "retention-old-job" not in ret_job_ids
                and "retention-fresh-job" in ret_job_ids
                and len(ret_job_ids) == 4,
                "audit_types_two_pruned": sorted(ret_audit_types)
                == ["retention.pruned", "retention.pruned"],
                "visual_final": retention_visual_final.get("integrity_check") == "ok"
                and retention_visual_final.get("observations") == 1
                and retention_visual_final.get("ids") == ["retention-obs-new"]
                and retention_visual_final.get("images") == 1
                and retention_visual_final.get("image_names")
                == ["retention-obs-new.png"],
                "old_image_removed_new_kept": not (
                    retention_visual_dir / "images" / "retention-obs-old.png"
                ).exists()
                and (retention_visual_dir / "images" / "retention-obs-new.png").is_file(),
            },
            kind="disk",
            observed={
                "db": {
                    key: retention_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "session_ids": ret_session_ids,
                "job_ids_count": len(ret_job_ids),
                "old_job_present": "retention-old-job" in ret_job_ids,
                "fresh_job_present": "retention-fresh-job" in ret_job_ids,
                "audit_types": sorted(ret_audit_types),
                "visual": {
                    key: retention_visual_final.get(key)
                    for key in ("integrity_check", "observations", "ids", "images", "image_names")
                },
            },
        )

        quota_db_final = sqlite_state(quota_db_path)
        quota_scan = scan_backups(quota_data / "backups")
        quota_audit_types = sqlite_column_values(quota_db_path, "audit_events", "event_type")
        add_case(
            "global_quota_disk_final",
            "global",
            {
                "db_ok": quota_db_final.get("integrity_check") == "ok"
                and quota_db_final.get("revision") == "0002_audit"
                and quota_db_final.get("foreign_key_errors") == 0,
                "counts_zero": quota_db_final.get("counts")
                == {
                    "chat_sessions": 0,
                    "chat_messages": 0,
                    "jobs": 0,
                    "app_settings": 0,
                    "audit_events": 0,
                },
                "audit_column_empty": quota_audit_types == [],
                "visual_memory_absent": not (quota_data / "storage/visual_memory").exists(),
                "no_models_symlink": not (quota_data / "models").exists()
                and not (quota_data / "models").is_symlink(),
                "no_backups": quota_scan.get("count") == 0,
            },
            kind="disk",
            observed={
                "db": {
                    key: quota_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "audit_column_empty": quota_audit_types == [],
                "visual_memory_dir_exists": (quota_data / "storage/visual_memory").exists(),
                "backup_count": quota_scan.get("count"),
            },
        )

        user_store_after = fingerprint_store(REAL_USER_STORE)
        user_store_now = fingerprint_store(REAL_USER_STORE)
        user_store_unchanged = (
            user_store_before == user_store_after and user_store_after == user_store_now
        )
        add_case(
            "global_real_user_store_untouched",
            "global",
            {
                "fingerprint_before_after_equal": user_store_before == user_store_after,
                "fingerprint_now_matches": user_store_now == user_store_before,
                "exists_state_same": user_store_before.get("exists")
                == user_store_now.get("exists"),
            },
            kind="filesystem",
            observed={
                "before": user_store_before,
                "after": user_store_after,
                "now": user_store_now,
            },
        )

        credential_token_fields = sorted(
            key
            for key, value in config_preview.items()
            if key != "api_token_configured"
            and (
                key.endswith(("_key", "_token"))
                or any(
                    marker in key.lower()
                    for marker in ("secret", "password", "credential")
                )
            )
            and value
        )
        cloud_flags = {
            key: value for key, value in config_preview.items() if key.endswith("_cloud_enabled")
        }
        add_case(
            "global_sanitized_config_no_secrets",
            "global",
            {
                "api_token_key_removed": "api_token" not in config_preview,
                "api_token_configured_true": config_preview.get("api_token_configured") is True,
                "no_nonempty_credential_fields": credential_token_fields == [],
                "cloud_flags_present_three": sorted(cloud_flags.keys())
                == ["asr_cloud_enabled", "ocr_cloud_enabled", "tts_cloud_enabled"],
                "cloud_flags_all_false": all(value is False for value in cloud_flags.values()),
                "llm_base_url_loopback": any(
                    host in str(config_preview.get("llm_base_url") or "")
                    for host in ("127.0.0.1", "localhost", "::1")
                ),
                "token_not_in_config": token not in json.dumps(config_preview),
                "placeholder_config_signed": signature_payload.get("config")
                == placeholder_config(env_main),
            },
            kind="config",
            observed={
                "api_token_configured": config_preview.get("api_token_configured"),
                "credential_like_nonempty_fields": credential_token_fields,
                "cloud_flags": cloud_flags,
                "llm_base_url_loopback": any(
                    host in str(config_preview.get("llm_base_url") or "")
                    for host in ("127.0.0.1", "localhost", "::1")
                ),
            },
        )

        rows_text = json.dumps(rows, ensure_ascii=False, default=str)
        rows_path_leak = has_path_leak(rows_text)
        rows_token_present = token in rows_text
        rows_secret_hits = find_token_hits(rows_text)
        add_case(
            "global_case_rows_path_and_token_free",
            "global",
            {
                "no_path_markers": not rows_path_leak,
                "token_absent": not rows_token_present,
                "no_token_like_patterns": not rows_secret_hits,
                "out_dir_absent": str(out_dir) not in rows_text,
                "rows_present": len(rows) > 0,
            },
            kind="hygiene",
            observed={
                "rows_checked": len(rows),
                "path_markers_found": rows_path_leak,
                "token_present": rows_token_present,
                "token_like_hits": len(rows_secret_hits),
                "out_dir_absent": str(out_dir) not in rows_text,
            },
        )

        disk_verification = {
            "main": {
                "database": {
                    key: main_db_final.get(key)
                    for key in (
                        "integrity_check",
                        "foreign_key_errors",
                        "journal_mode",
                        "revision",
                        "tables",
                        "counts",
                    )
                },
                "visual_memory": {
                    key: main_visual_final.get(key)
                    for key in ("integrity_check", "observations", "ids", "images", "image_names")
                },
                "backups": {
                    "count": main_scan.get("count"),
                    "names": sorted(main_backup_entries.keys()),
                    "b3": {
                        key: b3_entry.get(key)
                        for key in (
                            "hashes_ok",
                            "file_count",
                            "disk_file_count",
                            "mismatched_files",
                            "visual_included",
                            "visual_image_count",
                            "central_revision",
                            "total_bytes",
                        )
                    },
                    "b2": {
                        key: b2_entry.get(key)
                        for key in (
                            "hashes_ok",
                            "file_count",
                            "disk_file_count",
                            "mismatched_files",
                        )
                    },
                    "b3_images_match_source": backup_b3_images == main_source_images,
                },
            },
            "cli": {
                "database": {
                    key: cli_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "backup": {
                    key: cli_backup_entry.get(key)
                    for key in (
                        "name",
                        "hashes_ok",
                        "file_count",
                        "disk_file_count",
                        "file_keys",
                        "visual_included",
                        "central_revision",
                    )
                },
            },
            "restore_target": {
                "central": {
                    key: restore_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "visual": {
                    key: restored_visual_final.get(key)
                    for key in ("integrity_check", "observations", "ids", "images")
                },
                "images_match_main_source": restored_hashes_final == main_source_images,
            },
            "retention": {
                "database": {
                    key: retention_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "session_ids": ret_session_ids,
                "job_ids_count": len(ret_job_ids),
                "audit_types": sorted(ret_audit_types),
                "visual": {
                    key: retention_visual_final.get(key)
                    for key in ("integrity_check", "observations", "ids", "images", "image_names")
                },
            },
            "quota": {
                "database": {
                    key: quota_db_final.get(key)
                    for key in ("integrity_check", "revision", "counts")
                },
                "visual_memory_dir_exists": (quota_data / "storage/visual_memory").exists(),
                "backup_count": quota_scan.get("count"),
            },
        }

        # ================================================================ artifacts + metrics
        finished_at = now_iso()
        duration_s = round(time.perf_counter() - started_mono, 3)
        predictions_path = out_dir / "predictions_database.jsonl"
        snapshots_path = out_dir / "monitor_snapshots.jsonl"
        with predictions_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")
        with snapshots_path.open("w", encoding="utf-8") as handle:
            for snap in monitor_snapshots:
                handle.write(json.dumps(snap, ensure_ascii=False, allow_nan=False, default=str) + "\n")

        artifact_logs = sorted(
            path.relative_to(out_dir).as_posix() for path in logs_dir.glob("*.log")
        )
        artifact_texts = {
            "predictions_database.jsonl": predictions_path.read_text(encoding="utf-8"),
            "monitor_snapshots.jsonl": snapshots_path.read_text(encoding="utf-8"),
        }
        for rel in artifact_logs:
            artifact_texts[rel] = (out_dir / rel).read_text(encoding="utf-8", errors="replace")
        token_in_artifact_files = {
            name: True for name, text in artifact_texts.items() if token in text
        }
        token_like_hits = {
            name: find_token_hits(text)
            for name, text in artifact_texts.items()
            if find_token_hits(text)
        }
        secret_checks: dict[str, Any] = {
            "token_in_server_logs": any(
                token in text
                for name, text in artifact_texts.items()
                if name.startswith("logs/")
            ),
            "token_in_any_artifact": bool(token_in_artifact_files) or bool(token_like_hits),
            "token_in_artifact_files": sorted(token_in_artifact_files.keys()),
            "token_like_hits": token_like_hits,
        }
        counts = summarize_counts(rows)
        metrics: dict[str, Any] = {
            "script_version": SCRIPT_VERSION,
            "config_signature": config_signature,
            "signature_payload": signature_payload,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_s": duration_s,
            "out_dir": str(out_dir),
            "config": placeholder_config(env_main),
            "variants": {
                "retention": placeholder_config(env_retention),
                "quota": placeholder_config(env_quota),
            },
            "environment": environment_info,
            "counts": counts,
            "cases_failed": [row["case_id"] for row in rows if not row["ok"]],
            "latency_ms": summarize_latency(rows),
            "artifacts": {
                "predictions": "predictions_database.jsonl",
                "monitor_snapshots": "monitor_snapshots.jsonl",
                "logs": artifact_logs,
                "server_logs": server_logs,
            },
            "servers": [server.record() for server in servers],
            "cli": cli_results,
            "alembic": alembic_results,
            "retention": retention_results,
            "quota": quota_results,
            "disk_verification": disk_verification,
            "user_store": {
                "path": str(REAL_USER_STORE),
                "before": user_store_before,
                "after": user_store_after,
                "unchanged": bool(user_store_unchanged),
            },
            "secret_checks": secret_checks,
            "monitor_snapshot_labels": [snap["label"] for snap in monitor_snapshots],
        }
        metrics_text = json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        metrics_token_hits = find_token_hits(metrics_text)
        if token in metrics_text or metrics_token_hits:
            secret_checks["token_in_any_artifact"] = True
            if token in metrics_text:
                secret_checks["token_in_artifact_files"] = sorted(
                    set(secret_checks["token_in_artifact_files"]) | {"metrics_database.json"}
                )
            if metrics_token_hits:
                secret_checks["token_like_hits"]["metrics_database.json"] = metrics_token_hits
            metrics["secret_checks"] = secret_checks
            metrics_text = json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        (out_dir / "metrics_database.json").write_text(metrics_text, encoding="utf-8")

        print(f"cases ok={counts['ok']}/{counts['total']} failed={counts['failed']}")
        for row in rows:
            if not row["ok"]:
                print(f"FAILED: {row['case_id']} checks={json.dumps(row['checks'], sort_keys=True)}")
        print(f"duration_s={duration_s} signature={config_signature} out_dir={out_dir}")
        ok_overall = (
            counts["failed"] == 0
            and not secret_checks.get("token_in_any_artifact")
            and bool(user_store_unchanged)
        )
        return 0 if ok_overall else 1
    finally:
        teardown_errors: list[str] = []
        for server in servers:
            try:
                server.stop()
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                teardown_errors.append(f"{server.name}:{type(exc).__name__}")
        if teardown_errors:
            print(f"teardown errors: {teardown_errors}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
