#!/usr/bin/env python3
"""Independent verification and summary for the Phase 10 database/storage evaluation.

Reads the artifacts produced by ``run_phase10_database_storage_eval.py`` from an isolated
evaluation directory (never the real user visual-memory store) and:

  - recomputes case counts, category breakdown, latency summaries and failed-case lists
    from ``predictions_database.jsonl`` and compares them to ``metrics_database.json``;
  - recomputes the config signature from the stored signature payload and the backend
    code hash from the current repository files;
  - independently inspects the isolated SQLite databases, visual-memory stores, backup
    manifests/hashes and restored/retention/quota directories on disk;
  - verifies monitor snapshots, server logs, CLI/Alembic logs and artifact integrity;
  - checks the real user store metadata fingerprint is unchanged and still untouched;
  - scans artifacts for leaked bearer/query tokens, absolute eval paths in case rows and
    non-empty cloud/credential config fields;
  - writes ``phase10_summary.json`` and ``phase10_summary.md`` next to the artifacts.

Exit code is 0 only when there are zero consistency errors and zero failed cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_DIR = Path("/mnt/supervision-ai/experiments/phase10")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
SCRIPT_VERSION = "phase10-storage-analyze-v1"
PATH_MARKERS = ("/mnt/", "/home/", "/tmp/", "C:\\")
REQUIRED_TABLES = [
    "alembic_version",
    "app_settings",
    "audit_events",
    "chat_messages",
    "chat_sessions",
    "jobs",
]
DB_COUNT_TABLES = (
    "chat_sessions",
    "chat_messages",
    "jobs",
    "app_settings",
    "audit_events",
)
EXPECTED_SNAPSHOT_LABELS = [
    "main_baseline",
    "main_after_workload",
    "main_before_stop",
    "main_restart_baseline",
    "main_restart_final",
    "retention_final",
    "quota_final",
]
ZERO_COUNTS = {
    "chat_sessions": 0,
    "chat_messages": 0,
    "jobs": 0,
    "app_settings": 0,
    "audit_events": 0,
}
FORBIDDEN_BACKUP_PARTS = {".env", "models", "datasets", "experiments", "logs", "secrets"}

SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"[?&]token=[A-Za-z0-9._~+/=-]{16,}"),
)


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def close_enough(left: Any, right: Any, tolerance: float = 1e-6) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, bool) or isinstance(right, bool):
            return left == right
        return math.isclose(float(left), float(right), abs_tol=tolerance, rel_tol=0.0)
    return left == right


def compare_dicts(
    expected: dict[str, Any], actual: dict[str, Any], path: str, errors: list[str]
) -> None:
    if set(expected) != set(actual):
        errors.append(f"{path}: keys differ expected={sorted(expected)} actual={sorted(actual)}")
        return
    for key in sorted(expected):
        a, b = expected[key], actual[key]
        if isinstance(a, dict) and isinstance(b, dict):
            compare_dicts(a, b, f"{path}.{key}", errors)
        elif not close_enough(a, b, tolerance=1e-3 if "ms" in key else 1e-6):
            errors.append(f"{path}.{key}: expected={a!r} actual={b!r}")


def check_equal(label: str, actual: Any, expected: Any, errors: list[str]) -> None:
    if not close_enough(actual, expected):
        errors.append(f"{label}: expected={expected!r} actual={actual!r}")


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def find_tokens(text: str) -> list[str]:
    hits: list[str] = []
    for pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            hits.append(sha256_text(match.group(0))[:12])
    return sorted(set(hits))


def has_path_leak(text: str) -> bool:
    return any(marker in str(text) for marker in PATH_MARKERS)


# --------------------------------------------------------------------------- read-only disk inspection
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
        for table in DB_COUNT_TABLES:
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


def sqlite_rows(path: Path, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Read-only query helper restricted to inspection queries used below."""
    if not path.is_file():
        return []
    if not query.lstrip().lower().startswith("select "):
        raise ValueError("only read-only SELECT queries are allowed")
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return []
    try:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(query, params).fetchall()]
    except sqlite3.Error:
        return []
    finally:
        connection.close()


def visual_state(store_dir: Path) -> dict[str, Any]:
    """Read-only metadata summary of a visual-memory store directory."""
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
            entry.name
            for entry in images_dir.iterdir()
            if entry.is_file() and not entry.is_symlink()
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
    tmp_entries: list[str] = []
    if backups_dir.is_dir():
        for entry in sorted(backups_dir.iterdir(), key=lambda item: item.name, reverse=True):
            if entry.name.startswith("."):
                tmp_entries.append(entry.name)
                continue
            if entry.is_symlink() or not entry.is_dir():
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
            sidecars = sorted(
                path.relative_to(entry).as_posix()
                for path in entry.rglob("*")
                if path.is_file() and path.name.endswith(("-wal", "-shm", "-journal"))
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
                    "central_sha256": central.get("sha256"),
                    "visual_included": bool(visual.get("included")),
                    "visual_image_count": int(visual.get("image_count") or 0),
                    "visual_images": list(visual.get("images") or []),
                    "file_count": len(files),
                    "file_keys": file_keys,
                    "disk_file_count": len(disk_files),
                    "mismatched_files": mismatches,
                    "hashes_ok": not mismatches,
                    "total_bytes": manifest.get("total_bytes"),
                    "excludes": manifest.get("excludes") or [],
                    "forbidden_paths": forbidden,
                    "sidecars": sidecars,
                }
            )
    return {"count": len(entries), "backups": entries, "tmp_entries": tmp_entries}


def dir_regular_bytes(path: Path) -> int:
    """Sum regular-file bytes without following symlinks (absent -> 0)."""
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        try:
            total += int(item.stat().st_size)
        except OSError:
            continue
    return total


def sanitized_config_ok(config: dict[str, Any], errors: list[str], label: str) -> None:
    if "api_token" in config:
        errors.append(f"{label}: sanitized config still contains api_token")
    for key, value in config.items():
        if key == "api_token_configured":
            continue
        if key.endswith(("_key", "_endpoint", "_token", "_secret")) and value:
            errors.append(f"{label}: non-empty credential-like config field: {key}")
        if any(marker in key.lower() for marker in ("password", "credential")) and value:
            errors.append(f"{label}: non-empty credential-like config field: {key}")
    if config.get("api_token_configured") is not True:
        errors.append(f"{label}: config did not record api_token_configured=true")
    for name in ("ocr", "asr", "tts"):
        if config.get(f"{name}_cloud_enabled") is not False:
            errors.append(f"{label}: {name}_cloud_enabled is not false")
    llm_base = str(config.get("llm_base_url") or "")
    if not any(host in llm_base for host in ("127.0.0.1", "localhost", "::1")):
        errors.append(f"{label}: LLM base URL is not loopback: {llm_base!r}")
    dumped = json.dumps(config, ensure_ascii=False)
    if has_path_leak(dumped):
        errors.append(f"{label}: sanitized config contains an absolute path marker")
    if config.get("data_dir") != "<eval_data_dir>" or config.get("port") != 0:
        errors.append(f"{label}: placeholder data_dir/port not normalized")


# --------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_EVAL_DIR)
    args = parser.parse_args()
    eval_dir = args.dir.resolve()
    predictions_path = eval_dir / "predictions_database.jsonl"
    snapshots_path = eval_dir / "monitor_snapshots.jsonl"
    metrics_path = eval_dir / "metrics_database.json"
    for path in (predictions_path, snapshots_path, metrics_path):
        if not path.is_file():
            raise SystemExit(f"missing evaluation artifact: {path}")

    errors: list[str] = []
    warnings: list[str] = []
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = load_jsonl(predictions_path)
    snapshots = load_jsonl(snapshots_path)

    if metrics.get("out_dir") != str(eval_dir):
        errors.append(f"metrics out_dir mismatch: {metrics.get('out_dir')!r} vs {str(eval_dir)!r}")

    # ------------------------------------------------------------------ recompute aggregates
    counts = summarize_rows(rows)
    latency = summarize_latency(rows)
    expected_failed = [row["case_id"] for row in rows if not row["ok"]]
    if counts != metrics.get("counts"):
        errors.append(f"counts mismatch: recomputed={counts} stored={metrics.get('counts')}")
    compare_dicts(latency, metrics.get("latency_ms") or {}, "latency_ms", errors)
    if expected_failed != list(metrics.get("cases_failed") or []):
        errors.append(
            f"cases_failed mismatch: recomputed={expected_failed} "
            f"stored={metrics.get('cases_failed')}"
        )
    if rows and counts["failed"]:
        errors.append(f"{counts['failed']} evaluation case(s) failed: {expected_failed}")
    if metrics.get("cases_failed"):
        errors.append(f"stored failed cases: {metrics.get('cases_failed')}")
    for row in rows:
        checks = row.get("checks")
        if not isinstance(checks, dict) or not checks:
            errors.append(f"case {row.get('case_id')}: missing checks")
        elif not all(bool(value) for value in checks.values()):
            errors.append(f"case {row.get('case_id')}: non-passing checks in serialized row")

    # ------------------------------------------------------------------ signature + code hash
    signature_payload = metrics.get("signature_payload") or {}
    if sorted(signature_payload.keys()) != ["config", "environment", "script_version", "variants"]:
        errors.append(f"signature payload keys unexpected: {sorted(signature_payload.keys())}")
    recomputed_signature = sha256_text(
        json.dumps(signature_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    if recomputed_signature != metrics.get("config_signature"):
        errors.append(
            f"config signature mismatch: recomputed={recomputed_signature} "
            f"stored={metrics.get('config_signature')}"
        )
    if signature_payload.get("script_version") != metrics.get("script_version"):
        errors.append("signature payload script_version does not match metrics script_version")
    if signature_payload.get("config") != metrics.get("config"):
        errors.append("signature payload config differs from metrics config")
    if signature_payload.get("variants") != metrics.get("variants"):
        errors.append("signature payload variants differ from metrics variants")
    if signature_payload.get("environment") != metrics.get("environment"):
        errors.append("signature payload environment differs from metrics environment")
    stored_code_hash = ((metrics.get("environment") or {}).get("code_hash")) or ""
    current_code_hash = code_hash()
    if stored_code_hash != current_code_hash:
        errors.append(
            "backend code hash changed since evaluation: "
            f"stored={stored_code_hash[:16]} current={current_code_hash[:16]}"
        )
    stale_signatures = [
        row["case_id"]
        for row in rows
        if row.get("config_signature") != metrics.get("config_signature")
    ]
    if stale_signatures:
        errors.append(f"prediction rows with mismatched config signature: {stale_signatures}")

    # ------------------------------------------------------------------ config + secret hygiene
    config = metrics.get("config") or {}
    sanitized_config_ok(config, errors, "config")
    variants = metrics.get("variants") or {}
    if sorted(variants.keys()) != ["quota", "retention"]:
        errors.append(f"variants keys unexpected: {sorted(variants.keys())}")
    for name, variant in variants.items():
        if not isinstance(variant, dict):
            errors.append(f"variant {name}: not an object")
            continue
        sanitized_config_ok(variant, errors, f"variant {name}")
    if config.get("storage_quota_gb") != 0.0:
        errors.append("main config storage_quota_gb is not 0.0 (quota should be disabled)")
    if (variants.get("quota") or {}).get("storage_quota_gb") != 1e-9:
        errors.append("quota variant did not use 1e-9 GB test quota")
    if (variants.get("retention") or {}).get("visual_memory_retention_days") != 1:
        errors.append("retention variant did not enable 1-day visual-memory retention")
    for name in ("ocr", "asr", "tts"):
        if (config.get(f"{name}_cloud_enabled") is not False) or (
            (variants.get("retention") or {}).get(f"{name}_cloud_enabled") is not False
        ):
            errors.append(f"{name}_cloud_enabled is not false in all evaluation configs")

    rows_text = predictions_path.read_text(encoding="utf-8")
    snapshots_text = snapshots_path.read_text(encoding="utf-8")
    metrics_text = metrics_path.read_text(encoding="utf-8")
    if has_path_leak(rows_text):
        errors.append("prediction case rows contain an absolute path marker")
    if str(eval_dir) in rows_text:
        errors.append("prediction case rows contain the evaluation directory path")
    artifact_texts = {
        "predictions_database.jsonl": rows_text,
        "monitor_snapshots.jsonl": snapshots_text,
        "metrics_database.json": metrics_text,
    }
    artifacts = metrics.get("artifacts") or {}
    if artifacts.get("predictions") != "predictions_database.jsonl":
        errors.append("unexpected predictions artifact name")
    if artifacts.get("monitor_snapshots") != "monitor_snapshots.jsonl":
        errors.append("unexpected monitor_snapshots artifact name")
    log_rels = list(artifacts.get("logs") or [])
    server_log_rels = list(artifacts.get("server_logs") or [])
    if not log_rels:
        errors.append("no log files listed in artifacts")
    if sorted(server_log_rels) != sorted(
        [
            "logs/main_server.log",
            "logs/main_server_restart.log",
            "logs/retention_server.log",
            "logs/quota_server.log",
        ]
    ):
        errors.append(f"server_logs list unexpected: {server_log_rels}")
    for log_rel in sorted(set(log_rels) | set(server_log_rels)):
        log_path = eval_dir / log_rel
        if not log_path.is_file():
            errors.append(f"artifact log missing: {log_rel}")
            continue
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            errors.append(f"artifact log empty: {log_rel}")
        artifact_texts[log_rel] = text
        if str(eval_dir) in text:
            errors.append(f"evaluation directory path leaked into log: {log_rel}")
        if log_rel not in server_log_rels and has_path_leak(text):
            errors.append(f"absolute path marker leaked into CLI/Alembic log: {log_rel}")
        for line in text.splitlines():
            if "/mnt/" in line:
                errors.append(f"absolute /mnt path leaked into log: {log_rel}")
            if "/home/" in line and not (
                "/.venv/" in line and ("Warning" in line or "warnings.warn" in line)
            ):
                errors.append(f"unexpected /home path in log: {log_rel}")
    token_hits: dict[str, list[str]] = {}
    for name, text in artifact_texts.items():
        hits = find_tokens(text)
        if hits:
            token_hits[name] = hits
    if token_hits:
        errors.append(f"bearer/token-like secrets found in artifacts: {sorted(token_hits)}")
    secret_checks = metrics.get("secret_checks") or {}
    if secret_checks.get("token_in_server_logs") is not False:
        errors.append("server logs were flagged as containing the API token")
    if secret_checks.get("token_in_any_artifact") is not False:
        errors.append("artifacts were flagged as containing the API token")
    if secret_checks.get("token_in_artifact_files") != []:
        errors.append(f"token_in_artifact_files unexpected: {secret_checks.get('token_in_artifact_files')}")
    if secret_checks.get("token_like_hits") != {}:
        errors.append(f"token_like_hits unexpected: {secret_checks.get('token_like_hits')}")

    # ------------------------------------------------------------------ user store integrity
    store_metrics = metrics.get("user_store") or {}
    store_now = fingerprint_store(REAL_USER_STORE)
    if store_metrics.get("path") != str(REAL_USER_STORE):
        errors.append(f"user_store path mismatch: {store_metrics.get('path')!r}")
    if store_metrics.get("before") != store_metrics.get("after"):
        errors.append("real user store fingerprint changed during evaluation")
    if store_now != store_metrics.get("after"):
        errors.append(
            "real user store fingerprint differs now from evaluation end: "
            f"now={store_now} stored={store_metrics.get('after')}"
        )
    if store_metrics.get("unchanged") is not True:
        errors.append("metrics did not record user_store.unchanged=true")
    if REAL_USER_STORE.resolve() in eval_dir.parents or eval_dir == REAL_USER_STORE.resolve():
        errors.append("evaluation directory is inside the real user store")
    for child in ("server_data", "retention_data", "quota_data", "cli_data", "restore_data"):
        child_path = (eval_dir / child / "storage/visual_memory").resolve()
        if REAL_USER_STORE.resolve() in child_path.parents or child_path == REAL_USER_STORE.resolve():
            errors.append(f"{child} points at the real user store")
    if store_now.get("exists"):
        warnings.append(
            "real user store exists and is non-empty; fingerprint was unchanged but verify ownership"
        )

    # ------------------------------------------------------------------ server + monitor snapshots
    servers = metrics.get("servers") or []
    server_names = sorted(str(server.get("name")) for server in servers)
    if server_names != ["main", "main_restart", "quota", "retention"]:
        errors.append(f"server lifecycle names unexpected: {server_names}")
    for server in servers:
        if not (
            server.get("started") is True
            and server.get("stopped") is True
            and server.get("pid")
            and server.get("token_configured") is True
        ):
            errors.append(f"server lifecycle record incomplete: {server}")
        data_dir = str(server.get("data_dir") or "")
        if data_dir.startswith("/") or ".." in data_dir:
            errors.append(f"server record data_dir is not a plain folder name: {data_dir!r}")
    for name in ("main_server.log", "retention_server.log"):
        text = artifact_texts.get(f"logs/{name}", "")
        if "Application startup complete." not in text or "Application shutdown complete." not in text:
            errors.append(f"{name}: missing startup/shutdown lifecycle lines")
    for name in ("main_server_restart.log", "quota_server.log"):
        text = artifact_texts.get(f"logs/{name}", "")
        if "Application startup complete." not in text or "Application shutdown complete." not in text:
            errors.append(f"{name}: missing startup/shutdown lifecycle lines")
    if "jobs_marked_interrupted count=2" not in artifact_texts.get("logs/main_server_restart.log", ""):
        errors.append("restart log does not record marking two interrupted jobs")
    for marker in (
        "job_persist_failed",
        "chat_persist_failed",
        "database_init_failed",
        "database_health_failed",
        "backup_audit_failed",
        "Traceback (most recent call last)",
    ):
        for log_rel, text in artifact_texts.items():
            if log_rel.startswith("logs/") and marker in text:
                errors.append(f"failure marker {marker!r} found in {log_rel}")

    snapshot_labels = [snap.get("label") for snap in snapshots]
    if snapshot_labels != list(metrics.get("monitor_snapshot_labels") or []):
        errors.append(
            f"monitor snapshot labels mismatch: {snapshot_labels} vs "
            f"{metrics.get('monitor_snapshot_labels')}"
        )
    if snapshot_labels != EXPECTED_SNAPSHOT_LABELS:
        errors.append(
            f"monitor snapshot labels unexpected: {snapshot_labels} (expected {EXPECTED_SNAPSHOT_LABELS})"
        )
    if not snapshots:
        errors.append("no monitor snapshots recorded")
    else:
        snap_by_label = {str(snap.get("label")): snap for snap in snapshots}
        for label, snap in snap_by_label.items():
            ts = str(snap.get("timestamp") or "")
            if not ts.endswith("Z"):
                errors.append(f"snapshot {label}: timestamp not UTC Z ({ts!r})")
            db = snap.get("database") or {}
            if db.get("ok") is not True or db.get("revision") != "0002_audit":
                errors.append(f"snapshot {label}: database health not ok/head: {db}")
        baseline = snap_by_label.get("main_baseline") or {}
        if not all(
            value is False for value in (baseline.get("services_instantiated") or {}).values()
        ):
            errors.append("main_baseline snapshot shows instantiated services")
        if (baseline.get("queue") or {}).get("submitted_total") != 0:
            errors.append("main_baseline snapshot shows submitted jobs")
        after_workload = snap_by_label.get("main_after_workload") or {}
        after_services = after_workload.get("services_instantiated") or {}
        if not (
            after_services.get("memory") is True
            and after_services.get("brain") is True
            and after_services.get("ocr") is False
            and after_services.get("asr") is False
            and after_services.get("tts") is False
        ):
            errors.append(f"main_after_workload services unexpected: {after_services}")
        ret_final = snap_by_label.get("retention_final") or {}
        ret_services = ret_final.get("services_instantiated") or {}
        if not (
            ret_services.get("memory") is True
            and ret_services.get("brain") is True
            and ret_services.get("ocr") is False
            and ret_services.get("asr") is False
            and ret_services.get("tts") is False
        ):
            errors.append(f"retention_final services unexpected: {ret_services}")
        quota_final = snap_by_label.get("quota_final") or {}
        if not all(
            value is False for value in (quota_final.get("services_instantiated") or {}).values()
        ):
            errors.append("quota_final snapshot shows instantiated services")
        if (quota_final.get("queue") or {}).get("submitted_total") != 0:
            errors.append("quota_final snapshot shows submitted jobs")
        if ((quota_final.get("database") or {}).get("counts") or {}) != {
            "chat_sessions": 0,
            "chat_messages": 0,
            "jobs": 0,
            "settings": 0,
            "audit_events": 0,
        }:
            errors.append("quota_final snapshot database counts are not zero")

    # ------------------------------------------------------------------ CLI / Alembic / retention / quota metrics
    cli = metrics.get("cli") or {}
    cli_init = cli.get("init") or {}
    if cli_init.get("rc") != 0 or cli_init.get("revision") != "0002_audit":
        errors.append(f"CLI init result unexpected: {cli_init}")
    if sorted(cli_init.get("tables") or []) != REQUIRED_TABLES:
        errors.append(f"CLI init tables unexpected: {cli_init.get('tables')}")
    cli_status = cli.get("status") or {}
    if (
        cli_status.get("rc") != 0
        or cli_status.get("current") != "0002_audit"
        or cli_status.get("head") != "0002_audit"
        or cli_status.get("known") != ["0001_initial", "0002_audit"]
    ):
        errors.append(f"CLI status result unexpected: {cli_status}")
    cli_backup = cli.get("backup") or {}
    if not (
        cli_backup.get("rc") == 0
        and cli_backup.get("label") == "cli"
        and str(cli_backup.get("name") or "").endswith("_cli")
        and cli_backup.get("file_count") == 1
        and cli_backup.get("visual_included") is False
        and cli_backup.get("manifest_hashes_recomputed") is True
    ):
        errors.append(f"CLI backup result unexpected: {cli_backup}")
    cli_verify = cli.get("verify") or {}
    if (
        cli_verify.get("rc") != 0
        or cli_verify.get("ok") is not True
        or cli_verify.get("checked_files") != 1
        or cli_verify.get("errors") != 0
    ):
        errors.append(f"CLI verify result unexpected: {cli_verify}")
    cli_restore_fresh = cli.get("restore_fresh") or {}
    if not (
        cli_restore_fresh.get("rc") == 0
        and cli_restore_fresh.get("ok") is True
        and cli_restore_fresh.get("files_restored") == 1
        and cli_restore_fresh.get("visual_memory_restored") is False
    ):
        errors.append(f"CLI fresh restore result unexpected: {cli_restore_fresh}")
    cli_restore_visual = cli.get("restore_visual_force") or {}
    if not (
        cli_restore_visual.get("rc") == 0
        and cli_restore_visual.get("ok") is True
        and cli_restore_visual.get("central_database_restored") is True
        and cli_restore_visual.get("visual_memory_restored") is True
        and cli_restore_visual.get("files_restored") == 4
        and cli_restore_visual.get("restored_counts")
        == {
            "audit_events": 3,
            "chat_messages": 2,
            "chat_sessions": 1,
            "jobs": 4,
            "settings": 0,
        }
        and cli_restore_visual.get("restored_observations") == 2
        and cli_restore_visual.get("restored_images") == 2
    ):
        errors.append(f"CLI visual restore result unexpected: {cli_restore_visual}")

    alembic = metrics.get("alembic") or {}
    alembic_upgrade = alembic.get("upgrade") or {}
    if (
        alembic_upgrade.get("rc") != 0
        or alembic_upgrade.get("revision") != "0002_audit"
        or sorted(alembic_upgrade.get("tables") or []) != REQUIRED_TABLES
    ):
        errors.append(f"Alembic upgrade result unexpected: {alembic_upgrade}")
    alembic_current = alembic.get("current") or {}
    if alembic_current.get("rc") != 0 or "0002_audit" not in str(
        alembic_current.get("stdout") or ""
    ):
        errors.append(f"Alembic current result unexpected: {alembic_current}")
    alembic_check = alembic.get("check") or {}
    if alembic_check.get("rc") != 0 or alembic_check.get("no_new_operations") is not True:
        errors.append(f"Alembic check result unexpected: {alembic_check}")

    retention = metrics.get("retention") or {}
    preview_before = retention.get("preview_before") or {}
    check_equal(
        "retention.preview_before.jobs_eligible", preview_before.get("jobs_eligible"), 1, errors
    )
    check_equal(
        "retention.preview_before.chat_messages_eligible",
        preview_before.get("chat_messages_eligible"),
        2,
        errors,
    )
    if (preview_before.get("visual_memory") or {}) != {
        "configured_days": 1,
        "enabled": True,
        "exists": False,
        "eligible": 0,
    }:
        errors.append(f"retention preview_before visual unexpected: {preview_before.get('visual_memory')}")
    preview_eligible = retention.get("preview_eligible") or {}
    if (
        preview_eligible.get("jobs_eligible") != 1
        or preview_eligible.get("chat_messages_eligible") != 2
        or (preview_eligible.get("visual_memory") or {}).get("eligible") != 1
        or (preview_eligible.get("visual_memory") or {}).get("exists") is not True
    ):
        errors.append(f"retention preview_eligible unexpected: {preview_eligible}")
    cli_dry_run = retention.get("cli_dry_run") or {}
    if not (
        cli_dry_run.get("rc") == 0
        and cli_dry_run.get("applied") is False
        and cli_dry_run.get("jobs_eligible") == 1
        and cli_dry_run.get("chat_messages_eligible") == 2
        and (cli_dry_run.get("visual_memory") or {}).get("eligible") == 1
        and cli_dry_run.get("deleted")
        == {
            "chat_messages": 0,
            "chat_sessions": 0,
            "jobs": 0,
            "visual_memory_images": 0,
            "visual_memory_observations": 0,
        }
    ):
        errors.append(f"CLI prune dry-run unexpected: {cli_dry_run}")
    cli_refusal = retention.get("cli_refusal") or {}
    if cli_refusal != {
        "missing_rc": 2,
        "missing_error": "confirmation_required",
        "wrong_rc": 2,
        "wrong_error": "confirmation_required",
    }:
        errors.append(f"CLI prune visual refusal unexpected: {cli_refusal}")
    core_prune = retention.get("core_prune") or {}
    if (
        core_prune.get("applied") is not True
        or core_prune.get("deleted")
        != {
            "chat_messages": 2,
            "chat_sessions": 1,
            "jobs": 1,
            "visual_memory_images": 0,
            "visual_memory_observations": 0,
        }
        or core_prune.get("disk_counts") != {**ZERO_COUNTS, "chat_sessions": 1, "chat_messages": 2, "jobs": 4, "audit_events": 1}
        or core_prune.get("session_ids") != ["retention-fresh-chat"]
        or core_prune.get("job_ids_count") != 4
    ):
        errors.append(f"core prune result unexpected: {core_prune}")
    visual_prune = retention.get("visual_prune") or {}
    if (
        visual_prune.get("applied") is not True
        or visual_prune.get("deleted")
        != {
            "chat_messages": 0,
            "chat_sessions": 0,
            "jobs": 0,
            "visual_memory_images": 1,
            "visual_memory_observations": 1,
        }
        or visual_prune.get("disk_counts")
        != {**ZERO_COUNTS, "chat_sessions": 1, "chat_messages": 2, "jobs": 4, "audit_events": 2}
        or visual_prune.get("preview_after")
        != {
            "jobs_eligible": 0,
            "chat_messages_eligible": 0,
            "visual_memory": {
                "configured_days": 1,
                "enabled": True,
                "exists": True,
                "eligible": 0,
            },
        }
    ):
        errors.append(f"visual prune result unexpected: {visual_prune}")
    retention_events = retention.get("audit_events") or []
    if len(retention_events) != 2:
        errors.append(f"retention audit events count unexpected: {len(retention_events)}")
    else:
        if retention_events[0].get("detail") != {
            "chat_messages": 0,
            "chat_sessions": 0,
            "jobs": 0,
            "visual_memory_images": 1,
            "visual_memory_observations": 1,
        }:
            errors.append(f"retention newest audit detail unexpected: {retention_events[0]}")
        if retention_events[1].get("detail") != {
            "chat_messages": 2,
            "chat_sessions": 1,
            "jobs": 1,
            "visual_memory_images": 0,
            "visual_memory_observations": 0,
        }:
            errors.append(f"retention older audit detail unexpected: {retention_events[1]}")
        for event in retention_events:
            if (
                event.get("event_type") != "retention.pruned"
                or event.get("actor") != "api"
                or event.get("subject") is not None
            ):
                errors.append(f"retention audit event metadata unexpected: {event}")

    quota = metrics.get("quota") or {}
    quota_storage = quota.get("storage") or {}
    if not (
        quota_storage.get("quota_enabled") is True
        and quota_storage.get("quota_bytes") == 1
        and quota_storage.get("quota_ok") is False
        and int(quota_storage.get("used_bytes") or 0) > 1
    ):
        errors.append(f"quota storage snapshot unexpected: {quota_storage}")
    quota_rejection = quota.get("rejection") or {}
    if not (
        quota_rejection.get("status_code") == 507
        and quota_rejection.get("code") == "storage_quota_exceeded"
        and bool(quota_rejection.get("message"))
    ):
        errors.append(f"quota rejection result unexpected: {quota_rejection}")
    quota_after = quota.get("after_rejection") or {}
    if quota_after.get("services_instantiated") != {
        "memory": False,
        "brain": False,
        "ocr": False,
        "asr": False,
        "tts": False,
    }:
        errors.append(f"quota after_rejection services unexpected: {quota_after.get('services_instantiated')}")
    if (
        (quota_after.get("queue") or {}).get("submitted_total") != 0
        or (quota_after.get("queue") or {}).get("succeeded_total") != 0
        or (quota_after.get("queue") or {}).get("failed_total") != 0
        or (quota_after.get("queue") or {}).get("queued") != 0
        or (quota_after.get("queue") or {}).get("running") != 0
    ):
        errors.append(f"quota after_rejection queue unexpected: {quota_after.get('queue')}")
    if (quota_after.get("database") or {}).get("counts") != {
        "chat_sessions": 0,
        "chat_messages": 0,
        "jobs": 0,
        "settings": 0,
        "audit_events": 0,
    }:
        errors.append(f"quota after_rejection database counts unexpected: {quota_after.get('database')}")

    # ------------------------------------------------------------------ independent disk facts
    main_data = eval_dir / "server_data"
    retention_data = eval_dir / "retention_data"
    quota_data = eval_dir / "quota_data"
    cli_data = eval_dir / "cli_data"
    restore_data = eval_dir / "restore_data"
    alembic_data = eval_dir / "alembic_data"
    stored_disk = metrics.get("disk_verification") or {}

    main_db_path = main_data / "storage/database/supervision.db"
    main_db = sqlite_state(main_db_path)
    main_db_expected = {
        "integrity_check": "ok",
        "foreign_key_errors": 0,
        "journal_mode": "wal",
        "tables": REQUIRED_TABLES,
        "revision": "0002_audit",
        "counts": {
            "chat_sessions": 1,
            "chat_messages": 2,
            "jobs": 6,
            "app_settings": 0,
            "audit_events": 4,
        },
    }
    for key, expected in main_db_expected.items():
        check_equal(f"main db {key}", main_db.get(key), expected, errors)
    stored_main_db = (stored_disk.get("main") or {}).get("database") or {}
    for key in main_db_expected:
        check_equal(f"stored main db {key}", stored_main_db.get(key), main_db.get(key), errors)

    main_jobs = sqlite_rows(
        main_db_path,
        "SELECT id, kind, status, duration_ms, result, error FROM jobs",
    )
    if len(main_jobs) != 6:
        errors.append(f"main jobs query returned {len(main_jobs)} rows, expected 6")
    jobs_by_id = {str(job.get("id")): job for job in main_jobs}
    for job_id, is_queued in (("eval-job-crash-queued", True), ("eval-job-crash-running", False)):
        job = jobs_by_id.get(job_id)
        if not job:
            errors.append(f"main DB missing seeded crash job {job_id}")
            continue
        if job.get("status") != "failed":
            errors.append(f"{job_id}: status expected failed, got {job.get('status')!r}")
        try:
            error_payload = json.loads(job.get("error") or "{}")
        except ValueError:
            error_payload = {}
        if error_payload.get("code") != "server_restarted":
            errors.append(f"{job_id}: error code not server_restarted: {job.get('error')!r}")
        if is_queued and job.get("duration_ms") is not None:
            errors.append(f"{job_id}: queued interrupted job has duration_ms {job.get('duration_ms')!r}")
        if not is_queued and job.get("duration_ms") is None:
            errors.append(f"{job_id}: running interrupted job lost duration_ms")
    status_counts: dict[str, int] = {}
    for job in main_jobs:
        status = str(job.get("status"))
        status_counts[status] = status_counts.get(status, 0) + 1
    if status_counts != {"succeeded": 4, "failed": 2}:
        errors.append(f"main jobs status counts unexpected: {status_counts}")

    main_audit = sqlite_rows(
        main_db_path,
        "SELECT id, event_type, actor, subject, detail, created_at FROM audit_events ORDER BY id",
    )
    audit_type_counts: dict[str, int] = {}
    for event in main_audit:
        event_type = str(event.get("event_type"))
        audit_type_counts[event_type] = audit_type_counts.get(event_type, 0) + 1
        if event.get("actor") != "api":
            errors.append(f"main audit event actor not api: {event}")
    if audit_type_counts != {"chat.session_deleted": 1, "backup.created": 3}:
        errors.append(f"main audit type counts unexpected: {audit_type_counts}")
    audit_subjects = sorted(str(event.get("subject")) for event in main_audit)
    if "eval-ws-session" not in audit_subjects:
        errors.append("main audit missing eval-ws-session subject")
    backup_audit_subjects = sorted(
        str(event.get("subject"))
        for event in main_audit
        if event.get("event_type") == "backup.created"
    )
    if len(backup_audit_subjects) != 3:
        errors.append(f"backup.created audit subjects unexpected: {backup_audit_subjects}")
    for event in main_audit:
        if event.get("event_type") == "backup.created":
            try:
                detail = json.loads(event.get("detail") or "{}")
            except ValueError:
                detail = {}
            if not (
                detail.get("file_count") == 4
                and detail.get("visual_memory_included") is True
                and int(detail.get("total_bytes") or 0) > 0
            ):
                errors.append(f"backup.created audit detail unexpected: {detail}")

    main_visual_dir = main_data / "storage/visual_memory"
    main_visual = visual_state(main_visual_dir)
    if not (
        main_visual.get("integrity_check") == "ok"
        and main_visual.get("observations") == 2
        and main_visual.get("ids") == ["eval-obs-1", "eval-obs-2"]
        and main_visual.get("images") == 2
        and main_visual.get("image_names") == ["eval-obs-1.png", "eval-obs-2.png"]
    ):
        errors.append(f"main visual store unexpected: {main_visual}")
    stored_main_visual = (stored_disk.get("main") or {}).get("visual_memory") or {}
    for key in ("integrity_check", "observations", "ids", "images", "image_names"):
        check_equal(f"stored main visual {key}", stored_main_visual.get(key), main_visual.get(key), errors)
    main_image_hashes = image_hash_map(main_visual_dir / "images")

    main_backups_scan = scan_backups(main_data / "backups")
    if main_backups_scan.get("count") != 2:
        errors.append(f"main backups count expected 2, got {main_backups_scan.get('count')}")
    if main_backups_scan.get("tmp_entries"):
        errors.append(f"main backups contain temp entries: {main_backups_scan.get('tmp_entries')}")
    main_backup_entries = {entry.get("name"): entry for entry in main_backups_scan["backups"]}
    stored_main_backups = (stored_disk.get("main") or {}).get("backups") or {}
    b_names = sorted(main_backup_entries.keys())
    check_equal("stored main backup names", stored_main_backups.get("names"), b_names, errors)
    if b_names:
        b3_name = b_names[-1]
        b2_name = b_names[-2] if len(b_names) > 1 else ""
        b3_entry = main_backup_entries.get(b3_name) or {}
        b2_entry = main_backup_entries.get(b2_name) or {}
        if not (
            b3_entry.get("manifest") is True
            and b3_entry.get("schema") == "supervision.backup.v1"
            and b3_entry.get("label") == "eval3"
            and b3_entry.get("hashes_ok") is True
            and b3_entry.get("mismatched_files") == []
            and b3_entry.get("file_count") == 4
            and b3_entry.get("disk_file_count") == 4
            and b3_entry.get("visual_included") is True
            and b3_entry.get("visual_image_count") == 2
            and b3_entry.get("central_revision") == "0002_audit"
            and b3_entry.get("central_counts")
            == {"chat_sessions": 1, "chat_messages": 2, "jobs": 4, "app_settings": 0}
            and b3_entry.get("forbidden_paths") == []
            and b3_entry.get("sidecars") == []
            and b3_entry.get("excludes")
            and {"models", "datasets", "experiments", "logs", ".env", "backups", "secrets"}.issubset(
                set(b3_entry.get("excludes") or [])
            )
            and sorted(b3_entry.get("file_keys") or [])
            == [
                "supervision.db",
                "visual_memory/images/eval-obs-1.png",
                "visual_memory/images/eval-obs-2.png",
                "visual_memory/visual_memory.sqlite3",
            ]
        ):
            errors.append(f"newest backup {b3_name} verification unexpected: {b3_entry}")
        b3_images = image_hash_map(main_data / "backups" / b3_name / "visual_memory/images")
        if b3_images != main_image_hashes or len(main_image_hashes) != 2:
            errors.append("newest backup visual images do not match main visual store")
        b3_visual = visual_state(main_data / "backups" / b3_name / "visual_memory")
        if not (
            b3_visual.get("integrity_check") == "ok"
            and b3_visual.get("observations") == 2
            and b3_visual.get("ids") == ["eval-obs-1", "eval-obs-2"]
        ):
            errors.append(f"newest backup visual DB unexpected: {b3_visual}")
        if not (
            b2_entry.get("manifest") is True
            and b2_entry.get("label") == "eval2"
            and b2_entry.get("hashes_ok") is False
            and b2_entry.get("mismatched_files") == ["supervision.db"]
            and b2_entry.get("file_count") == 4
            and b2_entry.get("disk_file_count") == 4
            and b2_entry.get("visual_included") is True
            and b2_entry.get("forbidden_paths") == []
            and b2_entry.get("sidecars") == []
        ):
            errors.append(f"older tampered backup {b2_name} unexpected: {b2_entry}")
        stored_b3 = stored_main_backups.get("b3") or {}
        stored_b2 = stored_main_backups.get("b2") or {}
        for key in (
            "hashes_ok",
            "file_count",
            "disk_file_count",
            "mismatched_files",
            "visual_included",
            "visual_image_count",
            "central_revision",
            "total_bytes",
        ):
            check_equal(f"stored b3 {key}", stored_b3.get(key), b3_entry.get(key), errors)
        for key in ("hashes_ok", "file_count", "disk_file_count", "mismatched_files"):
            check_equal(f"stored b2 {key}", stored_b2.get(key), b2_entry.get(key), errors)
        if stored_main_backups.get("b3_images_match_source") is not True:
            errors.append("stored main backups did not record b3_images_match_source=true")
        if sorted(set(b_names) - set(backup_audit_subjects)):
            errors.append("current backup names not present in audit backup.created subjects")
    else:
        errors.append("no backups found in main data dir")

    # CLI isolated data dir
    cli_db_path = cli_data / "storage/database/supervision.db"
    cli_db = sqlite_state(cli_db_path)
    for key, expected in {
        "integrity_check": "ok",
        "revision": "0002_audit",
        "foreign_key_errors": 0,
        "counts": ZERO_COUNTS,
    }.items():
        check_equal(f"cli db {key}", cli_db.get(key), expected, errors)
    if (cli_data / "storage/visual_memory").exists():
        errors.append("CLI data dir unexpectedly contains visual_memory")
    cli_scan = scan_backups(cli_data / "backups")
    if cli_scan.get("count") != 1 or cli_scan.get("tmp_entries"):
        errors.append(f"CLI backups count/temp unexpected: {cli_scan}")
    cli_entry = cli_scan["backups"][0] if cli_scan.get("backups") else {}
    if not (
        cli_entry.get("manifest") is True
        and cli_entry.get("schema") == "supervision.backup.v1"
        and cli_entry.get("label") == "cli"
        and cli_entry.get("hashes_ok") is True
        and cli_entry.get("mismatched_files") == []
        and cli_entry.get("file_count") == 1
        and cli_entry.get("disk_file_count") == 1
        and cli_entry.get("file_keys") == ["supervision.db"]
        and cli_entry.get("visual_included") is False
        and cli_entry.get("central_revision") == "0002_audit"
        and cli_entry.get("forbidden_paths") == []
        and cli_entry.get("sidecars") == []
        and {"models", "datasets", "experiments", "logs", ".env", "backups", "secrets"}.issubset(
            set(cli_entry.get("excludes") or [])
        )
        and cli_entry.get("name") == (cli.get("backup") or {}).get("name")
    ):
        errors.append(f"CLI backup entry unexpected: {cli_entry}")
    stored_cli = stored_disk.get("cli") or {}
    for key in ("integrity_check", "revision", "counts"):
        check_equal(
            f"stored cli db {key}", (stored_cli.get("database") or {}).get(key), cli_db.get(key), errors
        )
    for key in (
        "name",
        "hashes_ok",
        "file_count",
        "disk_file_count",
        "file_keys",
        "visual_included",
        "central_revision",
    ):
        check_equal(
            f"stored cli backup {key}",
            (stored_cli.get("backup") or {}).get(key),
            cli_entry.get(key),
            errors,
        )

    # Restore target (b3 backup restored with --force into restore_data)
    restore_db_path = restore_data / "storage/database/supervision.db"
    restore_db = sqlite_state(restore_db_path)
    restore_counts = {
        "chat_sessions": 1,
        "chat_messages": 2,
        "jobs": 4,
        "app_settings": 0,
        "audit_events": 3,
    }
    for key, expected in {
        "integrity_check": "ok",
        "revision": "0002_audit",
        "foreign_key_errors": 0,
        "counts": restore_counts,
    }.items():
        check_equal(f"restore db {key}", restore_db.get(key), expected, errors)
    restore_visual_dir = restore_data / "storage/visual_memory"
    restore_visual = visual_state(restore_visual_dir)
    if not (
        restore_visual.get("integrity_check") == "ok"
        and restore_visual.get("observations") == 2
        and restore_visual.get("ids") == ["eval-obs-1", "eval-obs-2"]
        and restore_visual.get("images") == 2
        and restore_visual.get("image_names") == ["eval-obs-1.png", "eval-obs-2.png"]
    ):
        errors.append(f"restore visual store unexpected: {restore_visual}")
    restore_image_hashes = image_hash_map(restore_visual_dir / "images")
    if restore_image_hashes != main_image_hashes or len(main_image_hashes) != 2:
        errors.append("restored visual images do not match main visual store")
    restore_audit = sqlite_rows(
        restore_db_path,
        "SELECT event_type, actor, subject FROM audit_events ORDER BY id",
    )
    restore_audit_types: dict[str, int] = {}
    for event in restore_audit:
        event_type = str(event.get("event_type"))
        restore_audit_types[event_type] = restore_audit_types.get(event_type, 0) + 1
    if restore_audit_types != {"backup.created": 2, "chat.session_deleted": 1}:
        errors.append(f"restore audit types unexpected: {restore_audit_types}")
    stored_restore = stored_disk.get("restore_target") or {}
    for key in ("integrity_check", "revision", "counts"):
        check_equal(
            f"stored restore central {key}",
            (stored_restore.get("central") or {}).get(key),
            restore_db.get(key),
            errors,
        )
    for key in ("integrity_check", "observations", "ids", "images"):
        check_equal(
            f"stored restore visual {key}",
            (stored_restore.get("visual") or {}).get(key),
            restore_visual.get(key),
            errors,
        )
    if stored_restore.get("images_match_main_source") is not True:
        errors.append("stored restore images_match_main_source is not true")

    # Retention data dir
    retention_db_path = retention_data / "storage/database/supervision.db"
    retention_db = sqlite_state(retention_db_path)
    retention_counts = {
        "chat_sessions": 1,
        "chat_messages": 2,
        "jobs": 4,
        "app_settings": 0,
        "audit_events": 2,
    }
    for key, expected in {
        "integrity_check": "ok",
        "revision": "0002_audit",
        "foreign_key_errors": 0,
        "counts": retention_counts,
    }.items():
        check_equal(f"retention db {key}", retention_db.get(key), expected, errors)
    retention_sessions = sqlite_rows(
        retention_db_path, "SELECT id FROM chat_sessions ORDER BY id"
    )
    if [row.get("id") for row in retention_sessions] != ["retention-fresh-chat"]:
        errors.append(f"retention chat sessions unexpected: {retention_sessions}")
    retention_jobs = sqlite_rows(retention_db_path, "SELECT id, status FROM jobs ORDER BY id")
    retention_job_ids = sorted(str(row.get("id")) for row in retention_jobs)
    if (
        len(retention_job_ids) != 4
        or "retention-old-job" in retention_job_ids
        or "retention-fresh-job" not in retention_job_ids
    ):
        errors.append(f"retention jobs unexpected: {retention_job_ids}")
    if any(row.get("status") != "succeeded" for row in retention_jobs):
        errors.append(f"retention jobs statuses unexpected: {retention_jobs}")
    retention_audit_rows = sqlite_rows(
        retention_db_path,
        "SELECT event_type, actor, subject, detail, created_at FROM audit_events "
        "ORDER BY created_at DESC, id DESC",
    )
    if len(retention_audit_rows) != 2:
        errors.append(f"retention audit row count unexpected: {len(retention_audit_rows)}")
    else:
        details = []
        for row in retention_audit_rows:
            if (
                row.get("event_type") != "retention.pruned"
                or row.get("actor") != "api"
                or row.get("subject") is not None
            ):
                errors.append(f"retention audit row metadata unexpected: {row}")
            try:
                details.append(json.loads(row.get("detail") or "{}"))
            except ValueError:
                details.append({})
        if details != [
            {
                "chat_messages": 0,
                "chat_sessions": 0,
                "jobs": 0,
                "visual_memory_images": 1,
                "visual_memory_observations": 1,
            },
            {
                "chat_messages": 2,
                "chat_sessions": 1,
                "jobs": 1,
                "visual_memory_images": 0,
                "visual_memory_observations": 0,
            },
        ]:
            errors.append(f"retention audit details on disk unexpected: {details}")
    retention_visual_dir = retention_data / "storage/visual_memory"
    retention_visual = visual_state(retention_visual_dir)
    if not (
        retention_visual.get("integrity_check") == "ok"
        and retention_visual.get("observations") == 1
        and retention_visual.get("ids") == ["retention-obs-new"]
        and retention_visual.get("images") == 1
        and retention_visual.get("image_names") == ["retention-obs-new.png"]
        and not (retention_visual_dir / "images/retention-obs-old.png").exists()
        and (retention_visual_dir / "images/retention-obs-new.png").is_file()
    ):
        errors.append(f"retention visual store unexpected: {retention_visual}")
    if scan_backups(retention_data / "backups").get("count") != 0:
        errors.append("retention data dir unexpectedly contains backups")
    stored_retention = stored_disk.get("retention") or {}
    for key in ("integrity_check", "revision", "counts"):
        check_equal(
            f"stored retention db {key}",
            (stored_retention.get("database") or {}).get(key),
            retention_db.get(key),
            errors,
        )
    check_equal(
        "stored retention session ids",
        stored_retention.get("session_ids"),
        [row.get("id") for row in retention_sessions],
        errors,
    )
    check_equal(
        "stored retention job ids count",
        stored_retention.get("job_ids_count"),
        len(retention_job_ids),
        errors,
    )
    check_equal(
        "stored retention audit types",
        stored_retention.get("audit_types"),
        sorted(str(row.get("event_type")) for row in retention_audit_rows),
        errors,
    )
    for key in ("integrity_check", "observations", "ids", "images", "image_names"):
        check_equal(
            f"stored retention visual {key}",
            (stored_retention.get("visual") or {}).get(key),
            retention_visual.get(key),
            errors,
        )

    # Quota data dir
    quota_db_path = quota_data / "storage/database/supervision.db"
    quota_db = sqlite_state(quota_db_path)
    for key, expected in {
        "integrity_check": "ok",
        "revision": "0002_audit",
        "foreign_key_errors": 0,
        "counts": ZERO_COUNTS,
    }.items():
        check_equal(f"quota db {key}", quota_db.get(key), expected, errors)
    if (quota_data / "storage/visual_memory").exists():
        errors.append("quota data dir unexpectedly contains visual_memory")
    if (quota_data / "models").exists() or (quota_data / "models").is_symlink():
        errors.append("quota data dir unexpectedly contains models link")
    if scan_backups(quota_data / "backups").get("count") != 0:
        errors.append("quota data dir unexpectedly contains backups")
    quota_storage_bytes = dir_regular_bytes(quota_data / "storage")
    if quota_storage_bytes <= 1:
        errors.append(f"quota data storage bytes not above 1-byte quota: {quota_storage_bytes}")
    stored_quota = stored_disk.get("quota") or {}
    for key in ("integrity_check", "revision", "counts"):
        check_equal(
            f"stored quota db {key}",
            (stored_quota.get("database") or {}).get(key),
            quota_db.get(key),
            errors,
        )
    if stored_quota.get("visual_memory_dir_exists") is not False:
        errors.append("stored quota visual_memory_dir_exists is not false")
    if stored_quota.get("backup_count") != 0:
        errors.append("stored quota backup_count is not 0")

    # Alembic data dir
    alembic_db_path = alembic_data / "storage/database/supervision.db"
    alembic_db = sqlite_state(alembic_db_path)
    for key, expected in {
        "integrity_check": "ok",
        "revision": "0002_audit",
        "foreign_key_errors": 0,
        "tables": REQUIRED_TABLES,
        "counts": ZERO_COUNTS,
    }.items():
        check_equal(f"alembic db {key}", alembic_db.get(key), expected, errors)
    if (alembic_data / "storage/visual_memory").exists():
        errors.append("alembic data dir unexpectedly contains visual_memory")
    if (alembic_data / "backups").exists():
        errors.append("alembic data dir unexpectedly contains backups")

    # ------------------------------------------------------------------ summaries
    verification = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "verified_at": now_iso(),
        "script_version": SCRIPT_VERSION,
    }
    categories = counts["by_category"]
    backup_names = sorted(main_backup_entries.keys())
    backup_summary = {
        "count": main_backups_scan.get("count"),
        "names": backup_names,
        "newest": {
            key: (main_backup_entries.get(backup_names[-1]) or {}).get(key) if backup_names else None
            for key in (
                "hashes_ok",
                "file_count",
                "visual_included",
                "visual_image_count",
                "central_revision",
                "total_bytes",
            )
        }
        if backup_names
        else {},
        "older_tampered": {
            key: (main_backup_entries.get(backup_names[-2]) or {}).get(key)
            if len(backup_names) >= 2
            else None
            for key in ("hashes_ok", "mismatched_files", "file_count")
        }
        if len(backup_names) >= 2
        else {},
        "b3_images_match_source": len(backup_names) == 2
        and image_hash_map(main_data / "backups" / backup_names[-1] / "visual_memory/images")
        == main_image_hashes,
        "rotation_audit_subjects": backup_audit_subjects,
    }
    disk_verification = {
        "main": {
            "database": {
                key: main_db.get(key)
                for key in (
                    "integrity_check",
                    "foreign_key_errors",
                    "journal_mode",
                    "revision",
                    "counts",
                )
            },
            "job_status_counts": status_counts,
            "audit_type_counts": audit_type_counts,
            "visual_memory": {
                key: main_visual.get(key)
                for key in ("integrity_check", "observations", "ids", "images", "image_names")
            },
            "backups": backup_summary,
        },
        "cli": {
            "database": {
                key: cli_db.get(key) for key in ("integrity_check", "revision", "counts")
            },
            "backup": {
                key: cli_entry.get(key)
                for key in (
                    "name",
                    "label",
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
                key: restore_db.get(key) for key in ("integrity_check", "revision", "counts")
            },
            "audit_type_counts": restore_audit_types,
            "visual": {
                key: restore_visual.get(key)
                for key in ("integrity_check", "observations", "ids", "images", "image_names")
            },
            "images_match_main_source": restore_image_hashes == main_image_hashes,
        },
        "retention": {
            "database": {
                key: retention_db.get(key) for key in ("integrity_check", "revision", "counts")
            },
            "session_ids": [row.get("id") for row in retention_sessions],
            "job_ids_count": len(retention_job_ids),
            "audit_types": sorted(str(row.get("event_type")) for row in retention_audit_rows),
            "audit_details_newest_first": [
                json.loads(row.get("detail") or "{}") for row in retention_audit_rows
            ],
            "visual": {
                key: retention_visual.get(key)
                for key in ("integrity_check", "observations", "ids", "images", "image_names")
            },
        },
        "quota": {
            "database": {
                key: quota_db.get(key) for key in ("integrity_check", "revision", "counts")
            },
            "storage_bytes": quota_storage_bytes,
            "visual_memory_dir_exists": (quota_data / "storage/visual_memory").exists(),
            "backup_count": 0,
        },
        "alembic": {
            "database": {
                key: alembic_db.get(key)
                for key in ("integrity_check", "foreign_key_errors", "revision", "tables", "counts")
            },
            "visual_memory_dir_exists": (alembic_data / "storage/visual_memory").exists(),
            "backups_dir_exists": (alembic_data / "backups").exists(),
        },
    }

    summary: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "analyzed_at": verification["verified_at"],
        "eval_dir": str(eval_dir),
        "config_signature": metrics.get("config_signature"),
        "signature_recomputed": recomputed_signature,
        "code_hash": current_code_hash,
        "code_hash_matches": stored_code_hash == current_code_hash,
        "verification": verification,
        "cases": counts,
        "cases_failed": expected_failed,
        "latency_ms": latency,
        "environment": metrics.get("environment"),
        "servers": [
            {
                key: server.get(key)
                for key in (
                    "name",
                    "port",
                    "started",
                    "stopped",
                    "exit_code",
                    "log_file",
                    "data_dir",
                    "token_configured",
                )
            }
            for server in servers
        ],
        "cli": cli,
        "alembic": alembic,
        "retention": retention,
        "quota": quota,
        "disk_verification": disk_verification,
        "secret_checks": {
            "artifact_token_like_hits": token_hits,
            "recorded_secret_checks": secret_checks,
            "sanitized_config_ok": not any(
                "credential" in error or "api_token" in error or "cloud_enabled" in error
                for error in errors
            ),
            "prediction_rows_path_free": not has_path_leak(rows_text),
        },
        "user_store": {
            "path": str(REAL_USER_STORE),
            "before": store_metrics.get("before"),
            "after": store_metrics.get("after"),
            "now": store_now,
            "unchanged": store_metrics.get("unchanged") and store_now == store_metrics.get("after"),
        },
        "monitoring": {
            "snapshot_count": len(snapshots),
            "snapshot_labels": snapshot_labels,
            "baseline": {
                "services_instantiated": (snapshots[0].get("services_instantiated") if snapshots else None),
                "queue_submitted_total": (
                    ((snapshots[0].get("queue") or {}).get("submitted_total")) if snapshots else None
                ),
            },
            "final": {
                "services_instantiated": (
                    snapshots[-1].get("services_instantiated") if snapshots else None
                ),
                "database_counts": (
                    ((snapshots[-1].get("database") or {}).get("counts")) if snapshots else None
                ),
            },
        },
        "artifacts": {
            "predictions": "predictions_database.jsonl",
            "monitor_snapshots": "monitor_snapshots.jsonl",
            "metrics": "metrics_database.json",
            "logs": log_rels,
            "server_logs": server_log_rels,
            "eval_log": "eval_run.log" if (eval_dir / "eval_run.log").is_file() else None,
        },
    }

    summary_json_path = eval_dir / "phase10_summary.json"
    summary_md_path = eval_dir / "phase10_summary.md"
    summary_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines: list[str] = [
        "# Phase 10 database and storage evaluation summary",
        "",
        (
            f"- Verification: **{'PASS' if verification['ok'] else 'FAIL'}** "
            f"({len(errors)} errors, {len(warnings)} warnings)"
        ),
        (
            f"- Evaluated at: {metrics.get('started_at')} → {metrics.get('finished_at')} "
            f"({metrics.get('duration_s')} s)"
        ),
        f"- Config signature: `{metrics.get('config_signature')}`",
        f"- Backend code hash matches now: `{stored_code_hash == current_code_hash}`",
        f"- Cases: **{counts['ok']}/{counts['total']} passed** ({counts['failed']} failed)",
        (
            f"- Real user store unchanged: `{summary['user_store']['unchanged']}` "
            f"(exists={store_now.get('exists')})"
        ),
        "- Migrations at head: `0002_audit` (Alembic check no new operations)",
        "",
        "## Cases by category",
        "",
        "| Category | Total | OK | Failed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, bucket in categories.items():
        lines.append(f"| {name} | {bucket['total']} | {bucket['ok']} | {bucket['failed']} |")
    lines += ["", "## Latency (HTTP/WS request or end-to-end job time, ms)", ""]
    lines += [
        "| Group | n | Median | p95 | Mean | Min | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in latency.items():
        if stats.get("n", 0) == 0:
            continue
        lines.append(
            f"| {name} | {stats['n']} | {stats['median_ms']} | {stats['p95_ms']} | "
            f"{stats['mean_ms']} | {stats['min_ms']} | {stats['max_ms']} |"
        )
    lines += [
        "",
        "## Measured database & storage results",
        "",
        (
            f"- Main DB: integrity={main_db.get('integrity_check')}, "
            f"revision={main_db.get('revision')}, journal={main_db.get('journal_mode')}, "
            f"counts={main_db.get('counts')}"
        ),
        (
            f"- Main jobs: {status_counts} "
            "(crash-seeded queued/running marked failed with `server_restarted`)"
        ),
        f"- Main audit events: {audit_type_counts}",
        (
            f"- Main visual memory: observations={main_visual.get('observations')} "
            f"ids={main_visual.get('ids')} images={main_visual.get('images')}"
        ),
        (
            f"- Backups kept: {main_backups_scan.get('count')} "
            f"newest={backup_names[-1] if backup_names else None} "
            f"(hashes_ok={backup_summary['newest'].get('hashes_ok')}, "
            f"files={backup_summary['newest'].get('file_count')}, "
            f"visual_included={backup_summary['newest'].get('visual_included')}); "
            f"older tampered backup detected: {backup_summary['older_tampered']}"
        ),
        (
            f"- CLI backup (central-only): files={cli_entry.get('file_count')} "
            f"visual_included={cli_entry.get('visual_included')} "
            f"hashes_ok={cli_entry.get('hashes_ok')}"
        ),
        (
            f"- Restore target (b3 backup): central counts={restore_db.get('counts')}, "
            f"visual observations={restore_visual.get('observations')}, "
            f"images_identical={restore_image_hashes == main_image_hashes}"
        ),
        (
            f"- Retention: preview_before jobs={preview_before.get('jobs_eligible')} "
            f"chat_messages={preview_before.get('chat_messages_eligible')} "
            f"visual_exists={(preview_before.get('visual_memory') or {}).get('exists')}; "
            f"core prune={core_prune.get('deleted')}; "
            f"visual prune={visual_prune.get('deleted')}; "
            f"final visual ids={retention_visual.get('ids')}"
        ),
        (
            f"- Quota test: quota_bytes={quota_storage.get('quota_bytes')} "
            f"quota_ok={quota_storage.get('quota_ok')}; memory save rejected with "
            f"{quota_rejection.get('status_code')} `{quota_rejection.get('code')}`; "
            f"services after rejection={quota_after.get('services_instantiated')}"
        ),
        (
            f"- Alembic fresh upgrade: revision={alembic_db.get('revision')} "
            f"tables={alembic_db.get('tables')} counts={alembic_db.get('counts')}"
        ),
        "",
        "## Artifacts",
        "",
    ]
    for name in (
        "predictions_database.jsonl",
        "monitor_snapshots.jsonl",
        "metrics_database.json",
        "phase10_summary.json",
        "eval_run.log",
    ):
        if (eval_dir / name).is_file():
            lines.append(f"- `{name}` ({(eval_dir / name).stat().st_size} bytes)")
    lines.append(f"- `logs/` ({len(log_rels)} log files)")
    lines += ["", "## Verification errors", ""]
    if errors:
        lines += [f"- {error}" for error in errors]
    else:
        lines.append("- None")
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {warning}" for warning in warnings]
    summary_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"verification ok={verification['ok']} errors={len(errors)} warnings={len(warnings)} "
        f"cases={counts['ok']}/{counts['total']} signature={recomputed_signature[:12]}..."
    )
    for error in errors:
        print(f"ERROR: {error}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    return 0 if verification["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
