"""Phase 10 unit tests: migrations, repositories, storage, backup/restore, retention, CLI."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.database import (
    BACKUP_SCHEMA,
    VISUAL_MEMORY_CONFIRMATION,
    BackupError,
    BackupManager,
    BackupVerificationError,
    Database,
    InvalidStoragePathError,
    RestoreConflictError,
    RetentionConfirmationError,
    RetentionService,
    StorageError,
    StorageManager,
    StorageQuotaError,
    cli,
    migrations,
    sha256_file,
)
from backend.visual_memory.store import MemoryStore
from backend.visual_memory.types import Observation


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **overrides)


class _Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _make_visual_memory(settings: Settings, *, old: bool = False) -> tuple[str, Path]:
    """Create a small user-controlled visual-memory store with one observation."""
    store = MemoryStore(settings.visual_memory_dir)
    try:
        observed = datetime.now(UTC) - (timedelta(days=90) if old else timedelta(days=1))
        image = store.images_dir / "obs-1.png"
        image.write_bytes(b"png-bytes")
        observation = Observation(
            id="obs-1",
            timestamp=observed,
            confidence=0.8,
            image_path=str(image),
            description="a red cup",
            source="unit",
            tags=("cup",),
            width=8,
            height=8,
            image_sha256="abc",
            embedding_model="fake",
        )
        store.add(observation, [1.0, 0.0, 0.0, 0.0], image_file=image.name)
        return "obs-1", image
    finally:
        store.close()


# ---------------------------------------------------------------- migrations/engine


def test_database_is_lazy_migrates_and_downgrades_cleanly(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    StorageManager(settings).ensure_layout()
    database = Database(settings)
    # Constructing the wrapper must not create the SQLite file.
    assert not settings.database_path.exists()
    assert not settings.visual_memory_dir.exists()

    database.initialize()
    assert settings.database_path.is_file()
    health = database.health()
    assert health["ok"] is True
    assert health["backend"] == "sqlite"
    assert health["schema_current"] is True
    assert health["revision"] == migrations.head_revision() == "0002_audit"
    assert health["journal_mode"] == "wal"
    assert set(migrations.revisions()) == {"0001_initial", "0002_audit"}
    assert health["tables"] == [
        "alembic_version",
        "app_settings",
        "audit_events",
        "chat_messages",
        "chat_sessions",
        "jobs",
    ]
    assert health["counts"] == {
        "chat_sessions": 0,
        "chat_messages": 0,
        "jobs": 0,
        "settings": 0,
        "audit_events": 0,
    }
    assert health["database_bytes"] > 0
    database.close()

    migrations.downgrade(database.url, "base")
    connection = sqlite3.connect(settings.database_path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    finally:
        connection.close()
    assert tables <= {"alembic_version"}

    migrations.upgrade(database.url, "head")
    connection = sqlite3.connect(settings.database_path)
    try:
        version = connection.execute("SELECT version_num FROM alembic_version").fetchone()[0]
    finally:
        connection.close()
    assert version == "0002_audit"
    reopened = Database(settings)
    assert reopened.health()["schema_current"] is True
    reopened.close()
    # User visual memory is still absent after all database operations.
    assert not settings.visual_memory_dir.exists()


# ---------------------------------------------------------------- repositories


def test_chat_repository_records_lists_prunes_and_deletes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(settings).initialize()
    try:
        now = datetime.now(UTC)
        old = now - timedelta(days=45)
        turn = db.chat.record_turn(
            "session-one",
            "hello",
            {
                "text": "hi there",
                "language": "en",
                "route": "quick_reply",
                "llm_used": False,
                "tools_used": ["memory_search"],
                "sources": [{"id": "obs-1"}],
                "uncertainty": {"uncertain": True, "reason": "low_conf"},
                "latency_ms": 12.5,
                "query_used": "dog",
            },
            created_at=now,
        )
        assert turn["session"]["session_id"] == "session-one"
        assert turn["session"]["message_count"] == 2
        assert turn["user_message"]["role"] == "user"
        assert turn["assistant_message"]["role"] == "assistant"
        assert turn["assistant_message"]["tools_used"] == ["memory_search"]
        assert turn["assistant_message"]["sources"] == [{"id": "obs-1"}]
        assert turn["assistant_message"]["meta"]["query_used"] == "dog"

        second = db.chat.record_turn("session-two", "old", {"text": "old reply"}, created_at=old)
        assert second["session"]["message_count"] == 2
        assert db.chat.stats() == {"sessions": 2, "messages": 4}
        assert [s["session_id"] for s in db.chat.list_sessions()] == [
            "session-one",
            "session-two",
        ]
        full = db.chat.get_session("session-one", include_messages=True)
        assert full is not None
        assert [m["role"] for m in full["messages"]] == ["user", "assistant"]
        assert db.chat.get_session("missing") is None

        pruned = db.chat.prune_before(now - timedelta(days=30))
        assert pruned == {"messages": 2, "sessions": 1}
        assert db.chat.stats() == {"sessions": 1, "messages": 2}
        assert db.chat.get_session("session-two") is None
        updated = db.chat.get_session("session-one")
        assert updated is not None and updated["message_count"] == 2

        assert db.chat.delete_session("session-one") is True
        assert db.chat.delete_session("session-one") is False
        assert db.chat.stats() == {"sessions": 0, "messages": 0}
    finally:
        db.close()

    with pytest.raises(ValueError):
        db.chat.record_turn("bad id!", "text", {"text": "ok"})
    with pytest.raises(ValueError):
        db.chat.record_turn("valid", "  ", {"text": "ok"})
    with pytest.raises(ValueError):
        db.chat.record_turn("valid", "hello", {"text": "  "})


def test_job_repository_result_cap_interrupt_and_prune(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(settings).initialize()
    try:
        now = datetime.now(UTC)
        db.jobs.upsert(
            {
                "job_id": "job_old_ok",
                "kind": "tts",
                "status": "succeeded",
                "created_at": (now - timedelta(days=10)).isoformat(),
                "started_at": (now - timedelta(days=10)).isoformat(),
                "finished_at": (now - timedelta(days=10)).isoformat(),
                "result": {"text": "old"},
            }
        )
        t_big = now - timedelta(minutes=3)
        t_failed = now - timedelta(minutes=2)
        t_waiting = now - timedelta(minutes=1)
        db.jobs.upsert(
            {
                "job_id": "job_big",
                "kind": "ocr",
                "status": "succeeded",
                "created_at": t_big.isoformat(),
                "finished_at": t_big.isoformat(),
                "result": {"blob": "x" * 200},
            },
            max_result_bytes=20,
        )
        db.jobs.upsert(
            {
                "job_id": "job_failed",
                "kind": "asr",
                "status": "failed",
                "created_at": t_failed.isoformat(),
                "finished_at": t_failed.isoformat(),
                "error": {"code": "invalid_audio", "message": "bad", "status_code": 400},
            }
        )
        db.jobs.upsert(
            {
                "job_id": "job_waiting",
                "kind": "chat",
                "status": "queued",
                "created_at": t_waiting.isoformat(),
            }
        )
        db.jobs.upsert(
            {
                "job_id": "job_running",
                "kind": "chat",
                "status": "running",
                "created_at": now.isoformat(),
                "started_at": now.isoformat(),
            }
        )
        big = db.jobs.get("job_big")
        assert big is not None
        assert "result" not in big
        assert big["meta"]["persisted_result_omitted"] is True
        assert db.jobs.get("job_missing") is None
        assert db.jobs.get("job_old_ok")["result"] == {"text": "old"}
        assert db.jobs.count() == 5
        assert db.jobs.count(status="failed") == 1
        assert [row["job_id"] for row in db.jobs.list_jobs(limit=2)] == [
            "job_running",
            "job_waiting",
        ]
        assert [row["job_id"] for row in db.jobs.list_jobs(status="failed")] == ["job_failed"]
        listed = db.jobs.list_jobs(limit=20, include_result=True)
        assert [row["job_id"] for row in listed] == [
            "job_running",
            "job_waiting",
            "job_failed",
            "job_big",
            "job_old_ok",
        ]
        assert all(row["job_id"] != "job_missing" for row in listed)

        interrupted = db.jobs.mark_interrupted(now=now + timedelta(minutes=1))
        assert interrupted == 2
        waiting = db.jobs.get("job_waiting")
        assert waiting["status"] == "failed"
        assert waiting["error"]["code"] == "server_restarted"
        assert db.jobs.get("job_running")["finished_at"] is not None

        deleted = db.jobs.prune_finished_before(now - timedelta(days=7))
        assert deleted == 1
        assert db.jobs.get("job_old_ok") is None
        assert db.jobs.get("job_big") is not None
    finally:
        db.close()
    with pytest.raises(ValueError):
        db.jobs.upsert({"job_id": "x", "kind": "chat", "status": "bogus"})


def test_settings_and_audit_repositories_validate_and_redact(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(settings).initialize()
    try:
        now = datetime.now(UTC)
        stored = db.settings_repo.set("ui.theme", {"mode": "dark", "font": "large"}, now=now)
        assert stored["key"] == "ui.theme"
        assert db.settings_repo.get("ui.theme") == {"mode": "dark", "font": "large"}
        assert db.settings_repo.get("missing", "fallback") == "fallback"
        assert db.settings_repo.all() == {"ui.theme": {"mode": "dark", "font": "large"}}
        assert db.settings_repo.delete("ui.theme") is True
        assert db.settings_repo.delete("ui.theme") is False
        for bad_key in ("api_token", "google_api_key", "bad key!", "", "a" * 129):
            with pytest.raises(ValueError):
                db.settings_repo.set(bad_key, 1)
        with pytest.raises(ValueError):
            db.settings_repo.set("too.big", "x" * 70_000)

        event = db.audit.record(
            "backup.created",
            actor="unit",
            subject="backup_1",
            detail={
                "password": "secret",
                "nested": {"api_key": "secret2", "count": 2},
                "items": [{"token": "secret3"}],
                "ok": True,
            },
            now=now,
        )
        assert event["detail"]["password"] == "[REDACTED]"
        assert event["detail"]["nested"]["api_key"] == "[REDACTED]"
        assert event["detail"]["nested"]["count"] == 2
        assert event["detail"]["items"][0]["token"] == "[REDACTED]"
        assert event["detail"]["ok"] is True
        assert len(db.audit.list(event_type="backup.created")) == 1
        assert db.audit.list(event_type="other") == []
        with pytest.raises(ValueError):
            db.audit.record("Bad Event", detail={})
        with pytest.raises(ValueError):
            db.audit.record("valid.event", detail={"blob": "x" * 20_000})
        with pytest.raises(ValueError):
            db.settings_repo.set("nonfinite", float("nan"))
    finally:
        db.close()


# ---------------------------------------------------------------- storage manager


def test_storage_manager_layout_paths_atomic_writes_and_stats(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    manager = StorageManager(settings)
    layout = manager.ensure_layout()
    assert layout == {"ok": True, "storage_dir": "storage", "backups_dir": "backups"}
    for name in ("database", "audio", "documents", "observations", "embeddings"):
        assert (settings.storage_dir / name).is_dir()
    assert settings.backups_dir.is_dir()
    assert not settings.visual_memory_dir.exists()

    target = manager.atomic_write("documents/hello.txt", b"hello world")
    assert target == (settings.storage_dir / "documents" / "hello.txt").resolve()
    assert target.read_bytes() == b"hello world"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert not list(target.parent.glob("*.tmp"))
    manager.atomic_write("documents/hello.txt", b"replaced")
    assert target.read_bytes() == b"replaced"

    for bad in ("../escape.txt", "/etc/passwd", "", ".", "a/../../b"):
        with pytest.raises(InvalidStoragePathError):
            manager.safe_path(bad)
    nested = manager.safe_path("documents/nested/file.bin")
    assert nested == (settings.storage_dir / "documents" / "nested" / "file.bin").resolve()

    # Symlinks pointing outside the storage root are never followed by stats.
    external = tmp_path / "external"
    external.mkdir()
    (external / "big.bin").write_bytes(b"x" * 10_000)
    (settings.storage_dir / "observations" / "linked.bin").symlink_to(external / "big.bin")
    (settings.storage_dir / "linked_dir").symlink_to(external, target_is_directory=True)
    stats = manager.stats()
    assert stats["storage"]["exists"] is True
    assert stats["buckets"]["documents"]["files"] == 1
    assert stats["buckets"]["documents"]["bytes"] == len(b"replaced")
    assert stats["buckets"]["observations"]["files"] == 0
    assert stats["visual_memory_present"] is False
    assert stats["buckets"]["visual_memory"]["exists"] is False
    assert stats["quota_enabled"] is False
    assert stats["quota_ok"] is True
    assert stats["free_bytes"] is None or stats["free_bytes"] >= 0
    assert str(tmp_path) not in json.dumps(stats)
    assert manager.check_capacity(10)["ok"] is True
    with pytest.raises(StorageError):
        manager.check_capacity(-1)

    small = StorageManager(_settings(tmp_path, storage_quota_gb=1e-9))
    with pytest.raises(StorageQuotaError):
        small.check_capacity(1)
    assert small.stats()["quota_enabled"] is True
    assert small.stats()["quota_bytes"] == int(1e-9 * 1024 * 1024 * 1024)


# ---------------------------------------------------------------- backup / restore


def test_backup_verify_restore_rotation_and_tamper_detection(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    manager = StorageManager(settings)
    manager.ensure_layout()
    db = Database(settings).initialize()
    now = datetime.now(UTC)
    db.chat.record_turn("s1", "hello", {"text": "hi", "language": "en"}, created_at=now)
    db.jobs.upsert(
        {
            "job_id": "job_1",
            "kind": "tts",
            "status": "succeeded",
            "created_at": now.isoformat(),
            "finished_at": now.isoformat(),
            "result": {"text": "hi"},
        }
    )
    db.settings_repo.set("ui.theme", {"mode": "dark"})
    db.close()
    _make_visual_memory(settings)

    clock = _Clock(datetime(2026, 12, 30, 10, 0, 0, tzinfo=UTC))
    backups = BackupManager(settings, clock=clock)
    first = backups.create_backup(label="first", keep=10)
    assert first["schema"] == BACKUP_SCHEMA
    assert first["central_database"]["included"] is True
    assert first["central_database"]["schema_revision"] == "0002_audit"
    assert first["visual_memory"]["included"] is True
    assert first["visual_memory"]["image_count"] == 1
    assert first["file_count"] == 3  # central db + visual db + image
    backup_dir = settings.backups_dir / first["name"]
    manifest = json.loads((backup_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["central_database"]["counts"]["chat_messages"] == 2
    assert manifest["visual_memory"]["counts"]["observations"] == 1
    assert set(manifest["files"]) == {
        "supervision.db",
        "visual_memory/visual_memory.sqlite3",
        "visual_memory/images/obs-1.png",
    }
    assert "password" not in json.dumps(manifest)
    assert stat.S_IMODE((backup_dir / "supervision.db").stat().st_mode) == 0o600
    assert not list(backup_dir.rglob("*-wal"))
    assert not list(backup_dir.rglob("*-shm"))

    verified = backups.verify_backup(first["name"])
    assert verified["ok"] is True
    assert verified["errors"] == []
    assert verified["warnings"] == []
    assert verified["checked_files"] == 3
    assert verified["manifest"]["schema"] == BACKUP_SCHEMA

    target_dir = tmp_path / "restored"
    restored = backups.restore_backup(first["name"], target_data_dir=target_dir)
    assert restored["ok"] is True
    assert restored["central_database_restored"] is True
    assert restored["visual_memory_restored"] is True
    assert restored["files_restored"] == 3
    restored_settings = Settings(_env_file=None, data_dir=target_dir)
    restored_db = Database(restored_settings).initialize()
    try:
        assert restored_db.chat.stats() == {"sessions": 1, "messages": 2}
        assert restored_db.jobs.get("job_1")["result"] == {"text": "hi"}
        assert restored_db.settings_repo.get("ui.theme") == {"mode": "dark"}
    finally:
        restored_db.close()
    assert (restored_settings.visual_memory_dir / "images" / "obs-1.png").read_bytes() == b"png-bytes"
    store = MemoryStore(restored_settings.visual_memory_dir)
    try:
        assert store.count() == 1
    finally:
        store.close()

    with pytest.raises(RestoreConflictError):
        backups.restore_backup(first["name"], target_data_dir=target_dir)
    forced = backups.restore_backup(first["name"], target_data_dir=target_dir, force=True)
    assert forced["ok"] is True
    with pytest.raises(BackupError):
        backups.restore_backup(first["name"], target_data_dir=Path("/"))
    with pytest.raises(BackupError):
        backups.restore_backup("missing_backup", target_data_dir=tmp_path / "missing-target")

    # Rotation keeps the newest N backups by count.
    clock.now = datetime(2026, 12, 30, 10, 0, 1, tzinfo=UTC)
    second = backups.create_backup(label="second", keep=10)
    clock.now = datetime(2026, 12, 30, 10, 0, 2, tzinfo=UTC)
    third = backups.create_backup(label="third", keep=2)
    assert third["rotated_out"] == [first["name"]]
    assert {item["name"] for item in backups.list_backups()} == {
        second["name"],
        third["name"],
    }
    assert not (settings.backups_dir / first["name"]).exists()

    # Tampering any checksummed file is detected and blocks restore.
    target_third = backups.verify_backup(third["name"])
    assert target_third["ok"] is True
    db_file = settings.backups_dir / third["name"] / "supervision.db"
    with db_file.open("ab") as handle:
        handle.write(b"tamper")
    tampered = backups.verify_backup(third["name"])
    assert tampered["ok"] is False
    assert any("size mismatch" in error or "sha256 mismatch" in error for error in tampered["errors"])
    with pytest.raises(BackupVerificationError):
        backups.restore_backup(third["name"], target_data_dir=tmp_path / "should-not-exist")
    assert not (tmp_path / "should-not-exist").exists()

    # A malicious manifest path is rejected during verification.
    evil = tmp_path / "evil_backup"
    evil.mkdir()
    evil_manifest = dict(manifest)
    evil_manifest["files"] = {
        "supervision.db": manifest["files"]["supervision.db"],
        "../escape": {"sha256": "0" * 64, "size_bytes": 0},
    }
    (evil / "manifest.json").write_text(json.dumps(evil_manifest), encoding="utf-8")
    evil_result = backups.verify_backup(evil)
    assert evil_result["ok"] is False
    assert any("invalid path" in error for error in evil_result["errors"])

    with pytest.raises(BackupError):
        backups.create_backup(label="bad label!")
    assert sha256_file(backup_dir / "supervision.db") if backup_dir.exists() else True


def test_backup_requires_initialized_database_and_lists_corrupt_manifest(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    backups = BackupManager(settings)
    with pytest.raises(BackupError):
        backups.create_backup()
    settings.backups_dir.mkdir(parents=True)
    broken = settings.backups_dir / "backup_broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    listed = backups.list_backups()
    assert listed == [
        {
            "name": "backup_broken",
            "schema": None,
            "created_at": None,
            "label": None,
            "error": "invalid manifest",
        }
    ]
    with pytest.raises(BackupError):
        backups.verify_backup("backup_broken")


# ---------------------------------------------------------------- retention


def test_retention_preview_apply_and_visual_memory_confirmation(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        job_history_retention_days=7,
        chat_history_retention_days=30,
        visual_memory_retention_days=30,
    )
    db = Database(settings).initialize()
    try:
        now = datetime.now(UTC)
        old = now - timedelta(days=60)
        db.chat.record_turn("old-session", "old", {"text": "old reply"}, created_at=old)
        db.chat.record_turn("new-session", "new", {"text": "new reply"}, created_at=now)
        db.jobs.upsert(
            {
                "job_id": "job_old",
                "kind": "tts",
                "status": "succeeded",
                "created_at": old.isoformat(),
                "finished_at": old.isoformat(),
                "result": {"text": "old"},
            }
        )
        db.jobs.upsert(
            {
                "job_id": "job_new",
                "kind": "tts",
                "status": "succeeded",
                "created_at": now.isoformat(),
                "finished_at": now.isoformat(),
                "result": {"text": "new"},
            }
        )
        db.jobs.upsert(
            {
                "job_id": "job_old_queued",
                "kind": "chat",
                "status": "queued",
                "created_at": old.isoformat(),
            }
        )
        _make_visual_memory(settings, old=True)

        service = RetentionService(settings, db)
        preview = service.preview(now=now)
        assert preview["jobs_eligible"] == 1
        assert preview["chat_messages_eligible"] == 2
        assert preview["visual_memory"] == {
            "configured_days": 30,
            "enabled": True,
            "exists": True,
            "eligible": 1,
        }
        assert preview["policy"]["visual_memory_retention_days"] == 30
        # Dry run did not delete anything.
        assert db.jobs.count() == 3
        assert db.chat.stats() == {"sessions": 2, "messages": 4}

        with pytest.raises(RetentionConfirmationError):
            service.prune(apply=True, now=now, include_visual_memory=True)
        with pytest.raises(RetentionConfirmationError):
            service.prune(
                apply=True,
                now=now,
                include_visual_memory=True,
                confirm_visual_memory="yes",
            )
        still_there = MemoryStore(settings.visual_memory_dir)
        try:
            assert still_there.count() == 1
        finally:
            still_there.close()

        report = service.prune(
            apply=True,
            now=now,
            include_visual_memory=True,
            confirm_visual_memory=VISUAL_MEMORY_CONFIRMATION,
            actor="unit",
        )
        assert report["applied"] is True
        assert report["deleted"] == {
            "jobs": 1,
            "chat_messages": 2,
            "chat_sessions": 1,
            "visual_memory_observations": 1,
            "visual_memory_images": 1,
        }
        assert report["visual_memory_included"] is True
        assert db.jobs.get("job_old") is None
        assert db.jobs.get("job_new") is not None
        assert db.jobs.get("job_old_queued") is not None
        assert db.chat.stats() == {"sessions": 1, "messages": 2}
        assert not (settings.visual_memory_dir / "images" / "obs-1.png").exists()
        check = MemoryStore(settings.visual_memory_dir)
        try:
            assert check.count() == 0
        finally:
            check.close()
        audit = db.audit.list(event_type="retention.pruned")
        assert audit[0]["actor"] == "unit"
        assert audit[0]["detail"]["visual_memory_observations"] == 1
    finally:
        db.close()


def test_retention_never_creates_or_prunes_visual_memory_by_default(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(settings).initialize()
    try:
        service = RetentionService(settings, db)
        preview = service.preview()
        assert preview["visual_memory"] == {
            "configured_days": 0,
            "enabled": False,
            "exists": False,
            "eligible": 0,
        }
        report = service.prune(apply=True, include_visual_memory=True)
        assert report["applied"] is True
        assert report["deleted"]["visual_memory_observations"] == 0
        assert report["deleted"]["visual_memory_images"] == 0
        assert report["visual_memory_included"] is False
        assert not settings.visual_memory_dir.exists()
    finally:
        db.close()


# ---------------------------------------------------------------- CLI


def test_cli_init_status_backup_verify_restore_prune_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "cli-data"
    restore_target = tmp_path / "cli-restore"

    def run(*args: str) -> tuple[int, dict]:
        code = cli.main(["--data-dir", str(data_dir), *args])
        captured = capsys.readouterr()
        return code, json.loads(captured.out)

    code, init = run("init")
    assert code == 0 and init["ok"] is True
    assert init["database"]["schema_current"] is True
    # CLI must not create user visual memory during initialization.
    assert not (data_dir / "storage" / "visual_memory").exists()

    code, status = run("status")
    assert code == 0 and status["revisions"]["current"] == "0002_audit"
    assert status["storage"]["visual_memory_present"] is False

    code, backup = run("backup", "--label", "cli", "--keep", "2")
    assert code == 0 and backup["ok"] is True
    name = backup["backup"]["name"]
    assert name.endswith("_cli")

    code, backups = run("backups")
    assert code == 0 and backups["backups"][0]["name"] == name

    code, verify = run("verify", name)
    assert code == 0 and verify["ok"] is True
    assert verify["manifest_summary"]["file_count"] == 1

    code, restore = run("restore", name, "--target", str(restore_target))
    assert code == 0 and restore["ok"] is True
    assert restore["restored_database"]["schema_current"] is True
    assert (restore_target / "storage" / "database" / "supervision.db").is_file()

    code, preview = run("prune")
    assert code == 0 and preview["applied"] is False
    assert preview["deleted"]["jobs"] == 0
    code, applied = run("prune", "--apply")
    assert code == 0 and applied["applied"] is True

    code, audit = run("audit")
    assert code == 0
    assert any(event["event_type"] == "retention.pruned" for event in audit["events"])

    code, missing = run("verify", "missing_backup")
    assert code == 1 and missing["ok"] is False

    code, missing_manifest = run("backups")
    assert code == 0 and missing_manifest["backups"][0]["name"] == name

    # Unknown command is an argparse error (SystemExit 2), not a traceback.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--data-dir", str(data_dir), "not-a-command"])
    assert exc_info.value.code == 2
    assert os.path.exists(data_dir / "storage" / "database" / "supervision.db")
