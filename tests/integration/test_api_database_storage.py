"""Phase 10 integration tests: DB lifespan, history persistence, storage/backup/retention API."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tests.integration.helpers import TOKEN, build_harness, solid_image


def recv_until(ws, message_type: str, *, limit: int = 12) -> dict:
    for _ in range(limit):
        message = ws.receive_json()
        if message.get("type") == message_type:
            return message
    raise AssertionError(f"did not receive message type {message_type!r}")


def test_lifespan_initializes_database_storage_and_reports_status(harness_factory) -> None:
    h = harness_factory()
    assert h.settings.database_path.is_file()
    for name in ("database", "audio", "documents", "observations", "embeddings"):
        assert (h.settings.storage_dir / name).is_dir(), name
    assert h.settings.backups_dir.is_dir()
    # The user-controlled visual-memory store is never created just by starting the app.
    assert not h.settings.visual_memory_dir.exists()
    assert h.memory_holder == {}

    status = h.client.get("/api/v1/status", headers=h.headers).json()
    database = status["database"]
    assert database["ok"] is True
    assert database["backend"] == "sqlite"
    assert database["schema_current"] is True
    assert database["revision"] == "0002_audit"
    assert database["journal_mode"] == "wal"
    assert database["counts"] == {
        "chat_sessions": 0,
        "chat_messages": 0,
        "jobs": 0,
        "settings": 0,
        "audit_events": 0,
    }
    assert str(h.settings.data_dir) not in str(status["database"])
    assert "path" not in database

    storage = h.client.get("/api/v1/storage", headers=h.headers)
    assert storage.status_code == 200
    payload = storage.json()
    assert payload["ok"] is True
    assert payload["database"]["ok"] is True
    assert payload["storage"]["visual_memory_present"] is False
    assert payload["storage"]["buckets"]["visual_memory"]["exists"] is False
    assert payload["backup_count"] == 0
    assert payload["policy"]["visual_memory_retention_days"] == 0
    assert str(h.settings.data_dir) not in storage.text
    assert str(h.settings.storage_dir) not in storage.text

    monitor = h.client.get("/api/v1/monitor", headers=h.headers).json()
    assert monitor["database"]["ok"] is True

    preview = h.client.get("/api/v1/storage/retention", headers=h.headers)
    assert preview.status_code == 200
    assert preview.json()["visual_memory"]["exists"] is False
    assert not h.settings.visual_memory_dir.exists()
    assert h.memory_holder == {}

    for path in (
        "/api/v1/storage",
        "/api/v1/storage/backups",
        "/api/v1/storage/retention",
        "/api/v1/chat/sessions",
        "/api/v1/chat/sessions/default",
    ):
        assert h.client.get(path).status_code == 401, path

    replay = h.client.post(
        "/api/v1/storage/backups",
        headers={**h.headers, "Authorization": "Bearer wrong-token"},
    )
    assert replay.status_code == 401
    assert TOKEN not in replay.text


def test_chat_history_persists_rest_and_websocket_and_supports_delete(harness_factory) -> None:
    h = harness_factory()
    response = h.client.post(
        "/api/v1/chat",
        headers=h.headers,
        json={"text": "hello there", "session_id": "rest-session"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "fake reply:hello there"

    sessions = h.client.get("/api/v1/chat/sessions", headers=h.headers)
    assert sessions.status_code == 200
    body = sessions.json()
    assert body["count"] == 1
    session = body["sessions"][0]
    assert session["session_id"] == "rest-session"
    assert session["title"] == "hello there"
    assert session["language"] == "en"
    assert session["message_count"] == 2
    assert "Z" in session["created_at"]

    detail = h.client.get("/api/v1/chat/sessions/rest-session", headers=h.headers)
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "hello there"
    assert messages[0]["llm_used"] is False
    assert messages[1]["content"] == "fake reply:hello there"
    assert messages[1]["route"] == "llm_chat"
    assert messages[1]["language"] == "en"
    assert messages[1]["latency_ms"] == 1.25

    with h.client.websocket_connect(
        "/ws/chat", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json(
            {
                "type": "chat",
                "text": "ws turn",
                "session_id": "ws-session-1",
                "visual_context": [
                    {"observation_id": "obs-1", "description": "a cup", "confidence": 0.8}
                ],
            }
        )
        reply = recv_until(ws, "reply")
        assert reply["reply"]["text"] == "fake reply:ws turn"

    ws_detail = h.client.get("/api/v1/chat/sessions/ws-session-1", headers=h.headers).json()
    assert [m["role"] for m in ws_detail["messages"]] == ["user", "assistant"]
    assert ws_detail["messages"][0]["content"] == "ws turn"
    assert ws_detail["messages"][1]["content"] == "fake reply:ws turn"
    assert h.app.state.database.chat.stats() == {"sessions": 2, "messages": 4}

    # Paged message limit stays within bounds.
    limited = h.client.get(
        "/api/v1/chat/sessions/rest-session",
        headers=h.headers,
        params={"limit": 1},
    ).json()
    assert [m["role"] for m in limited["messages"]] == ["assistant"]
    assert (
        h.client.get(
            "/api/v1/chat/sessions/rest-session",
            headers=h.headers,
            params={"limit": 0},
        ).status_code
        == 422
    )
    assert (
        h.client.get("/api/v1/chat/sessions/missing", headers=h.headers).status_code == 404
    )

    denied = h.client.delete("/api/v1/chat/sessions/rest-session", headers=h.headers)
    assert denied.status_code == 400
    assert denied.json()["detail"]["code"] == "confirmation_required"
    deleted = h.client.delete(
        "/api/v1/chat/sessions/rest-session",
        headers=h.headers,
        params={"confirm": "true"},
    )
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "session_id": "rest-session"}
    assert (
        h.client.get("/api/v1/chat/sessions/rest-session", headers=h.headers).status_code == 404
    )
    assert (
        h.client.delete(
            "/api/v1/chat/sessions/rest-session",
            headers=h.headers,
            params={"confirm": "true"},
        ).status_code
        == 404
    )
    assert h.app.state.database.chat.stats() == {"sessions": 1, "messages": 2}
    audit = h.app.state.database.audit.list(event_type="chat.session_deleted")
    assert audit[0]["actor"] == "api"
    assert audit[0]["subject"] == "rest-session"

    # History persistence failure must never fail the user's reply.
    original = h.app.state.database.chat.record_turn

    def broken_record(*args, **kwargs):
        raise RuntimeError("simulated disk failure")

    h.app.state.database.chat.record_turn = broken_record
    try:
        fallback = h.client.post(
            "/api/v1/chat",
            headers=h.headers,
            json={"text": "still works", "session_id": "failed-persist"},
        )
    finally:
        h.app.state.database.chat.record_turn = original
    assert fallback.status_code == 200
    assert fallback.json()["text"] == "fake reply:still works"
    assert "simulated" not in fallback.text
    assert (
        h.client.get("/api/v1/chat/sessions/failed-persist", headers=h.headers).status_code
        == 404
    )


def test_job_history_survives_restart_and_marks_interrupted_jobs(tmp_path) -> None:
    base = tmp_path / "restart"
    first = build_harness(base)
    try:
        submitted = first.client.post(
            "/api/v1/tts", headers=first.headers, json={"text": "persist me"}
        )
        assert submitted.status_code == 202
        job_id = submitted.json()["job_id"]
        finished = first.poll_job(job_id)
        assert finished["status"] == "succeeded"
        persisted = first.app.state.database.jobs.get(job_id)
        assert persisted is not None
        assert persisted["status"] == "succeeded"
        assert persisted["result"]["text"] == "persist me"
        now = datetime.now(UTC).isoformat()
        first.app.state.database.jobs.upsert(
            {
                "job_id": "job_crash_queued",
                "kind": "chat",
                "status": "queued",
                "created_at": now,
            }
        )
        first.app.state.database.jobs.upsert(
            {
                "job_id": "job_crash_running",
                "kind": "chat",
                "status": "running",
                "created_at": now,
                "started_at": now,
            }
        )
    finally:
        first.close()

    second = build_harness(base)
    try:
        database = second.app.state.database
        for crash_id in ("job_crash_queued", "job_crash_running"):
            row = database.jobs.get(crash_id)
            assert row is not None
            assert row["status"] == "failed"
            assert row["error"]["code"] == "server_restarted"
            assert row["finished_at"] is not None

        fetched = second.client.get(f"/api/v1/jobs/{job_id}", headers=second.headers)
        assert fetched.status_code == 200
        body = fetched.json()
        assert body["status"] == "succeeded"
        assert body["result"]["text"] == "persist me"

        listed = second.client.get(
            "/api/v1/jobs", headers=second.headers, params={"limit": 20}
        ).json()
        ids = [row["job_id"] for row in listed["jobs"]]
        assert job_id in ids
        assert "job_crash_queued" in ids
        assert "job_crash_running" in ids
        assert all(row.get("result") is None for row in listed["jobs"])
        assert listed["count"] == len(ids)

        cancelled = second.client.delete(
            f"/api/v1/jobs/{job_id}", headers=second.headers
        )
        assert cancelled.status_code == 409
        assert cancelled.json()["detail"]["code"] == "job_not_cancellable"
        assert (
            second.client.get("/api/v1/jobs/job_missing", headers=second.headers).status_code
            == 404
        )

        status = second.client.get("/api/v1/status", headers=second.headers).json()
        assert status["database"]["counts"]["jobs"] == 3
        assert status["queue"]["jobs_retained"] == 0
    finally:
        second.close()


def test_storage_backup_verify_api_with_visual_memory(harness_factory) -> None:
    h = harness_factory()
    chat = h.client.post(
        "/api/v1/chat",
        headers=h.headers,
        json={"text": "backup chat", "session_id": "backup-session"},
    )
    assert chat.status_code == 200
    saved = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", solid_image((255, 0, 0)), "image/png")},
        data={
            "confidence": "0.9",
            "confirm": "true",
            "observation_id": "backup-obs",
            "description": "a red square",
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    assert saved.status_code == 200, saved.text

    created = h.client.post(
        "/api/v1/storage/backups",
        headers=h.headers,
        params={"label": "api", "keep": 2},
    )
    assert created.status_code == 200, created.text
    backup = created.json()["backup"]
    name = backup["name"]
    assert name.endswith("_api")
    assert backup["central_database"]["included"] is True
    assert backup["visual_memory"]["included"] is True
    assert backup["visual_memory"]["image_count"] == 1
    assert backup["file_count"] >= 3
    assert backup["total_bytes"] > 0

    verified = h.client.post(f"/api/v1/storage/backups/{name}/verify", headers=h.headers)
    assert verified.status_code == 200, verified.text
    verify_body = verified.json()
    assert verify_body["ok"] is True
    assert verify_body["errors"] == []
    assert verify_body["checked_files"] == backup["file_count"]
    assert verify_body["manifest_summary"]["visual_memory_included"] is True

    listing = h.client.get("/api/v1/storage/backups", headers=h.headers).json()
    assert listing["count"] == 1
    assert listing["backups"][0]["name"] == name

    storage = h.client.get("/api/v1/storage", headers=h.headers).json()
    assert storage["backup_count"] == 1
    assert storage["storage"]["visual_memory_present"] is True
    assert storage["storage"]["buckets"]["visual_memory"]["files"] >= 2
    assert storage["database"]["counts"]["chat_messages"] == 2
    assert storage["backups"][0]["name"] == name
    assert str(h.settings.data_dir) not in str(storage)

    audit = h.app.state.database.audit.list(event_type="backup.created")
    assert len(audit) == 1
    assert audit[0]["actor"] == "api"
    assert audit[0]["subject"] == name
    assert audit[0]["detail"]["visual_memory_included"] is True

    # Tampering a checksummed file is reported by verify (HTTP 200, ok=false).
    backup_dir = h.settings.backups_dir / name
    central = backup_dir / "supervision.db"
    central.write_bytes(central.read_bytes() + b"tamper")
    tampered = h.client.post(f"/api/v1/storage/backups/{name}/verify", headers=h.headers)
    assert tampered.status_code == 200
    assert tampered.json()["ok"] is False
    assert tampered.json()["errors"]
    assert str(backup_dir) not in tampered.text

    missing = h.client.post(
        "/api/v1/storage/backups/missing_backup/verify", headers=h.headers
    )
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "backup_invalid"

    bad_label = h.client.post(
        "/api/v1/storage/backups", headers=h.headers, params={"label": "bad label!"}
    )
    assert bad_label.status_code == 422
    bad_name = h.client.post(
        "/api/v1/storage/backups/bad$name/verify", headers=h.headers
    )
    assert bad_name.status_code == 422


def test_retention_api_preview_confirmation_and_visual_prune(harness_factory) -> None:
    h = harness_factory(
        job_history_retention_days=1,
        chat_history_retention_days=1,
        visual_memory_retention_days=1,
    )
    database = h.app.state.database
    old = datetime.now(UTC) - timedelta(days=10)
    database.jobs.upsert(
        {
            "job_id": "job_old_retention",
            "kind": "tts",
            "status": "succeeded",
            "created_at": old.isoformat(),
            "finished_at": old.isoformat(),
            "result": {"text": "old"},
        }
    )
    database.jobs.upsert(
        {
            "job_id": "job_new_retention",
            "kind": "tts",
            "status": "succeeded",
            "created_at": datetime.now(UTC).isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "result": {"text": "new"},
        }
    )
    database.chat.record_turn("old-chat", "old", {"text": "old reply"}, created_at=old)
    fresh = h.client.post(
        "/api/v1/chat",
        headers=h.headers,
        json={"text": "fresh chat", "session_id": "new-chat"},
    )
    assert fresh.status_code == 200
    saved = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", solid_image((255, 0, 0)), "image/png")},
        data={
            "confidence": "0.9",
            "confirm": "true",
            "observation_id": "old-obs",
            "description": "an old red square",
            "timestamp": old.isoformat(),
        },
    )
    assert saved.status_code == 200, saved.text
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 1

    preview = h.client.get("/api/v1/storage/retention", headers=h.headers)
    assert preview.status_code == 200
    pre = preview.json()
    assert pre["policy"]["job_history_retention_days"] == 1
    assert pre["jobs_eligible"] == 1
    assert pre["chat_messages_eligible"] == 2
    assert pre["visual_memory"]["enabled"] is True
    assert pre["visual_memory"]["eligible"] == 1
    assert database.jobs.count() == 4  # two seeded + fresh chat + memory_save jobs

    missing_confirm = h.client.post(
        "/api/v1/storage/retention",
        headers=h.headers,
        json={"confirm": False, "include_visual_memory": True},
    )
    assert missing_confirm.status_code == 400
    assert missing_confirm.json()["detail"]["code"] == "confirmation_required"
    no_phrase = h.client.post(
        "/api/v1/storage/retention",
        headers=h.headers,
        json={"confirm": True, "include_visual_memory": True},
    )
    assert no_phrase.status_code == 400
    assert no_phrase.json()["detail"]["code"] == "confirmation_required"
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 1
    assert database.jobs.count() == 4

    applied = h.client.post(
        "/api/v1/storage/retention",
        headers=h.headers,
        json={
            "confirm": True,
            "include_visual_memory": True,
            "confirm_visual_memory": "PRUNE VISUAL MEMORY",
        },
    )
    assert applied.status_code == 200, applied.text
    report = applied.json()
    assert report["applied"] is True
    assert report["deleted"] == {
        "jobs": 1,
        "chat_messages": 2,
        "chat_sessions": 1,
        "visual_memory_observations": 1,
        "visual_memory_images": 1,
    }
    assert report["visual_memory_included"] is True
    assert database.jobs.get("job_old_retention") is None
    assert database.jobs.get("job_new_retention") is not None
    assert database.chat.get_session("old-chat") is None
    assert database.chat.get_session("new-chat") is not None
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 0
    assert not (h.settings.visual_memory_dir / "images").exists() or not any(
        (h.settings.visual_memory_dir / "images").glob("old-obs.*")
    )
    audit = database.audit.list(event_type="retention.pruned")
    assert audit[0]["actor"] == "api"
    assert audit[0]["detail"]["visual_memory_observations"] == 1

    invalid = h.client.post(
        "/api/v1/storage/retention",
        headers=h.headers,
        json={"confirm": True, "unknown_field": 1},
    )
    assert invalid.status_code == 422


def test_storage_quota_rejects_memory_save_before_model_load(harness_factory) -> None:
    h = harness_factory(storage_quota_gb=1e-9)
    response = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", solid_image((255, 0, 0)), "image/png")},
        data={"confidence": "0.9", "confirm": "true", "observation_id": "quota-obs"},
    )
    assert response.status_code == 507
    assert response.json()["detail"]["code"] == "storage_quota_exceeded"
    assert h.memory_holder == {}
    assert not h.settings.visual_memory_dir.exists()

    info = h.client.get("/api/v1/storage", headers=h.headers).json()
    assert info["storage"]["quota_enabled"] is True
    assert info["storage"]["quota_ok"] is False
    assert info["database"]["counts"]["jobs"] == 0


def test_history_invalid_session_path_is_validation_error(harness_factory) -> None:
    h = harness_factory()
    bad = h.client.get("/api/v1/chat/sessions/bad%20id", headers=h.headers)
    assert bad.status_code == 422
