from __future__ import annotations

import threading
import time
from datetime import UTC, datetime

from tests.integration.helpers import TOKEN, solid_image


def test_chat_real_brain_quick_reply_never_calls_llm(harness_factory) -> None:
    h = harness_factory(real_brain=True)
    response = h.client.post("/api/v1/chat", headers=h.headers, json={"text": "hello"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["route"] == "quick_reply"
    assert body["intent"] == "greeting"
    assert body["llm_used"] is False
    assert body["llm_calls"] == []
    assert body["session_id"] == "default"
    assert body["text"]


def test_chat_fake_brain_visual_context_and_session(harness_factory) -> None:
    h = harness_factory()
    visual = [
        {
            "observation_id": "obs-1",
            "description": "a red cup on a table",
            "confidence": 0.82,
            "source": "detector",
            "tags": ["cup"],
        },
        {
            "observation_id": "obs-2",
            "description": "a blue chair",
            "confidence": 0.6,
            "timestamp": "2026-12-30T12:00:00Z",
        },
    ]
    before = datetime.now(UTC)
    response = h.client.post(
        "/api/v1/chat",
        headers=h.headers,
        json={
            "text": "What is in front of me?",
            "session_id": "phone-abc_1",
            "visual_context": visual,
            "debug": True,
        },
    )
    after = datetime.now(UTC)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "fake reply:What is in front of me?"
    assert body["session_id"] == "phone-abc_1"
    assert body["context"] == {"visual_items": 2}
    assert len(h.fakes["brain"].calls) == 1
    call = h.fakes["brain"].calls[0]
    assert call["text"] == "What is in front of me?"
    assert call["session_id"] == "phone-abc_1"
    assert call["debug"] is True
    first, second = call["visual_context"]
    assert first.observation_id == "obs-1"
    assert first.confidence == 0.82
    assert first.tags == ("cup",)
    assert first.timestamp.tzinfo is not None
    assert before <= first.timestamp <= after
    assert second.timestamp == datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    assert second.source is None

    # No visual context => None passed to the brain.
    second_response = h.client.post(
        "/api/v1/chat", headers=h.headers, json={"text": "hello"}
    )
    assert second_response.status_code == 200
    assert h.fakes["brain"].calls[-1]["visual_context"] is None
    assert h.fakes["brain"].calls[-1]["session_id"] == "default"


def test_chat_validation_and_error_redaction(harness_factory) -> None:
    h = harness_factory()
    bad_payloads = [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": "x" * 4001},
        {"text": "hi", "unknown_field": 1},
        {"text": "hi", "session_id": "bad session id"},
        {"text": "hi", "visual_context": [{"observation_id": "a", "description": "d", "confidence": 1.5}]},
        {
            "text": "hi",
            "visual_context": [
                {"observation_id": f"o{i}", "description": "d", "confidence": 0.5}
                for i in range(11)
            ],
        },
    ]
    for payload in bad_payloads:
        response = h.client.post("/api/v1/chat", headers=h.headers, json=payload)
        assert response.status_code == 422, payload

    h.fakes["brain"].error = RuntimeError("secret stack detail /home/private")
    failed = h.client.post("/api/v1/chat", headers=h.headers, json={"text": "hi"})
    assert failed.status_code == 500
    assert failed.json()["detail"] == {
        "code": "internal_error",
        "message": "Task execution failed.",
    }
    assert "secret" not in failed.text
    assert "private" not in failed.text


def test_chat_timeout_returns_504_and_job_finishes_in_background(harness_factory) -> None:
    h = harness_factory(request_timeout_s=0.05)
    h.fakes["brain"].delay_s = 0.25
    started = time.perf_counter()
    response = h.client.post("/api/v1/chat", headers=h.headers, json={"text": "slow"})
    elapsed = time.perf_counter() - started
    assert response.status_code == 504
    assert response.json()["detail"]["code"] == "timeout"
    assert elapsed < 0.22
    # The worker thread continues and the job record remains inspectable.
    deadline = time.monotonic() + 3.0
    job = None
    while time.monotonic() < deadline:
        jobs = h.client.get("/api/v1/jobs", headers=h.headers).json()["jobs"]
        matching = [row for row in jobs if row["kind"] == "chat"]
        if matching and matching[0]["status"] == "succeeded":
            job = matching[0]
            break
        time.sleep(0.02)
    assert job is not None
    detail = h.client.get(f"/api/v1/jobs/{job['job_id']}", headers=h.headers).json()
    assert detail["result"]["text"] == "fake reply:slow"


def test_memory_save_list_search_delete_with_real_service(harness_factory) -> None:
    h = harness_factory()
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 0
    assert "service" in h.memory_holder

    red = solid_image((255, 0, 0))
    no_confirm = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", red, "image/png")},
        data={"confidence": "0.9"},
    )
    assert no_confirm.status_code == 400
    assert no_confirm.json()["detail"]["code"] == "confirmation_required"
    false_confirm = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", red, "image/png")},
        data={"confidence": "0.9", "confirm": "false"},
    )
    assert false_confirm.status_code == 400
    bad_conf = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", red, "image/png")},
        data={"confidence": "1.5", "confirm": "true"},
    )
    assert bad_conf.status_code == 400
    assert bad_conf.json()["detail"]["code"] == "invalid_observation"
    bad_tags = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", red, "image/png")},
        data={"confidence": "0.9", "confirm": "true", "tags": "a" * 65},
    )
    assert bad_tags.status_code == 400
    assert bad_tags.json()["detail"]["code"] == "invalid_tags"
    corrupt = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("bad.png", b"not an image", "image/png")},
        data={"confidence": "0.9", "confirm": "true"},
    )
    assert corrupt.status_code == 400
    assert corrupt.json()["detail"]["code"] == "invalid_image"

    saved = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", red, "image/png")},
        data={
            "confidence": "0.9",
            "confirm": "true",
            "observation_id": "red-1",
            "description": "a red square",
            "source": "unit",
            "tags": "warm, square, warm",
            "timestamp": "2026-12-30T10:00:00Z",
        },
    )
    assert saved.status_code == 200, saved.text
    red_obs = saved.json()
    assert red_obs["id"] == "red-1"
    assert red_obs["confidence"] == 0.9
    assert red_obs["tags"] == ["warm", "square"]
    assert red_obs["width"] == 8 and red_obs["height"] == 8
    assert red_obs["embedding_model"] == "fake-clip"
    assert "image_path" not in red_obs
    assert "storage" not in saved.text

    duplicate = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("red.png", red, "image/png")},
        data={"confidence": "0.9", "confirm": "true", "observation_id": "red-1"},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["code"] == "observation_exists"

    green = solid_image((0, 255, 0))
    saved_green = h.client.post(
        "/api/v1/memory/observations",
        headers=h.headers,
        files={"file": ("green.png", green, "image/png")},
        data={
            "confidence": "0.7",
            "confirm": "true",
            "observation_id": "green-1",
            "description": "a green square",
            "source": "unit",
            "tags": "cool",
            "timestamp": "2026-12-30T11:00:00Z",
        },
    )
    assert saved_green.status_code == 200
    assert saved_green.json()["embedding_model"] == "fake-clip"

    stats = h.client.get("/api/v1/memory/stats", headers=h.headers).json()
    assert stats["count"] == 2
    assert stats["match_threshold"] == 0.2
    assert "uncertainty_note" in stats

    listed = h.client.get("/api/v1/memory/observations", headers=h.headers).json()
    assert listed["count"] == 2
    assert listed["total"] == 2
    assert [obs["id"] for obs in listed["observations"]] == ["green-1", "red-1"]
    assert all("image_path" not in obs for obs in listed["observations"])

    filtered = h.client.get(
        "/api/v1/memory/observations",
        headers=h.headers,
        params={"tags": "warm", "min_confidence": 0.8},
    ).json()
    assert [obs["id"] for obs in filtered["observations"]] == ["red-1"]
    assert filtered["count"] == 1 and filtered["total"] == 2

    bad_filter = h.client.get(
        "/api/v1/memory/observations",
        headers=h.headers,
        params={
            "start_time": "2026-12-30T12:00:00Z",
            "end_time": "2026-12-30T11:00:00Z",
        },
    )
    assert bad_filter.status_code == 400
    assert bad_filter.json()["detail"]["code"] == "invalid_query"

    fetched = h.client.get("/api/v1/memory/observations/red-1", headers=h.headers)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == "red-1"
    assert "image_path" not in fetched.json()
    assert (
        h.client.get("/api/v1/memory/observations/missing", headers=h.headers).status_code == 404
    )

    text_search = h.client.post(
        "/api/v1/memory/search",
        headers=h.headers,
        json={"query_text": "a red object", "top_k": 2},
    )
    assert text_search.status_code == 200, text_search.text
    result = text_search.json()
    assert result["query_type"] == "text"
    assert result["uncertain"] is False
    assert result["best_score"] == 1.0
    assert result["matches"][0]["id"] == "red-1"
    assert result["matches"][0]["score"] == 1.0
    assert "timestamp" in result["matches"][0]
    assert "confidence" in result["matches"][0]
    assert "image_path" not in result["matches"][0]
    assert "note" in result and "match_threshold" in result

    unknown_search = h.client.post(
        "/api/v1/memory/search",
        headers=h.headers,
        json={"query_text": "purple zebra"},
    )
    assert unknown_search.status_code == 200
    unknown = unknown_search.json()
    assert unknown["uncertain"] is True
    assert unknown["matches"][0]["low_similarity"] is True

    bad_search = h.client.post(
        "/api/v1/memory/search", headers=h.headers, json={"query_text": "   "}
    )
    assert bad_search.status_code == 422
    bad_time = h.client.post(
        "/api/v1/memory/search",
        headers=h.headers,
        json={
            "query_text": "red",
            "start_time": "2026-12-30T12:00:00Z",
            "end_time": "2026-12-30T11:00:00Z",
        },
    )
    assert bad_time.status_code == 400

    image_search = h.client.post(
        "/api/v1/memory/search/image",
        headers=h.headers,
        files={"file": ("green.png", green, "image/png")},
        data={"top_k": "1"},
    )
    assert image_search.status_code == 200, image_search.text
    image_result = image_search.json()
    assert image_result["query_type"] == "image"
    assert image_result["matches"][0]["id"] == "green-1"
    assert all("image_path" not in match for match in image_result["matches"])

    bad_image_search = h.client.post(
        "/api/v1/memory/search/image",
        headers=h.headers,
        files={"file": ("bad.png", b"nope", "image/png")},
    )
    assert bad_image_search.status_code == 400
    assert bad_image_search.json()["detail"]["code"] == "invalid_image"

    # Deletion requires explicit confirmation.
    assert (
        h.client.delete("/api/v1/memory/observations/red-1", headers=h.headers).status_code == 400
    )
    deleted = h.client.delete(
        "/api/v1/memory/observations/red-1", headers=h.headers, params={"confirm": "true"}
    )
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "observation_id": "red-1"}
    assert (
        h.client.delete(
            "/api/v1/memory/observations/red-1", headers=h.headers, params={"confirm": "true"}
        ).status_code
        == 404
    )

    wrong_wipe = h.client.post(
        "/api/v1/memory/delete-all",
        headers=h.headers,
        json={"confirm": True, "confirm_text": "delete all"},
    )
    assert wrong_wipe.status_code == 400
    assert wrong_wipe.json()["detail"]["code"] == "confirmation_required"
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 1

    wiped = h.client.post(
        "/api/v1/memory/delete-all",
        headers=h.headers,
        json={"confirm": True, "confirm_text": "DELETE ALL"},
    )
    assert wiped.status_code == 200
    assert wiped.json()["deleted"] == 1
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 0


def test_memory_prune_requires_confirmation_and_deletes_old(harness_factory) -> None:
    h = harness_factory()
    for obs_id, stamp in (("old-1", "2020-01-01T00:00:00Z"), ("new-1", "2026-12-30T00:00:00Z")):
        saved = h.client.post(
            "/api/v1/memory/observations",
            headers=h.headers,
            files={"file": (f"{obs_id}.png", solid_image((0, 0, 255)), "image/png")},
            data={
                "confidence": "0.8",
                "confirm": "true",
                "observation_id": obs_id,
                "timestamp": stamp,
            },
        )
        assert saved.status_code == 200, saved.text
    unconfirmed = h.client.post(
        "/api/v1/memory/prune", headers=h.headers, json={"older_than_days": 30}
    )
    assert unconfirmed.status_code == 400
    assert unconfirmed.json()["detail"]["code"] == "confirmation_required"
    assert h.client.get("/api/v1/memory/stats", headers=h.headers).json()["count"] == 2

    pruned = h.client.post(
        "/api/v1/memory/prune",
        headers=h.headers,
        json={"older_than_days": 30, "confirm": True},
    )
    assert pruned.status_code == 200
    assert pruned.json()["deleted"] == 1
    remaining = h.client.get("/api/v1/memory/observations", headers=h.headers).json()
    assert [obs["id"] for obs in remaining["observations"]] == ["new-1"]

    invalid = h.client.post(
        "/api/v1/memory/prune",
        headers=h.headers,
        json={"older_than_days": -1, "confirm": True},
    )
    assert invalid.status_code == 422


def test_memory_queue_full_and_blocked_brain_share_single_worker(harness_factory) -> None:
    h = harness_factory(queue_max_pending=1)
    gate = threading.Event()
    h.fakes["brain"].block_gate = gate
    h.fakes["brain"].entered = threading.Event()
    try:
        # Submit the blocking chat from a background thread so the test can continue.
        result: dict[str, object] = {}

        def call_chat() -> None:
            result["response"] = h.client.post(
                "/api/v1/chat", headers=h.headers, json={"text": "block"}
            )

        thread = threading.Thread(target=call_chat, daemon=True)
        thread.start()
        assert h.fakes["brain"].entered.wait(timeout=3.0)
        # With one worker and max_pending=1, the worker is busy and the queue is full.
        busy = h.client.post(
            "/api/v1/chat", headers=h.headers, json={"text": "second"}
        )
        assert busy.status_code == 429
        assert busy.json()["detail"]["code"] == "queue_full"
        assert "Retry-After" in busy.headers
    finally:
        gate.set()
        thread.join(timeout=5.0)
    assert result["response"].status_code == 200
    assert TOKEN not in str(result)
