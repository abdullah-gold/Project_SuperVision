from __future__ import annotations

import base64
import io
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from starlette.websockets import WebSocketDisconnect

from tests.integration.helpers import TOKEN, solid_image, wav_bytes


def recv_until(ws, message_type: str, *, limit: int = 12) -> dict:
    for _ in range(limit):
        message = ws.receive_json()
        if message.get("type") == message_type:
            return message
    raise AssertionError(f"did not receive message type {message_type!r}")


# ---------------------------------------------------------------- OCR


def test_ocr_job_lifecycle_validation_and_errors(harness_factory) -> None:
    h = harness_factory()
    image = solid_image((20, 120, 220), size=(16, 10))
    response = h.client.post(
        "/api/v1/ocr",
        headers=h.headers,
        files={"file": ("page.png", image, "image/png")},
        data={"language": "bn+en"},
    )
    assert response.status_code == 202, response.text
    submitted = response.json()
    assert submitted["kind"] == "ocr"
    assert submitted["status"] == "queued"
    assert submitted["poll_url"] == f"/api/v1/jobs/{submitted['job_id']}"

    job = h.poll_job(submitted["job_id"])
    assert job["status"] == "succeeded"
    assert job["error"] is None
    assert job["meta"] == {"size_bytes": len(image), "language": "bn+en"}
    assert job["result"]["text"] == "hello ocr"
    assert job["result"]["engine"] == "fake_ocr"
    assert job["result"]["language"] == "bn+en"
    assert h.fakes["ocr"].calls == [{"size": (16, 10), "mode": "RGB", "language": "bn+en"}]

    listed = h.client.get("/api/v1/jobs", headers=h.headers).json()
    assert listed["count"] == 1
    assert listed["jobs"][0]["job_id"] == submitted["job_id"]
    assert listed["jobs"][0].get("result") is None
    assert h.client.get(submitted["poll_url"], headers=h.headers).json()["result"]["text"]

    # Invalid image bytes are accepted as a job then fail with a safe code.
    bad = h.client.post(
        "/api/v1/ocr",
        headers=h.headers,
        files={"file": ("bad.png", b"not an image", "image/png")},
    )
    assert bad.status_code == 202
    bad_job = h.poll_job(bad.json()["job_id"])
    assert bad_job["status"] == "failed"
    assert bad_job["error"] == {
        "code": "invalid_image",
        "message": "Uploaded file is not a supported image.",
        "status_code": 400,
    }

    # Missing model files become a typed engine_unavailable failure.
    h.fakes["ocr"].error = FileNotFoundError("/mnt/private/model/path")
    missing = h.client.post(
        "/api/v1/ocr",
        headers=h.headers,
        files={"file": ("page.png", image, "image/png")},
    )
    missing_job = h.poll_job(missing.json()["job_id"])
    assert missing_job["status"] == "failed"
    assert missing_job["error"]["code"] == "engine_unavailable"
    assert missing_job["error"]["status_code"] == 503
    assert "/mnt/private" not in str(missing_job)

    bad_language = h.client.post(
        "/api/v1/ocr",
        headers=h.headers,
        files={"file": ("page.png", image, "image/png")},
        data={"language": "bn en!"},
    )
    assert bad_language.status_code == 400
    assert bad_language.json()["detail"]["code"] == "invalid_language"
    assert (
        h.client.post("/api/v1/ocr", headers=h.headers).status_code == 422
    )


# ---------------------------------------------------------------- ASR


def test_asr_job_resamples_audio_and_reports_limits(harness_factory) -> None:
    h = harness_factory()
    audio8k = wav_bytes(duration_s=0.2, sample_rate=8000)
    response = h.client.post(
        "/api/v1/asr",
        headers=h.headers,
        files={"file": ("speech.wav", audio8k, "audio/wav")},
        data={"language": "bn"},
    )
    assert response.status_code == 202, response.text
    job = h.poll_job(response.json()["job_id"])
    assert job["status"] == "succeeded", job
    assert job["kind"] == "asr"
    result = job["result"]
    assert result["text"] == "হ্যালো"
    assert result["engine"] == "fake_asr"
    assert result["language"] == "bn"
    assert result["decoded_duration_s"] == pytest.approx(0.2, abs=0.01)
    call = h.fakes["asr"].calls[0]
    assert call["sample_rate"] == 16000
    assert call["samples"] == pytest.approx(3200, abs=32)
    assert call["language"] == "bn"
    assert call["peak"] > 0.0

    bad = h.client.post(
        "/api/v1/asr",
        headers=h.headers,
        files={"file": ("bad.wav", b"not audio", "audio/wav")},
    )
    bad_job = h.poll_job(bad.json()["job_id"])
    assert bad_job["status"] == "failed"
    assert bad_job["error"]["code"] == "invalid_audio"
    assert bad_job["error"]["status_code"] == 400

    h.fakes["asr"].error = RuntimeError("model crashed")
    crashed = h.client.post(
        "/api/v1/asr",
        headers=h.headers,
        files={"file": ("speech.wav", audio8k, "audio/wav")},
    )
    crashed_job = h.poll_job(crashed.json()["job_id"])
    assert crashed_job["error"]["code"] == "engine_unavailable"
    assert crashed_job["error"]["status_code"] == 503
    assert "model crashed" not in str(crashed_job)

    bad_language = h.client.post(
        "/api/v1/asr",
        headers=h.headers,
        files={"file": ("speech.wav", audio8k, "audio/wav")},
        data={"language": "BN"},
    )
    assert bad_language.status_code == 400
    assert bad_language.json()["detail"]["code"] == "invalid_language"


def test_asr_rejects_audio_longer_than_limit(harness_factory) -> None:
    h = harness_factory(asr_max_audio_s=0.05)
    too_long = h.client.post(
        "/api/v1/asr",
        headers=h.headers,
        files={"file": ("long.wav", wav_bytes(duration_s=0.2), "audio/wav")},
    )
    job = h.poll_job(too_long.json()["job_id"])
    assert job["status"] == "failed"
    assert job["error"]["code"] == "audio_too_long"
    assert job["error"]["status_code"] == 413
    assert h.fakes["asr"].calls == []


# ---------------------------------------------------------------- TTS


def test_tts_job_returns_playable_wav_and_validates_input(harness_factory) -> None:
    h = harness_factory()
    response = h.client.post(
        "/api/v1/tts",
        headers=h.headers,
        json={"text": "হ্যালো", "voice": "bd_female", "language": "bn", "speed": 1.25},
    )
    assert response.status_code == 202, response.text
    submitted = response.json()
    job = h.poll_job(submitted["job_id"])
    assert job["status"] == "succeeded", job
    assert job["kind"] == "tts"
    result = job["result"]
    assert result["text"] == "হ্যালো"
    assert result["engine"] == "fake_tts"
    assert result["voice"] == "bd_female"
    assert result["language"] == "bn"
    assert result["sample_rate"] == 16000
    assert result["audio_duration_s"] == pytest.approx(0.1, abs=0.001)
    raw_wav = base64.b64decode(result["audio_wav_base64"])
    assert result["audio_wav_bytes"] == len(raw_wav)
    assert len(raw_wav) > 44
    data, sample_rate = sf.read(io.BytesIO(raw_wav), dtype="float32")
    assert sample_rate == 16000
    assert len(data) == 1600
    assert np.max(np.abs(data)) == pytest.approx(0.1, abs=0.01)
    assert h.fakes["tts"].calls[0] == {
        "text": "হ্যালো",
        "voice": "bd_female",
        "language": "bn",
        "speed": 1.25,
    }

    defaults = h.client.post("/api/v1/tts", headers=h.headers, json={"text": "hello"})
    default_job = h.poll_job(defaults.json()["job_id"])
    assert default_job["status"] == "succeeded"
    assert h.fakes["tts"].calls[1] == {
        "text": "hello",
        "voice": None,
        "language": None,
        "speed": 1.0,
    }
    assert default_job["result"]["voice"] == "fake-voice"

    for payload in (
        {"text": ""},
        {"text": "   "},
        {"text": "x" * 1001},
        {"text": "hi", "speed": 0.4},
        {"text": "hi", "speed": 2.5},
        {"text": "hi", "voice": "bad voice!"},
        {"text": "hi", "unknown": True},
    ):
        assert h.client.post("/api/v1/tts", headers=h.headers, json=payload).status_code == 422

    h.fakes["tts"].error = ValueError("unknown voice internal detail")
    bad = h.client.post("/api/v1/tts", headers=h.headers, json={"text": "hi"})
    bad_job = h.poll_job(bad.json()["job_id"])
    assert bad_job["error"]["code"] == "invalid_tts_input"
    assert bad_job["error"]["status_code"] == 400
    assert "internal detail" not in str(bad_job)

    h.fakes["tts"].error = FileNotFoundError("missing tts model")
    missing = h.client.post("/api/v1/tts", headers=h.headers, json={"text": "hi"})
    missing_job = h.poll_job(missing.json()["job_id"])
    assert missing_job["error"]["code"] == "engine_unavailable"
    assert missing_job["error"]["status_code"] == 503


# ---------------------------------------------------------------- jobs


def test_job_cancellation_queue_full_and_not_found(harness_factory) -> None:
    h = harness_factory(queue_max_pending=2)
    gate = threading.Event()
    h.fakes["tts"].block_gate = gate
    h.fakes["tts"].entered = threading.Event()
    try:
        first = h.client.post("/api/v1/tts", headers=h.headers, json={"text": "one"})
        assert first.status_code == 202
        first_id = first.json()["job_id"]
        assert h.fakes["tts"].entered.wait(timeout=3.0)
        second = h.client.post("/api/v1/tts", headers=h.headers, json={"text": "two"})
        assert second.status_code == 202
        second_id = second.json()["job_id"]
        time.sleep(0.03)
        assert h.client.get(f"/api/v1/jobs/{first_id}", headers=h.headers).json()["status"] == "running"
        assert h.client.get(f"/api/v1/jobs/{second_id}", headers=h.headers).json()["status"] == "queued"

        full = h.client.post("/api/v1/tts", headers=h.headers, json={"text": "three"})
        assert full.status_code == 429
        assert full.json()["detail"]["code"] == "queue_full"
        assert "Retry-After" in full.headers

        cancelled = h.client.delete(f"/api/v1/jobs/{second_id}", headers=h.headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert cancelled.json()["error"]["code"] == "cancelled"
        again = h.client.delete(f"/api/v1/jobs/{second_id}", headers=h.headers)
        assert again.status_code == 409
        assert again.json()["detail"]["code"] == "job_not_cancellable"
        running = h.client.delete(f"/api/v1/jobs/{first_id}", headers=h.headers)
        assert running.status_code == 409
        assert running.json()["detail"]["code"] == "job_not_cancellable"
    finally:
        gate.set()
    finished = h.poll_job(first_id)
    assert finished["status"] == "succeeded"
    assert finished["result"]["text"] == "one"
    assert len(h.fakes["tts"].calls) == 1

    assert h.client.get("/api/v1/jobs/job_missing", headers=h.headers).status_code == 404
    assert h.client.delete("/api/v1/jobs/job_missing", headers=h.headers).status_code == 404
    assert h.client.get("/api/v1/jobs/bad$id", headers=h.headers).status_code == 422
    only_one = h.client.get("/api/v1/jobs", headers=h.headers, params={"limit": 1}).json()
    assert only_one["count"] == 1
    assert only_one["jobs"][0]["job_id"] == second_id
    assert only_one["jobs"][0]["status"] == "cancelled"
    both = h.client.get("/api/v1/jobs", headers=h.headers).json()
    assert [row["job_id"] for row in both["jobs"]] == [second_id, first_id]
    assert h.client.get("/api/v1/jobs", headers=h.headers, params={"limit": 0}).status_code == 422


# ---------------------------------------------------------------- upload limits


def test_upload_and_request_body_limits(harness_factory) -> None:
    h = harness_factory(max_upload_mb=1)
    oversized = b"x" * (1024 * 1024 + 10)
    too_big = h.client.post(
        "/api/v1/ocr",
        headers=h.headers,
        files={"file": ("big.png", oversized, "image/png")},
    )
    assert too_big.status_code == 413
    assert too_big.json()["detail"]["code"] == "file_too_large"

    empty = h.client.post(
        "/api/v1/ocr",
        headers=h.headers,
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty.status_code == 400
    assert empty.json()["detail"]["code"] == "empty_file"

    # Body larger than upload + 1 MiB overhead is rejected before parsing.
    huge = b"x" * (2 * 1024 * 1024 + 1024)
    body_cap = h.client.post(
        "/api/v1/ocr",
        headers={**h.headers, "Content-Type": "image/png"},
        content=huge,
    )
    assert body_cap.status_code == 413
    assert body_cap.json()["detail"]["code"] == "request_too_large"

    # Auth is checked before the body-size rule: unauthenticated huge bodies get 401.
    unauth = h.client.post(
        "/api/v1/ocr", headers={"Content-Type": "image/png"}, content=huge
    )
    assert unauth.status_code == 401


# ---------------------------------------------------------------- WebSocket


def test_websocket_requires_auth_and_accepts_header_or_query(harness_factory) -> None:
    h = harness_factory()
    with pytest.raises(WebSocketDisconnect), h.client.websocket_connect("/ws/chat"):
        pass
    with pytest.raises(WebSocketDisconnect), h.client.websocket_connect(
        "/ws/chat", headers={"Authorization": "Bearer wrong-token"}
    ):
        pass
    with pytest.raises(WebSocketDisconnect), h.client.websocket_connect(
        "/ws/chat?token=wrong-token"
    ):
        pass

    for url, headers in (
        ("/ws/chat", {"Authorization": f"Bearer {TOKEN}"}),
        ("/ws/chat", {"X-API-Token": TOKEN}),
        (f"/ws/chat?token={TOKEN}", {}),
    ):
        with h.client.websocket_connect(url, headers=headers) as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["app"] == "Super Vision AI"
            assert hello["protocol"] == 1
            assert hello["heartbeat_s"] == 1.0


def test_websocket_dev_mode_loopback_only(harness_factory) -> None:
    loopback = harness_factory(api_token="", client_addr=("127.0.0.1", 50301))
    with loopback.client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json()["type"] == "hello"

    lan = harness_factory(api_token="", client_addr=("192.168.1.77", 50302))
    with pytest.raises(WebSocketDisconnect), lan.client.websocket_connect("/ws/chat"):
        pass

    lan_token = harness_factory(api_token=TOKEN, client_addr=("192.168.1.78", 50303))
    with lan_token.client.websocket_connect(
        "/ws/chat", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        assert ws.receive_json()["type"] == "hello"


def test_websocket_protocol_chat_errors_and_monitoring(harness_factory) -> None:
    h = harness_factory()
    with h.client.websocket_connect(
        "/ws/chat", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"

        ws.send_json({"type": "ping"})
        pong = recv_until(ws, "pong")
        assert "ts" in pong

        ws.send_json({"type": "status"})
        status = recv_until(ws, "status")
        assert status["status"]["version"] == "0.1.0"
        assert "queue" in status["status"] and "monitor" in status["status"]

        ws.send_json(
            {
                "type": "chat",
                "text": "What do you see?",
                "session_id": "ws-session-1",
                "visual_context": [
                    {
                        "observation_id": "obs-ws",
                        "description": "a cup",
                        "confidence": 0.77,
                    }
                ],
            }
        )
        reply = recv_until(ws, "reply")
        assert reply["reply"]["text"] == "fake reply:What do you see?"
        assert reply["reply"]["session_id"] == "ws-session-1"
        assert reply["reply"]["context"] == {"visual_items": 1}
        call = h.fakes["brain"].calls[0]
        assert call["session_id"] == "ws-session-1"
        assert call["visual_context"][0].observation_id == "obs-ws"
        assert call["visual_context"][0].timestamp.tzinfo is not None

        ws.send_json({"type": "chat", "text": ""})
        assert recv_until(ws, "error")["code"] == "invalid_request"
        ws.send_json({"type": "unknown"})
        assert recv_until(ws, "error")["code"] == "unknown_type"
        ws.send_text("this is not json")
        assert recv_until(ws, "error")["code"] == "invalid_json"
        ws.send_json([1, 2, 3])
        assert recv_until(ws, "error")["code"] == "invalid_message"

        ws.send_json({"type": "ping"})
        assert recv_until(ws, "pong")["type"] == "pong"

    status = h.client.get("/api/v1/status", headers=h.headers).json()
    assert status["websocket_connections"] == 0
    monitor = h.client.get("/api/v1/monitor", headers=h.headers).json()
    assert monitor["websocket"]["connections_total"] == 1
    assert monitor["websocket"]["messages"] >= 8


def test_websocket_heartbeat_and_timeout(harness_factory) -> None:
    h = harness_factory(ws_heartbeat_s=0.05)
    with h.client.websocket_connect(
        "/ws/chat", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        assert ws.receive_json()["type"] == "hello"
        heartbeat = ws.receive_json()
        assert heartbeat["type"] == "heartbeat"
        assert "ts" in heartbeat
        ws.send_json({"type": "ping"})
        assert recv_until(ws, "pong")["type"] == "pong"

    slow = harness_factory(request_timeout_s=0.05, ws_heartbeat_s=1.0)
    slow.fakes["brain"].delay_s = 0.2
    with slow.client.websocket_connect(
        "/ws/chat", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "chat", "text": "slow"})
        error = recv_until(ws, "error")
        assert error["code"] == "timeout"
        assert "timeout" in error["message"].lower()


def test_websocket_large_message_closes_connection(harness_factory) -> None:
    h = harness_factory(ws_max_message_bytes=128)
    with h.client.websocket_connect(
        "/ws/chat", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "chat", "text": "x" * 300})
        error = ws.receive_json()
        assert error["type"] == "error"
        assert error["code"] == "message_too_large"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1009
