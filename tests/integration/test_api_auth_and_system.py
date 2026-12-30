from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.security import SlidingWindowRateLimiter
from backend.services import ServiceRegistry
from tests.integration.helpers import TOKEN


def test_health_is_public_but_protected_routes_require_auth(harness_factory) -> None:
    h = harness_factory()
    health = h.client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["app"] == "Super Vision AI"
    assert "X-Request-ID" in health.headers

    for path in ("/api/v1/status", "/api/v1/monitor", "/api/v1/memory/stats", "/api/v1/jobs"):
        missing = h.client.get(path)
        assert missing.status_code == 401, path
        assert missing.json()["detail"]["code"] == "missing_token"
        assert TOKEN not in missing.text

    # Unknown protected paths are guarded too (401 before 404).
    assert h.client.get("/api/v1/does-not-exist").status_code == 401
    assert h.client.get("/api/v1/does-not-exist", headers=h.headers).status_code == 404


def test_token_auth_variants_and_no_token_echo(harness_factory) -> None:
    h = harness_factory()
    status = h.client.get("/api/v1/status", headers={"Authorization": f"Bearer {TOKEN}"})
    assert status.status_code == 200
    body = status.json()
    assert body["status"] == "ok"
    assert body["auth"] == {"token_configured": True}
    assert TOKEN not in status.text
    assert "request_id" in status.headers or "X-Request-ID" in status.headers

    # Lowercase header name + X-API-Token both work.
    alt = h.client.get("/api/v1/status", headers={"x-api-token": TOKEN})
    assert alt.status_code == 200
    lower = h.client.get("/api/v1/status", headers={"authorization": f"bearer {TOKEN}"})
    assert lower.status_code == 200

    wrong = "wrong-token-xyz"
    invalid = h.client.get("/api/v1/status", headers={"Authorization": f"Bearer {wrong}"})
    assert invalid.status_code == 401
    assert invalid.json()["detail"]["code"] == "invalid_token"
    assert wrong not in invalid.text
    assert TOKEN not in invalid.text

    malformed = h.client.get(
        "/api/v1/status", headers={"Authorization": "Basic abc", "X-API-Token": TOKEN}
    )
    assert malformed.status_code == 401

    # A loopback client is NOT exempt when a token is configured.
    no_header = h.client.get("/api/v1/status")
    assert no_header.status_code == 401


def test_no_token_is_loopback_dev_only(harness_factory) -> None:
    loopback = harness_factory(api_token="", client_addr=("127.0.0.1", 50123))
    ok = loopback.client.get("/api/v1/status")
    assert ok.status_code == 200
    assert ok.json()["auth"] == {"token_configured": False}

    lan = harness_factory(api_token="", client_addr=("192.168.1.40", 50124))
    assert lan.client.get("/health").status_code == 200
    blocked = lan.client.get("/api/v1/status")
    assert blocked.status_code == 403
    assert blocked.json()["detail"]["code"] == "token_not_configured"
    # A token in the header cannot bypass a server without a configured token.
    spoof = lan.client.get("/api/v1/status", headers={"Authorization": "Bearer anything"})
    assert spoof.status_code == 403

    # With a token configured, a LAN client is allowed only with the correct token.
    lan_token = harness_factory(api_token=TOKEN, client_addr=("192.168.1.41", 50125))
    assert lan_token.client.get("/api/v1/status").status_code == 401
    assert (
        lan_token.client.get(
            "/api/v1/status", headers={"Authorization": f"Bearer {TOKEN}"}
        ).status_code
        == 200
    )


def test_rate_limit_applies_to_protected_routes_not_health(harness_factory) -> None:
    h = harness_factory(rate_limit_per_minute=3)
    for _ in range(3):
        assert h.client.get("/health").status_code == 200
        assert h.client.get("/api/v1/status", headers=h.headers).status_code == 200
    limited = h.client.get("/api/v1/status", headers=h.headers)
    assert limited.status_code == 429
    assert limited.json()["detail"]["code"] == "rate_limited"
    assert int(limited.headers["Retry-After"]) >= 1
    assert "X-Request-ID" in limited.headers
    # Health remains public and unlimited.
    assert h.client.get("/health").status_code == 200


def test_failed_auth_attempts_consume_rate_limit(harness_factory) -> None:
    h = harness_factory(rate_limit_per_minute=2)
    assert h.client.get("/api/v1/status").status_code == 401
    assert h.client.get("/api/v1/status").status_code == 401
    third = h.client.get("/api/v1/status", headers=h.headers)
    assert third.status_code == 429


def test_status_and_monitor_are_lazy_and_measured(harness_factory) -> None:
    h = harness_factory()
    status = h.client.get("/api/v1/status", headers=h.headers).json()
    assert status["services"]["memory"]["instantiated"] is False
    assert status["services"]["brain"]["instantiated"] is False
    assert status["services"]["ocr"]["instantiated"] is False
    assert status["services"]["asr"]["instantiated"] is False
    assert status["services"]["tts"]["instantiated"] is False
    assert status["services"]["ocr"]["cloud_enabled"] is False
    assert status["services"]["asr"]["cloud_enabled"] is False
    assert status["services"]["tts"]["cloud_enabled"] is False
    assert status["queue"]["max_workers"] == 1
    assert status["queue"]["workers_alive"] == 1
    assert status["websocket_connections"] == 0
    assert h.fakes["brain"].calls == []
    assert h.memory_holder == {}

    first = h.client.get("/api/v1/monitor", headers=h.headers)
    assert first.status_code == 200
    snap = first.json()
    for key in (
        "timestamp",
        "started_at",
        "uptime_s",
        "requests",
        "websocket",
        "process",
        "system",
        "disk",
        "gpu",
        "queue",
        "rate_limit",
        "services_instantiated",
    ):
        assert key in snap, key
    assert snap["gpu"]["available"] is True
    assert snap["gpu"]["name"] == "Fake GPU"
    assert snap["gpu"]["memory_total_mb"] == 4096.0
    assert snap["services_instantiated"] == {
        "memory": False,
        "brain": False,
        "ocr": False,
        "asr": False,
        "tts": False,
    }
    assert snap["requests"]["total"] >= 2
    assert snap["requests"]["by_status_class"].get("2xx", 0) >= 1
    assert snap["requests"]["in_flight"] >= 1  # this monitor request itself
    assert snap["process"]["rss_mb"] > 0
    assert snap["system"]["cpu_count"] >= 1
    assert snap["disk"]["total_gb"] > 0
    assert snap["rate_limit"]["enabled"] is True
    assert len(h.gpu_calls) == 1
    # GPU subprocess result is cached briefly.
    second = h.client.get("/api/v1/monitor", headers=h.headers).json()
    assert second["gpu"]["available"] is True
    assert len(h.gpu_calls) == 1
    assert TOKEN not in first.text


def test_brain_info_instantiates_brain_but_not_other_engines(harness_factory) -> None:
    h = harness_factory()
    info = h.client.get("/api/v1/brain/info", headers=h.headers)
    assert info.status_code == 200
    assert info.json()["tools"][0]["name"] == "memory_search"
    status = h.client.get("/api/v1/status", headers=h.headers).json()
    assert status["services"]["brain"]["instantiated"] is True
    assert status["services"]["memory"]["instantiated"] is True
    assert status["services"]["ocr"]["instantiated"] is False


def test_app_factory_can_inject_custom_rate_limiter(tmp_path) -> None:
    from backend.core.config import Settings

    settings = Settings(
        data_dir=tmp_path / "data",
        api_token=TOKEN,
        monitor_gpu_enabled=False,
        rate_limit_per_minute=100,
    )
    app = create_app(
        settings,
        services=ServiceRegistry(settings),
        rate_limiter=SlidingWindowRateLimiter(0),
    )
    with TestClient(app, client=("127.0.0.1", 50200)) as client:
        for _ in range(5):
            assert client.get("/api/v1/status", headers={"X-API-Token": TOKEN}).status_code == 200
