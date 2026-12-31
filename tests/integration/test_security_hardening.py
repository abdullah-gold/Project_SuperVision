"""Phase 14 API hardening integration tests (security headers, body cap, audit)."""

from __future__ import annotations

from collections.abc import Iterator

from tests.integration.helpers import TOKEN


def test_security_headers_on_all_responses(harness_factory) -> None:
    h = harness_factory()
    for response in (
        h.client.get("/health"),
        h.client.get("/api/v1/status"),
        h.client.get("/api/v1/status", headers=h.headers),
    ):
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        assert response.headers["Cache-Control"] == "no-store"
        assert "Strict-Transport-Security" not in response.headers
        assert "X-Request-ID" in response.headers

    tls_like = harness_factory(ssl_certfile="/tmp/unused.crt", ssl_keyfile="/tmp/unused.key")
    response = tls_like.client.get("/health")
    assert response.headers["Strict-Transport-Security"] == "max-age=31536000"


def test_auth_failure_and_rate_limit_are_audited_without_token(harness_factory) -> None:
    h = harness_factory(rate_limit_per_minute=1)
    first = h.client.get("/api/v1/status")
    assert first.status_code == 401
    limiter = h.client.get("/api/v1/status", headers=h.headers)
    assert limiter.status_code == 429
    assert limiter.headers["X-Frame-Options"] == "DENY"

    auth_events = h.app.state.database.audit.list(event_type="security.auth_failed")
    assert auth_events
    auth_detail = auth_events[0]["detail"]
    assert auth_detail["reason"] == "missing_token"
    assert auth_detail["surface"] == "http"
    assert auth_detail["path"] == "/api/v1/status"
    assert TOKEN not in str(auth_events)

    rate_events = h.app.state.database.audit.list(event_type="security.rate_limited")
    assert rate_events
    assert rate_events[0]["detail"]["surface"] == "http"
    assert rate_events[0]["detail"]["path"] == "/api/v1/status"
    assert TOKEN not in str(rate_events)


def test_chunked_body_without_content_length_is_capped(harness_factory) -> None:
    h = harness_factory(max_upload_mb=1)

    def oversized_chunks() -> Iterator[bytes]:
        for _ in range(6):
            yield b"x" * (512 * 1024)

    response = h.client.post(
        "/api/v1/chat",
        headers={**h.headers, "Content-Type": "application/json"},
        content=oversized_chunks(),
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "request_too_large"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "X-Request-ID" in response.headers


def test_websocket_message_rate_limit_and_audit(harness_factory) -> None:
    h = harness_factory(rate_limit_per_minute=2)
    with h.client.websocket_connect("/ws/chat", headers=h.headers) as websocket:
        hello = websocket.receive_json()
        assert hello["type"] == "hello"
        for _ in range(2):
            websocket.send_json({"type": "ping"})
            assert websocket.receive_json()["type"] == "pong"
        websocket.send_json({"type": "ping"})
        error = websocket.receive_json()
        assert error["type"] == "error"
        assert error["code"] == "rate_limited"
    events = h.app.state.database.audit.list(event_type="security.rate_limited")
    assert any(
        event["detail"].get("surface") == "ws_message"
        and event["detail"].get("path") == "/ws/chat"
        for event in events
    )
    assert TOKEN not in str(events)
