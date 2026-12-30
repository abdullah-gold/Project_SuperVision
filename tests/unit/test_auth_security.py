from __future__ import annotations

import logging

import pytest

from backend.security import (
    QueryTokenRedactingFilter,
    SlidingWindowRateLimiter,
    auth_status,
    evaluate_auth,
    evaluate_ws_auth,
    extract_presented_token,
    install_log_redaction,
    is_loopback_host,
    public_auth_status,
    redact_query_token,
    tokens_equal,
)

TOKEN = "local-test-token-value"


def test_tokens_equal_handles_empty_and_mismatch() -> None:
    assert tokens_equal(TOKEN, TOKEN)
    assert not tokens_equal(TOKEN, TOKEN + "x")
    assert not tokens_equal(TOKEN, "different")
    assert not tokens_equal("", "")
    assert not tokens_equal(TOKEN, "")
    assert not tokens_equal("", TOKEN)


def test_extract_presented_token_sources_and_malformed_authorization() -> None:
    assert extract_presented_token({"Authorization": f"Bearer {TOKEN}"}) == TOKEN
    assert extract_presented_token({"authorization": f"bearer   {TOKEN}  "}) == TOKEN
    assert extract_presented_token({"X-API-Token": f"  {TOKEN} "}) == TOKEN
    assert extract_presented_token({"x-api-token": "abc"}) == "abc"
    assert extract_presented_token({}) is None
    assert extract_presented_token({"Authorization": "Basic abc"}) is None
    assert extract_presented_token({"Authorization": "Bearer"}) is None
    # Malformed Authorization must not fall through to X-API-Token.
    assert (
        extract_presented_token({"Authorization": "Basic abc", "X-API-Token": TOKEN}) is None
    )
    assert extract_presented_token({"Authorization": "Bearer ", "X-API-Token": TOKEN}) is None


def test_auth_status_states() -> None:
    assert auth_status({}, "") == "not_configured"
    assert auth_status({}, TOKEN) == "missing"
    assert auth_status({"Authorization": "Bearer wrong"}, TOKEN) == "invalid"
    assert auth_status({"Authorization": f"Bearer {TOKEN}"}, TOKEN) == "ok"
    assert auth_status({"X-API-Token": TOKEN}, TOKEN) == "ok"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.42.0.9", True),
        ("::1", True),
        ("[::1]", True),
        ("::ffff:127.0.0.1", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("192.168.1.50", False),
        ("10.0.0.2", False),
        ("8.8.8.8", False),
        ("::ffff:192.168.1.2", False),
        ("testclient", False),
        ("unknown", False),
        ("", False),
        (None, False),
    ],
)
def test_is_loopback_host(host: str | None, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_evaluate_auth_with_token_requires_token_even_on_loopback() -> None:
    ok = evaluate_auth({"Authorization": f"Bearer {TOKEN}"}, TOKEN, "127.0.0.1")
    assert (ok.allowed, ok.reason, ok.status_code, ok.mode) == (True, "ok", 200, "token")

    missing = evaluate_auth({}, TOKEN, "127.0.0.1")
    assert not missing.allowed
    assert (missing.reason, missing.status_code, missing.mode) == ("missing_token", 401, "denied")
    assert "token" in missing.error_detail()["message"]
    assert TOKEN not in str(missing.to_dict())

    invalid = evaluate_auth({"Authorization": "Bearer nope"}, TOKEN, "192.168.1.9")
    assert not invalid.allowed
    assert (invalid.reason, invalid.status_code) == ("invalid_token", 401)

    lan_ok = evaluate_auth({"X-API-Token": TOKEN}, TOKEN, "192.168.1.9")
    assert lan_ok.allowed and lan_ok.mode == "token"


def test_evaluate_auth_without_token_is_loopback_dev_only() -> None:
    local = evaluate_auth({}, "", "::1")
    assert local.allowed
    assert (local.reason, local.status_code, local.mode) == (
        "token_not_configured_loopback",
        200,
        "loopback_dev",
    )

    lan = evaluate_auth({}, "", "192.168.1.20")
    assert not lan.allowed
    assert (lan.reason, lan.status_code, lan.mode) == (
        "token_not_configured",
        403,
        "denied",
    )
    assert "non-loopback" in lan.error_detail()["message"]

    # Even a presented token does not help when the server has no token configured.
    lan_with_header = evaluate_auth({"Authorization": "Bearer anything"}, "", "192.168.1.20")
    assert not lan_with_header.allowed


def test_evaluate_ws_auth_query_token_and_precedence() -> None:
    ok_header = evaluate_ws_auth({"Authorization": f"Bearer {TOKEN}"}, None, TOKEN, "127.0.0.1")
    assert ok_header.allowed

    ok_query = evaluate_ws_auth({}, TOKEN, TOKEN, "192.168.1.5")
    assert ok_query.allowed

    wrong_query = evaluate_ws_auth({}, "wrong", TOKEN, "192.168.1.5")
    assert not wrong_query.allowed and wrong_query.reason == "invalid_token"

    missing = evaluate_ws_auth({}, None, TOKEN, "127.0.0.1")
    assert not missing.allowed and missing.reason == "missing_token"

    # A malformed Authorization header must not be rescued by a query token.
    malformed = evaluate_ws_auth(
        {"Authorization": "Basic abc"}, TOKEN, TOKEN, "127.0.0.1"
    )
    assert not malformed.allowed

    lan_dev = evaluate_ws_auth({}, None, "", "192.168.1.5")
    assert not lan_dev.allowed and lan_dev.reason == "token_not_configured"
    loop_dev = evaluate_ws_auth({}, None, "", "127.0.0.1")
    assert loop_dev.allowed


def test_public_auth_status_never_contains_token() -> None:
    payload = public_auth_status(TOKEN)
    assert payload == {"token_configured": True}
    assert TOKEN not in str(payload)
    assert public_auth_status("") == {"token_configured": False}


def test_rate_limiter_allows_limit_then_rejects_and_recovers() -> None:
    now = [100.0]
    limiter = SlidingWindowRateLimiter(2, window_s=10.0, clock=lambda: now[0])
    assert limiter.check("a") == (True, 0.0)
    now[0] = 101.0
    assert limiter.check("a") == (True, 0.0)
    allowed, retry = limiter.check("a")
    assert not allowed
    assert 8.0 < retry <= 9.0
    # Another key is independent.
    assert limiter.check("b") == (True, 0.0)
    # Oldest event at t=100 leaves at t=110.
    now[0] = 109.9
    assert not limiter.check("a")[0]
    now[0] = 110.1
    assert limiter.check("a") == (True, 0.0)
    stats = limiter.stats()
    assert stats["enabled"] is True
    assert stats["limit"] == 2
    assert stats["rejected_total"] == 2
    assert stats["active_keys"] == 2
    limiter.reset()
    assert limiter.stats()["active_keys"] == 0


def test_rate_limiter_disabled_and_key_eviction() -> None:
    disabled = SlidingWindowRateLimiter(0)
    assert disabled.enabled is False
    for _ in range(100):
        assert disabled.check("x") == (True, 0.0)
    assert disabled.stats()["rejected_total"] == 0

    limiter = SlidingWindowRateLimiter(1, window_s=60.0, max_keys=2)
    assert limiter.check("k1")[0]
    assert limiter.check("k2")[0]
    assert limiter.check("k3")[0]
    assert limiter.stats()["active_keys"] == 2
    # k1 was evicted, so it is allowed again.
    assert limiter.check("k1")[0]
    assert not limiter.check("k3")[0]


def test_query_token_redaction_in_log_records() -> None:
    assert (
        redact_query_token('WebSocket /ws/chat?token=secret-value [accepted]')
        == 'WebSocket /ws/chat?token=[REDACTED] [accepted]'
    )
    assert (
        redact_query_token("/ws/chat?foo=1&token=abc_DEF-123&x=2")
        == "/ws/chat?foo=1&token=[REDACTED]&x=2"
    )
    assert redact_query_token('"WebSocket /ws/chat?token=abc" 403') == (
        '"WebSocket /ws/chat?token=[REDACTED]" 403'
    )
    assert redact_query_token("no query token here") == "no query token here"

    logger = logging.getLogger("test.supervision.redaction")
    logger.filters.clear()
    logger.addFilter(QueryTokenRedactingFilter())
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        1,
        '%s - "WebSocket %s" %s',
        ("127.0.0.1:1234", "/ws/chat?token=super-secret-token", "[accepted]"),
        None,
    )
    assert logger.filter(record) is record
    message = record.getMessage()
    assert "super-secret-token" not in message
    assert "token=[REDACTED]" in message

    # Installing on server loggers is idempotent.
    install_log_redaction("test.supervision.redaction")
    install_log_redaction("test.supervision.redaction")
    filters = [
        item
        for item in logging.getLogger("test.supervision.redaction").filters
        if isinstance(item, QueryTokenRedactingFilter)
    ]
    assert len(filters) == 1
