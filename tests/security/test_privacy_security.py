"""Phase 14 privacy/security unit tests: redaction, TLS config, token rotation."""

from __future__ import annotations

import logging
import stat
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.security import (
    QueryTokenRedactingFilter,
    TLSConfigError,
    install_log_redaction,
    redact_sensitive_text,
    resolve_tls_files,
    update_env_token,
)

SECRET = "super-secret-token-value-1234567890"


def test_redact_sensitive_text_covers_headers_query_and_known_secrets() -> None:
    text = (
        "Authorization: Bearer abcdef1234567890 "
        "X-API-Token: another-secret "
        "ws://pc/ws/chat?token=querysecret "
        f"leaked={SECRET}"
    )
    redacted = redact_sensitive_text(text, [SECRET])
    for secret in ("abcdef1234567890", "another-secret", "querysecret", SECRET):
        assert secret not in redacted
    assert "[REDACTED]" in redacted
    assert "token=[REDACTED]" in redacted
    # Short values are ignored so ordinary log text is not mangled.
    assert redact_sensitive_text("token=abc", ["abc"]) == "token=abc"


def test_redaction_filter_registers_known_secrets_idempotently() -> None:
    name = "test.supervision.phase14.redaction"
    logger = logging.getLogger(name)
    logger.filters.clear()
    install_log_redaction(name, secrets=[SECRET])
    install_log_redaction(name, secrets=[SECRET, "another-cloud-key-123"])
    filters = [item for item in logger.filters if isinstance(item, QueryTokenRedactingFilter)]
    assert len(filters) == 1
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        1,
        "Authorization: Bearer %s leaked %s",
        (SECRET, "another-cloud-key-123"),
        None,
    )
    assert logger.filter(record) is record
    message = record.getMessage()
    assert SECRET not in message
    assert "another-cloud-key-123" not in message
    assert message.count("[REDACTED]") >= 2


def test_tls_config_validation_fails_closed(tmp_path: Path) -> None:
    assert resolve_tls_files("", "") is None
    with pytest.raises(TLSConfigError):
        resolve_tls_files(str(tmp_path / "cert.pem"), "")
    with pytest.raises(TLSConfigError):
        resolve_tls_files(str(tmp_path / "missing.pem"), str(tmp_path / "missing.key"))

    cert = tmp_path / "server.crt"
    key = tmp_path / "server.key"
    cert.write_text("certificate-placeholder\n", encoding="utf-8")
    key.write_text("key-placeholder\n", encoding="utf-8")
    key.chmod(0o644)
    with pytest.raises(TLSConfigError, match="permissions"):
        resolve_tls_files(str(cert), str(key))
    key.chmod(0o600)
    resolved = resolve_tls_files(str(cert), str(key))
    assert resolved == (cert.resolve(), key.resolve())
    cert.write_text("", encoding="utf-8")
    with pytest.raises(TLSConfigError, match="empty"):
        resolve_tls_files(str(cert), str(key))


def test_settings_tls_enabled_property() -> None:
    assert Settings(ssl_certfile="", ssl_keyfile="").tls_enabled is False
    assert Settings(ssl_certfile="/tmp/a.crt", ssl_keyfile="").tls_enabled is False
    assert (
        Settings(ssl_certfile="/tmp/a.crt", ssl_keyfile="/tmp/a.key").tls_enabled is True
    )


def test_token_rotation_replaces_inserts_and_keeps_mode(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    old_token = "old-token-" + "x" * 40
    env_file.write_text(
        "# comment\nSUPERVISION_HOST=127.0.0.1\n"
        f"SUPERVISION_API_TOKEN={old_token}\nSUPERVISION_PORT=8443\n",
        encoding="utf-8",
    )
    env_file.chmod(0o644)
    new_token = "new-token-" + "y" * 50
    result = update_env_token(env_file, new_token)
    content = env_file.read_text(encoding="utf-8")
    assert f"SUPERVISION_API_TOKEN={new_token}" in content
    assert old_token not in content
    assert "# comment" in content
    assert "SUPERVISION_HOST=127.0.0.1" in content
    assert "SUPERVISION_PORT=8443" in content
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert result["length"] == len(new_token)
    assert result["replacements"] == 1
    assert new_token not in str(result)
    assert result["fingerprint"] and len(result["fingerprint"]) == 12

    second = update_env_token(env_file)
    assert second["fingerprint"] != result["fingerprint"]
    assert new_token not in env_file.read_text(encoding="utf-8")

    appended = tmp_path / "new.env"
    update_env_token(appended, new_token)
    assert appended.read_text(encoding="utf-8") == f"SUPERVISION_API_TOKEN={new_token}\n"

    before = env_file.read_bytes()
    with pytest.raises(ValueError):
        update_env_token(env_file, "too-short")
    with pytest.raises(ValueError):
        update_env_token(env_file, "has whitespace " + "z" * 40)
    assert env_file.read_bytes() == before
