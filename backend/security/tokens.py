"""Local API token rotation helpers (Phase 14).

Keeps the token out of stdout/logs/return values: callers only receive a non-secret
SHA-256 fingerprint and length. The ``.env`` rewrite is atomic and always leaves the
file mode at ``0600``.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
import tempfile
from pathlib import Path
from typing import Any

AUTH_ENV_KEY = "SUPERVISION_API_TOKEN"
TOKEN_BYTES = 48
MIN_TOKEN_LENGTH = 32
_TOKEN_LINE_RE = re.compile(r"^\s*(?:export\s+)?SUPERVISION_API_TOKEN\s*=.*$")


def generate_api_token(nbytes: int = TOKEN_BYTES) -> str:
    """Return a URL-safe random token (48 bytes -> 64 characters)."""
    if int(nbytes) < 24:
        raise ValueError("token byte length must be at least 24")
    return secrets.token_urlsafe(int(nbytes))


def token_fingerprint(token: str) -> str:
    """Short SHA-256 fingerprint safe to print for audit comparisons."""
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()[:12]


def update_env_token(env_path: Path | str, new_token: str | None = None) -> dict[str, Any]:
    """Replace/insert ``SUPERVISION_API_TOKEN`` in ``env_path`` without exposing the token.

    Returns sanitized metadata only (path, length, fingerprint, replacement count).
    """
    path = Path(env_path)
    token = generate_api_token() if new_token is None else str(new_token)
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(f"API token must be at least {MIN_TOKEN_LENGTH} characters.")
    if any(character.isspace() for character in token):
        raise ValueError("API token must not contain whitespace.")
    if path.exists():
        original = path.read_text(encoding="utf-8")
    else:
        original = ""
    lines = original.splitlines(keepends=True)
    replacements = 0
    updated: list[str] = []
    for line in lines:
        if _TOKEN_LINE_RE.match(line.rstrip("\r\n")):
            ending = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            updated.append(f"{AUTH_ENV_KEY}={token}{ending}")
            replacements += 1
        else:
            updated.append(line)
    if replacements == 0:
        if updated and not updated[-1].endswith(("\n", "\r\n")):
            updated[-1] += "\n"
        updated.append(f"{AUTH_ENV_KEY}={token}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(updated).encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        os.chmod(path, 0o600)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
    return {
        "path": str(path),
        "length": len(token),
        "fingerprint": token_fingerprint(token),
        "replacements": replacements,
        "mode": oct(stat.S_IMODE(path.stat().st_mode)),
    }


__all__ = [
    "AUTH_ENV_KEY",
    "MIN_TOKEN_LENGTH",
    "TOKEN_BYTES",
    "generate_api_token",
    "token_fingerprint",
    "update_env_token",
]
