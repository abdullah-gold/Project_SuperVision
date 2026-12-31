"""Local LAN TLS configuration validation (Phase 14).

The server speaks HTTPS/WSS directly with a locally generated CA + server certificate
(no cloud certificate authority, no reverse proxy required). These helpers fail closed:
a half-configured or missing certificate stops startup instead of silently downgrading
to cleartext HTTP, and a private key readable by other local users is rejected.
"""

from __future__ import annotations

import stat
from pathlib import Path


class TLSConfigError(RuntimeError):
    """Raised when TLS files are missing, incomplete, or unsafe."""


def resolve_tls_files(certfile: str, keyfile: str) -> tuple[Path, Path] | None:
    """Validate and return resolved ``(certfile, keyfile)`` paths, or ``None`` if disabled.

    An empty pair means HTTP is intentionally disabled for loopback development. Setting
    only one of the two values is treated as a configuration error.
    """
    cert_raw = str(certfile or "").strip()
    key_raw = str(keyfile or "").strip()
    if not cert_raw and not key_raw:
        return None
    if not cert_raw or not key_raw:
        raise TLSConfigError(
            "Both SUPERVISION_SSL_CERTFILE and SUPERVISION_SSL_KEYFILE must be set."
        )
    cert = Path(cert_raw).expanduser()
    key = Path(key_raw).expanduser()
    if not cert.is_file():
        raise TLSConfigError(f"TLS certificate file not found: {cert}")
    if not key.is_file():
        raise TLSConfigError(f"TLS private key file not found: {key}")
    try:
        cert_size = cert.stat().st_size
        key_mode = stat.S_IMODE(key.stat().st_mode)
    except OSError as exc:
        raise TLSConfigError("TLS files could not be inspected.") from exc
    if cert_size <= 0:
        raise TLSConfigError("TLS certificate file is empty.")
    if key_mode & 0o077:
        raise TLSConfigError(
            f"TLS private key permissions are too open ({oct(key_mode)}); run chmod 600 on it."
        )
    return cert.resolve(), key.resolve()


__all__ = ["TLSConfigError", "resolve_tls_files"]
