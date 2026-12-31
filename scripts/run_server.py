#!/usr/bin/env python3
"""Start the local Super Vision AI backend, enabling TLS when configured.

Reads ``SUPERVISION_*`` settings from the environment/``.env``. When both
``SUPERVISION_SSL_CERTFILE`` and ``SUPERVISION_SSL_KEYFILE`` are set, uvicorn serves
HTTPS/WSS directly with the local CA-signed certificate; otherwise it serves HTTP for
loopback development. A partial/missing/unsafe TLS configuration exits non-zero instead
of silently falling back to cleartext.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn

from backend.core.config import get_settings
from backend.security import TLSConfigError, resolve_tls_files


def main() -> int:
    settings = get_settings()
    try:
        tls_files = resolve_tls_files(settings.ssl_certfile, settings.ssl_keyfile)
    except TLSConfigError as exc:
        print(f"TLS configuration error: {exc}", file=sys.stderr)
        return 2
    options: dict[str, object] = {
        "host": settings.host,
        "port": int(settings.port),
        "log_level": str(settings.log_level).lower(),
        "proxy_headers": False,
        "server_header": False,
    }
    if tls_files is not None:
        cert_path, key_path = tls_files
        options["ssl_certfile"] = str(cert_path)
        options["ssl_keyfile"] = str(key_path)
    scheme = "https" if tls_files is not None else "http"
    print(
        f"Super Vision AI server: {scheme}://{settings.host}:{settings.port} "
        f"(tls={'on' if tls_files is not None else 'off'})",
        flush=True,
    )
    uvicorn.run("backend.main:app", **options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
