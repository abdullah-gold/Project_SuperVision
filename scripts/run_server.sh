#!/usr/bin/env bash
# Start the Super Vision AI local backend with the project virtual environment.
# TLS is enabled automatically when both SUPERVISION_SSL_CERTFILE and
# SUPERVISION_SSL_KEYFILE are configured (see scripts/generate_tls_certs.sh).
set -euo pipefail

cd "$(dirname "$0")/.."
exec uv run python scripts/run_server.py
