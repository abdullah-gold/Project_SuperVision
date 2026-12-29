#!/usr/bin/env bash
# Start the Super Vision AI local backend with the project virtual environment.
set -euo pipefail

cd "$(dirname "$0")/.."
exec uv run uvicorn backend.main:app --host "${SUPERVISION_HOST:-127.0.0.1}" --port "${SUPERVISION_PORT:-8000}"
