# scripts

Small operational helpers.

| Script | Purpose |
|---|---|
| `health_check.py` | Verifies Python env, config, storage symlinks/dirs, and CUDA tensor computation |
| `run_server.sh` | Starts the FastAPI server via `uv run uvicorn` (default `127.0.0.1:8000`; override with `SUPERVISION_HOST` / `SUPERVISION_PORT`). Loads `.env`; `/health` is public, protected `/api/v1/*` and `/ws/chat` require `SUPERVISION_API_TOKEN` when set or loopback when empty |

Dataset build/fetch/audit CLIs are in `ai-research/preprocessing/` — see its README.

## Local server notes (Phase 9)

- Generate a local API token for `.env` (never commit `.env`):
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
- Default bind is loopback `127.0.0.1:8000`; do not bind `0.0.0.0` on an untrusted
  network without a token/firewall (full LAN/TLS hardening is Phase 14).
- Inference runs in a bounded worker queue (`SUPERVISION_QUEUE_WORKERS=1`,
  `SUPERVISION_QUEUE_MAX_PENDING=16`); Phase 9 kept jobs in memory only, while Phase 10
  persists job/chat history in local SQLite under `<data_dir>/storage/database/` and
  marks unfinished jobs `server_restarted` on the next startup.
- Query-string WebSocket tokens are redacted from uvicorn logs; prefer the
  `Authorization: Bearer` or `X-API-Token` header when possible.

## Android client build/evaluation (Phase 11)

The client lives in `android-app/` (see `android-app/README.md`). Build/test/lint with
JDK 17 and `ANDROID_HOME=$HOME/Android/Sdk`:

```bash
cd android-app && ./gradlew assembleDebug testDebugUnitTest lintDebug --no-daemon
```

The reproducible host verification (Gradle build/tests/lint + opt-in live contract test
against an isolated loopback backend with generated token/data, artifacts preserved under
`/mnt/supervision-ai/experiments/phase11/`) is
`uv run python ai-research/evaluation/run_phase11_android_client_check.py --out-dir
/mnt/supervision-ai/experiments/phase11`. No emulator/device is started.

## Local database/storage operations (Phase 10)

The operator CLI lives in `backend/database/` and is run with `uv run python -m
backend.database` from the repository root (JSON output; `--data-dir DIR` isolates a
run). It creates the local SQLite layout/migrations, manages `<data_dir>/backups`
(`supervision.backup.v1` with SHA-256 manifests), restores only into an explicit
`--target`, and previews/applies retention (dry-run by default; visual-memory pruning
additionally needs retention days > 0, `--include-visual-memory` and exact
`--confirm-visual-memory "PRUNE VISUAL MEMORY"`). It never creates or modifies the user
visual-memory store unless that explicit phrase-gated prune is requested, never calls
cloud services, and prints sanitized output. See `backend/README.md` and
`documentation/phase_10_database_storage.md` for commands and limits.
