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
- Inference runs in a bounded in-memory worker queue (`SUPERVISION_QUEUE_WORKERS=1`,
  `SUPERVISION_QUEUE_MAX_PENDING=16`); jobs are lost on restart in Phase 9.
- Query-string WebSocket tokens are redacted from uvicorn logs; prefer the
  `Authorization: Bearer` or `X-API-Token` header when possible.
