# scripts

Small operational helpers.

| Script | Purpose |
|---|---|
| `health_check.py` | Verifies Python env, config, storage symlinks/dirs, and CUDA tensor computation |
| `run_server.sh` | Starts the FastAPI server via `uv run python scripts/run_server.py` (default `127.0.0.1:8000`; override with `SUPERVISION_HOST` / `SUPERVISION_PORT`). Loads `.env`; `/health` is public, protected `/api/v1/*` and `/ws/chat` require `SUPERVISION_API_TOKEN` when set or loopback when empty |
| `run_server.py` (Phase 14) | Uvicorn runner: when `SUPERVISION_SSL_CERTFILE` + `SUPERVISION_SSL_KEYFILE` are set it serves HTTPS/WSS directly; invalid/half/missing/unsafe TLS config exits 2 instead of falling back to HTTP. Disables proxy headers and the server header. |
| `generate_tls_certs.sh` (Phase 14) | Creates/reuses a local CA + server cert under `$SUPERVISION_DATA_DIR/certs` (default `/mnt/supervision-ai/certs`) with SANs for `127.0.0.1`, `localhost`, hostname and LAN IP(s); keys mode 600; copies only the public CA PEM to `android-app/app/src/main/res/raw/supervision_local_ca.pem`. Options: `--lan-ip`, `--dns`, `--force-ca`, `--out-dir`, `--android-pem`, `--no-android`. |
| `rotate_token.py` (Phase 14) | Generates a 48-byte (64-char) token, atomically replaces/inserts `SUPERVISION_API_TOKEN` in `.env`, forces mode 600, prints only path/length/fingerprint/mode. Restart server + update phone Settings afterwards. |
| `security_scan.py` (Phase 14) | Local hygiene scan: `.env` mode/ignore, token length, configured secrets absent from tracked files, no private keys tracked, TLS chain/key-mode/expiry + Android raw CA match, Android cleartext-block/local-CA config, `uv pip check`, Ruff `S` rules on backend (excluding `S101`). Never prints secret values. |
| `install_user_service.sh` (Phase 16) | Installs/refreshes the systemd **user** service from `deployment/supervision-ai.service` (substitutes the absolute repo path), runs `daemon-reload`, enables and restarts `supervision-ai.service`, and waits until active. Service runs `.venv/bin/python scripts/run_server.py` with `SUPERVISION_HOST=0.0.0.0` and appends logs to `/mnt/supervision-ai/logs/local_server.log`; secrets stay only in `.env` mode 600. |

Dataset build/fetch/audit CLIs are in `ai-research/preprocessing/` — see its README.

## Local server notes (Phase 9)

- Generate a local API token for `.env` (never commit `.env`):
  `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
- Default bind is loopback `127.0.0.1:8000`. Phase 14 LAN setup: generate certs with
  `./scripts/generate_tls_certs.sh --lan-ip <PC-LAN-IP>`, set `SUPERVISION_PORT=8443`,
  `SUPERVISION_SSL_CERTFILE=/mnt/supervision-ai/certs/server.crt`,
  `SUPERVISION_SSL_KEYFILE=/mnt/supervision-ai/certs/server.key`, bind `0.0.0.0` only on a
  trusted LAN, and restrict port 8443 with a firewall (UFW commands documented, not
  applied automatically). The live server now serves HTTPS/WSS on `0.0.0.0:8443` and
  port 8000 is closed.
- Rotate the token with `uv run python scripts/rotate_token.py` (atomic `.env` rewrite,
  mode 600, never prints the token), restart the server, and update the token in the
  Android app Settings. Run `.venv/bin/python scripts/security_scan.py` for a local
  security hygiene check (all checks passed in Phase 14).
- Inference runs in a bounded worker queue (`SUPERVISION_QUEUE_WORKERS=1`,
  `SUPERVISION_QUEUE_MAX_PENDING=16`); Phase 9 kept jobs in memory only, while Phase 10
  persists job/chat history in local SQLite under `<data_dir>/storage/database/` and
  marks unfinished jobs `server_restarted` on the next startup.
- Query-string WebSocket tokens are redacted from uvicorn logs; prefer the
  `Authorization: Bearer` or `X-API-Token` header when possible.
- Deployed operations (Phase 16): the server runs as the enabled systemd user service
  `supervision-ai.service` (`deployment/supervision-ai.service`). Use
  `systemctl --user status|restart|stop supervision-ai.service`,
  `./scripts/install_user_service.sh` to refresh the unit, and
  `tail -f /mnt/supervision-ai/logs/local_server.log` for logs. The user has
  `Linger=no`, so the service starts when the user logs in. Full runbook:
  `documentation/phase_16_final_docs_deployment.md`.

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
