# Phase 14 — Privacy and Security

Date: 2026-12-31 · Status: **complete for PC/LAN hardening + Android TLS-enforced client
build; physical-phone validation of the new HTTPS URL/token is pending because the phone
was not attached to USB during this phase. Local LAN TLS (HTTPS/WSS with a local CA),
security headers, actual/chunked body caps, WebSocket message rate limiting, throttled
security audit events, extended log redaction, atomic token rotation, a local security
scan, and Android cleartext blocking/local-only endpoint validation are in place. `ruff`
clean, **291 tests passed** (9 new), Android unit tests/lint/build succeeded, and
`scripts/security_scan.py` ALL CHECKS PASSED.**

> **Scope and honesty note:** no cloud service, certificate authority, or new package was
> added. Certificates are generated locally with the system `openssl`; private keys stay
> outside the repository under `/mnt/supervision-ai/certs` (mode 600) and only the public
> CA certificate is bundled into the Android app. The existing 2 user visual-memory
> observations were verified unchanged (same IDs, same 2 images); tests never open the
> real store. The live API token was rotated during this phase — the phone must be given
> the new token in Settings before it can authenticate again. No token value appears in
> this document, the repository, the server log, or the APK.

## 1. Changes made

### 1.1 Backend TLS and server startup

| File | Change |
|---|---|
| `backend/core/config.py` | New `ssl_certfile` / `ssl_keyfile` settings (`SUPERVISION_SSL_CERTFILE`, `SUPERVISION_SSL_KEYFILE`) and `tls_enabled` helper. Both empty = loopback HTTP development; both set = HTTPS/WSS. |
| `backend/security/tls.py` | `resolve_tls_files()` fails closed: a half-configured pair, missing/empty files, or a private key readable by group/others (`mode & 077`) raises `TLSConfigError` instead of downgrading to HTTP. |
| `scripts/run_server.py` | Python uvicorn runner: enables `ssl_certfile`/`ssl_keyfile` when configured, exits non-zero (code 2) on invalid TLS config, disables proxy-header trust and the `server: uvicorn` header. |
| `scripts/run_server.sh` | Now execs `uv run python scripts/run_server.py` (no change to `.env` loading). |
| `scripts/generate_tls_certs.sh` | Generates a 3072-bit RSA local CA (10 years) and an RSA-2048 server certificate (825 days) with SANs `IP:127.0.0.1`, `DNS:localhost`, hostname and the LAN IP(s); reuses the CA on re-runs so the installed Android CA stays valid; copies only the public CA PEM to `android-app/app/src/main/res/raw/supervision_local_ca.pem`; keys are created under `umask 077` and chmod 600. |

Live certificate written to `/mnt/supervision-ai/certs/`:

- CA: `/mnt/supervision-ai/certs/ca.crt` (644) + `ca.key` (600)
- Server: `/mnt/supervision-ai/certs/server.crt` (644) + `server.key` (600)
- Subject `CN=supervision-ai-local, O=Super Vision AI`, issuer `CN=Super Vision AI Local CA`
- SAN: `IP Address:127.0.0.1, DNS:localhost, DNS:rvx-ar, IP Address:192.168.0.104`
- Validity: `notBefore=Dec 31 12:26:08 2026 GMT`, `notAfter=Apr 4 12:26:08 2029 GMT`
- `openssl verify -CAfile ca.crt server.crt` → `OK`

`scripts/run_server.sh` also logs whether TLS is on or off, and `backend/main.py` logs
non-secret warnings at startup when binding on LAN without a token, with a weak (<32 char)
token, or without TLS.

### 1.2 Backend request/WebSocket hardening

| Area | Change (`backend/main.py`, `backend/api/ws.py`, `backend/security/auth.py`, `backend/security/audit.py`) |
|---|---|
| Security headers | Every response (including auth/rate-limit/413 errors) gets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`; `Strict-Transport-Security: max-age=31536000` is added when TLS is configured. `X-Request-ID` is preserved. |
| Body-size cap | Declared `Content-Length` still rejected early with 413. Added an ASGI `_BodySizeLimitMiddleware` inside the auth/rate-limit guard that buffers POST/PUT/PATCH bodies up to `max_upload_mb + 1 MiB`; chunked or undeclared oversized bodies now get the same `413 request_too_large` envelope **before** the endpoint parses them (previously a streaming JSON parse error returned 400). |
| Redaction | `redact_sensitive_text()` and the (compatibility-named) `QueryTokenRedactingFilter` now redact query-string `token=`, `Authorization: Bearer …`, `X-API-Token: …`, plus all configured secret values (API token/cloud keys, ≥8 chars). `install_log_redaction(secrets=...)` is idempotent and updates an existing filter. |
| Security audit | New throttled (10 events/min per event+host) `security.auth_failed` and `security.rate_limited` audit rows via `record_security_audit()`, for HTTP auth failures, HTTP rate limits, WebSocket handshake failures/limits, and WebSocket message limits. Detail contains only reason/surface/method/path/retry-after (never presented credentials); auditing is best-effort and never breaks requests. Inspect with `python -m backend.database audit --event-type security.auth_failed`. |
| WebSocket message limit | In addition to the existing per-host connect limit, every incoming WS message consumes the limiter (`ws-msg:{host}`). Excess messages receive `{"type":"error","code":"rate_limited"}` and the socket closes `1008`; an audit row is written. |
| Security lint cleanup | `backend/database/backup.py` uses a fixed SQL constant per allowlisted table (no table-name f-string); `backend/services/monitor.py` invokes `/usr/bin/nvidia-smi` directly (no PATH lookup). |

### 1.3 Token rotation

| File | Change |
|---|---|
| `backend/security/tokens.py` | `generate_api_token()` (48 bytes → 64 URL-safe chars), `token_fingerprint()` (12 hex SHA-256), `update_env_token()` — preserves comments/other lines, replaces or appends `SUPERVISION_API_TOKEN`, writes atomically via `mkstemp` + `fsync` + `os.replace`, forces mode `0600`, returns only sanitized metadata (path, length, fingerprint, replacements, mode). |
| `scripts/rotate_token.py` | CLI wrapper; prints only fingerprint/length/mode, never the token. |

Executed once against the live `.env`: token rotated from SHA-256 prefix `cc3075b9` to
**`b10278961343`** (length 64, `.env` mode 600). The live server was restarted with the
new config. **The Android app still holds the old token and needs the new token entered in
Settings** (view it locally on the PC with
`grep '^SUPERVISION_API_TOKEN=' /home/noxious/Documents/SuperVisionAI/.env`; do not paste
it into chats or logs).

### 1.4 Android TLS, cleartext block and local-only endpoint validation

| File | Change |
|---|---|
| `android-app/app/src/main/res/raw/supervision_local_ca.pem` | Public local CA certificate (1598 bytes) bundled in the APK; matches `/mnt/supervision-ai/certs/ca.crt` SHA-256. |
| `android-app/app/src/main/res/xml/network_security_config.xml` | `cleartextTrafficPermitted="false"` app-wide; trust anchors = system CAs + `@raw/supervision_local_ca`. |
| `android-app/app/src/main/AndroidManifest.xml` | `android:usesCleartextTraffic="false"`. |
| `android-app/app/src/main/java/com/supervision/ai/data/SettingsStore.kt` | Default URL `http://10.0.2.2:8000` → `https://10.0.2.2:8443`. |
| `android-app/app/src/main/java/com/supervision/ai/data/Models.kt` | `normalizeBaseUrl()` now defaults a scheme-less entry to `https://`; new `isSecureBaseUrl()` (HTTPS only) and `isLocalBaseUrl()` (loopback/private IPv4 ranges 127/8, 10/8, 172.16/12, 192.168/16, 169.254/16, 100.64/10; IPv6 `::1`/fc/fd/fe80; `.local`/`.lan`/`.home`/`.internal`/`.localhost` or single-label LAN hostnames; rejects public domains and public IPs). Explicit `http://` is still parsed for unit-test compatibility but rejected by the UI and blocked by the Android network config at runtime. |
| `android-app/app/src/main/java/com/supervision/ai/ui/AppViewModel.kt` | Save & test rejects non-HTTPS URLs and non-local/LAN URLs before saving or connecting. |
| `android-app/app/src/main/res/values/strings.xml`, `values-en/strings.xml` | URL hint changed to `https://<PC-IP>:8443`; privacy note states HTTPS/WSS with local CA and cleartext blocked. |
| `android-app/app/src/test/java/com/supervision/ai/data/ModelsTest.kt` | Updated default-normalization/WS mapping tests to HTTPS/8443; added `isSecureBaseUrl` and `isLocalBaseUrl` coverage (LAN accepted, public domains/IPs rejected). |

### 1.5 Local security scan

`scripts/security_scan.py` runs local-only checks and prints no secret values:

1. `.env` exists, mode 600, git-ignored/untracked
2. API token configured and ≥32 characters
3. no configured secret value appears in any tracked file
4. no `PRIVATE KEY` block in any tracked file
5. TLS cert/key/CA exist, key mode 600, chain verifies, certificate unexpired, Android raw CA matches the server CA
6. Android network config forbids cleartext and trusts `@raw/supervision_local_ca`, manifest has `usesCleartextTraffic="false"`
7. `uv pip check --python .venv/bin/python` — dependency consistency
8. `.venv/bin/ruff check --select S --ignore S101 backend` — security lint rules clean

`bandit` and `pip-audit` were **not installed** (no new package installs were requested or
needed); Ruff's bandit-derived `S` rules plus `uv pip check` are used instead. `S101`
(`assert`) is ignored for backend because existing invariant guards use `assert`; tests
intentionally use `assert`.

## 2. Verification performed (actual results)

### 2.1 Automated tests

- `.venv/bin/ruff check backend tests` → **All checks passed!**
- `.venv/bin/python -m pytest -q` → **291 passed, 1 warning in 27.65 s** (282 previous +
  9 new: 5 unit tests in `tests/security/test_privacy_security.py` for redaction/TLS
  validation/token rotation and 4 integration tests in
  `tests/integration/test_security_hardening.py`: security headers/HSTS, auth+rate-limit
  audit without token, chunked body cap 413, WebSocket message rate limit + audit).
- `.venv/bin/python scripts/security_scan.py` → **ALL CHECKS PASSED** (11/11 listed checks).

### 2.2 Live HTTPS server (restarted after changes)

- Old HTTP process on port 8000 was stopped; `ss -ltnp` shows only
  `0.0.0.0:8443` (python uvicorn) — port 8000 is closed.
- `curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health` → `200`
  `{"status":"ok","app":"Super Vision AI","version":"0.1.0","environment":"development"}`
- Same health check to `https://192.168.0.104:8443/health` → `200`.
- Authenticated `GET https://127.0.0.1:8443/api/v1/status` with the rotated token via
  `Authorization: Bearer` → `200`, `{"status":"ok","auth":{"token_configured":true},"database_ok":true}`
  (only those fields printed during verification).
- Isolated client check against the live LAN URL with `httpx`/`websockets`:
  - health 200, no-auth `GET /api/v1/status` → 401, valid Bearer → 200
  - wrong Bearer token → 401 `invalid_token`, error body did not echo the token
  - `wss://192.168.0.104:8443/ws/chat` with Bearer header → `hello`, `ping` → `pong`
  - `wss://…/ws/chat` without auth → TLS/WS handshake rejected
- Server log scan with `grep -F "$TOKEN"` → `token_absent_from_log=true`.
- `python -m backend.database audit --limit 6` showed the expected
  `security.auth_failed` rows (`reason=missing_token`/`invalid_token`,
  `surface=http`/`ws`, subject the client IP) with no token in detail.

### 2.3 Android build/test/lint

- `./gradlew assembleDebug testDebugUnitTest lintDebug --no-daemon` → **BUILD SUCCESSFUL**
  with JDK 17 + Android SDK 35.
- `ModelsTest` 8/8, `ApiClientTest` 13/13, `ChatSocketTest` 3/3, `WavFormatTest` 3/3,
  `FormatsTest` 3/3 passed; `LiveBackendContractTest` skipped (opt-in) — **31 tests total,
  30 passed, 1 skipped**. Lint: no errors, 10 `GradleDependency` warnings only (version
  updates available; not changed).
- APK built at `android-app/app/build/outputs/apk/debug/app-debug.apk` (~20.1 MB); APK
  contents include `res/raw/supervision_local_ca.pem` and
  `res/xml/network_security_config.xml`.
- **Not installed on the phone yet:** `adb install -r` failed because ADB reported no
  attached devices (`device 'RFCNC0EC0JL' not found`) after the phone USB connection
  dropped. The new APK must be installed in Phase 15 before device validation.

### 2.4 User data and secrets

- Real visual-memory store `/mnt/supervision-ai/storage/visual_memory/visual_memory.sqlite3`
  read-only check after all work: `observations rows 2`, IDs
  `14794b142284498ebed1d4ee78419f1e`, `4b748abbd9524ccdb657342028c3d6c4`, 2 images; store
  mtime files untouched by tests/evaluation (tests use `tmp_path`).
- `.env` remains untracked, mode 600; cert private keys `ca.key`/`server.key` mode 600
  outside the repository; `.gitignore` ignores `/certs/`, `*.key`, `*.csr`, `*.srl`.
- Security scan confirmed no configured secret or private key in tracked files.

## 3. Operating the local HTTPS server

```bash
cd /home/noxious/Documents/SuperVisionAI

# 1) One-time / LAN-IP-changed certificate setup (reuses existing CA if present)
./scripts/generate_tls_certs.sh --lan-ip 192.168.0.104
#    -> writes /mnt/supervision-ai/certs/*, refreshes res/raw/supervision_local_ca.pem
#    -> if the CA itself was regenerated (--force-ca), rebuild/reinstall the Android APK

# 2) .env (mode 600) for HTTPS on the LAN
#    SUPERVISION_HOST=0.0.0.0        # only on a trusted local network + firewall
#    SUPERVISION_PORT=8443
#    SUPERVISION_SSL_CERTFILE=/mnt/supervision-ai/certs/server.crt
#    SUPERVISION_SSL_KEYFILE=/mnt/supervision-ai/certs/server.key

# 3) Start / restart
setsid nohup env SUPERVISION_HOST=0.0.0.0 ./scripts/run_server.sh \
  </dev/null >> /mnt/supervision-ai/logs/local_server.log 2>&1 &

# 4) Verify
curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health
curl --cacert /mnt/supervision-ai/certs/ca.crt https://192.168.0.104:8443/health
curl --cacert /mnt/supervision-ai/certs/ca.crt \
  -H "Authorization: Bearer $SUPERVISION_API_TOKEN" \
  https://127.0.0.1:8443/api/v1/status

# 5) Rotate the token (atomic .env rewrite, mode 600; restart + update phone Settings)
.venv/bin/python scripts/rotate_token.py
.venv/bin/python scripts/security_scan.py
```

Android Settings for the physical phone: `https://192.168.0.104:8443` plus the current
`SUPERVISION_API_TOKEN` from `.env`. Emulator default: `https://10.0.2.2:8443`. Plain
`http://` URLs are rejected by the UI and blocked by the OS network security config.

## 4. Considered and rejected / not done

- **Reverse proxy (Caddy/nginx) or mkcert install**: not needed for a single local server;
  `openssl` + direct uvicorn TLS avoids new packages/services. A local CA bundled in the
  APK is the trust anchor.
- **Public CA / Let's Encrypt**: impossible/undesirable for a private LAN IP and would
  require internet exposure.
- **Installing `bandit`/`pip-audit`**: would add packages without user approval; local
  Ruff `S` rules and `uv pip check` were used instead. A full CVE audit (`pip-audit`) is
  recommended as a later optional check once approved.
- **Applying UFW firewall rules automatically**: `ufw` is currently `inactive`; changing
  host firewall state could disrupt the user's network/SSH and requires approval. See
  recommended rules below.
- **System-wide install of the local CA on the phone**: not needed; the app trusts the
  bundled public CA via `network_security_config.xml` only.
- **Re-encrypting/rotating visual-memory images or SQLite at rest**: out of scope for
  this phase; they remain local plaintext files under the protected data directory.
- **Changing TTS/media routing**: user's Bluetooth earbuds (`soundcore R50i`) receive
  Android media audio by system routing; no app change required (audible check still
  pending Phase 15).

## 5. Firewall recommendation (not applied)

`ufw` was left **inactive** deliberately. If the user wants host-firewall enforcement,
review these commands before running them (keep an SSH allow rule first if remote login is
used; `enp34s0` is the current LAN interface):

```bash
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow in on enp34s0 from 192.168.0.0/24 to any port 8443 proto tcp
# add: sudo ufw allow from 192.168.0.0/24 to any port 22 proto tcp   # only if SSH is needed
sudo ufw enable
sudo ufw status verbose
```

Never port-forward 8443 to the internet.

## 6. Limits and open items

- **Phone not yet updated:** old APK still has cleartext-enabled config and the old token;
  new APK is built but not installed (phone disconnected from USB). Phase 15 must install
  it, enter `https://192.168.0.104:8443` + the new token, and confirm `/health` +
  authenticated `/api/v1/status`, WSS chat, camera OCR, mic/ASR, TTS playback through
  earbuds with explicit ear confirmation, visual memory save/search/delete (without
  touching the 2 existing observations), and TalkBack.
- **TLS certificate lifecycle:** server leaf expires 2029-04-04; re-run
  `scripts/generate_tls_certs.sh --lan-ip 192.168.0.104` to re-issue a leaf while keeping
  the CA/APK trust. If the local CA key is lost/compromised, use `--force-ca`, rebuild and
  reinstall the Android APK. No CRL/OCSP or certificate pinning beyond the bundled CA.
- **Local-only endpoint check is client-side + OS-enforced:** Android restricts URLs to
  HTTPS + local/LAN hosts and the network security config trusts system + local CA; the
  server still binds `0.0.0.0:8443` with no host-level firewall (UFW inactive) and relies on
  token auth/rate limits/TLS.
- **Security scan scope:** checks tracked files and configured secrets, not every file in
  the working tree or git history; `bandit`/`pip-audit` not run (not installed).
- **At-rest data:** SQLite, backups, `.env`, visual-memory PNGs remain plaintext on the
  local disk (protected by directory permissions and `.env` 600); full-disk encryption or
  per-user encryption is a separate deployment decision.
- **Body cap middleware buffers request bodies up to the configured cap in memory**
  (default limit is upload MB + 1 MiB); uploads themselves were already in-memory for
  image/audio processing. Very large concurrent uploads remain bounded by auth/rate limit
  and the configured cap.
- **Python dependencies:** no new packages installed; torch remains pinned at
  `2.14.1+cu126` and NVIDIA driver 580 was not touched.
- Phase 15 (final validation) and Phase 16 (final docs/deployment) remain.

## 7. Files touched in Phase 14

Backend: `backend/core/config.py`, `backend/main.py`, `backend/api/ws.py`,
`backend/security/__init__.py`, `backend/security/auth.py`,
`backend/security/audit.py` (new), `backend/security/tls.py` (new),
`backend/security/tokens.py` (new), `backend/database/backup.py`,
`backend/services/monitor.py`.

Scripts/config: `scripts/run_server.py` (new), `scripts/run_server.sh`,
`scripts/generate_tls_certs.sh` (new), `scripts/rotate_token.py` (new),
`scripts/security_scan.py` (new), `.env.example`, `.gitignore`.

Android: `android-app/app/src/main/AndroidManifest.xml`,
`android-app/app/src/main/res/xml/network_security_config.xml`,
`android-app/app/src/main/res/raw/supervision_local_ca.pem` (new, public CA only),
`android-app/app/src/main/java/com/supervision/ai/data/Models.kt`,
`SettingsStore.kt`, `android-app/app/src/main/java/com/supervision/ai/ui/AppViewModel.kt`,
`res/values/strings.xml`, `res/values-en/strings.xml`,
`app/src/test/java/com/supervision/ai/data/ModelsTest.kt`.

Tests: `tests/security/test_privacy_security.py` (new),
`tests/integration/test_security_hardening.py` (new), `tests/integration/helpers.py`.

Docs: this report plus README/CLAUDE/documentation/backend/android-app/scripts/tests
README updates.
