# Phase 16 — Final Documentation and Local Deployment (private/personal setup)

Date: 2026-12-31 · Status: **COMPLETE for the private, LAN-only personal deployment.**
The project is now deployed on this PC as a systemd **user** service
(`supervision-ai.service`) that serves the local HTTPS/WSS backend on the trusted LAN
(`0.0.0.0:8443`, local CA, token-protected API), with the verified Phase 14 debug APK
installed on the Samsung Galaxy S21+ and a reproducible copy saved on the data disk.
No public deployment, port-forwarding, UFW rules, or public showcase was done — the
project is intentionally kept private/personal for now.

> **Scope and honesty note:** no backend, Android, model, database, or `.env` settings
> were changed in this phase. Only deployment packaging (systemd user unit + installer),
> a local APK copy/checksum, and documentation were added. Final verification commands
> were run in this environment and their actual results are recorded below. Secrets
> (API token, CA/server private keys) are never printed here or committed.

## 1. What was deployed

| Item | Location / value |
|---|---|
| Systemd user unit template (tracked) | `deployment/supervision-ai.service` |
| Installer/refresh script (tracked) | `scripts/install_user_service.sh` (idempotent; copies unit with absolute repo path, reloads systemd user manager, enables + restarts the service, waits for active, prints no secrets) |
| Installed unit (machine-local) | `~/.config/systemd/user/supervision-ai.service` (enabled via `default.target.wants`) |
| Service runtime | `WorkingDirectory=/home/noxious/Documents/SuperVisionAI`; `SUPERVISION_HOST=0.0.0.0`; `ExecStart=.venv/bin/python scripts/run_server.py`; `Restart=on-failure`, `RestartSec=5`, `TimeoutStopSec=20` |
| Service logs | appended to `/mnt/supervision-ai/logs/local_server.log` (same file as before) |
| Live endpoint | `https://192.168.0.104:8443` (HTTPS/WSS, local CA `/mnt/supervision-ai/certs/ca.crt`, `development`, DB `0002_audit`) |
| Config / secrets | untracked `.env` mode `600`; token fingerprint `b10278961343`; no secret in unit, script, logs, or docs |
| Verified APK copy (untracked, outside repo) | `/mnt/supervision-ai/deploy/SuperVisionAI-0.1.0-debug.apk` + `.sha256`; sha256 `8df8baf27004515cf5c33e6501f4a73bdc9995094aecd7f6b2378d578cbe3d50` (matches the installed Phase 14 build) |
| Phone | Samsung Galaxy S21+ `SM-G996U1` (Android 14) with `com.supervision.ai 0.1.0`, Settings `https://192.168.0.104:8443` + rotated token |

### Service migration performed

1. Verified the legacy manually started server (`PID 27586`, `uv run …`) and stopped it
   gracefully (`SIGTERM`); confirmed both `8443` and `8000` were closed and no leftover
   `run_server.py` process remained.
2. Ran `./scripts/install_user_service.sh` → installed unit, `daemon-reload`, enabled and
   started `supervision-ai.service`.
3. Verified the new service (PID `34451` at verification time) is **active (running)**
   and **enabled**, listens on `0.0.0.0:8443` only (`8000` closed), and returns HTTPS
   health.
4. Relaunched the Android app; it auto-connected to the new service (`WebSocket /ws/chat
   [accepted]` from phone `192.168.0.101`, `/health` 200, `/api/v1/status` 200, chat
   history 200, UI chip **Connected**).

**Autostart scope:** the unit is enabled for the systemd **user** session. `Linger=no`
on this account, so it starts when the user logs in (not before login at boot). Enabling
lingering (`loginctl enable-linger noxious`) is optional and was **not** applied.

## 2. Final verification (actual results)

| Check | Result |
|---|---|
| `systemctl --user is-active supervision-ai.service` | `active` |
| `systemctl --user is-enabled supervision-ai.service` | `enabled` |
| Listener | `0.0.0.0:8443` (Python service); `8000` closed |
| `curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health` | `{"status":"ok","app":"Super Vision AI","version":"0.1.0","environment":"development"}` |
| Auth | `/api/v1/status` without token → `401`; with Bearer token → `200`; DB revision `0002_audit`, `schema_current=true` |
| Phone after service migration | UI `Connected`; server log shows WS accepted + health/status/history 200 from `192.168.0.101` |
| Token hygiene | token absent from `/mnt/supervision-ai/logs/local_server.log` and `journalctl --user -u supervision-ai.service` |
| Real visual-memory store | untouched: `count 2`, original IDs `14794b142284498ebed1d4ee78419f1e` and `4b748abbd9524ccdb657342028c3d6c4`, images 2 |
| `.venv/bin/python scripts/health_check.py` | **ALL CHECKS PASSED** (Python 3.12.16, config/data dirs, PyTorch 2.14.1+cu126, CUDA GTX 1050 Ti sm_61 tensor test; 97.6 GiB free) |
| `.venv/bin/ruff check backend tests scripts` | **All checks passed!** |
| `.venv/bin/python scripts/security_scan.py` | **ALL CHECKS PASSED** (`.env` 600/ignored, token length 64, no secrets in tracked files, no private keys tracked, TLS chain/key mode/expiry + Android raw CA match, Android cleartext block/local CA, `uv pip check`, Ruff `S` clean) |
| `.venv/bin/python -m pytest -q` | **291 passed**, 1 pre-existing `torch.jit.load` FutureWarning, 28.05 s |
| Phase 15 physical-device validation | **PASS with documented model limits** (see `phase_15_testing_validation.md`) |

## 3. Operator runbook (private local setup)

All commands are run from `/home/noxious/Documents/SuperVisionAI`; never paste the API
token into chat, logs, screenshots, or git.

### Service control

```bash
systemctl --user status supervision-ai.service        # state, PID, recent lines
systemctl --user restart supervision-ai.service       # apply .env / code changes
systemctl --user stop supervision-ai.service          # stop for maintenance
./scripts/install_user_service.sh                     # reinstall/refresh unit + restart
tail -f /mnt/supervision-ai/logs/local_server.log     # server log
```

### Health / security checks

```bash
curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health
.venv/bin/python scripts/security_scan.py
.venv/bin/python scripts/health_check.py
.venv/bin/ruff check backend tests scripts
.venv/bin/python -m pytest -q
```

For the authenticated status check, load the token locally without echoing it:

```bash
TOKEN=$(awk -F= '/^SUPERVISION_API_TOKEN=/{print substr($0,index($0,"=")+1); exit}' .env)
curl --cacert /mnt/supervision-ai/certs/ca.crt -H "Authorization: Bearer $TOKEN" \
  https://127.0.0.1:8443/api/v1/status
unset TOKEN
```

### Token rotation / phone update

```bash
.venv/bin/python scripts/rotate_token.py
systemctl --user restart supervision-ai.service
```

Then open the Android app **Settings**, paste the new token from `.env` locally, and tap
**Save & test** until "Connected to server" appears. The old token is invalid immediately
after rotation.

### TLS certificate renewal / LAN IP change

```bash
./scripts/generate_tls_certs.sh --lan-ip 192.168.0.104
systemctl --user restart supervision-ai.service
```

This reuses the local CA, refreshes the leaf certificate, and copies the public CA to
the Android raw resource. If the CA itself is regenerated (`--force-ca`), rebuild and
reinstall the APK because the bundled CA changes. If the PC LAN IP changes, update the
URL in the phone Settings too.

### Phone build/install

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export ANDROID_HOME="$HOME/Android/Sdk" ANDROID_SDK_ROOT="$HOME/Android/Sdk"
cd android-app
./gradlew assembleDebug testDebugUnitTest lintDebug --no-daemon
adb -s RFCNC0EC0JL install -r app/build/outputs/apk/debug/app-debug.apk
```

The installed build is `0.1.0`; a verified copy + checksum is kept at
`/mnt/supervision-ai/deploy/` for local reinstall.

### Backup / verify / restore (local only)

```bash
.venv/bin/python -m backend.database status
.venv/bin/python -m backend.database backup --label manual
.venv/bin/python -m backend.database backups
.venv/bin/python -m backend.database verify <backup-name>
# Restore only into an explicit target directory; never run against the live data root without a plan:
# .venv/bin/python -m backend.database restore <backup-name> --target /path/to/restore
```

Backups are plaintext local files under `/mnt/supervision-ai/backups` (tamper-evident
manifests, not encrypted or replicated). Visual-memory pruning remains disabled by
default and requires the exact `PRUNE VISUAL MEMORY` phrase gate via the CLI.

### Update workflow

```bash
git pull --ff-only
uv sync
.venv/bin/python scripts/security_scan.py
systemctl --user restart supervision-ai.service
# rebuild/reinstall the APK only if Android code or bundled CA changed
```

## 4. Final documentation map

- `README.md` — project overview, final status, setup/run commands, layout, hardware constraints.
- `CLAUDE.md` (→ `AGENTS.md`) — contributor/agent rules, phase status, architecture constraints.
- `documentation/README.md` — index of all phase reports (0–16).
- `documentation/phase_0…15_*.md` — per-phase design, evaluation, integration, performance,
  security, and physical-device validation reports.
- `android-app/README.md` — Android build/install/connect instructions, screens, tests, limits.
- `backend/README.md` — backend module map, REST/WS contract, persistence/security notes.
- `scripts/README.md` — operational helpers (health, TLS certs, token rotation, security scan,
  service installer) and database CLI notes.
- `tests/README.md` — test-suite layout, isolation rules, and commands.
- `deployment/supervision-ai.service` — systemd user unit template.
- Local (untracked) artifacts: `/mnt/supervision-ai/experiments/phase15_device/`
  (token-free device session evidence), `/mnt/supervision-ai/deploy/` (APK + checksum),
  `/mnt/supervision-ai/logs/local_server.log`, `/mnt/supervision-ai/certs/`.

## 5. Known limitations (carried forward, not regressions)

- **OCR:** EasyOCR is the best evaluated local Bengali engine but remains low-accuracy on
  curved/angled real-world Bengali packaging; clean synthetic labels read correctly.
- **ASR:** Bangla Zipformer is strong on FLEURS Bengali test (7.41% WER) but real
  code-mixed/English speech and phone-mic accuracy are limited; Phase 15 recognized one
  real utterance without a reference transcript.
- **LLM/brain:** local `qwen3.5:0.8b` general Bengali chat quality is weak (Phase 15
  reply was unrelated though correctly disclaimed); visual/memory answers are
  deterministic grounded templates, not free-form LLM inventions. Bengali visual-memory
  text search relies on a small lexicon; CLIP text encoder is English-only.
- **Vision models:** detector/obstacle training remains limited by available labelled
  training data; no production obstacle/key model is claimed.
- **Android:** debug APK only (not release-signed); no offline mode (PC server required);
  camera OCR uses explicit captures, not continuous automatic scene description; TalkBack
  was only basically checked.
- **Operations:** systemd user service starts at user login (`Linger=no`); no systemd
  linger/boot-before-login; UFW/firewall rules are documented but not applied; server binds
  `0.0.0.0:8443` on the trusted LAN only; no public exposure, port-forwarding, or public
  release. No encryption at rest/replication for local backups. `pip-audit`/`bandit` are
  not installed; Ruff security rules + `uv pip check` + `security_scan.py` are used.
- **Deferred deliberately:** public-facing docs, showcase, hosting, and public security
  hardening per the user's instruction to keep the project private/personal for now.

## 6. Phase completion checklist

- [x] Local systemd user service packaged, installed, enabled, active, verified over HTTPS.
- [x] Phone reconnects automatically to the deployed service; history/status healthy.
- [x] Verified APK copy + SHA-256 saved outside the repo for local reinstall.
- [x] Final verification commands executed with actual results recorded.
- [x] Ops runbook, backup/rotation/certificate/update commands documented.
- [x] Documentation index updated; no secrets or private artifacts committed.
- [x] Private/personal scope preserved (no public deployment or firewall changes).
