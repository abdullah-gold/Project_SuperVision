# Super Vision AI

A **Bengali-first personal visual intelligence assistant**. The smartphone is only the
camera, microphone, speaker, and UI client; the Ubuntu PC is the local AI server.

> **Safety note:** This is an assistive information system, not a guaranteed autonomous
> navigation or emergency safety system. It must never replace a white cane, guide dog,
> or established mobility aid. The system must communicate uncertainty instead of
> inventing information.

## Current status

- **Phase 0 — Environment audit:** complete (see `documentation/phase_0_environment_audit.md`)
- **Phase 1 — Project foundation:** complete and verified
  (see `documentation/phase_1_foundation.md`)
- **Phase 2 — Dataset engineering:** complete for approved Tier 1 data — COCO val2017
  (4,952 images), Open Images V7 val obstacle subset (278 images: Door/Stairs/Ladder/
  Door handle), FLEURS Bengali test (920 utterances), BanglaWild (2,535 images, eval
  only, CC-BY-NC), synthetic Bengali printed OCR (252 images), and Phase 4 synthetic
  English/mixed OCR pipeline checks; all manifests audited with 0 errors (see
  `documentation/phase_2_dataset_engineering.md`, `configs/datasets.yaml`)
- **Phase 3 — Computer Vision:** evaluation/tracking/alert-dedup/fine-tune pipeline
  complete on available data — full COCO val2017 comparison of YOLO11n, YOLO11s,
  RF-DETR Nano and torchvision Faster R-CNN MobileNetV3; zero-shot obstacle evals
  (OWL-ViT, YOLO-World); synthetic robustness; ByteTrack + IoU/centroid tracking with
  `AlertGate`; YOLO11n COCO128 fine-tune smoke run. Obstacle/key production training
  remains blocked on labelled training splits (see
  `documentation/phase_3_computer_vision.md`)
- **Phase 4 — OCR:** local-first baseline evaluated on all 2,535 BanglaWild test
  images and synthetic Bengali/English/mixed checks — EasyOCR (`bn+en`, GPU) micro CER
  37.94% / exact 6.31% at 359 ms median (best real-scene Bengali); Shobdo Read v2.2
  CPU INT8 fastest at 60 ms median but micro CER 85.61%; Tesseract 5.5 unsuitable on
  full scenes (180.48% CER) though strong on clean synthetic lines. Guarded cloud OCR
  adapters added but disabled and never called (no keys). Real English benchmark and
  real phone captures still pending (see `documentation/phase_4_ocr.md`)
- **Phase 5 — Speech recognition:** local ASR baselines evaluated on all 920 FLEURS
  Bengali test utterances (3.43 h) and all 647 FLEURS English test utterances (1.77 h,
  downloaded with user approval), plus a tiny LibriSpeech dummy smoke set (73 utts),
  synthetic English/mixed TTS checks, and a 7-condition robustness proxy on the same
  100 FLEURS Bengali utterances. Bangla Zipformer INT8 (CPU) is best on Bengali — 7.41%
  micro WER / 1.95% micro CER / 44.89% exact, 250.8 ms median, ~0.02 RTF, no GPU, and
  most robust to noise/telephony/low volume (7.69% → 29.62% WER at 0 dB noise).
  Shobdo-ASR-v3-Mobile (GPU INT8) 37.27% WER / 23.54% CER; Shobdo Ear (CPU, no LM)
  70.72% WER / 46.50% CER; generic Whisper-small fails on forced Bengali (120.11% WER)
  but is the only usable English engine — **6.83% micro WER / 2.69% micro CER / 37.71%
  exact** on FLEURS en_us at 547 ms median, 0.060 RTF, 346 MB GPU (7.83% WER on
  LibriSpeech dummy, 7.30% on Piper TTS). Guarded cloud ASR adapters are added but
  disabled and never called. Real code-mixed speech, English robustness and real
  phone-microphone audio remain pending (see `documentation/phase_5_speech_recognition.md`)
- **Phase 6 — Text-to-speech:** five local CPU engines evaluated on 162 synthetic
  Bengali/English/mixed seed phrases (810 engine×phrase pairs), with streaming and
  barge-in probes and an ASR round-trip intelligibility proxy (not naturalness/MOS).
  `shobdo_voice` (ONNX INT8, 24 kHz) is fastest and smallest — 17.8–24.5 ms median,
  0.012–0.013 RTF, 123–128 MB peak RSS — and best on Bengali round-trip (11.28% micro
  WER / 5.82% CER / 82.54% exact); `piper_en` is best for English-only replies
  (5.84% WER / 3.55% CER / 91.53% exact); `piper_bn` is a strong Bengali alternative
  (17.29% WER / 7.66% CER). `shobdo_voice`/`piper_bn`/`piper_en` synthesized all
  162/162 prompts; MMS-TTS (CC-BY-NC-4.0) is slow (~1.1 GB RSS), single-script and
  fails 112/810 pairs. Streaming pre-cancel/after-chunk cancel is ~0.01 ms and
  in-flight barge-in discards the in-progress chunk (bounded by one chunk synthesis).
  Guarded cloud TTS adapters are added but disabled and never called. No naturalness/
  MOS listening test or real phone playback test yet (see
  `documentation/phase_6_text_to_speech.md`)
- **Phase 7 — Visual memory:** local user-controlled observation store
  (`backend/visual_memory/`: SQLite + image files + normalized 512-d CLIP ViT-B/32
  embeddings on CPU) with explicit save (timestamp + confidence), text/image search
  with metadata filters, delete/prune/delete-all, persistence and structural
  uncertainty notes/flags. Evaluated on an existing-local COCO val2017 retrieval proxy
  (300 saved observations, 100 held-out image queries, 79 English class-name text
  queries, 10 Bengali probes, 5 out-of-scope probes; evaluation store separate from the
  real user store): image hit@1 89.0% / hit@5 97.0% / mAP@10 0.868; English text hit@1
  69.6% / hit@5 87.3% / mAP 0.508; self-retrieval 20/20 at cosine 1.0; save median
  73.4 ms, image embed 66.0 ms, text search 59.6 ms (CPU), 0 MB GPU. **Native Bengali
  text queries are not supported yet** (mAP 0.096 vs paired English 0.496 —
  CLIP's text encoder is English-only); default threshold 0.20 flags none of 5
  out-of-scope probes (0.25 flags 3/5). Delete/file removal/persistence verified. No
  REST/WebSocket endpoint or phone integration yet (see
  `documentation/phase_7_visual_memory.md`)
- **Phase 8 — Personal AI brain:** local Python library (`backend/brain/`,
  `backend/llm/`, `backend/context_manager/`, `backend/decision_engine/`,
  `backend/tool_router/`) wired to a loopback-only Ollama server with local
  `qwen3.5:0.8b` (Q8_0 GGUF, 1.3 GB) and a 56-image evaluation-only CLIP store.
  Deterministic pre-router: 30/30 routing/tool/language probes, 26/26 no-LLM
  isolation, 17/17 unsafe/mutation refusals with no LLM/tools/audit/store change;
  visual-context honesty 8/8 (no LLM; no/stale context never answered as if seen).
  English memory search 14/14 grounded (native LLM tool call 10/14 + deterministic
  fallback 4/14; top-1 proxy 78.6%, top-3 92.9%; mean 832 ms); Bengali lexicon-covered
  search 9/9 accepted with no LLM (~38 ms) while out-of-lexicon LLM translation was
  only 1/4 correct; OOS uncertain flag only 2/5 at threshold 0.20; general chat 8/8
  by local LLM with correct script but weak Bengali content; Bengali multi-turn recall
  1/2 strict. Memory/visual replies are deterministic grounded templates. No
  REST/WebSocket API or phone integration yet (see
  `documentation/phase_8_personal_ai_brain.md`)
- **Phase 9 — Backend server:** FastAPI app factory with lazy service registry and a
  bounded in-memory worker queue (1 worker default). REST `/api/v1` routes for status/
  monitor, brain info, chat, visual-memory CRUD/search, OCR/ASR/TTS job submission and
  job list/get/cancel; WebSocket `/ws/chat` with hello/ping/pong/status/heartbeat/chat
  replies and structured errors. Static API token auth (`Authorization: Bearer` or
  `X-API-Token`; WS also `?token=`), loopback-only no-token dev mode, public `/health`,
  upload/body limits, per-IP rate limiting, query-token log redaction, explicit memory-
  mutation confirmations, and monitoring without importing torch. Live evaluation with
  real local EasyOCR/Bangla Zipformer/Shobdo Voice/CLIP/Ollama: **93/93 API cases
  passed** (independent analyzer 0 errors/warnings), 257 tests passed overall, baseline
  lazy loading verified, real OCR CER 0.0 on both samples, ASR WER 4.88%/1.29% CER
  (34.56 s clip), valid 5.739 s TTS WAV, memory save/search/delete/wipe verified;
  local 0.8B Bengali general-chat answer was factually wrong (reported honestly), and
  jobs are in-memory only with no Android/LAN/TLS integration yet (see
  `documentation/phase_9_backend_server.md`)
- **Phase 10 — Database and storage:** local SQLite app database at
  `<data_dir>/storage/database/supervision.db` migrated by embedded Alembic revisions
  `0001_initial` → `0002_audit` (chat sessions/messages, persisted jobs, settings,
  audit log); queue/chat persistence hooks (failures never break replies/jobs);
  restart recovery marks unfinished jobs `server_restarted`; storage layout with safe
  paths/atomic writes/symlink-skipping accounting and optional quota (`507
  storage_quota_exceeded` before model/job load); local `supervision.backup.v1` backups
  with SHA-256 manifests, verify, tamper detection, explicit-target restore and rotation;
  explicit retention (jobs 7 d / chat 30 d defaults, visual memory disabled) with a
  `PRUNE VISUAL MEMORY` phrase gate; `python -m backend.database` CLI
  (`init`/`status`/`backup`/`backups`/`verify`/`restore`/`prune`/`audit`) and standalone
  Alembic support. Live evaluation: **92/92 cases passed**, 274 tests passed,
  independent on-disk verification 0 errors/warnings; real user visual-memory store
  unchanged/absent; no Android/LAN/TLS/encryption-at-rest yet (see
  `documentation/phase_10_database_storage.md`)
- **Phase 11 — Android client:** Bengali-first Compose app under `android-app/` (Kotlin
  `2.1.10`, AGP `8.9.3`, Gradle `8.11.1`, compile/target SDK 35, minSdk 26, CameraX
  `1.4.1`, OkHttp `4.12.0`; app id `com.supervision.ai`, version `0.1.0`). CameraX
  JPEG capture → multipart `/api/v1/ocr` + `/api/v1/jobs/{id}` polling; **Save to
  memory** confirmation dialog → `/api/v1/memory/observations` with `confirm=true`;
  authenticated `/ws/chat` (bearer header, bounded reconnect) with REST `/api/v1/chat`
  fallback and persisted session history; 16 kHz mono PCM16 WAV mic recording (max
  30 s) → `/api/v1/asr`; TTS `/api/v1/tts` base64 WAV playback via `MediaPlayer`;
  metadata-only memory list/search/delete; Settings stores URL/token privately
  (`allowBackup=false`, data-extraction exclusions) and tests `/health` +
  `/api/v1/status`; token never logged/placed in URLs/saved state; cleartext HTTP for
  trusted local LAN dev only (TLS in Phase 14). Verification: **29 JVM unit/MockWebServer
  tests passed (+1 opt-in live test skipped)**, **1/1 live local-backend contract test
  passed** (health/status/auth rejection/REST chat+history/WS chat), Android lint 0
  errors/11 warnings (pinned dependency updates + documented cleartext), debug APK
  built (`19,390,191` bytes) with only network/camera/mic permissions, real user
  visual-memory store untouched. **No emulator or physical-phone runtime UI/camera/mic/
  speaker test was performed** (system image not installed); OCR/ASR/TTS/memory model
  calls were MockWebServer-tested only; backend remains on SQLite (see
  `documentation/phase_11_android_client.md`, `android-app/README.md`)
- **Phase 12 — System integration:** PC-side preflight harness
  `ai-research/evaluation/run_phase12_system_integration_check.py` runs an isolated real
  `uvicorn` + isolated data dir + generated token and exercises app-exact contracts with real
  local models — **23/23 checks PASS** (health/auth/WS rejection, lazy services, OCR `bn+en`
  `"SUPER VISION 123"`, Bengali + English TTS WAV, 16 kHz app-style WAV ASR round-trip,
  REST+WS chat + persistence + unknown-session 404, memory save/list/search/delete, token
  and real-user-store hygiene) — artifacts in
  `/mnt/supervision-ai/experiments/phase12_preflight_v2/`. Real device session on the
  Samsung Galaxy S21+ (Android 14) against the live LAN server: camera OCR jobs, explicit
  memory save/search/confirm-delete (user's 2 original observations preserved), typed
  English/Bengali chat, history reload after force-stop, WS reconnect, TTS playback via
  `MediaPlayer`, 16 kHz mic → ASR → chat → TTS pipeline, Settings Save & test / clear-token /
  bad-token / server-down error paths; 0 app crashes, token absent from logcat/artifacts.
  Follow-up checks: TTS audio follows Android's media route — verified playing to the user's
  Bluetooth soundcore R50i earbuds (`MediaPlayer state:started`, A2DP `deviceId 6027`) and to
  the phone speaker (`deviceId 3`) when Bluetooth was off; a real human utterance recorded
  through the phone mic (9.04 s) was recognized in 193 ms (`"হ্যালো হাওয়ার ইউ"`, partial /
  code-mixed) and completed the mic → ASR → chat → TTS pipeline. **Not yet verified:** explicit
  ear confirmation of earbuds output, TalkBack walkthrough, OCR on legible real-world text,
  TLS (Phase 14). No app/backend code changed; `ruff` clean, 274 tests passed
  (see `documentation/phase_12_system_integration.md`)
- **Phase 13 — Real-time performance optimization:** measured with real local models on
  three isolated servers (`baseline` CPU/no-draft, `gpu_full`, `optimized`) via
  `ai-research/evaluation/run_phase13_performance_eval.py` — **43/43 checks PASS**,
  artifacts in `/mnt/supervision-ai/experiments/phase13/`. Two safe changes: EasyOCR now
  runs on CUDA when available with automatic CPU fallback on CUDA OOM
  (`ocr_gpu=True`), and large JPEG uploads are decoded with PIL DCT draft scaling down to
  `ocr_max_side` before OCR (`ocr_jpeg_draft=True`). Measured on a synthetic 12.1 MP photo:
  OCR warm end-to-end median **4,270 → 964 ms (4.43×)**, OCR warm engine time
  **4,046 → 725 ms (5.58×)**, local decode+resize **164.8 → 56.8 ms (2.9×)**, with
  identical OCR text in every mode. ASR (~260–282 ms warm e2e), TTS (~263 ms for 8.9 s
  audio), quick-reply (~50 ms) and memory paths were already fast and are unchanged;
  GPU peak ~3.3 GiB of 4 GiB with EasyOCR + `qwen3.5:0.8b` resident. `ruff` clean,
  **282 tests passed** (8 new), `scripts/health_check.py` ALL CHECKS PASSED (see
  `documentation/phase_13_performance_optimization.md`)
- **Phase 14 — Privacy and security:** local-LAN TLS is now live — a locally generated
  CA/server certificate (`/mnt/supervision-ai/certs`, leaf SANs `127.0.0.1`, `localhost`,
  `rvx-ar`, `192.168.0.104`; keys mode 600) is served by `scripts/run_server.py`
  (HTTPS/WSS on `0.0.0.0:8443`; port 8000 closed; invalid/half TLS config fails closed).
  Android enforces HTTPS/WSS with `cleartextTrafficPermitted="false"`, manifest
  `usesCleartextTraffic="false"`, the public CA bundled at
  `res/raw/supervision_local_ca.pem`, default `https://10.0.2.2:8443`, and UI rejection
  of non-HTTPS or non-local/LAN URLs (`isSecureBaseUrl` + `isLocalBaseUrl`). Backend
  hardening: security headers (HSTS when TLS), real chunked body-size cap (`413`
  `request_too_large`), per-message WebSocket rate limit, throttled
  `security.auth_failed` / `security.rate_limited` audit events (never containing
  credentials), extended redaction (Bearer/X-API-Token/query token/configured secrets),
  atomic `scripts/rotate_token.py` (live token rotated; phone must enter the new token),
  and local `scripts/security_scan.py`. Verification: live HTTPS health/auth/WSS checks
  passed on loopback and LAN, token absent from log, **291 pytest passed** (9 new),
  `ruff` clean, Android build/test/lint successful (31 tests: 30 passed, 1 opt-in
  skipped; 0 lint errors), security scan ALL CHECKS PASSED; the 2 existing visual-memory
  observations were unchanged. **Pending:** new APK was built but not installed (phone
  was not attached over USB); UFW rules documented but not applied; `pip-audit`/`bandit`
  not installed. See `documentation/phase_14_privacy_security.md`
- **Phase 15 — Testing and validation (real Galaxy S21+ vs live HTTPS server):** the Phase 14
  APK was installed on `SM-G996U1` (Android 14) and connected via Settings **Save & test** to
  `https://192.168.0.104:8443` with the rotated token (HTTP URL rejected). Verified typed chat,
  history persistence after force-stop/relaunch, Reconnect; a real 7.5 s phone-mic utterance →
  `bangla_zipformer` ASR `হ্যালো কে খবর` (144 ms) → LLM reply (4.27 s, disclaimer present;
  content unrelated — known 0.8B limit); TTS routed to connected `soundcore R50i` Bluetooth
  earbuds (A2DP) with **explicit ear confirmation**; CameraX OCR on a real Bengali printed
  medicine tube (EasyOCR 39%, 1.81 s, partial/garbled — known OCR limitation); memory
  save → list → search (`lighter`, 2 results) → confirm-delete, with the user's two original
  observations intact; basic TalkBack focus/TTS check (then disabled and settings restored);
  0 crashes, token absent from logcat/server log/screenshots/artifacts. No app/backend code
  changed; 291 pytest baseline unchanged. UFW not applied and public showcase deferred while
  the project stays private/personal. See `documentation/phase_15_testing_validation.md`
- **Phase 16 — Final documentation and local deployment:** the private LAN-only
  deployment is complete. The backend runs as an enabled systemd **user** service
  `supervision-ai.service` (`deployment/supervision-ai.service`,
  `scripts/install_user_service.sh`) with `SUPERVISION_HOST=0.0.0.0`, logging to
  `/mnt/supervision-ai/logs/local_server.log`, serving HTTPS/WSS on `0.0.0.0:8443` with
  the local CA and token-protected API. Verified active/enabled, `/health` 200, status
  `401` without token / `200` with token, DB `0002_audit`, phone auto-reconnect after
  migration, token absent from log/journal, and the 2 original visual-memory observations
  unchanged. Verified APK copied to `/mnt/supervision-ai/deploy/` with SHA-256. Final
  checks: **291 pytest passed**, `ruff` clean, `health_check.py` ALL CHECKS PASSED,
  `security_scan.py` ALL CHECKS PASSED. Full ops runbook and limitations:
  `documentation/phase_16_final_docs_deployment.md`. Project remains private/personal;
  public showcase/deployment and UFW changes deferred. **All planned phases 0–16 are
  complete for this private local setup.**

## Hardware constraints (verified)

| Component | This machine | Consequence |
|---|---|---|
| OS | Ubuntu 26.04.1 LTS | — |
| CPU | AMD Ryzen 5 3500X (6C/6T, AVX2) | good for quantized CPU inference |
| RAM | 15 GiB usable + 4 GiB swap | model lazy-loading required |
| GPU | NVIDIA GTX 1050 Ti, 4 GiB, **compute capability 6.1 (Pascal)** | must use **PyTorch 2.14.1+cu126**; CUDA 13 wheels do not support Pascal |
| Driver | 580.196.07 | **do not upgrade past 580** (last branch supporting Pascal) |
| System disk | 50 GiB free on `/` | code + venv only |
| AI data disk | `/dev/nvme0n1p4` (111 GiB) mounted at `/mnt/supervision-ai` | models, datasets, storage, logs |

## Project layout

```
SuperVisionAI/
├── ai-research/        # research code (see ai-research/README.md)
│   ├── preprocessing/  # manifests, audits, builders; seed phrase lists
│   ├── training/       # fine-tuning scripts (Phase 3+)
│   ├── evaluation/     # detection/OCR benchmark runners + metrics (Phase 3+)
│   ├── experiments/    # run logs/notes
│   ├── notebooks/      # exploratory only
│   └── datasets -> /mnt/supervision-ai/datasets
├── backend/            # FastAPI server; package map in backend/README.md
├── models -> /mnt/supervision-ai/models
├── storage -> /mnt/supervision-ai/storage
├── logs -> /mnt/supervision-ai/logs
├── android-app/        # Kotlin / Jetpack Compose client (Phase 11)
├── tests/              # unit/ (current), integration/, performance/, security/
├── scripts/            # health_check.py, run_server.sh, install_user_service.sh (see scripts/README.md)
├── deployment/         # systemd user service template (supervision-ai.service)
├── documentation/      # phase reports; index in documentation/README.md
├── configs/            # datasets.yaml registry + config notes
├── .env.example
├── .gitignore
├── pyproject.toml      # dependencies (uv-managed)
├── CLAUDE.md           # contributor/agent rules (AGENTS.md symlink)
└── README.md
```

## Setup (already performed for this machine)

```bash
cd /home/noxious/Documents/SuperVisionAI
uv sync                 # creates .venv with Python 3.12 and installs pinned deps
cp .env.example .env    # then edit as needed
```

**Why the PyTorch pin matters:** the GTX 1050 Ti is `sm_61`; CUDA 13 builds from PyTorch
2.15+ no longer include Pascal kernels. `pyproject.toml` pins
`torch==2.14.1+cu126` from the `pytorch-cu126` index. Do not replace it with a plain
`pip install torch`.

## Run

```bash
# 1. Health check (Python, config, storage, CUDA tensor test)
uv run python scripts/health_check.py

# 2. Unit tests
uv run pytest

# 3. Local TLS certs (once; reuses CA, refreshes leaf + Android raw CA)
./scripts/generate_tls_certs.sh --lan-ip 192.168.0.104
#    Set SUPERVISION_PORT=8443 plus SUPERVISION_SSL_CERTFILE/KEYFILE in .env (mode 600).

# 4. Deployed local server (systemd user service; HTTPS/WSS on 0.0.0.0:8443)
systemctl --user status supervision-ai.service
./scripts/install_user_service.sh   # reinstall/refresh unit and restart if needed
# Manual foreground alternative (uses .env; set SUPERVISION_HOST=0.0.0.0 for LAN):
# SUPERVISION_HOST=0.0.0.0 ./scripts/run_server.sh

# 5. Check public health and authenticated status
curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health
curl --cacert /mnt/supervision-ai/certs/ca.crt \
  -H "Authorization: Bearer $SUPERVISION_API_TOKEN" https://127.0.0.1:8443/api/v1/status

# Security hygiene scan (env perms/secrets, TLS chain, Android cleartext, deps, ruff S)
.venv/bin/python scripts/security_scan.py
```

## Storage

The dedicated NVMe partition is formatted ext4 (label `SuperVisionAI`, UUID
`0d796281-d42b-44db-aea4-65fd98e7e73b`) and mounted at `/mnt/supervision-ai` with an
`/etc/fstab` entry (`defaults,nofail,noatime`). Directories in the project (`models`,
`storage`, `logs`, `ai-research/datasets`) are symlinks into that partition.

## Documentation

- `documentation/README.md` — index of all phase reports and related docs
- `documentation/phase_0_environment_audit.md` — audit report and constraints
- `documentation/phase_1_foundation.md` — foundation setup and verification results
- `documentation/phase_2_dataset_engineering.md` — datasets, manifests, audits, limits
- `documentation/phase_3_computer_vision.md` — detector benchmarks, obstacles,
  robustness, tracking/alert dedup, fine-tune smoke run, gaps
- `documentation/phase_4_ocr.md` — Bengali + English OCR engine comparison, BanglaWild
  breakdowns, synthetic checks, cloud adapter guard rails, gaps
- `documentation/phase_5_speech_recognition.md` — Bengali/English/mixed ASR engine
  comparison on FLEURS Bengali + tiny English/mixed checks, robustness proxy, latency/
  memory/VRAM, cloud ASR adapter guard rails, gaps
- `documentation/phase_6_text_to_speech.md` — Bengali/English/mixed local TTS engine
  comparison (latency/RTF/RSS, audio sanity, streaming/barge-in, ASR round-trip proxy),
  cloud TTS adapter guard rails, gaps
- `documentation/phase_7_visual_memory.md` — local visual-memory store/search/delete
  behavior, CLIP ViT-B/32 retrieval proxy, Bengali text-query limitation, uncertainty
  threshold sweep, gaps
- `documentation/phase_8_personal_ai_brain.md` — local LLM adapter, context manager,
  deterministic decision engine, whitelisted tool router, grounded memory/visual
  replies, real `qwen3.5:0.8b` evaluation results and honest model limitations, gaps
- `documentation/phase_9_backend_server.md` — FastAPI REST/WebSocket API, auth/rate
  limits/upload guards, bounded in-memory job queue, monitoring, live local-model
  evaluation results, verification record and limitations
- `documentation/phase_10_database_storage.md` — SQLite schema/Alembic migrations,
  persisted chat/job history, restart recovery, storage layout/quota, local backups and
  restore, retention/confirmation gates, CLI, live evaluation results and limitations
- `documentation/phase_11_android_client.md` — Android client screens/contracts,
  source layout, privacy/URL validation, JVM tests, live local-backend contract run,
  debug APK metadata, and explicit device/emulator runtime limits
- `documentation/phase_12_system_integration.md` — PC preflight + real Galaxy S21+
  device session, audio-route follow-up, open device caveats
- `documentation/phase_13_performance_optimization.md` — measured OCR GPU/JPEG-draft
  optimization (4.4× warm OCR e2e), benchmark tables and limits
- `documentation/phase_14_privacy_security.md` — local-CA HTTPS/WSS, Android cleartext
  block + local-only URL policy, security headers/body/WS/audit/redaction hardening,
  token rotation, security scan, verification results and pending items
- `documentation/phase_15_testing_validation.md` — physical Galaxy S21+ validation
  against the live HTTPS server (ear-confirmed TTS, real-mic ASR, OCR pipeline, memory,
  TalkBack, hygiene, model limits)
- `documentation/phase_16_final_docs_deployment.md` — final local deployment (systemd
  user service), final verification results, operator runbook, documentation map and
  known limitations
- `android-app/README.md` — Android build/install/connect instructions and client notes
- `CLAUDE.md` — engineering rules and roadmap for AI agents working on this repo
