# Super Vision AI — Agent / Contributor Guide

## Project

**Super Vision AI — A Bengali-First Personal Visual Intelligence Assistant**

The Ubuntu PC is the AI server (training, inference, backend, database, storage).
The Android phone (Samsung Galaxy S21+) is only a client: camera, microphone, speaker, UI.
Communication is over the local Wi-Fi LAN: REST for requests, WebSocket for realtime,
authenticated, with connection monitoring/reconnection.

## Non-negotiable constraints on this machine

- **GPU:** GTX 1050 Ti, 4 GiB VRAM, Pascal compute capability 6.1.
  - **PyTorch must stay pinned to `2.14.1+cu126`** from `https://download.pytorch.org/whl/cu126`.
  - Do **not** upgrade torch to 2.15+ / CUDA 13 wheels: they have no Pascal kernels.
  - Do **not** upgrade the NVIDIA driver past branch 580.
  - No Tensor Cores, no BF16, weak FP16. Prefer FP32 for GPU CV models and quantized
    INT8/GGUF/ONNX on CPU for ASR/LLM/TTS.
  - Only ~3.4 GiB VRAM is free with the desktop running. Load models lazily and unload
    when idle; never assume detector + VLM + ASR fit in VRAM together.
- **RAM:** 15 GiB usable, 4 GiB swap. Avoid running heavy models concurrently.
- **Storage:**
  - Code and `.venv` live in `/home/noxious/Documents/SuperVisionAI`.
  - Models, datasets, storage, logs live on `/mnt/supervision-ai`
    (`/dev/nvme0n1p4`, ext4 label `SuperVisionAI`, 111 GiB) and are symlinked into the project.
  - Never commit weights, datasets, `.env`, secrets, or private observations.
- **Python:** 3.12 via `uv` (`.venv`). System Python is 3.14 and has no pip.
- **Privacy:** local-only by default. Never send user images/audio/documents to cloud
  services without explicit permission. Ollama's `deepseek-v4.1-flash:cloud` is a cloud
  model and must not be used for private data.
- **No fake results:** never claim a model/test/benchmark works unless it was executed
  and measured. Report failures honestly. Ask before large downloads, paid APIs,
  cloud resources, or destructive operations.

## Architecture principles

- Phone sends selected frames/audio; PC does all AI processing.
- Routine detection/alerts use efficient CV models + deterministic logic; do **not**
  call an LLM for every camera frame.
- LLM is for contextual reasoning, user questions, and structured tool coordination.
  It must not invent visual information not supplied by a model or verified observation.
- Visual memory is user-controlled, saves selected observations only, never records
  every frame, and always returns timestamps + confidence while stating uncertainty.
- Decision engine / tool router use structured, whitelisted tools only. No unrestricted
  shell commands or private file access from model output.
- Keep inference isolated from API request handling; use queues/concurrency limits.

## Current phase status

- Phase 0 — Environment audit: **done** (`documentation/phase_0_environment_audit.md`)
- Phase 1 — Project foundation: **done** (`documentation/phase_1_foundation.md`)
- Phase 2 — Dataset engineering: **done for approved Tier 1 data** (COCO val2017,
  Open Images V7 val obstacle subset, FLEURS bn test, BanglaWild eval, synthetic Bengali
  OCR; manifests audited) (`documentation/phase_2_dataset_engineering.md`,
  `configs/datasets.yaml`)
- Phase 3 — Computer Vision: **done for available data** (full COCO val benchmarks of
  YOLO11n/YOLO11s/RF-DETR Nano/Faster R-CNN MobileNetV3, zero-shot OWL-ViT & YOLO-World
  obstacle evals, synthetic robustness, ByteTrack/IoU/centroid tracking + AlertGate,
  YOLO11n COCO128 pipeline fine-tune). Obstacle/key production training blocked: no
  labelled train split (val splits are eval-only; keys absent from COCO/OI).
  (`documentation/phase_3_computer_vision.md`)
- Phase 4 — OCR (Bengali + English): **done for local engines on available data**
  (Tesseract 5.5 ben+eng, EasyOCR 1.7.2 bn+en, Shobdo Read v2.2 ONNX INT8 evaluated on
  full BanglaWild test + synthetic Bengali/English/mixed checks; guarded cloud OCR
  adapters added but disabled/not called; no real English benchmark or keys yet)
  (`documentation/phase_4_ocr.md`)
- Phase 5 — Speech recognition: **done for local engines on available data** (4 local
  ASR engines evaluated on all 920 FLEURS Bengali test utterances + all 647 FLEURS
  English test utterances (user-approved download) + tiny LibriSpeech dummy smoke set +
  synthetic English/mixed TTS checks + 7-condition Bengali robustness proxy on a
  100-utterance FLEURS subset; Bangla Zipformer CPU INT8 best on Bengali at 7.41% micro
  WER / 1.95% micro CER, 250.8 ms median, no GPU, most robust; Whisper-small is the only
  usable English engine at 6.83% WER / 2.69% CER / 37.71% exact on FLEURS en_us (547 ms
  median, 0.060 RTF, 346 MB GPU) and fails on forced Bengali; guarded cloud ASR adapters
  added but disabled/not called; real code-mixed speech, English robustness or phone-mic
  audio not yet available) (`documentation/phase_5_speech_recognition.md`)
- Phase 6 — Text-to-speech: **done for local engines on synthetic prompt coverage**
  (5 local CPU engines evaluated on 162 Bengali/English/mixed seed phrases = 810 pairs:
  latency/RTF/RSS/audio sanity, streaming + pre-cancel/after-chunk/in-flight barge-in
  probes, ASR round-trip intelligibility proxy). `shobdo_voice` is default (fastest,
  smallest, full prompt coverage, best Bengali round-trip 11.28% WER / 5.82% CER);
  `piper_en` is best English-only (5.84% WER / 3.55% CER); `piper_bn` is a strong
  Bengali alternative (17.29% WER); MMS-TTS is slow/single-script/CC-BY-NC-4.0 with
  112 script errors. Guarded cloud TTS adapters added but disabled/not called; no
  naturalness/MOS or real phone playback test yet; mixed round-trip is confounded by
  Phase 5 ASR code-mixing limits (`documentation/phase_6_text_to_speech.md`)
- Phase 7 — Visual memory: **done for the local library + existing-local COCO val2017
  retrieval proxy** (`backend/visual_memory/`: SQLite + image files + normalized 512-d
  CLIP ViT-B/32 on CPU; explicit save with timestamp + confidence, text/image search
  with filters, delete/prune/delete-all, structural uncertainty note/flags). 300 saved
  observations, 100 held-out image queries (hit@1 89.0%, hit@5 97.0%, mAP@10 0.868),
  79 English class-name text queries (hit@1 69.6%, hit@5 87.3%, mAP 0.508), 20/20
  self-retrieval at cosine 1.0, save median 73.4 ms, image embed 66.0 ms, text search
  59.6 ms (CPU, 0 MB GPU); persistence/delete/prune verified. **Bengali text queries are
  not supported with CLIP ViT-B/32** (mAP 0.0963 vs 0.4955 paired English) and default
  threshold 0.20 flags none of 5 out-of-scope probes (0.25 flags 3/5). No REST/API or
  phone integration yet; real user store untouched (`documentation/phase_7_visual_memory.md`)
- Phase 8 — Personal AI brain: **done for the local Python library + real Ollama
  `qwen3.5:0.8b` on a 56-image evaluation-only CLIP store** (`backend/brain/`,
  `backend/llm/` loopback-only, `backend/context_manager/`, deterministic
  `backend/decision_engine/`, read-only whitelisted `backend/tool_router/`).
  Routing/tool/language 30/30, deterministic no-LLM isolation 26/26, unsafe/mutation
  refusals 17/17 with no LLM/tools/store change, visual honesty 8/8; English memory
  search grounded 14/14 (native tool call 10/14 + fallback 4/14, top-1 proxy 78.6%,
  top-3 92.9%); Bengali lexicon search 9/9 accepted with no LLM (~38 ms), out-of-lexicon
  LLM translation only 1/4; OOS uncertain 2/5 at threshold 0.20; local LLM general chat
  8/8 by script but weak Bengali content; multi-turn context included 2/2, strict reply
  recall 1/2. Memory/visual replies are deterministic grounded templates. No REST/API
  or phone integration yet (`documentation/phase_8_personal_ai_brain.md`)
- Phase 9 — Backend server: **done for the local FastAPI server + live real-model
  evaluation** (`backend/api/`, `schemas/`, `security/`, `services/`; lazy
  `ServiceRegistry`; bounded in-memory `JobQueue`; static-token/loopback auth;
  `/api/v1/*` REST + `/ws/chat`; upload/body/rate-limit guards; monitoring). Live run:
  93/93 API cases passed, 257 tests passed, real EasyOCR/Bangla Zipformer/Shobdo Voice/
  CLIP/Ollama exercised, baseline lazy loading, queue overflow/cancel, WS protocol,
  secret/log redaction and real-user-store unchanged verified; 0.8B Bengali general
  chat answer was factually wrong (honest limit). Jobs are in-memory only; no Android
  client, persistent DB or LAN/TLS hardening yet (`documentation/phase_9_backend_server.md`)
- Phase 10 — Database and storage: **done for local SQLite + storage/backup/retention
  evaluation** (`backend/database/`, `backend/api/storage.py`, `schemas/storage.py`,
  `alembic.ini`). Central SQLite DB at `<data_dir>/storage/database/supervision.db`
  migrated by embedded Alembic `0001_initial` → `0002_audit` (chat sessions/messages,
  persisted jobs, settings, audit). Chat (REST/WS) and queue job snapshots persist with
  best-effort failure handling; startup marks unfinished jobs `server_restarted`; jobs
  API merges live + persisted history; new `/chat/sessions`, `/storage*` routes and DB
  health in `/status`/`/monitor`; storage layout/safe paths/atomic writes/symlink-safe
  accounting and optional quota (`507 storage_quota_exceeded` before job/model load);
  local `supervision.backup.v1` backups (online SQLite normalized to DELETE, optional
  visual-memory DB+images, SHA-256 manifest, verify, tamper detection, explicit-target
  restore with overwrite refusal/`force`, count rotation, audit events); explicit
  retention (jobs 7 d, chat 30 d, visual memory 0/disabled) with exact phrase
  `PRUNE VISUAL MEMORY`; `python -m backend.database` CLI; real user visual-memory store
  untouched. Live run: 92/92 database/storage cases passed, 274 tests passed,
  independent on-disk verification 0 errors/0 warnings, Alembic head `0002_audit`; no
  Android/LAN/TLS/encryption-at-rest yet (`documentation/phase_10_database_storage.md`)
- Phase 11 — Android client: **done for build/JVM tests/lint and live local backend
  contract; device runtime not yet verified** (`android-app/`, `android-app/README.md`).
  Bengali-first Jetpack Compose client (`com.supervision.ai`, minSdk 26/targetSdk 35,
  Kotlin 2.1.10, AGP 8.9.3, Gradle 8.11.1, CameraX 1.4.1, OkHttp 4.12.0): CameraX JPEG
  capture → `/api/v1/ocr` + job polling; explicit-confirm save to visual memory; bearer-
  header `/ws/chat` with REST fallback + persisted history; 30 s 16 kHz WAV mic → ASR;
  TTS WAV playback; metadata-only memory list/search/delete; private settings with
  fail-closed origin validation, `allowBackup=false`/data-extraction exclusions and no
  token in logs/URLs/saved state. Debug APK built (19,390,191 bytes, SHA-256
  `fb03cb48…e86fa`, only INTERNET/ACCESS_NETWORK_STATE/CAMERA/RECORD_AUDIO requested);
  JVM tests 29 passed + 1 opt-in live skipped, live contract 1/1 passed against isolated
  `uvicorn`, lint 0 errors/11 warnings (10 pinned-dependency updates, 1 documented
  cleartext HTTP for local LAN dev). **No emulator or physical phone UI/camera/mic/
  speaker run** (no system image installed); OCR/ASR/TTS/memory model calls are
  MockWebServer contract-tested only; backend unchanged (SQLite), real user
  visual-memory store untouched (`documentation/phase_11_android_client.md`)
- Phase 12 — System integration: **done for PC preflight + real Galaxy S21+ device session**
  (`ai-research/evaluation/run_phase12_system_integration_check.py`,
  `documentation/phase_12_system_integration.md`). Isolated-server preflight **23/23 PASS**
  with real local models and app-exact requests (health/auth/WS 403/lazy services, OCR
  `bn+en` `"SUPER VISION 123"`, Bengali+English TTS WAVs, 16 kHz WAV ASR round-trip,
  REST+WS chat + persistence + unknown-session 404, isolated memory save/list/search/delete,
  no token/secret leaks, real-store fingerprint unchanged); artifacts in
  `/mnt/supervision-ai/experiments/phase12_preflight_v2/` (v1 20/20 kept separately).
  Physical phone (SM-G996U1, Android 14) on local LAN `192.168.0.104:8000`: settings
  Save & test + clear/wrong token + server-down errors + restore, typed English/Bengali
  chat, WS reconnect, history persistence across force-stop, TTS jobs + `MediaPlayer`
  playback/stop, 5.5 s mic WAV → ASR → LLM reply with disclaimer → TTS, CameraX OCR jobs,
  explicit memory save/search/confirm-delete with the user's 2 original observations
  untouched, 0 app crashes, token not in logcat/artifacts (one accidentally token-revealing
  screenshot was deleted and never preserved; token rotation recommended). Follow-up: TTS
  audio follows Android's media route — plays to connected Bluetooth earbuds (soundcore R50i,
  A2DP `deviceId 6027`, user's preferred route for outside noise) and to the phone speaker
  (`deviceId 3`) when Bluetooth is off; real human speech through the phone mic (9.04 s) was
  recognized in 193 ms as `"হ্যালো হাওয়ার ইউ"` (partial/code-mixed) → WS chat → LLM reply
  with disclaimer → TTS via earbuds. **Open caveats:** explicit ear confirmation of earbuds
  output pending, no TalkBack walkthrough, OCR only on text-free real frames, wider real-speech
  ASR validation deferred to Phase 15. No app/backend code changed; `ruff` clean, 274 tests
  passed.
- Phase 13 done (2026-12-31): real-time performance optimization measured end-to-end on three
  isolated servers (`run_phase13_performance_eval.py`, artifacts
  `/mnt/supervision-ai/experiments/phase13/`, 43/43 checks PASS): EasyOCR now defaults to
  CUDA when available (`ocr_gpu=True`) with automatic CUDA-OOM CPU fallback in
  `backend/ocr/engines/easyocr.py`; large JPEGs use PIL DCT draft decode down to
  `ocr_max_side` before OCR (`ocr_jpeg_draft=True`, `decode_image_bytes(..., draft_side=...)`).
  Synthetic 12.1 MP OCR warm e2e median 4,270 → 964 ms (4.43×), engine 4,046 → 725 ms
  (5.58×), decode+resize 164.8 → 56.8 ms (2.9×), OCR text identical in all modes; ASR/TTS/
  quick-reply/memory unchanged and already fast; GPU peak ~3.3 GiB with EasyOCR + LLM
  resident (~3.1–3.3 GiB of 4 GiB); cold OCR ~5.2 s and LLM cold/warm 6.2–9.1 s / 3.7–5.0 s
  documented. `.env` `SUPERVISION_OCR_GPU=true`, live server restarted; 8 new tests,
  `ruff` clean, 282 tests passed.
- Phase 14 done (2026-12-31): privacy/security hardening. Local CA + leaf certs in
  `/mnt/supervision-ai/certs` (keys 600, SANs 127.0.0.1/localhost/rvx-ar/192.168.0.104,
  leaf expires 2029-04-04), generated by `scripts/generate_tls_certs.sh` (public CA copied
  to `android-app/app/src/main/res/raw/supervision_local_ca.pem`). `scripts/run_server.py`
  serves HTTPS/WSS via uvicorn and fails closed on invalid/half TLS config; live server on
  `0.0.0.0:8443` (port 8000 closed), `.env` mode 600. Android now blocks cleartext
  (`usesCleartextTraffic=false`, network config trusts system + raw local CA), defaults to
  `https://10.0.2.2:8443`, rejects non-HTTPS and non-local/LAN URLs in Settings
  (`isSecureBaseUrl`, `isLocalBaseUrl`). Backend adds security headers + HSTS when TLS,
  buffered body cap for chunked uploads (413), per-message WS rate limit, throttled
  `security.*` audit events, extended secret redaction, atomic `scripts/rotate_token.py`
  (live token rotated: fingerprint `cc3075b9` → `b10278961343`; **phone must update the
  token**), and `scripts/security_scan.py` (ALL CHECKS PASSED). `ruff` clean, **291 tests
  passed** (9 new), Android build/test/lint successful (31 tests: 30 passed, 1 opt-in
  skipped; 0 lint errors), 2 existing visual-memory observations unchanged. **Pending:**
  new APK built but not installed (phone disconnected from USB); UFW inactive with rules
  documented only; `pip-audit`/`bandit` not installed (Ruff S + `uv pip check` used).
- Phase 15 done (2026-12-31): physical-device validation of the Phase 14 APK against the live
  HTTPS/WSS server on Samsung Galaxy S21+ (`SM-G996U1`, Android 14, Wi-Fi `192.168.0.101`).
  APK installed (`0.1.0`, sha256 `8df8baf2…3d50`); app-private prefs set to
  `https://192.168.0.104:8443` + rotated token (ADB URL typing was unreliable; Settings
  Save & test then passed, HTTP URL rejected, Realtime Connected). Typed `hello` →
  quick_reply 6 ms; force-stop/relaunch restored history and auto-connected; Reconnect
  opened a fresh WS. Real 7.5 s phone-mic utterance → ASR job `job_4b029cb7656249df99355cec`
  (`bangla_zipformer`, 144.2 ms) text `হ্যালো কে খবর` → Send → LLM reply 4.27 s with
  disclaimer (reply content unrelated/nonsensical — known 0.8B limitation; no ground-truth
  transcript, so no WER claim). TTS quick-reply job `job_3cb33173742f4a828029d34b` played
  over `soundcore R50i` A2DP (`A2dpStateMachine started playing`) and the user explicitly
  confirmed hearing it in the earbuds. Camera OCR: no-text frame handled (0%), real angled
  Bengali medicine tube returned garbled partial text (EasyOCR 39%, 1.81 s — known Phase 4
  limitation). Memory save (`fbfc6f4cd52a4916a2f56ed9bb626bf4`) → search `lighter` (2 results)
  → confirm-delete; final store count 2 with original IDs/images intact. TalkBack enabled,
  service bound/touch exploration/focus + SamsungTTS caller `talkback` observed, then fully
  disabled and settings restored (basic check only). 0 FATAL EXCEPTION; token absent from
  logcat, server log, screenshots and `summary.json` in
  `/mnt/supervision-ai/experiments/phase15_device/`; 291 pytest baseline unchanged, no code
  changed. UFW not applied (private/LAN-only scope; public showcase deferred per user).
- Phase 16 done (2026-12-31): final documentation and private/personal local deployment.
  Added `deployment/supervision-ai.service` (systemd user unit template) and
  `scripts/install_user_service.sh` (fills repo path, reloads user systemd, enables +
  restarts, waits for active). Migrated from the legacy manual `PID 27586` process to
  enabled user service `supervision-ai.service` (`SUPERVISION_HOST=0.0.0.0`,
  `ExecStart=.venv/bin/python scripts/run_server.py`, logs appended to
  `/mnt/supervision-ai/logs/local_server.log`, `Restart=on-failure`). Verified active +
  enabled, `0.0.0.0:8443` only (`8000` closed), `/health` 200, `/api/v1/status` 401
  no-auth / 200 auth, DB `0002_audit`, phone auto-reconnected (WS accepted from
  `192.168.0.101`, UI Connected), token absent from log/journal, 2 original visual-memory
  observations unchanged. Verified APK + SHA-256 copied to
  `/mnt/supervision-ai/deploy/SuperVisionAI-0.1.0-debug.apk` (sha256 `8df8baf2…3d50`).
  Final checks: **291 pytest passed**, `ruff` clean, `health_check.py` ALL CHECKS PASSED,
  `security_scan.py` ALL CHECKS PASSED. `Linger=no` (starts at user login, not pre-login
  boot); UFW not applied; public showcase/deployment deferred per user. Full runbook/
  limitations in `documentation/phase_16_final_docs_deployment.md`.
- All planned phases 0–16 are complete for the private/personal local setup. Public
  showcase/exposure and UFW changes remain deferred until explicitly requested.

## Development workflow

- Work phase by phase; inspect existing files before modifying; never overwrite work.
- Explain installs before doing them. Use `uv add`/`uv sync` for Python deps and keep
  torch on the cu126 index (see `[tool.uv.sources]` in `pyproject.toml`).
- After each phase report: what was done, files created/modified, dependencies installed,
  commands executed, tests performed, actual results, known issues, hardware limitations,
  next recommended phase.
- Run `uv run pytest` and `uv run python scripts/health_check.py` after changes.
- Do not push to GitHub or upload data without permission.

## Useful commands

```bash
cd /home/noxious/Documents/SuperVisionAI
uv sync
uv run python scripts/health_check.py
uv run pytest
./scripts/run_server.sh
curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health
.venv/bin/python scripts/security_scan.py
```

## Planned phases

0. Environment audit — done
1. Project foundation — done
2. Dataset engineering (objects, obstacles, Bengali/English OCR, speech, scenes)
3. Computer vision: detection + tracking, fine-tune, evaluate — done for available data
4. OCR: Bengali + English comparison and evaluation — done for local engines on available data
5. Speech recognition: Bengali/English/mixed, WER, latency — done
6. Text-to-speech: Bengali/English, clarity, latency, interruption — done for local engines on synthetic prompt coverage
7. Visual memory: save/search/delete observations, embeddings — done for local library + COCO retrieval proxy (Bengali text query limitation)
8. Personal AI brain: LLM, context manager, decision engine, tool router — done for local Python library (lexicon-first Bengali; deterministic grounded replies; 0.8B chat limits measured)
9. Backend server: REST + WebSocket, auth, queues, monitoring — done (Phase 10 adds chat/job persistence; LAN/TLS hardening in Phase 14)
10. Database and storage: schema, migrations, backup, retention — done (SQLite + Alembic, backups/restore, retention, CLI, quota; LAN/TLS/encryption in Phase 14)
11. Android client: Kotlin, Compose, CameraX, audio — done for build/JVM tests/lint + live backend contract; real-device pipeline session done in Phase 12 (audible TTS / real-speech ASR / TalkBack still unconfirmed; LAN/TLS in Phase 14)
12. System integration — done (PC preflight 23/23; real Galaxy S21+ device session with open audio/accessibility caveats)
13. Real-time performance optimization — done (OCR GPU + JPEG draft decode; 4.4× OCR e2e; measured)
14. Privacy and security — done (local-CA HTTPS/WSS, Android cleartext block + local-only URL policy, headers/body/WS/audit/redaction, token rotation, security scan; phone APK installed + HTTPS validated in Phase 15)
15. Testing and validation — done (physical Galaxy S21+ vs live HTTPS server: connection/settings, typed + real-voice chat, ear-confirmed TTS via soundcore R50i, real printed-text OCR pipeline, memory save/search/delete with originals intact, basic TalkBack, restart/reconnect, token/crash hygiene; model-quality limits documented)
16. Final documentation and deployment — done (systemd user service `supervision-ai.service` active/enabled, HTTPS `0.0.0.0:8443`, phone reconnected, final checks passed, ops runbook; private/personal scope; public showcase/firewall deferred)
