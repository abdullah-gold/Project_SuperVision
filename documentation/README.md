# documentation

Phase-by-phase reports for Super Vision AI. Each phase file records what was done,
files touched, commands run, actual measured results, limitations, and next steps.
`CLAUDE.md` (symlinked as `AGENTS.md`) is the contributor/agent rulebook and roadmap.

| Document | Phase | Status |
|---|---|---|
| `phase_0_environment_audit.md` | 0 — Environment audit | complete |
| `phase_1_foundation.md` | 1 — Project foundation | complete |
| `phase_2_dataset_engineering.md` | 2 — Dataset engineering | complete for approved Tier 1 data |
| `phase_3_computer_vision.md` | 3 — Computer vision | evaluation/tracking/fine-tune pipeline complete; obstacle/key fine-tune blocked on train split |
| `phase_4_ocr.md` | 4 — OCR (Bengali + English) | local baseline evaluated on real BanglaWild + synthetic checks; cloud adapters prepared, no live calls; real English benchmark pending |
| `phase_5_speech_recognition.md` | 5 — Speech recognition (Bengali + English + mixed) | local ASR baselines evaluated on full FLEURS bn test + full FLEURS en test (user-approved download) + smoke/mixed checks + Bengali robustness subset; cloud ASR adapters prepared, no live calls; real code-mixed speech, English robustness and phone-mic audio pending |
| `phase_6_text_to_speech.md` | 6 — Text-to-speech (Bengali + English + mixed) | 5 local CPU engines evaluated on 162 synthetic prompts (latency/RTF/RSS/audio sanity, streaming + barge-in probes, ASR round-trip proxy); cloud TTS adapters prepared, no live calls; no naturalness/MOS, no phone playback test |
| `phase_7_visual_memory.md` | 7 — Visual memory (save/search/delete observations, embeddings) | local SQLite + image store + CLIP ViT-B/32 (CPU) evaluated on existing COCO val2017 retrieval proxy (300 saved, 100 image queries, 79 English text queries); save/search/delete/prune/persistence verified; Bengali text queries measured as unsupported (mAP 0.0963); no REST/API or phone integration yet |
| `phase_8_personal_ai_brain.md` | 8 — Personal AI brain (local LLM, context manager, decision engine, tool router) | local Python library evaluated end-to-end with real Ollama `qwen3.5:0.8b` + 56-image evaluation-only CLIP store: deterministic routing/policy 30/30 and 17/17, visual honesty 8/8, English memory search 14/14 grounded (10/14 native tool calls + fallback, top-1 78.6%/top-3 92.9%), Bengali lexicon search 9/9 accepted (out-of-lexicon LLM translation only 1/4), weak 0.8B Bengali chat/multi-turn quality, weak OOD flag at threshold 0.20 (2/5); no REST/API or phone integration yet |
| `phase_9_backend_server.md` | 9 — Backend server (REST + WebSocket, auth, queues, monitoring) | FastAPI server wired to real local OCR/ASR/TTS/CLIP/Ollama with lazy-loaded services, bounded in-memory job queue, static-token/loopback auth, upload/body/rate-limit guards, WebSocket protocol, monitoring, and token/log hygiene: 93/93 live API cases passed, 257 tests passed, real OCR/ASR/TTS/memory/chat measured, weak Bengali 0.8B chat quality noted; jobs in-memory only, no Android/LAN/TLS yet |
| `phase_10_database_storage.md` | 10 — Database and storage (SQLite, migrations, backups, retention, quota) | Local SQLite app DB (`0002_audit` Alembic migrations: chat sessions/messages, persisted jobs, settings, audit), storage layout/safe paths/atomic writes/quota, `supervision.backup.v1` backups with SHA-256 manifests/verify/restore/rotation, explicit retention with phrase-gated visual-memory prune, `python -m backend.database` CLI: 92/92 live cases passed, 274 tests passed, independent on-disk verification 0 errors/warnings, real user visual-memory store untouched; no Android/LAN/TLS/encryption-at-rest yet |
| `phase_11_android_client.md` | 11 — Android client (Kotlin, Jetpack Compose, CameraX, audio) | Bengali-first Compose client (`com.supervision.ai`, minSdk 26/targetSdk 35): CameraX JPEG → OCR job polling, explicit-confirm memory save, authenticated WS chat with REST fallback + history, 30 s WAV mic → ASR, TTS WAV playback, metadata-only memory list/search/delete, private settings + local-only endpoint validation; 29 JVM MockWebServer/unit tests passed (+1 opt-in skipped), 1/1 live local backend contract passed, lint 0 errors/11 warnings, debug APK built; **no emulator/physical-device runtime UI, camera, mic or speaker test**; backend unchanged (SQLite) |

| `phase_12_system_integration.md` | 12 — System integration (PC preflight + real phone session) | PC preflight **23/23 PASS** (isolated real `uvicorn` + real local OCR/ASR/TTS/CLIP/brain, app-exact payloads, token/store hygiene); real Samsung Galaxy S21+ (Android 14) session against live LAN server: Settings Save & test + clear/wrong token + server-down errors, typed English/Bengali chat + WS reconnect + history after force-stop, TTS playback/stop, mic 5.5 s WAV → ASR → LLM reply with disclaimer → TTS, CameraX OCR jobs, explicit memory save/search/confirm-delete with the user's 2 original observations intact, 0 app crashes, token absent from logcat/artifacts; follow-up: TTS routes to connected Bluetooth earbuds (soundcore R50i, A2DP `deviceId 6027`) and to phone speaker (`deviceId 3`) when Bluetooth is off, real human speech via phone mic (9.04 s) → ASR `"হ্যালো হাওয়ার ইউ"` (193 ms, partial/code-mixed) → chat → TTS via earbuds; **open caveats:** ear confirmation of earbuds output pending, no TalkBack walkthrough, OCR only on text-free real frames; no app/backend code changed, 274 tests passed |

| `phase_13_performance_optimization.md` | 13 — Real-time performance optimization (measured) | three isolated-server modes (`baseline` CPU/no-draft, `gpu_full`, `optimized` GPU+draft), real local models: **43/43 checks PASS**; OCR warm e2e 4,270 → 964 ms (4.43×), engine 4,046 → 725 ms (5.58×), decode+resize 164.8 → 56.8 ms (2.9×), identical OCR text; EasyOCR GPU default + CUDA-OOM CPU fallback; JPEG draft decode; ASR/TTS/quick-reply/memory unchanged; GPU peak ~3.3 GiB of 4 GiB with EasyOCR + `qwen3.5:0.8b`; 8 new tests, `ruff` clean, 282 tests passed; artifacts `/mnt/supervision-ai/experiments/phase13/` |

Related machine-readable/config docs:

- `configs/datasets.yaml` + `configs/README.md` — dataset registry and runtime config notes.
- `ai-research/preprocessing/README.md` — preprocessing scripts and workflows.
- `backend/README.md` — backend package layout and planned responsibilities.
- Dataset-level docs live on the data disk: `/mnt/supervision-ai/datasets/README.md`
  and each dataset's `manifests/ATTRIBUTION.md`.

Next: Phase 14 — Privacy and security.
