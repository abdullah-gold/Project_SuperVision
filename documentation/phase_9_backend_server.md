# Phase 9 — Backend Server Report (REST + WebSocket, auth, queues, monitoring)

Date: 2026-12-30 · Status: **FastAPI backend server implemented and evaluated end-to-end
on this machine with real local `uvicorn` processes, real local EasyOCR/ASR/TTS/CLIP
models, and real loopback-only Ollama `qwen3.5:0.8b`; 93/93 API evaluation cases passed;
independent verification passed with 0 errors and 0 warnings; no Android phone
integration, persistent job storage or LAN/TLS hardening yet**

> **Scope and honesty note:** every number below was measured on this machine
> (GTX 1050 Ti 4 GiB + 6-core AMD Ryzen 5 3500X + 15 GiB RAM) by
> `ai-research/evaluation/run_phase9_server_eval.py` and independently recomputed by
> `ai-research/evaluation/analyze_phase9_results.py`. The server exposes REST routes
> under `/api/v1`, a WebSocket at `/ws/chat`, and public `/health`. Heavy AI services are
> lazy-loaded and inference runs in a bounded in-memory worker queue, never in request
> handlers or on the event loop. Phase 9 jobs are **in-memory only** and are lost on
> restart; SQLite job persistence/migrations are Phase 10. Evaluation servers ran on
> `127.0.0.1` only with isolated data dirs under
> `/mnt/supervision-ai/experiments/phase9/`; the real user visual-memory store
> `/mnt/supervision-ai/storage/visual_memory` was never opened or created (it does not
> exist before or after the run). No cloud API was called, no dataset was downloaded, no
> new Python package was installed, and the client/server evaluation does not claim any
> Android, real phone camera/microphone, real personal gallery, concurrency or
> production-load result. The local 0.8B model's Bengali general-chat answer was
> factually wrong in this run and is reported as measured below.

## 1. Objectives and outcome

| Phase 9 requirement | Outcome |
|---|---|
| REST API for existing AI libraries | Implemented routers in `backend/api/` (`system`, `chat`, `memory`, `media`, `jobs`) plus WebSocket `ws`; 17 paths in OpenAPI (16 REST + `/health`) and `/ws/chat`; built with `create_app(settings, services, queue, rate_limiter, monitor)` factory. |
| WebSocket real-time chat | `/ws/chat` with auth (header or `?token=`), `hello` handshake, `ping`/`pong`, `status`, periodic `heartbeat`, `chat`/`reply`, structured `error` messages, protocol-version 1, per-host rate limit, max-message-size enforcement (close `1009`), and cleanup on disconnect. |
| Authentication | Single static token from `SUPERVISION_API_TOKEN`; SHA-256 + constant-time compare; `Authorization: Bearer` or `X-API-Token` (WS also accepts query `token`); loopback is not exempt when a token is configured; empty token allows private routes only for loopback clients and rejects non-loopback with `403 token_not_configured`; `/health` and `/openapi.json` stay public; malformed Authorization is rejected without falling through to another header. |
| Request/job queues | Bounded `JobQueue` (`sv-job-N` daemon workers, default 1 worker, `max_pending=16`, FIFO, 429 `queue_full` + `Retry-After`, `202` job submit + poll, cancel queued-only, retention pruning, safe error/result caps, in-memory only). OCR/ASR/TTS submit return job handles; chat/memory run through the same queue and await results via `asyncio.to_thread`. |
| Monitoring | `GET /api/v1/monitor` (psutil process/system/disk + cached `nvidia-smi` GPU + request/WS/queue/rate-limit snapshots, no torch import) and `GET /api/v1/status`; request middleware tracks counters, status classes, latency and `X-Request-ID`. |
| Request safety | Upload byte cap (`max_upload_mb`, default 20 MB), early request-body cap (+1 MB), auth before size checks, early auth/rate-limit middleware on `/api/v1/*`, Pydantic strict schemas, structured errors, local `image_path` stripped from API responses, memory mutations require explicit confirmation, token redaction in logs, no secrets in responses/artifacts. |
| Lazy loading / inference isolation | `ServiceRegistry` constructs memory/brain/OCR/ASR/TTS only on first use; baseline `/status` showed all five uninstantiated; all inference ran in queue workers; import-time server/app creation loads no models. |
| Wiring existing libraries | Real EasyOCR (`bn+en`/`en`, CPU), Bangla Zipformer INT8 (CPU), Shobdo Voice v2 Pro ONNX INT8 (CPU), CLIP ViT-B/32 visual memory (CPU), and loopback-only Ollama `qwen3.5:0.8b` brain all exercised through real HTTP/WebSocket calls. Cloud paths remain disabled and were not called. |
| Reproducible evaluation | `run_phase9_server_eval.py` (real uvicorn subprocesses, HTTP/WS clients, real models, artifacts, signature, resource sampling, teardown, secret/user-store checks), `analyze_phase9_results.py` (independent recomputation/verification), executed notebook, and **60 new collected tests** (`257` total). |

## 2. Environment, dependencies and models

- Hardware unchanged: GTX 1050 Ti 4 GiB (`sm_61`), 6-core Ryzen 5 3500X, ~15 GiB RAM;
  driver 580.196.07 and PyTorch `2.14.1+cu126` unchanged.
- **No new Python package was installed.** The server uses already-present FastAPI
  `0.170.2`, Starlette `1.11.2`, uvicorn `0.58.0`, Pydantic `2.14.4`,
  pydantic-settings `2.16.4`, httpx `0.29.0`, websockets `17.4`, psutil `7.2.2`,
  python-multipart `0.0.37`, soundfile `0.14.0`, numpy `2.6.0`; `pyproject.toml` only
  added a Ruff per-file ignore for FastAPI `Depends` defaults in `backend/api/*.py`.
- **Models already present locally, no downloads:** EasyOCR Bengali/English under
  `/mnt/supervision-ai/models/ocr/easyocr`; Bangla Zipformer INT8 under
  `/mnt/supervision-ai/models/asr/bangla_zipformer/int8`; Shobdo Voice v2 Pro ONNX INT8
  under `/mnt/supervision-ai/models/tts/shobdo/upstream/web/models`; CLIP ViT-B/32 under
  `/mnt/supervision-ai/models/embeddings/clip`; local Ollama 0.40.19 model
  `qwen3.5:0.8b` (Q8_0 GGUF, 1,322,069,277 bytes, digest
  `de63045f29755d4721c09d54c9b45c2dadb644f4fd7d604d4cac90d96049971c`) at
  `http://127.0.0.1:11434`.
- **Config additions** (`backend/core/config.py`, `.env.example`):
  `SUPERVISION_QUEUE_WORKERS=1`, `SUPERVISION_QUEUE_MAX_PENDING=16`,
  `SUPERVISION_REQUEST_TIMEOUT_S=180`, `SUPERVISION_JOB_RETENTION_S=3600`,
  `SUPERVISION_WS_HEARTBEAT_S=20`, `SUPERVISION_WS_MAX_MESSAGE_BYTES=16384`,
  `SUPERVISION_MONITOR_GPU_ENABLED=true`, `SUPERVISION_GPU_MONITOR_CACHE_S=2`,
  `SUPERVISION_RATE_LIMIT_PER_MINUTE=120`, `SUPERVISION_OCR_GPU=false`,
  `SUPERVISION_ASR_MAX_AUDIO_S=60`. Existing `SUPERVISION_API_TOKEN` and
  `SUPERVISION_MAX_UPLOAD_MB` are now enforced by the API layer.
- Cloud model/API paths were disabled (`ocr_cloud_enabled=false`,
  `asr_cloud_enabled=false`, `tts_cloud_enabled=false`) and never called in the
  evaluation; the LLM truthful metadata reports `local_only=true`,
  `cloud_models_allowed=false`.

## 3. API surface implemented

| Method / path | Behaviour |
|---|---|
| `GET /health` | Public/backward-compatible liveness `{status, app, version, environment}`; not rate-limited or token-protected. |
| `GET /api/v1/status` | Non-secret auth configuration summary, queue stats, counters, uptime and per-service instantiated/configured info. |
| `GET /api/v1/monitor` | Request/WS/queue counters, process RSS/CPU/threads, host CPU/memory/disk, cached GPU info, rate-limit stats, instantiated services. |
| `GET /api/v1/brain/info` | Brain config, whitelisted tool names/permissions, LLM local-only config and context stats; no LLM call. |
| `POST /api/v1/chat` | Validated chat turn (`text`, optional `session_id`, max 10 `visual_context` items, `debug`) through the queue; returns `ChatResponse` with route/LLM/tool/source/uncertainty metadata. |
| `GET /api/v1/memory/stats` | Store counts/sizes/embedding info (does not instantiate CLIP). |
| `GET /api/v1/memory/observations` | List saved observations with `limit` and metadata filters (`start_time`, `end_time`, `min_confidence`, `source`, `tags`); local `image_path` stripped. |
| `GET /api/v1/memory/observations/{id}` | Fetch one observation; `404 observation_not_found`. |
| `POST /api/v1/memory/observations` | Multipart save (image, confidence, optional metadata) requiring form `confirm=true`; runs CLIP embedding in the queue. |
| `POST /api/v1/memory/search` | JSON English text query + metadata filters; CLIP text embed + SQLite search in the queue; returns ranked matches with timestamps/confidence/scores/uncertainty note. |
| `POST /api/v1/memory/search/image` | Multipart image query + filters; runs in the queue; returns ranked matches. |
| `DELETE /api/v1/memory/observations/{id}?confirm=true` | Delete one observation + file; confirmation required. |
| `POST /api/v1/memory/delete-all` | Requires `{"confirm": true, "confirm_text": "DELETE ALL"}`. |
| `POST /api/v1/memory/prune` | Requires `{"older_than_days": ..., "confirm": true}`. |
| `POST /api/v1/ocr` | Multipart image (optional `language`) → `202 {job_id, kind, status, poll_url}`; limit/validation errors are synchronous. |
| `POST /api/v1/asr` | Multipart audio (optional `language`) → `202` job handle; audio decode/duration limit (`asr_max_audio_s=60`) enforced in the worker. |
| `POST /api/v1/tts` | JSON `{text, voice?, language?, speed?}` → `202` job handle; result includes base64 WAV and `audio_wav_bytes`. |
| `GET /api/v1/jobs?limit=` | Recent jobs newest first (results omitted; limit 1–100). |
| `GET /api/v1/jobs/{id}` | Job snapshot with result only when succeeded; safe error object on failure; `404 job_not_found`. |
| `DELETE /api/v1/jobs/{id}` | Cancel queued job; running/finished → `409 job_not_cancellable`. |
| `WS /ws/chat` | Authenticated realtime chat. Client sends `{"type":"chat",...}`, `{"type":"ping"}`, `{"type":"status"}`; server sends `hello`, `reply`, `pong`, `status`, `heartbeat`, `error`. |

Error responses use `{"detail": {"code": ..., "message": ...}}` for REST; logs and
messages never echo presented tokens or server-local file paths. `X-Request-ID` is
returned on HTTP responses.

## 4. Evaluation data and protocol

### 4.1 Cases and servers

The evaluation ran **93 cases** across 12 categories: `auth` 9, `system` 6, `jobs` 10,
`websocket` 8, `asr` 4, `ocr` 4, `tts` 3, `memory` 26, `chat` 12, `security` 3,
`rate_limit` 5, `dev_mode` 3.

Three real `uvicorn backend.main:app` subprocesses were launched on `127.0.0.1` with
generated tokens (except dev mode) and separate data dirs:

| Server | Purpose / config |
|---|---|
| Main | Real workload; generated API token; 1 queue worker, `queue_max_pending=2` (to exercise backpressure), rate limit 1000/min, `ws_heartbeat_s=1.0`, `ws_max_message_bytes=4096`, upload limit 20 MB, GPU monitor on, all three cloud adapters off, evaluation-only data dir with `models -> /mnt/supervision-ai/models`. |
| Guard | Lightweight request-safety server; upload limit 1 MB (body cap 2 MB), rate limit 5/min, GPU monitor off, same token/limits otherwise; docs/health/guard checks only. |
| Dev mode | No API token; loopback-only private routes; GPU monitor off, rate limit 1000/min; checks public health and loopback `/status` + `/monitor`. |

Inputs were existing local evaluation files, not new downloads: first image of the
synthetic Bengali printed OCR manifest and first image of the synthetic English printed
OCR manifest; shortest and longest (20–60 s) FLEURS Bengali test clips (4.26 s and
34.56 s); six COCO val2017 images (dog/cat/bus, two each) plus a separate held-out dog
image for image search; TTS text
`হ্যালো, আমি সুপার ভিশন এআই। এখন আমি আপনার সাথে বাংলায় কথা বলছি।`; local Ollama
`qwen3.5:0.8b` for general chat and English memory-search tool arguments.

### 4.2 Procedure

1. The script refuses to overwrite existing predictions/metrics in the output dir,
   creates isolated main/guard/dev data dirs with a read-only `models` symlink, records
   the real user store metadata fingerprint (path/size/mtime only; never opens files),
   and starts the three real uvicorn subprocesses.
2. Baseline checks verify public `/health` and `/openapi.json`, 401 for missing/wrong/
   malformed credentials, `X-API-Token` and Bearer acceptance, protected unknown path
   auth-first, lazy services (all false at baseline), queue state and baseline monitor.
3. Main server workload runs sequentially: queue backpressure/cancel/job API tests,
   real OCR/ASR/TTS jobs polled to terminal state, memory save/search/delete/wipe over
   REST, chat probes (quick/visual/refusal/general/multi-turn/memory search), WebSocket
   protocol/auth/limits/chat tests, status and monitor snapshots after each workload
   group. A 0.2 s server-process RSS sampler runs alongside; monitor snapshots record
   GPU utilisation/memory.
4. Guard server verifies 413 for oversized upload/body, 400 empty upload, limiter allows
   4th/5th and rejects 6th with `429 rate_limited` + `Retry-After`, `/health` remains
   200, and an unauthenticated protected request is rejected (rate-limited/auth).
   Dev-mode server verifies public health and loopback no-token `/status` + `/monitor`.
5. On teardown, the script unloads the Ollama model (`keep_alive=0`), verifies `/api/ps`
   is empty, checks artifacts/logs for the generated token, records the user-store
   fingerprint again, and writes `predictions_api.jsonl`, `monitor_snapshots.jsonl`,
   `metrics_server.json`, `tts_sample.wav` and server logs.
6. `analyze_phase9_results.py` independently recomputes counts, categories, latency
   summaries, async-job counts and failed-case lists from `predictions_api.jsonl`;
   re-hashes `signature_payload` and the backend code; verifies TTS WAV bytes/SHA256/
   format/audio; checks monitor labels/baseline/final snapshots and queue balance;
   checks no token/credential in artifacts or logs; re-fingerprints the real user store;
   writes `phase9_summary.json` and `phase9_summary.md`. Exit 0 requires zero errors.

## 5. Results

Source artifacts: `/mnt/supervision-ai/experiments/phase9/`
(`predictions_api.jsonl`, `monitor_snapshots.jsonl`, `metrics_server.json`,
`tts_sample.wav`, `eval_run.log`, `logs/`, `phase9_summary.json`,
`phase9_summary.md`, plus isolated server data dirs). Final config signature:
`366ed4018b91b9172ff7b5c778ae71b243a404c36658075454db6e9e6c729507`; backend code
hash: `fab38a854a31c75dc56548f2dd180bbf6afdde952cfba1558ae6ef7f0c25da08`
(analyzer confirmed the signature payload hash and current backend code hash match).
The metrics file recorded the prior committed base `2f9988e` plus uncommitted Phase 9
changes; the code-hash check pins the evaluated backend files.

### 5.1 All 93 cases passed, 0 failed

| Category | Total | OK | Failed |
|---|---:|---:|---:|
| asr | 4 | 4 | 0 |
| auth | 9 | 9 | 0 |
| chat | 12 | 12 | 0 |
| dev_mode | 3 | 3 | 0 |
| jobs | 10 | 10 | 0 |
| memory | 26 | 26 | 0 |
| ocr | 4 | 4 | 0 |
| rate_limit | 5 | 5 | 0 |
| security | 3 | 3 | 0 |
| system | 6 | 6 | 0 |
| tts | 3 | 3 | 0 |
| websocket | 8 | 8 | 0 |
| **Total** | **93** | **93** | **0** |

### 5.2 Authentication, guards and lazy loading

- Public `/health` → 200 with body `{status:"ok", app:"Super Vision AI",
  version:"0.1.0", environment:"evaluation"}`; `/openapi.json` → 200 with 17 paths.
- Missing token → `401 missing_token`; wrong token → `401 invalid_token`; malformed
  `Authorization: Basic ...` plus a valid `X-API-Token` → `401 missing_token` (no
  fall-through); Bearer and `X-API-Token` on `/api/v1/status` → 200 with
  `auth.token_configured=true`. Protected unknown path without token → 401; with token
  → 404 (auth checked first). No response echoed the presented token.
- Guard server: 1 MB+10 upload → `413 file_too_large`; 2 MB+1024 body →
  `413 request_too_large`; empty upload → `400 empty_file`; requests 4 and 5 in the
  minute → 200, request 6 → `429 rate_limited` with `Retry-After: 60`; `/health` before
  and after limiting → 200; unauthenticated protected request after the rate limit was
  rejected 429 (the dedicated auth precedence/rejection cases ran on the main server).
- Dev-mode server: `/health` → 200; loopback `/api/v1/status` and `/api/v1/monitor`
  without a token → 200 with `auth.token_configured=false`; guard tests confirm
  non-loopback no-token denial in unit/integration tests (`403 token_not_configured`).
- Baseline `/api/v1/status` showed queue 0 submitted/queued/running and
  `services_instantiated = {memory:false, brain:false, ocr:false, asr:false, tts:false}`;
  monitor baseline RSS 92.2 MB, GPU 380 MB used (desktop baseline), 12 requests counted
  at snapshot time. Final monitor showed all five services instantiated.
- Log redaction (query-string tokens in uvicorn WebSocket handshake URLs) was verified
  by the secret scan and unit tests: no server log, prediction, snapshot or metrics
  artifact contained the token.

### 5.3 Queue, jobs and WebSocket

- Final queue: 1 worker alive, max pending 2, submitted **32**, succeeded **26**,
  failed **5**, cancelled **1**, rejected **1**, retained 32, queued/running/unfinished
  0, still open (not shut down before snapshot). Terminal counts balance submitted.
- Flow checks: first ASR job `running`, second `queued`, third submit rejected
  `429 queue_full` (`max_pending=2`) with `Retry-After: 1`; queued second job cancelled
  (`status=cancelled`, error code `cancelled`, 409) before it started; jobs list showed
  32 jobs (26 succeeded, 5 failed, 1 cancelled) with results omitted; succeeded TTS job
  detail exposed `audio_wav_base64`; unknown job → 404; cancelling succeeded job → 409;
  invalid limit and invalid job id → 422.
- Async job rows: 8 terminal jobs (ASR 4 = 2 succeeded + 1 failed invalid audio + 1
  cancelled; OCR 3 = 2 succeeded + 1 failed invalid image; TTS 1 succeeded). The
  remaining succeeded/failed queue jobs include chat, memory and WebSocket work.
- WebSocket: 3 accepted connections total (header-auth connection for handshake/
  ping/pong/status/chat/error tests, query-token-auth connection, oversized-message
  connection), 6 counted client messages, 0 open at end. Missing/wrong header/wrong
  query handshakes were rejected (InvalidStatus) without accepting. `hello` reported
  app/version/protocol 1/heartbeat 1.0 s; `ping`→`pong`; `status` returned queue
  submitted counter; periodic `heartbeat` arrived; visual chat reply was grounded
  (`route=visual_answer`, `llm_used=false`); invalid JSON / unknown type / invalid
  request returned structured error codes; query-token auth handshake succeeded; a
  >4096-byte message returned `error code=message_too_large` then closed with code
  `1009`.

### 5.4 Live media services through the API

| Service | Measured result | Request→job end-to-end latency |
|---|---|---:|
| OCR Bengali (`easyocr`, `bn+en`, CPU) | Text `আমার সামনে কী আছে`; CER **0.0**, exact after normalization **true**; confidence 0.758; 1 line; engine/language fields correct | 4,542.369 ms (first OCR, includes easyocr/model load; engine-only timed 359.708 ms) |
| OCR English (`easyocr`, `en`, CPU) | Text `Emergency Exit`; CER **0.0**, exact **true**; confidence 0.6996; engine/language correct | 317.704 ms (engine-only 310.488 ms) |
| ASR long (Bangla Zipformer INT8, CPU; 34.56 s FLEURS clip) | WER **4.88%**, CER **1.29%**, decoded 34.56 s; job succeeded | 1,497.816 ms (job 1,464.644 ms + 0.276 ms queue wait; first ASR load) |
| ASR short (same engine; 4.26 s FLEURS clip) | WER **25.0%**, CER **2.22%**, decoded 4.26 s; job succeeded | 108.374 ms (job 96.124 ms + 0.921 ms queue wait) |
| TTS (Shobdo Voice v2 Pro ONNX INT8, CPU) | Bengali sentence; valid 24 kHz mono WAV, **137,728 samples / 5.739 s / 275,500 bytes**, peak 0.6993, RMS 0.0905, finite audio; SHA256 `335b477d...b7d62`; base64 decoded WAV verified independently | 319.466 ms |
| Invalid cases | ASR invalid audio → failed job `invalid_audio`; OCR invalid image → failed job `invalid_image`; ASR/OCR invalid language → 400 `invalid_language`; TTS empty/blank text and speed out of range → 422 validation; job errors contained no server path | — |

OCR end-to-end group (n=2, ms): median 2,430.036, p95 4,331.136, min 317.704, max
4,542.369. ASR end-to-end (n=2): median 803.095, p95 1,428.344, min 108.374, max
1,497.816. TTS end-to-end (n=1): 319.466. HTTP submit endpoints (n=3): median 1.920,
p95 7.837, max 8.495 ms. These small sequential CPU measurements include first-use
model loading and are not throughput benchmarks.

### 5.5 Visual memory over REST (evaluation-only store)

- Saved 6 observations (dog/cat/bus ×2; synthetic evaluator confidence 0.92→0.72 and
  timestamps 10:00–10:05Z, descriptions from COCO labels, source
  `coco_val2017_eval`); unconfirmed save → `400 confirmation_required`; duplicate id →
  `409 observation_exists`; invalid image → `400 invalid_image`; list/get/filter and
  stats worked; local `image_path` was absent from save/list/search responses.
- Save latency (n=6, ms): mean 414.720, median 124.824, p95 1,448.590, min 100.690,
  max 1,884.115 (first save includes CLIP model load; subsequent saves ~100–142 ms).
- English text search `"a photo of a dog"` (n=2 including OOS): top ids
  `p9-dog-2, p9-cat-1, p9-dog-1`, top-1 score 0.237002, `uncertain=false`; latency
  36.259 ms. Out-of-scope probe: best score 0.183821 below threshold 0.20,
  `uncertain=true`; latency 29.881 ms.
- Held-out dog image search: ranked ids `p9-cat-2, p9-cat-1, p9-dog-2`; top-1 was a
  **cat** (score 0.629657), a dog appeared in top-3 (`dog_in_top3=true`); latency
  105.460 ms. Image retrieval accuracy is reported as observed, not hidden or used as a
  hard API pass condition; this matches Phase 7's CLIP noise.
- Delete unconfirmed → 400; prune unconfirmed → 400; delete one → 5 remain; delete-all
  with wrong text → 400 and count unchanged; delete-all with `confirm=true` +
  `DELETE ALL` deleted 5 → 0. The real user store fingerprint (metadata unchanged,
  absent before/after/now) confirmed tests/evaluation never created or touched it.
- Memory latencies (ms): text search group n=2 median 33.070/p95 35.940; image search
  n=1 105.460; mutation fastest 2.029–2.229; list 2.755; stats 1.243–3.092.

### 5.6 Chat over REST and WebSocket (real local brain + `qwen3.5:0.8b`)

- 12 chat rows: 11 brain requests + 1 validation case (`chat_validation_empty` → 422).
  5 used the local LLM, 6 were deterministic/no-LLM, 1 was validation-only.
- Deterministic/grounded routes (no LLM): English and Bengali quick replies; fresh
  visual context listed only the supplied observation with id/timestamp/confidence/
  source and "not a calibrated probability" disclaimer; missing visual context returned
  the honest no-observation reply (`uncertainty_kind=no_visual`); unsafe request was
  refused with `route=refuse`; Bengali memory search translated `কুকুরের → dog` via the
  local lexicon (`translated=true`, `translation_source=lexicon`,
  `routing_source=deterministic_lexicon`, `llm_used=false`), quoted 3 saved matches
  with metadata and the Bengali similarity disclaimer.
- English memory search (`"Do you remember the saved photo of a dog?"`) used the local
  LLM tool-call stage plus deterministic fallback (`routing_source=
  deterministic_fallback`, `llm_used=true`, `query_used=dog`), returned 3 grounded
  matches (top score 0.232039; top id `p9-dog-2`) with metadata and disclaimer.
- General chat (local `qwen3.5:0.8b`): English "capital of France" reply
  `"The capital of France is Paris."` was correct (`quality_paris_found=true`,
  `llm_used=true`, 2,525.229 ms incl. model load). Bengali capital-of-France reply was
  **factually wrong**: `ফ্রান্সের রাজধানী পাবলিক অ্যাডমিনিস্ট্রেশন (PAB) অবস্থিত, যা
  ফ্রান্সের দক্ষিণ-পূর্ব এলাকা।` (`quality_paris_found=false`,
  `quality_bengali_script=true`, 1,129.802 ms). Two-turn English session: turn 1
  greeting, turn 2 answer contained `Rahim` (`quality_rahim_found=true`); turn-2
  context prompting/assembly itself is covered by the existing brain tests/Phase 8
  evaluation, not separately re-scored by this API run.
- Latencies (ms, end-to-end HTTP): quick n=2 median 4.788/p95 7.781; visual n=2 median
  1.158/p95 1.162; deterministic/refusal/validation group n=1 1.163; general chat n=4
  median 835.493/p95 2,315.915 (min 498.473, max 2,525.229); memory chat n=2 median
  492.081/p95 900.974 (min 37.757 lexicon, max 946.406 LLM). WebSocket visual chat
  round-trip 0.884 ms. General-chat quality limits match Phase 8; this evaluation tests
  API wiring/grounding, not Bengali conversational quality.

### 5.7 Monitoring and resources

- Monitor snapshots (9): baseline, after brain info, after queued ASR, after OCR, after
  TTS, after memory, after chat, after WebSocket, final. Baseline HTTP requests 12
  (6 2xx, 5 4xx at snapshot); final 209 total (185 2xx, 23 4xx; 1 in flight for the
  final monitor request) with average latency 42.456 ms and max 2,524.590 ms.
- Server process RSS: baseline 92.2 MB → final 2,432.6 MB; 82 sampler observations at
  0.2 s: first 147.12 MB, mean 1,815.82 MB, peak **2,757.79 MB**, last 2,432.21 MB.
  GPU: baseline 380.0 MB used / 2% util (desktop) → final **2,060.0 MB used / 41%
  util** of 4,096 MB while sequentially loaded OCR/ASR/TTS/CLIP/LLM were resident/
  recently used; after evaluation, Ollama unload returned `/api/ps` to `[]`
  (`empty_after=true`, unload status 200). These are single-run, single-worker,
  sequential measurements, not concurrent-load or memory-leak claims.
- Real user store: `exists=false`, entries 0, fingerprint unchanged before/after/now.
  Secret checks: `token_in_server_logs=false`, no token-like hits in predictions,
  snapshots, metrics or logs; sanitized config contains `api_token_configured=true`
  and no credential/key/endpoint values; cloud flags false. Ollama metadata: local-only
  true, `cloud_models_allowed=false`, loopback base URL.

### 5.8 Verification record (2026-12-30)

- **Run completion:** `eval_run.log` ends with `done: 93/93 cases passed, 0 failed`;
  metrics/artifacts written under `/mnt/supervision-ai/experiments/phase9/`.
- **Independent analyzer:** `.venv/bin/python
  ai-research/evaluation/analyze_phase9_results.py --dir
  /mnt/supervision-ai/experiments/phase9` → `verification ok=True errors=0 warnings=0
  cases=93/93 signature=366ed4018b91...`, exit 0. It recomputed all counts/latency/job
  summaries, re-hashed config signature payload and backend code, independently decoded
  and hashed the TTS WAV, checked monitor snapshots/queue balance/memory lifecycle/chat
  no-LLM deterministic routes, checked secrets/user store, and confirmed Ollama empty.
- **Tests:** `uv run pytest -q` → **257 passed, 1 warning in 24.14 s** (197 prior + 60
  new collected across `test_auth_security.py` 25, `test_job_queue.py` 9,
  `test_api_auth_and_system.py` 8, `test_api_chat_memory.py` 7,
  `test_api_jobs_media_ws.py` 11; warning is PyTorch's `torch.jit.load` deprecation in
  the existing CLIP smoke test).
- **Lint:** `uv run ruff check .` → All checks passed; explicit ruff on
  `run_phase9_server_eval.py` and `analyze_phase9_results.py` → All checks passed.
- **Health check:** `uv run python scripts/health_check.py` → **ALL CHECKS PASSED**
  (Python 3.12.16, PyTorch 2.14.1+cu126, CUDA GTX 1050 Ti compute 6.1, 97.7 GiB free
  on `/mnt/supervision-ai`).
- **Notebook:** `ai-research/notebooks/phase9_backend_server_eval.ipynb` — 15 cells,
  7 code cells executed (counts 1–7) with **0 errors**; outputs cover signature/cases,
  auth/guards/lazy loading, queue/jobs/WebSocket, live media, memory, chat, monitoring/
  resources/verification, and findings.
- **No cloud / no dataset / no new package / no private data:** evaluated stack used
  only `127.0.0.1` local services/files; no dataset downloaded; no dependency added;
  no real user store created/touched; no private data uploaded. Failed pre-formal
  evaluation attempts and smoke data remain outside git under `phase9/attempt*` and
  `phase9/smoke_data`; the formal artifacts are the top-level phase9 outputs.

## 6. Files added/modified

Added:
- `backend/api/chat.py`, `deps.py`, `jobs.py`, `media.py`, `memory.py`, `system.py`,
  `ws.py`
- `backend/schemas/chat.py`, `common.py`, `media.py`, `memory.py`, `ws.py`
- `backend/security/auth.py`, `rate_limit.py`
- `backend/services/errors.py`, `media.py`, `monitor.py`, `queue.py`, `registry.py`,
  `runner.py`, `tasks.py`
- `tests/unit/test_auth_security.py`, `tests/unit/test_job_queue.py`
- `tests/integration/conftest.py`, `helpers.py`,
  `test_api_auth_and_system.py`, `test_api_chat_memory.py`,
  `test_api_jobs_media_ws.py`
- `ai-research/evaluation/run_phase9_server_eval.py`,
  `analyze_phase9_results.py`
- `ai-research/notebooks/phase9_backend_server_eval.ipynb`
- `documentation/phase_9_backend_server.md` (this report)

Modified:
- `backend/main.py` (app factory, lifespan, middleware, public `/health`, routers,
  log redaction install), `backend/core/config.py`, `.env.example`
- `backend/api/__init__.py`, `backend/schemas/__init__.py`,
  `backend/security/__init__.py`, `backend/services/__init__.py`
- `backend/brain/brain.py` (Bengali lexicon-translation note wording corrected to
  `স্থানীয়ভাবে অনুবাদ করা হয়েছে`; no behavioral metric change)
- `pyproject.toml` (Ruff `B008` ignore for FastAPI `Depends` defaults in
  `backend/api/*.py`)
- Documentation indexes: `documentation/README.md`, root `README.md`, `CLAUDE.md`,
  `backend/README.md`, `ai-research/README.md`, `tests/README.md`,
  `scripts/README.md`

Experiment artifacts (outside git, `/mnt/supervision-ai/experiments/phase9/`):
`predictions_api.jsonl`, `monitor_snapshots.jsonl`, `metrics_server.json`,
`tts_sample.wav`, `eval_run.log`, `phase9_summary.json`, `phase9_summary.md`, `logs/`,
`server_data/`, `ratelimit_data/`, `devmode_data/` (plus preserved non-formal
`attempt1_token_leak/`, `attempt2_pre_wording_fix/`, `smoke_data/`).

## 7. Commands

```bash
cd /home/noxious/Documents/SuperVisionAI

# 1) Formal evaluation (refuses to overwrite existing metrics in out-dir)
uv run python ai-research/evaluation/run_phase9_server_eval.py \
  --out-dir /mnt/supervision-ai/experiments/phase9

# 2) Independent verification + summary
uv run python ai-research/evaluation/analyze_phase9_results.py \
  --dir /mnt/supervision-ai/experiments/phase9

# 3) Tests / lint / health
uv run pytest -q
uv run ruff check .
uv run ruff check ai-research/evaluation/run_phase9_server_eval.py \
  ai-research/evaluation/analyze_phase9_results.py
uv run python scripts/health_check.py

# Manual local server (set SUPERVISION_API_TOKEN in .env first; loopback only default)
./scripts/run_server.sh
curl http://127.0.0.1:8000/health
# With a token: curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/status
```

## 8. Limitations and recommendations

- **In-memory jobs only.** Queue/job records are lost on restart; `max_records=1000` and
  retention 3600 s bound memory. Phase 10 should add the persistent database,
  migrations, backup/retention for job/report history while keeping the queue worker
  isolated.
- **Single static token, HTTP loopback.** Phase 9 auth is one shared token with an
  in-memory per-IP rate limiter and no TLS/reverse proxy; `.env.example` keeps bind
  host `127.0.0.1` and warns before LAN exposure. Multi-user accounts, token rotation,
  scoped permissions, TLS, firewall and phone pairing belong to Phase 14.
- **Sequential single-worker measurements.** All results were collected with one worker
  and one client; latencies include lazy model load on first use. Do not interpret them
  as concurrent throughput or long-run stability. RSS grew to ~2.4 GB with peak
  ~2.76 GB on this 15 GiB machine while all CPU services + CLIP were loaded; keep the
  single-worker default and measure concurrency before increasing workers.
- **WebSocket query-token handling.** Query-token auth is supported for client
  convenience and redacted from uvicorn access logs, but tokens in URLs can still appear
  in client/proxy history; prefer the Authorization header or `X-API-Token` when the
  phone client supports it.
- **Local model quality unchanged.** General Bengali chat can be factually wrong
  (observed here) and Bengali memory search is lexicon-first; deterministic grounded
  visual/memory replies and policy refusals remain essential. No LLM was involved in
  those routes.
- **Media and memory are single-sample checks.** OCR/ASR/TTS/memory API tests reuse one
  OCR image per language, two FLEURS clips, six saved COCO observations and one
  held-out dog query; they verify wiring and measured sample behavior, not full
  benchmark accuracy. CLIP image retrieval was noisy (top-1 cat for dog query; dog in
  top-3), consistent with Phase 7. Real personal gallery and real Bengali phone audio
  remain untested.
- **No Android/client integration yet.** Phase 9 exposes the API/WebSocket but no
  Kotlin client, connection reconnection logic, camera/mic streaming or end-to-end
  phone session has been implemented or tested.
- **Next recommended phase:** **Phase 10 — Database and storage** per the roadmap,
  adding the schema, migrations, backup/retention and (where appropriate) persisting
  jobs/observations metadata while preserving local-only/privacy constraints. Do not
  start Phase 10, add cloud APIs, or download larger models without user approval.
