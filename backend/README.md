# backend

Local FastAPI server for Super Vision AI. Phase 9 wires the existing AI libraries into
authenticated REST routes under `/api/v1`, a WebSocket at `/ws/chat`, and public
`/health`. Heavy services are constructed lazily by `ServiceRegistry` and all inference
runs in the bounded `JobQueue` worker thread(s) — never in request handlers or on the
event loop. Phase 10 adds a local SQLite app database (`<data_dir>/storage/database/
supervision.db`, embedded Alembic migrations `0001_initial` → `0002_audit`) persisting
chat history, job snapshots, settings and audit events under `<data_dir>/storage`, plus
local backups/retention/quota; the user-controlled visual-memory store remains separate
and is never created just by starting the app. Phase 11 adds the Android client under
`android-app/` (see `android-app/README.md`) consuming these REST/WebSocket contracts.
Phase 13 adds measured OCR performance defaults: EasyOCR runs on CUDA when available with
automatic CPU fallback on CUDA out-of-memory (`ocr_gpu=True`), and OCR uploads decode large
JPEGs with PIL draft DCT scaling down to `ocr_max_side` before OCR (`ocr_jpeg_draft=True`).
Phase 14 adds local-LAN TLS (`SUPERVISION_SSL_CERTFILE`/`SUPERVISION_SSL_KEYFILE`, served by
`scripts/run_server.py`; fail-closed validation), security response headers (HSTS when TLS),
a buffered chunked-body cap (413), per-message WebSocket rate limiting, throttled secret-free
`security.auth_failed`/`security.rate_limited` audit events, extended log redaction, and
atomic local token rotation helpers (`backend/security/`). Phase 16 deploys this backend on
the PC as the systemd user service `supervision-ai.service`
(`deployment/supervision-ai.service`, installed by `scripts/install_user_service.sh`) with
HTTPS/WSS on `0.0.0.0:8443`; see `documentation/phase_16_final_docs_deployment.md`.

| Path | Responsibility | Phase |
|---|---|---|
| `main.py` | FastAPI app factory `create_app(...)`, lifespan, HTTP guard middleware, public `/health`, router wiring, log redaction install | 1, 9 |
| `core/config.py` | `pydantic-settings` config (`SUPERVISION_*` env vars) | 1, 4–9, 13 |
| `api/` | REST + WebSocket routers and shared auth/error/upload/job dependencies (`system`, `chat`, `memory`, `media`, `jobs`, `ws`, `deps`) | 9 |
| `schemas/` | Strict Pydantic request/response and shared data models | 9 |
| `security/` | Static-token auth, loopback policy, query-token log redaction, sliding-window rate limiter | 9, 14 |
| `services/` | Lazy `ServiceRegistry`, bounded `JobQueue`, task closures, request/queue runner, media decode/WAV helpers (Phase 13 JPEG draft decode), psutil/GPU `Monitor`, typed errors | 9, 13 |
| `ocr/` | Local OCR engines (Tesseract/EasyOCR/Shobdo; EasyOCR GPU default with CPU OOM fallback), metrics/normalization, guarded cloud adapters | 4, 13 |
| `asr/` | Local ASR engines (Bangla Zipformer, Shobdo-ASR-v3-Mobile, Whisper-small CT2, Shobdo Ear), 16 kHz audio utils/corruptions, WER/CER metrics, guarded cloud ASR adapters | 5 |
| `tts/` | Local CPU TTS engines (Shobdo Voice, Piper bn/en, MMS-TTS bn/en), text chunking, audio finalise/resample/stats, interruptible streaming service, guarded cloud TTS adapters | 6 |
| `llm/` | Loopback-only Ollama client (`qwen3.5:0.8b` by default): rejects remote hosts/cloud model tags, native tool calls, `/api/ps`, unload | 8 |
| `brain/` | Orchestrator (`Brain`/`BrainConfig`/`BrainReply`), Bengali→English visual lexicon, deterministic grounded memory/visual reply composers | 8 |
| `decision_engine/` | Deterministic pre-router/response logic over user text and model outputs: quick replies, unsafe/mutation refusals, intent/tool selection, language detection, query extraction | 8 |
| `tool_router/` | Whitelisted structured tools only (default `read` permission; builtins `memory_search`, `memory_recent`, `memory_stats`, `clock_now`; strict schema validation, redaction, audit); no shell/file/network/mutation tools | 8 |
| `context_manager/` | In-memory per-session history/token budget/summary, visual-context TTL/stale flags, prompt assembly with honesty rules | 8 |
| `visual_memory/` | Local user-controlled observation store: SQLite + image files + CLIP ViT-B/32 (CPU) embeddings; save/search/delete/prune with timestamps, confidence and uncertainty notes/flags | 7 |
| `database/` | Local SQLite `Database` (lazy init, WAL/FK pragmas, repositories for chat/jobs/settings/audit), embedded Alembic migrations (`migrations/`), storage layout/safe paths/atomic writes/quota (`storage.py`), `supervision.backup.v1` backups/verify/restore/rotation (`backup.py`), retention + phrase-gated visual prune (`retention.py`), `python -m backend.database` CLI (`cli.py`) | 10 |

## Server surface (Phase 9 + 10)

- **Public:** `GET /health` (backward-compatible `{status, app, version, environment}`)
  and `/openapi.json`; `/health` is not rate-limited or token-protected.
- **Protected REST (`/api/v1`):** `GET /status`, `/monitor`, `/brain/info`;
  `POST /chat`; memory `GET /memory/stats`, `/memory/observations`,
  `/memory/observations/{id}`, `POST /memory/observations`,
  `/memory/search`, `/memory/search/image`, `/memory/delete-all`, `/memory/prune`,
  `DELETE /memory/observations/{id}`; `POST /ocr`, `/asr`, `/tts` (202 job handles);
  `GET /jobs`, `/jobs/{id}`, `DELETE /jobs/{id}` (cancel queued only).
- **Chat history (Phase 10):** `GET /chat/sessions?limit=`, `GET /chat/sessions/{id}?limit=`,
  `DELETE /chat/sessions/{id}?confirm=true` (records `chat.session_deleted` audit; deleted
  sessions 404 afterwards). Successful `POST /chat` and WS chat replies persist turns.
- **Storage/backup/retention (Phase 10):** `GET /storage` (DB health, symlink-safe storage
  buckets/accounting, quota fields, backup summaries, policy; no absolute paths),
  `GET /storage/backups`, `POST /storage/backups?label=&keep=` (verifies + rotates +
  `backup.created` audit), `POST /storage/backups/{name}/verify`, `GET /storage/retention`
  (read-only preview), `POST /storage/retention` (strict body `{confirm,
  include_visual_memory, confirm_visual_memory}`; confirmation required, visual-memory
  pruning needs enabled days + include flag + exact `PRUNE VISUAL MEMORY`). `/status` and
  `/monitor` include sanitized `database` health.
- **WebSocket:** `WS /ws/chat` — auth via header or `?token=`, `hello`, `ping`/`pong`,
  `status`, periodic `heartbeat`, `chat`/`reply`, structured `error`, close `1009` for
  oversized messages.
- **Auth:** if `SUPERVISION_API_TOKEN` is set, every `/api/v1/*` route and `/ws/chat`
  require `Authorization: Bearer <token>` or `X-API-Token: <token>` (WS also
  `?token=`); loopback is not exempt. If empty, protected routes are allowed only for
  loopback clients; non-loopback clients get `403 token_not_configured`. Token values
  are never echoed in responses or normal logs; query-string tokens are redacted by a
  logging filter.
- **Queues/limits:** one worker by default (`SUPERVISION_QUEUE_WORKERS`,
  `SUPERVISION_QUEUE_MAX_PENDING`), `429 queue_full` + `Retry-After` under backpressure,
  request timeout `SUPERVISION_REQUEST_TIMEOUT_S`, upload cap `SUPERVISION_MAX_UPLOAD_MB`
  with early body-size check, per-IP rate limit `SUPERVISION_RATE_LIMIT_PER_MINUTE`
  (HTTP and WS), error envelope `{"detail":{"code","message"}}`, `X-Request-ID`
  response header.
- **Memory safety:** save/delete/delete-all/prune require explicit confirmations
  (`confirm=true`; delete-all also `confirm_text="DELETE ALL"`). API responses strip
  server-local `image_path`; `memory/search` text queries remain English (CLIP), with
  Bengali handled via the brain's lexicon/translation path for chat queries. Memory save
  checks the optional storage quota before queue/service use and returns
  `507 storage_quota_exceeded` without queuing a job or loading a model.
- **Persistence/backups/CLI (Phase 10):** SQLite DB at `<data_dir>/storage/database/
  supervision.db` (WAL, foreign keys, migrations to `0002_audit`); jobs list/detail merge
  live queue and persisted history (persisted terminal jobs reject cancel with
  `409 job_not_cancellable`); startup marks leftover `queued`/`running` jobs `failed`
  with `server_restarted` (queued keeps `duration_ms=null`, running keeps recorded
  duration); persistence failures are logged and never break chat/job execution. Local
  backups under `<data_dir>/backups` use schema `supervision.backup.v1` (online SQLite
  normalized to DELETE with no WAL/SHM sidecars, optional visual-memory DB+images,
  manifest SHA-256/sizes; excludes `.env`, models, datasets, experiments, logs, backups,
  secrets); restore needs an explicit target, verifies before writing, refuses existing
  data unless `force=True`, and refuses `/`/home. Retention defaults: jobs 7 days, chat
  30 days, visual memory 0 (disabled); `python -m backend.database init|status|backup|
  backups|verify|restore|prune|audit` outputs JSON (`--data-dir` for isolation), with
  visual-prune confirmation refusal exiting 2. The real user visual-memory store is never
  created by layout/DB/CLI/tests; DB/backups are plaintext local files (tamper-evident,
  not encrypted or replicated).

- **Privacy/security hardening (Phase 14):** `backend/security/auth.py` redacts
  `?token=`, `Authorization: Bearer …`, `X-API-Token: …` and configured secrets from logs;
  `backend/security/tls.py` validates cert/key pairs on startup; `backend/security/tokens.py`
  rotates `SUPERVISION_API_TOKEN` atomically (mode 0600, sanitized metadata only);
  `backend/security/audit.py` records throttled `security.auth_failed`/`security.rate_limited`
  events without presented credentials. `backend/main.py` applies
  `X-Content-Type-Options`/`X-Frame-Options`/`Referrer-Policy`/`Cache-Control` (and HSTS when
  TLS is configured) to every response, caps chunked bodies with an inner ASGI middleware,
  and audits HTTP/WS failures; `backend/api/ws.py` also limits per-connection message rate.
  `scripts/security_scan.py` checks env modes, tracked-secret absence, TLS chain, Android
  cleartext config, `uv pip check` and Ruff `S` rules.

Rules of thumb: keep inference out of request handlers (use the queue/workers),
lazy-load models, never log secrets or private user data, and prefer deterministic CV
logic over LLM calls for routine frame processing. OCR is local-first; cloud OCR adapters
are disabled unless `SUPERVISION_OCR_CLOUD_ENABLED=true` and credentials are supplied
(used by the API via `ServiceRegistry`; model downloads are disabled for EasyOCR in the
registry). ASR is local-first too: cloud speech adapters (`asr/cloud.py`) are disabled
unless `SUPERVISION_ASR_CLOUD_ENABLED=true` and credentials are supplied. For
CTranslate2 (CUDA) engines, `torch` is imported during `load()` so the torch-bundled
cuBLAS runtime is discoverable on this machine. TTS is local-first and CPU-first:
`tts/` defaults to `shobdo_voice` (ONNX INT8, 24 kHz); cloud TTS adapters
(`tts/cloud.py`) are disabled unless `SUPERVISION_TTS_CLOUD_ENABLED=true` and
credentials are supplied. `TTSService.stream` + `InterruptibleStream` support chunked
streaming and cooperative barge-in cancellation (an in-flight neural synthesis call is
not preempted); the Phase 9 `/tts` route currently returns one complete base64 WAV job
result (streaming over WebSocket/phone is later work).

Visual memory (`visual_memory/`) is local-only and explicitly user-controlled: only
saved observations are stored under `<data_dir>/storage/visual_memory`, embeddings use
local CLIP ViT-B/32 weights under `<data_dir>/models/embeddings/clip` (no runtime
download, no cloud calls). CLIP ViT-B/32's text encoder is English-only; Bengali text
queries are not supported yet (translate locally or use a multilingual embedder later).
Every search returns timestamp/confidence per match plus an uncertainty note/flag;
threshold 0.20 is permissive (0.25 flags more out-of-scope queries at some cost on valid
queries). Phase 9 exposes this store over REST; retrieval noise observed in the API
evaluation matched Phase 7's CLIP limits. No Android integration yet.

Personal AI brain (`brain/`, `llm/`, `context_manager/`, `decision_engine/`,
`tool_router/`) is local-only: the Ollama client refuses non-loopback URLs and cloud
model tags and defaults to `qwen3.5:0.8b` on `http://127.0.0.1:11434`; routine
routing/refusals/visual replies make no LLM call, memory and current-visual replies are
deterministic templates over tool/observation outputs (no invented visual content), and
the tool router exposes only read-only builtins. English memory search asks the local
model for `memory_search` args then validates/falls back deterministically; Bengali
search uses a small local visual lexicon first (no LLM) and only uncovered queries fall
back to local-LLM translation, which is unreliable with the 0.8B model. General chat
quality is usable for short English prompts but weak in Bengali (the Phase 9 API
evaluation recorded a factually wrong Bengali general-chat answer). Phase 9 exposes the
brain over `/api/v1/chat` and `/ws/chat`; both await queue results without blocking the
event loop.
