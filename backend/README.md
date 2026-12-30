# backend

Local FastAPI server for Super Vision AI. Phase 9 wires the existing AI libraries into
authenticated REST routes under `/api/v1`, a WebSocket at `/ws/chat`, and public
`/health`. Heavy services are constructed lazily by `ServiceRegistry` and all inference
runs in the bounded `JobQueue` worker thread(s) — never in request handlers or on the
event loop. Phase 9 jobs are **in-memory only** (lost on restart); persistence, schema
and migrations belong to Phase 10. No Android/LAN/TLS hardening yet (Phase 11/14).

| Path | Responsibility | Phase |
|---|---|---|
| `main.py` | FastAPI app factory `create_app(...)`, lifespan, HTTP guard middleware, public `/health`, router wiring, log redaction install | 1, 9 |
| `core/config.py` | `pydantic-settings` config (`SUPERVISION_*` env vars) | 1, 4–9 |
| `api/` | REST + WebSocket routers and shared auth/error/upload/job dependencies (`system`, `chat`, `memory`, `media`, `jobs`, `ws`, `deps`) | 9 |
| `schemas/` | Strict Pydantic request/response and shared data models | 9 |
| `security/` | Static-token auth, loopback policy, query-token log redaction, sliding-window rate limiter | 9, 14 |
| `services/` | Lazy `ServiceRegistry`, bounded `JobQueue`, task closures, request/queue runner, media decode/WAV helpers, psutil/GPU `Monitor`, typed errors | 9 |
| `ocr/` | Local OCR engines (Tesseract/EasyOCR/Shobdo), metrics/normalization, guarded cloud adapters | 4 |
| `asr/` | Local ASR engines (Bangla Zipformer, Shobdo-ASR-v3-Mobile, Whisper-small CT2, Shobdo Ear), 16 kHz audio utils/corruptions, WER/CER metrics, guarded cloud ASR adapters | 5 |
| `tts/` | Local CPU TTS engines (Shobdo Voice, Piper bn/en, MMS-TTS bn/en), text chunking, audio finalise/resample/stats, interruptible streaming service, guarded cloud TTS adapters | 6 |
| `llm/` | Loopback-only Ollama client (`qwen3.5:0.8b` by default): rejects remote hosts/cloud model tags, native tool calls, `/api/ps`, unload | 8 |
| `brain/` | Orchestrator (`Brain`/`BrainConfig`/`BrainReply`), Bengali→English visual lexicon, deterministic grounded memory/visual reply composers | 8 |
| `decision_engine/` | Deterministic pre-router/response logic over user text and model outputs: quick replies, unsafe/mutation refusals, intent/tool selection, language detection, query extraction | 8 |
| `tool_router/` | Whitelisted structured tools only (default `read` permission; builtins `memory_search`, `memory_recent`, `memory_stats`, `clock_now`; strict schema validation, redaction, audit); no shell/file/network/mutation tools | 8 |
| `context_manager/` | In-memory per-session history/token budget/summary, visual-context TTL/stale flags, prompt assembly with honesty rules | 8 |
| `visual_memory/` | Local user-controlled observation store: SQLite + image files + CLIP ViT-B/32 (CPU) embeddings; save/search/delete/prune with timestamps, confidence and uncertainty notes/flags | 7 |
| `database/` | Persistence, migrations, retention/backup helpers | 10 |

## Phase 9 server surface

- **Public:** `GET /health` (backward-compatible `{status, app, version, environment}`)
  and `/openapi.json`; `/health` is not rate-limited or token-protected.
- **Protected REST (`/api/v1`):** `GET /status`, `/monitor`, `/brain/info`;
  `POST /chat`; memory `GET /memory/stats`, `/memory/observations`,
  `/memory/observations/{id}`, `POST /memory/observations`,
  `/memory/search`, `/memory/search/image`, `/memory/delete-all`, `/memory/prune`,
  `DELETE /memory/observations/{id}`; `POST /ocr`, `/asr`, `/tts` (202 job handles);
  `GET /jobs`, `/jobs/{id}`, `DELETE /jobs/{id}` (cancel queued only).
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
  Bengali handled via the brain's lexicon/translation path for chat queries.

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
