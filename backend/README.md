# backend

Local FastAPI server for Super Vision AI. Only the health endpoint and config are
implemented in the API layer (Phase 1); the AI libraries below exist as Python packages
and are not yet wired to REST/WebSocket routes (Phase 9). The remaining packages are
placeholders for the phases noted.

| Path | Responsibility | Phase |
|---|---|---|
| `main.py` | FastAPI app factory + `/health` | 1 |
| `core/config.py` | `pydantic-settings` config (`SUPERVISION_*` env vars) | 1 |
| `api/` | REST + WebSocket routers, auth dependencies | 9 |
| `schemas/` | Pydantic request/response and shared data models | 9 |
| `security/` | Auth, rate limiting, local-network trust rules | 9, 14 |
| `ocr/` | Local OCR engines (Tesseract/EasyOCR/Shobdo), metrics/normalization, guarded cloud adapters | 4 |
| `asr/` | Local ASR engines (Bangla Zipformer, Shobdo-ASR-v3-Mobile, Whisper-small CT2, Shobdo Ear), 16 kHz audio utils/corruptions, WER/CER metrics, guarded cloud ASR adapters | 5 |
| `tts/` | Local CPU TTS engines (Shobdo Voice, Piper bn/en, MMS-TTS bn/en), text chunking, audio finalise/resample/stats, interruptible streaming service, guarded cloud TTS adapters | 6 |
| `services/` | Vision/OCR/ASR/TTS service wrappers and job queues | 3–6, 9 |
| `llm/` | Loopback-only Ollama client (`qwen3.5:0.8b` by default): rejects remote hosts/cloud model tags, native tool calls, `/api/ps`, unload | 8 |
| `brain/` | Orchestrator (`Brain`/`BrainConfig`/`BrainReply`), Bengali→English visual lexicon, deterministic grounded memory/visual reply composers | 8 |
| `decision_engine/` | Deterministic pre-router/response logic over user text and model outputs: quick replies, unsafe/mutation refusals, intent/tool selection, language detection, query extraction | 8 |
| `tool_router/` | Whitelisted structured tools only (default `read` permission; builtins `memory_search`, `memory_recent`, `memory_stats`, `clock_now`; strict schema validation, redaction, audit); no shell/file/network/mutation tools | 8 |
| `context_manager/` | In-memory per-session history/token budget/summary, visual-context TTL/stale flags, prompt assembly with honesty rules | 8 |
| `visual_memory/` | Local user-controlled observation store: SQLite + image files + CLIP ViT-B/32 (CPU) embeddings; save/search/delete/prune with timestamps, confidence and uncertainty notes/flags | 7 |
| `database/` | Persistence, migrations, retention/backup helpers | 10 |

Rules of thumb: keep inference out of request handlers (use queues/workers), lazy-load
models, never log secrets or private user data, and prefer deterministic CV logic over
LLM calls for routine frame processing. OCR is local-first; cloud OCR adapters are
disabled unless `SUPERVISION_OCR_CLOUD_ENABLED=true` and credentials are supplied.
ASR is local-first too: cloud speech adapters (`asr/cloud.py`) are disabled unless
`SUPERVISION_ASR_CLOUD_ENABLED=true` and credentials are supplied. For CTranslate2
(CUDA) engines, `torch` is imported during `load()` so the torch-bundled cuBLAS
runtime is discoverable on this machine.
TTS is local-first and CPU-first: `tts/` defaults to `shobdo_voice` (ONNX INT8,
24 kHz); cloud TTS adapters (`tts/cloud.py`) are disabled unless
`SUPERVISION_TTS_CLOUD_ENABLED=true` and credentials are supplied. `TTSService.stream`
+ `InterruptibleStream` support chunked streaming and cooperative barge-in
cancellation (an in-flight neural synthesis call is not preempted). TTS is currently a
library package only — no REST/WebSocket routes yet.
Visual memory (`visual_memory/`) is local-only and explicitly user-controlled: only
saved observations are stored under `<data_dir>/storage/visual_memory`, embeddings use
local CLIP ViT-B/32 weights under `<data_dir>/models/embeddings/clip` (no runtime
download, no cloud calls). CLIP ViT-B/32's text encoder is English-only; Bengali text
queries are not supported yet (translate locally or use a multilingual embedder later).
Every search returns timestamp/confidence per match plus an uncertainty note/flag;
threshold 0.20 is permissive (0.25 flags more out-of-scope queries at some cost on valid
queries). No REST/WebSocket routes or Android integration yet.

Personal AI brain (`brain/`, `llm/`, `context_manager/`, `decision_engine/`,
`tool_router/`) is a local-only Python library: the Ollama client refuses non-loopback
URLs and cloud model tags and defaults to `qwen3.5:0.8b` on `http://127.0.0.1:11434`;
routine routing/refusals/visual replies make no LLM call, memory and current-visual
replies are deterministic templates over tool/observation outputs (no invented visual
content), and the tool router exposes only read-only builtins. English memory search
asks the local model for `memory_search` args then validates/falls back deterministically;
Bengali search uses a small local visual lexicon first (no LLM) and only uncovered
queries fall back to local-LLM translation, which is unreliable with the 0.8B model.
General chat quality is usable for short English prompts but weak in Bengali. No
REST/WebSocket routes yet.
