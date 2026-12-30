# backend

Local FastAPI server for Super Vision AI. Only the health endpoint and config are
implemented (Phase 1); the remaining packages are placeholders for the phases noted.

| Path | Responsibility | Phase |
|---|---|---|
| `main.py` | FastAPI app factory + `/health` | 1 |
| `core/config.py` | `pydantic-settings` config (`SUPERVISION_*` env vars) | 1 |
| `api/` | REST + WebSocket routers, auth dependencies | 9 |
| `schemas/` | Pydantic request/response and shared data models | 9 |
| `security/` | Auth, rate limiting, local-network trust rules | 9, 14 |
| `ocr/` | Local OCR engines (Tesseract/EasyOCR/Shobdo), metrics/normalization, guarded cloud adapters | 4 |
| `services/` | Vision/OCR/ASR/TTS service wrappers and job queues | 3–6, 9 |
| `decision_engine/` | Deterministic alert/response logic over model outputs | 8 |
| `tool_router/` | Whitelisted structured tools only (no unrestricted shell) | 8 |
| `context_manager/` | Conversation/session context and prompt assembly | 8 |
| `visual_memory/` | Selected-observation save/search/delete with timestamps + confidence | 7 |
| `database/` | Persistence, migrations, retention/backup helpers | 10 |

Rules of thumb: keep inference out of request handlers (use queues/workers), lazy-load
models, never log secrets or private user data, and prefer deterministic CV logic over
LLM calls for routine frame processing. OCR is local-first; cloud OCR adapters are
disabled unless `SUPERVISION_OCR_CLOUD_ENABLED=true` and credentials are supplied.
