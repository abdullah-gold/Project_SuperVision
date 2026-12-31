# tests

Pytest suite (`uv run pytest -q`).

| Folder | Contents |
|---|---|
| `unit/` | `test_config.py`, `test_health.py` (Phase 1); `test_preprocessing.py` (manifest, splits, audit, hashing, builders); `test_evaluation_metrics.py`, `test_tracking.py` (Phase 3); `test_ocr.py` (Phase 4); `test_asr.py` (Phase 5 — 13 core tests + 4 local-engine smoke tests); `test_tts.py` (Phase 6 — 11 core/cloud tests + 3 local-engine smoke tests covering 5 registered TTS engines); `test_visual_memory.py` (Phase 7 — 12 core store/search/delete/validation/CLIP-guard tests + 1 local CLIP ViT-B/32 smoke test); `test_llm_client.py`, `test_context_manager.py`, `test_decision_engine.py`, `test_tool_router.py`, `test_brain.py` (Phase 8 — 114 collected tests across loopback/cloud rejection + tool-call parsing, history/budget/summary/visual freshness, routing/refusals/extraction, router permission/schema/redaction/audit, and brain orchestration/lexicon/grounded replies with fake LLM + fake embedder); `test_auth_security.py` (Phase 9 — 25 tests: token/loopback auth policy, mismatch/error bodies, loopback detection, query-token log redaction, sliding-window rate limiter); `test_job_queue.py` (Phase 9 — 9 tests: bounded queue workers, FIFO/order, overflow rejection, cancellation, retention pruning, shutdown); `test_database_storage.py` (Phase 10 — 10 tests: lazy DB/migrations/downgrade, chat/job/settings/audit repositories with caps/interrupt/redaction, storage layout/safe paths/atomic writes/symlink-safe stats/quota, backup verify/restore/rotation/tamper/manifest-path rejection, retention preview/apply/phrase gate, CLI init/status/backup/verify/restore/prune/audit) |
| `integration/` | FastAPI API tests using an isolated data dir and injected fake services/queue (offline, no real models, never the real user store): Phase 9 `helpers.py`, `conftest.py`, `test_api_auth_and_system.py` (8), `test_api_chat_memory.py` (7), `test_api_jobs_media_ws.py` (11); Phase 10 `test_api_database_storage.py` (7: lifespan DB/storage/reporting/auth, REST+WS chat history/session delete/audit + persistence-failure fallback, job history across restart/interrupted jobs/cancel-refusal, storage backup/verify/tamper API with visual memory, retention preview/gates/visual prune API, quota 507 before model load, invalid session path 422); Phase 14 `test_security_hardening.py` (4: security headers + HSTS when TLS, auth-failure/rate-limit audit without token, chunked body cap 413, WebSocket message rate limit + audit) |
| `security/` | `test_privacy_security.py` (Phase 14 — 5 tests: extended redaction of query/Bearer/X-API-Token/configured secrets, idempotent log-filter secret registration, fail-closed TLS file validation, `Settings.tls_enabled`, atomic token rotation preserving comments/other lines/mode 0600 without exposing the token) |
| `performance/` | Reserved: latency/VRAM benchmarks on target hardware (Phase 13) |

Unit tests must not hit the network or require downloaded datasets/GPU unless marked.
The four Phase 5 `local_engine_smoke` tests load the local ASR model weights from
`/mnt/supervision-ai/models/asr/` on CPU and skip automatically when those weights
are absent; they never call cloud APIs.

The three Phase 6 `test_tts.py` local-engine smoke tests load the local TTS model
weights from `/mnt/supervision-ai/models/tts/` on CPU and skip automatically when those
weights are absent; cloud TTS tests use mocked HTTP only and never call real endpoints.

The Phase 7 `test_visual_memory.py` tests use a deterministic fake embedder for fast
unit coverage; the one real CLIP ViT-B/32 smoke test loads weights from
`/mnt/supervision-ai/models/embeddings/clip/` on CPU and skips automatically if absent.
The real user memory store (`/mnt/supervision-ai/storage/visual_memory`) is never used
by tests.

The Phase 8 brain/LLM tests use fake/scripted LLM clients and a deterministic fake
embedder for fast unit coverage; they never call the local Ollama server or the
network. Live Ollama `qwen3.5:0.8b` behavior is measured only by
`ai-research/evaluation/run_brain_eval.py` (artifacts under
`/mnt/supervision-ai/experiments/phase8/`).

The Phase 9 API integration tests use FastAPI `TestClient` with injected fake
services and an isolated temporary `SUPERVISION_DATA_DIR`; they make no network calls
and never touch the real user store. The real local models/uvicorn evaluation lives
in `ai-research/evaluation/run_phase9_server_eval.py` (artifacts under
`/mnt/supervision-ai/experiments/phase9/`). `TestClient`'s default client host is
`testclient` (non-loopback), so protected-route tests pass `client=("127.0.0.1", ...)`
or configure a token.

The Phase 10 unit/integration tests use `tmp_path` isolated `data_dir`s and never create
or open `/mnt/supervision-ai/storage/visual_memory`; SQLite DBs/backups live only under
temporary dirs. The real live database/CLI/Alembic evaluation lives in
`ai-research/evaluation/run_phase10_database_storage_eval.py` with artifacts under
`/mnt/supervision-ai/experiments/phase10/` (never committed). Visual-memory tests in unit
suites use a deterministic fake embedder plus the existing local CLIP smoke test.

The Phase 11 Android client has its own JVM test suite under `android-app/app/src/test/`
(not run by pytest): `ApiClientTest`, `ChatSocketTest`, `ModelsTest`, `WavFormatTest`,
`FormatsTest` use JUnit 4 + OkHttp MockWebServer/offline fakes, never a real server or
network. `LiveBackendContractTest` is opt-in and skipped unless `SUPERVISION_LIVE_URL`
and `SUPERVISION_LIVE_TOKEN` are set; the real local-backend contract run lives in
`ai-research/evaluation/run_phase11_android_client_check.py` with artifacts under
`/mnt/supervision-ai/experiments/phase11/`. No Android emulator/device test exists yet.
Run it from `android-app/` with JDK 17 and `ANDROID_HOME`:
`./gradlew assembleDebug testDebugUnitTest lintDebug --no-daemon`.

The Phase 14 security tests run entirely offline with `tmp_path` env/cert placeholders and
FastAPI `TestClient` fake services; they never open the real `.env` or real visual-memory
store, and assert that presented tokens never appear in audit events or logs. Total suite
after Phase 14: **291 passed** (`ruff check backend tests` clean). Android JVM tests:
31 total (30 passed + `LiveBackendContractTest` skipped), 0 lint errors. The local
hygiene checks live in `scripts/security_scan.py`.

Useful commands:

```bash
uv run pytest -q
uv run pytest -q tests/unit/test_asr.py -k "not local_engine_smoke"  # fast ASR core only
uv run pytest -q tests/unit/test_tts.py -k "not smoke"               # fast TTS core/cloud only
uv run pytest -q tests/unit/test_visual_memory.py -k "not clip_local_engine_smoke"  # fast visual-memory core only
uv run pytest -q tests/unit/test_llm_client.py tests/unit/test_context_manager.py tests/unit/test_decision_engine.py tests/unit/test_tool_router.py tests/unit/test_brain.py  # fast Phase 8 brain/LLM core (fakes, no Ollama)
uv run pytest -q tests/unit/test_auth_security.py tests/unit/test_job_queue.py tests/integration/  # fast Phase 9 API/auth/queue suite
uv run pytest -q tests/unit/test_database_storage.py tests/integration/test_api_database_storage.py  # fast Phase 10 DB/storage suite (17 tests)
```
