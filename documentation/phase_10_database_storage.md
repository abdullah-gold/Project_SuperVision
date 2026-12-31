# Phase 10 — Database & Local Storage Report (SQLite migrations, persistence, backups, retention, quota)

Date: 2026-12-31 · Status: **Local SQLite database, migrations, chat/job persistence, backup/verify/
restore/rotation, retention, CLI and storage quota implemented and evaluated end-to-end on this
machine with real local `uvicorn` processes and real CLI/Alembic commands; 92/92 database/storage
evaluation cases passed; independent verification passed with 0 errors and 0 warnings; no Android
client, LAN/TLS hardening or encryption-at-rest yet**

> **Scope and honesty note:** every number below was measured on this machine
> (GTX 1050 Ti 4 GiB + 6-core AMD Ryzen 5 3500X + 15 GiB RAM) by
> `ai-research/evaluation/run_phase10_database_storage_eval.py` and independently recomputed and
> verified on disk by `ai-research/evaluation/analyze_phase10_results.py`. Evaluation servers ran on
> `127.0.0.1` with ephemeral ports, generated tokens and isolated data directories under
> `/mnt/supervision-ai/experiments/phase10/`. The real user visual-memory store
> `/mnt/supervision-ai/storage/visual_memory` was never created, opened or modified — it does not
> exist before or after the run and its metadata fingerprint is unchanged. The central app database
> is local SQLite at `<data_dir>/storage/database/supervision.db`; user visual-memory observations
> stay in their separate dedicated store and are only backed up/retained explicitly. No dataset or
> model was downloaded, no cloud API was called, no private data left the machine, and this phase
> does not claim multi-user concurrency, large-database scale, crash/power-loss durability under
> concurrent writers, encryption-at-rest or off-device replication.

## 1. Objectives and outcome

| Phase 10 requirement | Outcome |
|---|---|
| Schema and migrations | SQLAlchemy 2.x models and embedded Alembic revisions `0001_initial` → `0002_audit` create `chat_sessions`, `chat_messages`, `jobs`, `app_settings`, `audit_events` (+ `alembic_version`) in local SQLite; WAL, foreign keys (`ON DELETE CASCADE` for messages), busy timeout 30 s; standalone `alembic upgrade head`/`current`/`check` verified on a fresh temp data dir. |
| Local persistence | Successful REST and WebSocket chat turns persist as session + user/assistant messages with route/language/LLM/tool/source/uncertainty/latency metadata; job snapshots persist via an optional queue callback with a 2 MB default result cap; history endpoints read persisted data after restart. |
| Crash/restart handling | Lifespan initializes layout/database lazily, marks leftover `queued`/`running` jobs `failed` with error code `server_restarted` (queued keeps `duration_ms=null`, running keeps its recorded duration) and attaches queue persistence; chat/job persistence failures are logged and never break replies or job execution. |
| Backup / verify / restore | `supervision.backup.v1` local backup directories with online SQLite backup normalized to DELETE journal mode (no WAL/SHM sidecars), optional visual-memory DB + images, manifest SHA-256/sizes and metadata; verification recomputes hashes/sizes, checks central tables/revision/hash, visual DB/images and manifest path safety; restore requires an explicit target, verifies first, refuses existing data unless `force=True`, and refuses `/` or home roots. |
| Rotation and audit | Count-based backup rotation (`backup_keep=5` default; evaluation used `keep=2`), atomic temp-dir → final-directory commit, and local audit events `backup.created`, `chat.session_deleted`, `retention.pruned` with secret-like detail keys redacted. |
| Retention | Read-only preview; apply requires `confirm=true`; finished old jobs and old chat messages/sessions pruned; visual-memory retention disabled by default (`0` days) and only performed when `days > 0`, `include_visual_memory=true` **and** exact phrase `PRUNE VISUAL MEMORY` (API `400 confirmation_required`; CLI exit 2 with `confirmation_required`). |
| Storage layout, safety and quota | `StorageManager.ensure_layout()` creates `storage/{database,audio,documents,observations,embeddings}` + `backups` with private modes and never creates `visual_memory`; `safe_path` rejects absolute/`..`/escape paths, atomic writes use temp + fsync + replace, stats skip symlinks and never leak absolute paths; optional quota rejects a memory save synchronously with `507 storage_quota_exceeded` before any job or service/model load. |
| CLI / operations | `python -m backend.database` provides `init`, `status`, `backup`, `backups`, `verify`, `restore`, `prune`, `audit` with JSON output, `--data-dir` override, sanitized output and clear exit codes. |
| Reproducible evaluation | Real local `uvicorn` subprocesses (main, restart, retention, quota), real CLI/Alembic invocations, 92 live cases, artifacts + config signature + backend code hash, independent on-disk verification, executed notebook, and **17 new tests** (274 total). |

## 2. Environment, dependencies and config

- Hardware unchanged: GTX 1050 Ti 4 GiB (`sm_61`), 6-core Ryzen 5 3500X, ~15 GiB RAM;
  driver 580.196.07 and PyTorch `2.14.1+cu126` unchanged.
- **Dependency installed:** only Alembic via `uv add "alembic>=1.13"` → `alembic==1.20.1` and
  `mako==1.4.3` (with `uv.lock` updated). SQLAlchemy `2.1.10`, FastAPI `0.170.2`, uvicorn
  `0.58.0`, Pydantic `2.14.4`, httpx `0.29.0`, websockets `17.4`, psutil `7.2.2`, Pillow `13.0.0`
  and torch `2.14.1+cu126` were already present. No other package was installed or upgraded.
- **No models/datasets downloaded; no cloud calls.** Evaluation used the existing local CLIP
  ViT-B/32 weights (`server_data/models -> /mnt/supervision-ai/models`) for two synthetic
  observations and the existing local brain service for quick replies/WS echo paths; metrics
  `chat_http`/`ws_chat` measured a fast quick reply via the real brain queue path, not a new LLM
  benchmark.
- **New config** (`backend/core/config.py`, `.env.example`; env prefix `SUPERVISION_`):
  `DATABASE_ECHO=false`, `JOB_PERSIST_RESULT_MAX_BYTES=2000000`,
  `JOB_HISTORY_RETENTION_DAYS=7`, `CHAT_HISTORY_RETENTION_DAYS=30`,
  `VISUAL_MEMORY_RETENTION_DAYS=0`, `BACKUP_KEEP=5`, `STORAGE_QUOTA_GB=0`.
  Settings paths: `backups_dir=<data_dir>/backups`,
  `database_dir=<data_dir>/storage/database`, `database_path=.../supervision.db`,
  `database_url=sqlite:///.../supervision.db`.
- **Data model notes:** timestamps are stored naive UTC and exposed as aware UTC `...Z` at the
  repository boundary; secrets/tokens/absolute paths are not stored in the central tables;
  settings keys and audit event types are validated and an audit detail size cap is enforced;
  the central DB deliberately does **not** merge/copy visual-memory observations.

## 3. Database, storage and API surface implemented

### 3.1 Central schema (`backend/database/models.py`, migrations)

| Table | Purpose / notable columns |
|---|---|
| `chat_sessions` | `id` (validated pattern/length), optional `title`, `language`, `created_at`/`updated_at`, `message_count`, `extra` JSON; cascade-deletes messages. |
| `chat_messages` | `session_id` FK → `chat_sessions.id ON DELETE CASCADE`, `role` (`user`/`assistant`), `content`, timestamps, `route`, `language`, `llm_used`, `tools_used`, `sources`, `uncertainty`, `latency_ms`, `meta`; composite indexes on `(session_id, created_at)` and `(created_at, session_id)`. |
| `jobs` | `id`, `kind`, `status`, `created_at`/`started_at`/`finished_at`, `queue_wait_ms`, `duration_ms`, capped JSON `result`/`result_bytes`, JSON `error`, `meta`, `updated_at`; indexes on status/kind/created/finished and `(status, finished_at)`, `(created_at, status)`. |
| `app_settings` | `key` primary key, JSON `value`, `updated_at`; rejects secret-like keys such as `api_token`/`*_api_key`. |
| `audit_events` | Auto-increment `id`, `event_type`, optional `actor`/`subject`, JSON `detail` (nested password/api_key/token values replaced with `[REDACTED]`), `created_at`. |

Migrations are embedded in the package (`backend/database/migrations/`, `alembic.ini` at repo
root): `0001_initial` creates chat/jobs/settings; `0002_audit` adds `audit_events` and retention
composite indexes. `Database(...)` construction is side-effect free; `initialize()` (called by
FastAPI lifespan, CLI commands or first repository access) creates the parent directory with
`0700`, runs `alembic upgrade head`, and opens the engine with SQLite pragmas
`journal_mode=WAL`, `synchronous=NORMAL`, `foreign_keys=ON`, `busy_timeout=30000`.
`Database.health()` returns a sanitized summary (`ok`, `backend`, `revision`, `head_revision`,
`schema_current`, `journal_mode`, `tables`, `counts`, DB/WAL/SHM bytes) without absolute paths;
`/health` remains independent of lifespan/DB startup.

### 3.2 Lifecycle and persistence wiring

- `backend/main.py` lifespan: `StorageManager.ensure_layout()`, `database.initialize()`,
  `database.jobs.mark_interrupted()` (logs warning `jobs_marked_interrupted count=...`),
  `queue.set_persistence(...)` under the queue lock, then queue start. Initialization errors are
  caught/logged as `database_init_failed` and the queue still starts; teardown clears persistence,
  stops the queue, closes services and closes the database.
- `JobQueue` invokes the persistence callback on submit, start, terminal completion and
  cancellation (still under its lock); callback exceptions are logged `job_persist_failed` and
  never break job execution. Persisted result JSON is omitted (with `meta.persisted_result_omitted`)
  when it exceeds `job_persist_result_max_bytes`.
- Chat REST (`POST /api/v1/chat`) and WebSocket replies persist their turn in
  `asyncio.to_thread(...)` after a successful reply; persistence errors are logged
  `chat_persist_failed` and the reply still returns.
- Jobs list/get merge live in-memory jobs with persisted rows (deduped by job id, newest first,
  results omitted from listings); cancel on a persisted-only terminal job returns
  `409 job_not_cancellable`.

### 3.3 REST routes added/changed (all `/api/v1/*` under existing auth policy)

| Method / path | Behaviour |
|---|---|
| `GET /chat/sessions?limit=` | List persisted local sessions newest first (`limit` 1–200, default 50), no messages. |
| `GET /chat/sessions/{session_id}?limit=` | Session detail with most recent messages (`limit` 1–500, default 100); invalid id `422`, missing `404 session_not_found`. |
| `DELETE /chat/sessions/{session_id}?confirm=true` | Requires `confirm=true` (`400 confirmation_required`); deletes session + messages, records `chat.session_deleted` audit event; returns `{deleted, session_id}`. |
| `GET /storage` | `{ok, database, storage, backups, backup_count, policy}`; `storage` contains buckets (`database`, `visual_memory`, `audio`, `documents`, `observations`, `embeddings`), `visual_memory_present`, quota fields (`quota_enabled`, `quota_bytes`, `quota_ok`, `free_bytes`), DB/WAL/SHM file sizes and backup totals; no absolute paths. |
| `GET /storage/backups` | List local backups newest first (manifest summaries only). |
| `POST /storage/backups?label=&keep=` | Create + verify one local backup, rotate by count, record `backup.created` audit (`actor=api`); label 1–32 `[A-Za-z0-9_-]`, keep 1–100; errors `400/500 backup_failed`. |
| `POST /storage/backups/{name}/verify` | Recompute manifest hashes/sizes and SQLite metadata; sanitized result; missing `404 backup_invalid`; validation errors returned with `200 ok=false`. |
| `GET /storage/retention` | Read-only retention preview (policy, eligible jobs/chat messages, visual-memory status/eligible count, backup count); never creates/opens visual memory unless retention days > 0 and store DB already exists (read-only). |
| `POST /storage/retention` | Strict body `{confirm, include_visual_memory, confirm_visual_memory}`; `confirm=false` or phrase gate → `400 confirmation_required`; applies and records `retention.pruned` with deleted counts. |
| `GET /status`, `GET /monitor` | Now include the sanitized `database` health summary. |
| Memory save (`POST /memory/observations`) | Checks `StorageManager.check_capacity(len(raw))` before queue/service use; over-quota returns `507 storage_quota_exceeded` with no job queued and no service instantiated. |
| Existing `POST /chat`, `/ws/chat`, `/jobs` | Same request/response contracts plus persistence/fallback behavior above. |

Error envelope stays `{"detail": {"code", "message"}}`; token, query-token redaction and auth-first
guards are unchanged. New routes are covered by the same auth tests (401 without/wrong token).

### 3.4 Storage, backup, retention and CLI modules

- `backend/database/storage.py` — `StorageManager` layout, `safe_path`, `atomic_write`
  (temp + fsync + `os.replace`, `0600`), symlink-skipping recursive stats, quota check.
- `backend/database/backup.py` — `BackupManager.create_backup` (online `sqlite3.backup` to a temp
  dir, normalization to `journal_mode=DELETE`, optional visual-memory DB + images, manifest with
  schema `supervision.backup.v1`, files SHA-256/size, central metadata/counts, visual metadata,
  explicit `scope`/`excludes`), `list_backups`, `verify_backup`, `restore_backup` (explicit target,
  verifies before writing, refuses overwrite without `force`, hash re-check during copy),
  `prune_backups` (`keep` count, default `backup_keep=5`). Exclusions include `.env`, `models`,
  `datasets`, `experiments`, `logs`, `backups`, `secrets`.
- `backend/database/retention.py` — `RetentionService.preview` / `prune` (jobs/chat cutoff by days,
  visual-memory store only if enabled+exists, exact phrase guard, audit event with all deleted
  counts, actor `api` or `local_cli`).
- `backend/database/cli.py` + `__main__.py` — `python -m backend.database [--data-dir DIR]` with
  commands `init`, `status`, `backup [--label] [--keep]`, `backups`, `verify <name>`,
  `restore <name> --target DIR [--force]`, `prune [--apply] [--include-visual-memory]
  [--confirm-visual-memory PHRASE]`, `audit [--limit] [--event-type]`. JSON stdout, sanitized
  manifest summary, exit codes 0 success / 1 operation error / 2 confirmation-required or
  argparse usage error.

## 4. Evaluation data and protocol

### 4.1 Cases and servers

The formal evaluation ran **92 cases** across 12 categories: `startup` 6, `auth` 4, `storage` 5,
`history` 12, `jobs` 6, `backup` 8, `restart` 10, `cli` 16, `alembic` 2, `retention` 10,
`quota` 4, `global` 9.

Four real `uvicorn backend.main:app` subprocesses ran on `127.0.0.1` with ephemeral ports and
generated API tokens, plus isolated data dirs:

| Server / run | Purpose / config |
|---|---|
| `main` (`server_data`, port 38667) | Startup/OpenAPI/auth/storage layout, two synthetic observation saves via real CLIP (IDs `eval-obs-1`, `eval-obs-2`), REST/WS chat history, job listing/cancel, three backups with `keep=2`, tamper of backup b2, final status/monitor. `models -> /mnt/supervision-ai/models`. |
| `main_restart` (`server_data`, port 52729) | Restart on the same data dir after seeding one queued and one running unfinished job: baseline lazy services, DB ready, chat/job/backups/memory preserved, interrupted jobs marked `server_restarted`, final monitor. |
| `retention` (`retention_data`, port 37529) | `job_history_retention_days=1`, `chat_history_retention_days=1`, `visual_memory_retention_days=1`; seeded old/fresh jobs, old/fresh chat, old/new observations; preview, confirmation/phrase gates, core prune, phrase-gated visual prune, audit and final monitor. |
| `quota` (`quota_data`, port 38885) | `storage_quota_gb=1e-9` (1 byte); startup DB ready/lazy services, `/storage` quota report, memory save rejected `507` before queue/service/model use. |
| CLI data (`cli_data`) | Real `python -m backend.database` commands: `init`, `status`, `backup --label cli`, `backups`, `verify`, `restore` (missing target / fresh target / overwrite refusal / `--force` / tampered refusal / visual restore), `audit`, `prune` dry-run, visual prune refusal. |
| Alembic data (`alembic_data`) | Real `alembic upgrade head`, `current`, `check` on a fresh isolated data dir. |

Inputs were synthetic images/chat text generated by the script; no dataset or model download and
no cloud call occurred. The main data dir symlinked the existing local models directory only for
the real CLIP embedder/quick-reply brain path; the quota dir had no `models` link.

### 4.2 Procedure

1. The script refuses to overwrite existing predictions/metrics or reuse non-empty evaluation
   subdirectories, records the real user store metadata fingerprint (metadata only, never opens
   files), creates isolated data dirs (plus read-only `models` symlink only for the main server),
   and starts the main uvicorn subprocess with a generated token.
2. Main server checks public `/health` and new OpenAPI routes, auth on all new storage/history
   routes, baseline `/status` DB/storage/lazy services/monitor, storage layout, quota-disabled
   policy. It then saves two synthetic observations through real CLIP, exercises REST/WS chat
   history/session list/detail/limit/delete/audit, job list/detail/cancel-refusal/validation,
   creates three backups (b1, b2, b3 with `keep=2` rotation), verifies, tampers b2's
   `supervision.db` and confirms verification failure, then stops the server.
3. Seeded interrupted jobs are written into `server_data` via SQLite between server runs; a
   second real uvicorn process restarts on the same data dir and verifies preserved history,
   backups, visual memory, interrupted-job failure shape (`server_restarted`), lazy services and
   final monitor snapshot.
4. CLI commands run against isolated `cli_data`/`restore_data` dirs and against backups produced
   by the main server (b3 visual restore, tampered restore refusal, overwrite refusal/force).
   Standalone Alembic upgrade/current/check runs on fresh `alembic_data`.
5. Retention server runs with 1-day retention: disabled-before-visual preview, old/new seeded
   records, read-only eligible preview, missing-confirm/wrong-phrase gates with no disk changes,
   body validation, confirmed core prune, phrase-gated visual prune, audit check and final monitor.
   Quota server verifies 1-byte quota reporting and `507` memory-save rejection without jobs,
   DB rows, `visual_memory/` dir or service instantiation.
6. On teardown the script stops all servers, independently inspects SQLite integrity/foreign
   keys/revisions/counts/tables, visual-memory DB/images, backup manifests/hashes, restored and
   retention/quota dirs, scans artifacts/logs for token-like patterns/eval paths, re-fingerprints
   the real user store, writes `predictions_database.jsonl`, `monitor_snapshots.jsonl`,
   `metrics_database.json`, `eval_run.log`, `logs/` (26 logs incl. 4 server logs), and preserves
   per-run data dirs.
7. `analyze_phase10_results.py` recomputes counts/categories/latency/failed cases from the
   predictions JSONL, re-hashes `signature_payload` and the backend code hash, checks sanitized
   configs and token/secret scans, checks snapshot labels/services/DB counts, independently
   re-inspects every SQLite DB, backup manifest, restored/quota/visual-memory directory and log
   lifecycle markers, verifies the user-store fingerprint, and writes `phase10_summary.json` /
   `phase10_summary.md`; exit 0 requires zero errors and zero failed cases.

## 5. Results

Source artifacts: `/mnt/supervision-ai/experiments/phase10/`
(`predictions_database.jsonl`, `monitor_snapshots.jsonl`, `metrics_database.json`, `eval_run.log`,
`logs/` 26 files, `phase10_summary.json`, `phase10_summary.md`, plus `server_data/`,
`retention_data/`, `quota_data/`, `cli_data/`, `restore_data/`, `alembic_data/`).
Final config signature: `a77438e32553b1ef5f70180576af6ca65091e315a28d8e72e67ac73234b1798e`;
backend code hash `c01fc5bb3a86b9a812658d374dd38151b0e989f20f6e3a2b04eb4d901b790676`.

### 5.1 All 92 cases passed, 0 failed

Live run: **cases ok=92/92 failed=0**, duration **21.571 s** (started `2026-12-31T05:02:32.040463Z`,
finished `2026-12-31T05:02:53.611174Z`). Categories:

| Category | Total | OK | Failed |
|---|---:|---:|---:|
| alembic | 2 | 2 | 0 |
| auth | 4 | 4 | 0 |
| backup | 8 | 8 | 0 |
| cli | 16 | 16 | 0 |
| global | 9 | 9 | 0 |
| history | 12 | 12 | 0 |
| jobs | 6 | 6 | 0 |
| quota | 4 | 4 | 0 |
| restart | 10 | 10 | 0 |
| retention | 10 | 10 | 0 |
| startup | 6 | 6 | 0 |
| storage | 5 | 5 | 0 |

### 5.2 Startup, Alembic, CLI and lazy loading

- Main `/health` stayed public/backward-compatible; OpenAPI exposed the six new Phase 10 paths;
  all new `/api/v1` storage/history routes returned `401` without/wrong token and `200` with the
  generated token; errors never echoed the token.
- Baseline `/status` showed schema current at `0002_audit`, WAL, zero counts, queue zero and all
  five services uninstantiated (`memory/brain/ocr/asr/tts=false`); `/monitor` DB health `ok`.
  Baseline storage buckets existed for `database/audio/documents/observations/embeddings` but
  `visual_memory` was absent; `backup_count=0`; quota disabled (`quota_enabled=false`).
- Fresh CLI `init` created `0002_audit` with all six tables and zero rows, without creating
  `visual_memory`; `status` reported current/head `0002_audit`, known
  `["0001_initial", "0002_audit"]`. Standalone `alembic upgrade head` on a fresh dir produced the
  same tables/revision, `alembic current` printed `0002_audit (head)`, `alembic check` printed
  `No new upgrade operations detected.`; the fresh Alembic dir had no `visual_memory` or backups.
- Real CLI backup on the fresh data dir produced one central-only backup
  `backup_20261231T050240258293Z_cli` (`label=cli`, `file_count=1`, `visual_included=false`),
  verified with `checked_files=1`, `errors=0`.

### 5.3 Chat history, job history and restart persistence

- REST quick-reply turn and WebSocket chat turn persisted as sessions `rest-session` and
  `eval-ws-session` (2 messages each); session list/detail, paged `limit`, invalid-id `422`,
  missing-session `404` passed. Deleting a session without `confirm=true` returned
  `400 confirmation_required`; confirmed delete returned 200, made the session 404 afterwards,
  and recorded `chat.session_deleted` (`actor=api`, subject `eval-ws-session`).
- Job list/detail/cancel/validation cases used persisted jobs from chat/memory saves:
  job detail returned the succeeded result, cancelling a persisted terminal job returned
  `409 job_not_cancellable` with status in message, unknown job `404`, `limit` bounds `422`.
- Main DB final counts before stop: `{chat_sessions:1, chat_messages:2, jobs:6, app_settings:0,
  audit_events:4}` (jobs: 4 succeeded + 2 seeded crash jobs; audit: 3 `backup.created` +
  1 `chat.session_deleted`). Integrity `ok`, foreign-key errors 0, journal `wal`, revision
  `0002_audit`.
- After restart on the same data dir, health/DB, chat history, job history/detail, backups and
  visual memory were preserved. The seeded queued and running jobs were marked `failed` with
  error `{code: "server_restarted", message: "Server restarted before the job finished.",
  status_code: 503}`; the queued job's `duration_ms` remained `null`, the running job kept its
  recorded `duration_ms` (595.475 ms in the observed row). Restart log recorded
  `jobs_marked_interrupted count=2`.

### 5.4 Storage layout, visual memory, backups, restore and CLI

- Two synthetic observations (`eval-obs-1`, `eval-obs-2`) were saved through the real local
  CLIP ViT-B/32 CPU path; `/memory/observations` and `/storage` reflected `visual_memory_present=true`
  and a 5-file visual bucket; final isolated visual DB integrity `ok`, observations 2, images 2
  (`eval-obs-1.png`, `eval-obs-2.png`). Deletion/retention of visual observations is confined to
  the isolated store; the real user store was untouched.
- Three backups were created (`label=eval`, `eval2`, `eval3`) with `keep=2`: b3 rotation removed
  b1 and kept b2+b3. b3 was valid with `file_count=4`, `total_bytes=155953`: `supervision.db`
  (normalized to DELETE journal mode, no sidecars) + `visual_memory/visual_memory.sqlite3` +
  2 PNG images, all hashes verified; backup b3 images matched the source image hashes; manifest
  central metadata recorded revision `0002_audit` and counts for `chat_sessions=1`,
  `chat_messages=2`, `jobs=4`, `app_settings=0`. Subsequent tampering of b2's `supervision.db`
  made verification fail with 3 errors (size/hash/central-hash mismatch; `hashes_ok=false`);
  b2 was left in place as tampered evidence and the audit log still held all 3 backup subjects
  after rotation.
- CLI restore requires `--target` (argparse exit 2 with usage message and no target dir created);
  fresh target restored the central-only CLI backup (1 file, no visual memory). Restoring into a
  non-empty target without `--force` exited 1 with `RestoreConflictError` and left target data
  unchanged; `--force` overwrote and restored 1 file with zero counts. Restoring tampered b2 was
  refused (`BackupVerificationError`, target unchanged). Restoring b3 with `--force` into
  `restore_data` restored 4 files (central DB + visual DB + 2 images) with central counts
  `{chat_sessions:1, chat_messages:2, jobs:4, app_settings:0, audit_events:3}`, visual
  observations 2 / images 2 matching the source image hashes; `audit` on the main DB returned 4
  events with the expected types/subjects.
- Restore target on disk matched: integrity `ok`, revision `0002_audit`, foreign-key errors 0;
  `restore_target` visual DB `integrity_check=ok`; CLI backup and main backup manifests recomputed
  independently by the analyzer with hashes matching and no forbidden paths/sidecars.

### 5.5 Retention (preview, gates, core prune, visual prune)

- With retention days set to 1, the retention server's initial preview saw jobs eligible 1 and
  chat messages eligible 2; visual memory was configured `days=1`, `enabled=true` but `exists=false`
  (before any observation existed) and eligible 0. After saving old/new observations and fresh
  chat, preview reported jobs 1, chat messages 2, visual `exists=true`, eligible 1, and was
  read-only (disk counts unchanged).
- API gates: `confirm=false` → `400 confirmation_required`; `include_visual_memory=true` without
  or with wrong-case phrase → `400 confirmation_required`; disk counts and visual store remained
  unchanged (DB `{chat_sessions:2, chat_messages:4, jobs:5, app_settings:0, audit_events:0}`,
  visual observations 2/images 2). Extra request field and overlong phrase → `422`.
- CLI gates: `prune` dry-run exited 0 with `applied=false` and zero deleted; visual prune without
  phrase or with wrong phrase exited 2 with `error=confirmation_required`.
- Core prune deleted 1 job, 2 chat messages and 1 chat session; fresh job, fresh chat session
  (`retention-fresh-chat`) and 3 other jobs remained, with `audit_events=1` (`retention.pruned`
  detail `{jobs:1, chat_messages:2, chat_sessions:1, visual_memory_observations:0,
  visual_memory_images:0}`). Phrase-gated visual prune deleted 1 old observation + 1 image;
  fresh observation `retention-obs-new` and its image remained, preview after showed all eligible
  counts 0, and final retention DB counts were `{chat_sessions:1, chat_messages:2, jobs:4,
  app_settings:0, audit_events:2}` with audit newest-first details (visual prune then core prune)
  both `retention.pruned`, `actor=api`, subject null. Final isolated visual store integrity `ok`,
  observation `["retention-obs-new"]`, image `retention-obs-new.png`; old image absent.

### 5.6 Quota enforcement

- Quota server (`storage_quota_gb=1e-9`, effective 1 byte) started with DB schema current and all
  services uninstantiated; `/storage` reported `quota_enabled=true`, `quota_bytes=1`,
  `used_bytes=151552`, `quota_ok=false`, no backup.
- Saving a synthetic observation returned `507` with `detail.code=storage_quota_exceeded`
  (`"storage quota exceeded"`). After rejection: queue submitted/succeeded/failed all 0 and
  queued/running 0; database counts all zero; all five services still uninstantiated; no
  `visual_memory/` dir, no `models` link and no backups in the quota data dir; storage bytes
  151552 (> 1-byte quota).

### 5.7 Measured latency (HTTP/WS request or end-to-end job time, ms)

| Group | n | Median | p95 | Mean | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| backup_create | 2 | 19.465 | 20.144 | 19.465 | 18.712 | 20.219 |
| backup_verify | 4 | 2.599 | 3.008 | 2.433 | 1.456 | 3.078 |
| chat_http | 1 | 50.527 | 50.527 | 50.527 | 50.527 | 50.527 |
| chat_http_retention | 1 | 41.719 | 41.719 | 41.719 | 41.719 | 41.719 |
| http_health | 2 | 26.604 | 49.583 | 26.604 | 1.071 | 52.136 |
| http_history | 6 | 2.514 | 3.264 | 2.337 | 1.236 | 3.439 |
| http_jobs | 6 | 1.624 | 2.948 | 1.834 | 1.008 | 3.060 |
| http_memory | 2 | 5.068 | 5.981 | 5.068 | 4.054 | 6.082 |
| http_monitor | 1 | 3.117 | 3.117 | 3.117 | 3.117 | 3.117 |
| http_retention | 5 | 4.718 | 6.743 | 4.299 | 1.839 | 6.950 |
| http_status | 5 | 3.443 | 5.947 | 3.987 | 2.416 | 6.042 |
| http_storage | 4 | 3.175 | 3.547 | 2.700 | 0.851 | 3.600 |
| memory_save | 2 | 2360.141 | 4426.834 | 2360.141 | 63.816 | 4656.467 |
| memory_save_quota | 1 | 5.244 | 5.244 | 5.244 | 5.244 | 5.244 |
| memory_save_retention | 1 | 64.683 | 64.683 | 64.683 | 64.683 | 64.683 |
| ws_chat | 1 | 6.197 | 6.197 | 6.197 | 6.197 | 6.197 |

The first `memory_save` (4.66 s) includes one-time lazy CLIP model load/embedding on CPU; the
second save was 63.8 ms. One-sample groups are indicative only, not throughput measurements.

### 5.8 Monitoring, security, isolation and artifacts

- Seven monitor snapshots with expected labels (`main_baseline`, `main_after_workload`,
  `main_before_stop`, `main_restart_baseline`, `main_restart_final`, `retention_final`,
  `quota_final`), all DB health `ok` at `0002_audit`. Baseline services all false and queue
  submitted 0; after main workload `memory=true, brain=true, ocr/asr/tts=false`; retention final
  also `memory=true, brain=true`, others false; quota final all false with zero DB rows/queue.
  Disk stayed 97.67 GiB free / 10.7% used on the 110.63 GiB data disk; server RSS was ~105 MB at
  baseline (monitor snapshots; no GPU measurement because `monitor_gpu_enabled=false` in eval
  configs).
- All four server logs contained uvicorn startup/shutdown lifecycle lines; restart log contained
  `jobs_marked_interrupted count=2`; no failure markers (`job_persist_failed`,
  `chat_persist_failed`, `database_init_failed`, `database_health_failed`, `backup_audit_failed`,
  tracebacks) appeared in any log. The only absolute path in server logs is the benign third-party
  PyTorch `FutureWarning` line under `.venv/.../torch/jit/_serialization.py`; no evaluation
  directory path leaked into logs or predictions.
- Secret/config hygiene: sanitized metrics config/variants contain no `api_token`, no non-empty
  `_key`/`_endpoint`/`_token`/secret fields, `api_token_configured=true`, all cloud flags false,
  loopback `llm_base_url`, placeholder `data_dir="<eval_data_dir>"` and `port=0`. Token-like scans
  (`Bearer ...`, `?token=...`) over predictions, snapshots, metrics and all 26 logs found nothing;
  case rows contain no absolute path markers.
- Real user store `/mnt/supervision-ai/storage/visual_memory`: `before == after == now`
  (`exists=false`, `entries=0`, sha256 `5ad38304...`), `unchanged=true`; evaluation dirs are not
  inside the real store and all isolated `visual_memory/` dirs are under the experiments folder.
- Artifacts present and verified: `predictions_database.jsonl` (92 rows, all with passing checks),
  `monitor_snapshots.jsonl` (7 rows), `metrics_database.json`, `eval_run.log`, 26 logs in `logs/`
  (including the 4 server logs), per-run isolated data dirs, and analyzer summaries
  `phase10_summary.json`/`phase10_summary.md`.

### 5.9 Verification record (2026-12-31)

- **Formal evaluation:** `.venv/bin/python
  ai-research/evaluation/run_phase10_database_storage_eval.py --out-dir
  /mnt/supervision-ai/experiments/phase10` → `cases ok=92/92 failed=0`, duration `21.571 s`,
  signature `a77438e32553...`, exit 0; artifacts under
  `/mnt/supervision-ai/experiments/phase10/`. A first attempt
  (`phase10_attempt1_failed`, 15/92 failed due to eval expectation/seed timing issues) was
  preserved outside the final directory and is not reported as the result.
- **Independent analyzer:** `.venv/bin/python
  ai-research/evaluation/analyze_phase10_results.py --dir
  /mnt/supervision-ai/experiments/phase10` → `verification ok=True errors=0 warnings=0
  cases=92/92`, exit 0. It recomputed counts/category/latency/failed list from JSONL, re-derived
  the config signature and backend code hash, independently inspected all six isolated SQLite DBs,
  visual-memory stores, backup manifests/hashes, restored/retention/quota dirs, server log
  lifecycle/failure markers, secrets and the real user store fingerprint.
- **Tests:** `uv run pytest -q` → **274 passed, 1 warning in 27.77 s** (257 prior + 17 new:
  `tests/unit/test_database_storage.py` 10, `tests/integration/test_api_database_storage.py` 7;
  warning is the existing PyTorch `torch.jit.load` deprecation in the CLIP smoke test).
- **Lint:** `uv run ruff check .` → All checks passed; explicit ruff on
  `run_phase10_database_storage_eval.py` and `analyze_phase10_results.py` → All checks passed.
- **Health check:** `uv run python scripts/health_check.py` → **ALL CHECKS PASSED** (Python
  3.12.16, PyTorch 2.14.1+cu126, CUDA GTX 1050 Ti compute 6.1, 97.7 GiB free on
  `/mnt/supervision-ai`). The real user store remained absent.
- **Notebook:** `ai-research/notebooks/phase10_database_storage_eval.ipynb` — 15 cells, 7 executed
  code cells with 0 errors; outputs cover signature/cases, migrations/CLI/Alembic, restart
  persistence, backups/restore, retention, quota, security/artifacts, and findings/limitations.
- **No cloud / no dataset / no private data:** evaluated stack used only `127.0.0.1` local
  processes/files; no dataset downloaded; no model weights changed; no private data uploaded; no
  real user store created or touched.

## 6. Files added/modified

Added:
- `backend/api/storage.py`, `backend/schemas/storage.py`
- `backend/database/__init__.py` contents, `__main__.py`, `base.py`, `engine.py`, `models.py`,
  `repositories.py`, `migrations.py`, `storage.py`, `backup.py`, `retention.py`, `cli.py`
- `backend/database/migrations/env.py`, `script.py.mako`,
  `versions/0001_initial_schema.py`, `versions/0002_audit_and_indexes.py`
- `alembic.ini`
- `tests/unit/test_database_storage.py`, `tests/integration/test_api_database_storage.py`
- `ai-research/evaluation/run_phase10_database_storage_eval.py`,
  `analyze_phase10_results.py`
- `ai-research/notebooks/phase10_database_storage_eval.ipynb`
- `documentation/phase_10_database_storage.md` (this report)

Modified:
- `backend/main.py` (lifespan DB/storage init, interrupted-job recovery, queue persistence hook,
  cleanup), `backend/core/config.py`, `.env.example` (new Phase 10 settings)
- `backend/api/chat.py` (history persistence + session list/detail/delete routes),
  `backend/api/ws.py` (WS chat persistence), `backend/api/deps.py` (`get_database`,
  `persist_chat_turn`), `backend/api/jobs.py` (persisted history merge/fallback),
  `backend/api/system.py` (DB health in `/status` and `/monitor`),
  `backend/api/memory.py` (quota check before save)
- `backend/services/queue.py` (optional snapshot persistence callback under lock)
- `backend/schemas/__init__.py` (export `RetentionApplyRequest`)
- `pyproject.toml`, `uv.lock` (Alembic 1.20.1 + Mako 1.4.3)
- Documentation indexes: `documentation/README.md`, root `README.md`, `CLAUDE.md` (symlinked as
  `AGENTS.md`), `backend/README.md`, `ai-research/README.md`, `tests/README.md`,
  `scripts/README.md`

Experiment artifacts (outside git, `/mnt/supervision-ai/experiments/phase10/`):
`predictions_database.jsonl`, `monitor_snapshots.jsonl`, `metrics_database.json`, `eval_run.log`,
`phase10_summary.json`, `phase10_summary.md`, `logs/`, `server_data/`, `retention_data/`,
`quota_data/`, `cli_data/`, `restore_data/`, `alembic_data/`. The earlier failed first attempt is
preserved separately at `/mnt/supervision-ai/experiments/phase10_attempt1_failed/`.

## 7. Commands

```bash
cd /home/noxious/Documents/SuperVisionAI

# 1) Formal evaluation (refuses to overwrite existing metrics/subdirs)
uv run python ai-research/evaluation/run_phase10_database_storage_eval.py \
  --out-dir /mnt/supervision-ai/experiments/phase10

# 2) Independent verification + summary
uv run python ai-research/evaluation/analyze_phase10_results.py \
  --dir /mnt/supervision-ai/experiments/phase10

# 3) Tests / lint / health
uv run pytest -q
uv run ruff check .
uv run ruff check ai-research/evaluation/run_phase10_database_storage_eval.py \
  ai-research/evaluation/analyze_phase10_results.py
uv run python scripts/health_check.py

# Manual local database/storage operations (JSON output; --data-dir to isolate)
uv run python -m backend.database init
uv run python -m backend.database status
uv run python -m backend.database backup --label manual --keep 5
uv run python -m backend.database backups
uv run python -m backend.database verify <backup-name>
uv run python -m backend.database restore <backup-name> --target /path/to/new-data-dir --force
uv run python -m backend.database prune                    # dry-run preview
uv run python -m backend.database audit --limit 50
# Alembic alignment (uses SUPERVISION_DATA_DIR / .env database URL)
uv run alembic upgrade head
uv run alembic current
uv run alembic check
```

## 8. Limitations and recommendations

- **Single-host functional/scale scope.** Results come from loopback uvicorn subprocesses, one
  client, small synthetic records and a fresh SQLite DB; no concurrent-writer stress, long soak,
  multi-client load, large-table query plans or power-loss/crash-injection tests were run.
- **Backups are tamper-evident, not tamper-proof or encrypted.** Local plaintext SQLite files and
  PNGs with SHA-256 manifests detect accidental corruption/tampering, but there is no signing,
  encryption at rest, off-device replication, retention of rotated backups or key management.
  Backup rotation deletes old directories permanently (`keep` count); restore overwrites target
  data under `--force` without an automatic pre-restore backup.
- **Retention is explicit, not scheduled.** Pruning only happens when the API/CLI command is
  invoked (`apply=true`/`--apply`); there is no background cron/scheduler. Visual-memory retention
  is disabled by default and always requires both enabled days, explicit include flag and exact
  phrase. `visual_memory_retention_days=0` leaves the user store untouched; tests/evaluation never
  opened the real user store.
- **Quota test uses an artificial 1-byte limit.** It verifies rejection before job/service/model
  load, not real disk exhaustion, race behavior under concurrent saves, or behavior when free disk
  space runs out after a check. Quota defaults to disabled (`0`); disk free space is still reported.
- **Audit/manifest detail limits.** Backup manifests record central counts for
  `chat_sessions`/`chat_messages`/`jobs`/`app_settings` (all tables including `audit_events` are
  listed and covered by file hashes/full restore); visual-memory SQLite has no Alembic revision, so
  manifest `schema_revision` is `null` for that store. Audit detail keys are redacted and size
  capped, but the central DB and backups are not encrypted — protect the data disk and OS account.
- **Job/chat persistence is best-effort by design.** Persistence callback failures and chat-history
  write failures are logged and swallowed so user replies/jobs still succeed; a disk failure can
  therefore lose history entries while the live queue continues. Interrupted `queued`/`running`
  jobs become `failed` (`server_restarted`), not resumed/retried.
- **No Android client, LAN/TLS or cloud integration.** Phase 10 keeps the Phase 9 loopback-only
  default; the phone client, pairing, TLS/reverse proxy, multi-user auth and LAN hardening remain
  Phase 11/14 work. Cloud APIs remain disabled and were not called.
- **Next recommended phase:** **Phase 11 — Android client** per the roadmap (Kotlin/Compose
  CameraX client talking to the local server over Wi-Fi, using the REST/WebSocket API including
  the new history/storage surfaces). Do not start Phase 11, add cloud APIs, or download larger
  models without user approval.
