# Phase 11 — Android Client Report (Kotlin, Jetpack Compose, CameraX, audio)

Date: 2026-12-31 · Status: **Bengali-first Android client implemented, compiled to a debug APK,
JVM unit/MockWebServer tests and Android lint pass, and the real Kotlin REST/WebSocket clients
passed a live contract check against an isolated local backend; no Android emulator or physical
phone UI/camera/microphone/speaker run was performed**

> **Scope and honesty note:** every number below was measured on this machine by
> `ai-research/evaluation/run_phase11_android_client_check.py` with artifacts preserved under
> `/mnt/supervision-ai/experiments/phase11/`. The Android project builds with JDK 17, Gradle
> `8.11.1`, AGP `8.9.3` and Android SDK platform 35/build-tools 35.0.0 (already installed; only
> the zero-byte `package.xml` metadata files were rewritten with `sdkmanager` and the existing
> Gradle distribution was re-extracted). **No emulator system image or device was installed or
> available**, so CameraX preview/capture, `AudioRecord` recording, `MediaPlayer` playback, runtime
> permission dialogs and Compose screen interaction are compiled/linted but **not exercised at
> runtime**. Real-device behavior on the Samsung Galaxy S21+ remains unverified. The live backend
> contract test covers only health/status/auth rejection/REST chat/history/WebSocket chat; OCR,
> ASR, TTS and memory mutation HTTP contracts were verified against MockWebServer, not live model
> inference. No cloud API was called, no dataset/model was downloaded, no private data left the
> machine, and the real user visual-memory store
> `/mnt/supervision-ai/storage/visual_memory` remained absent and untouched. The backend stays on
> local SQLite; PostgreSQL integration was not part of this phase.

## 1. Objectives and outcome

| Phase 11 requirement | Outcome |
|---|---|
| Phone as camera/mic/speaker/UI only | The app contains no AI runtime or cloud SDK: it captures camera JPEGs and 16 kHz mono PCM16 WAV audio, sends them to the user-configured local PC server, and renders server responses; all OCR/ASR/TTS/LLM/memory inference stays on the PC. |
| Bengali-first UI | Default string resources are Bengali (`res/values/strings.xml`, app label `সুপার ভিশন এআই`); English is provided in `res/values-en/strings.xml` and selected by device language. |
| Camera → OCR | CameraX `1.4.1` preview + one explicit JPEG capture posts multipart `file` to `POST /api/v1/ocr`, polls `GET /api/v1/jobs/{id}`, and shows OCR text, engine, confidence and latency. No continuous frame upload or automatic LLM call. |
| Explicit visual-memory save | **Save to memory** opens a confirmation dialog (confidence slider 0–1 + optional description); only then is the selected frame posted to `POST /api/v1/memory/observations` with `confirm=true`, `source=android_camera`. Routine frames are never saved. |
| Chat over authenticated WS with REST fallback | `ChatSocket` connects to `/ws/chat` with `Authorization: Bearer` (never `?token=`), handles `hello`/`reply`/`error`, reconnects with bounded 1–30 s exponential backoff, and falls back to `POST /api/v1/chat` when the socket is not connected. Session history is restored via `GET /api/v1/chat/sessions/{id}`. |
| Voice input and spoken replies | Mic button records up to 30 s of 16 kHz mono PCM16 WAV, uploads to `POST /api/v1/asr`, inserts the recognized text into the input box for review before sending. Assistant bubbles offer local TTS via `POST /api/v1/tts` and play the returned base64 WAV through `MediaPlayer` (tap again to stop). |
| Memory screen | Lists saved observations and counts (`/api/v1/memory/observations`, `/api/v1/memory/stats`), English text search (`POST /api/v1/memory/search`) with threshold/uncertainty note, and per-item delete behind a confirmation dialog (`?confirm=true`). Metadata only — the backend exposes no observation image-fetch route, so no thumbnails are shown; Bengali memory questions stay in Chat. |
| Settings and auth hygiene | Server URL + masked token (reveal toggle), **Save & test** calls public `/health` and authenticated `/api/v1/status`, clear-token action, WebSocket state, session id and server info (version, SQLite health/revision, queue counters, lazy services). Token is kept out of logs/URLs/saved-instance-state, stored in app-private SharedPreferences, excluded from backup (`allowBackup=false` + explicit data-extraction exclusions). |
| URL validation fails closed | `normalizeBaseUrl` trims, defaults to `http://`, accepts only an `http`/`https` origin with no path/query/fragment/userinfo, and returns canonical `scheme://host[:port]`; `buildWsUrl` maps `http→ws`, `https→wss` with `/ws/chat`. Invalid URLs reject requests before any network call. |
| Build, test, lint and live contract | `assembleDebug testDebugUnitTest lintDebug` succeeded; 29 unit tests passed (+1 opt-in live test skipped in the normal suite), the opt-in `LiveBackendContractTest` passed 1/1 against a real isolated `uvicorn`; Android lint reported 0 errors and 11 warnings; debug APK built and its badging verified. |

## 2. Environment, dependencies and toolchain

- **Host/toolchain unchanged:** Ubuntu 26.04.1, JDK 17
  (`/usr/lib/jvm/java-17-openjdk-amd64`), Android SDK at `/home/noxious/Android/Sdk` with
  `platforms;android-35`, `build-tools;35.0.0`, `platform-tools`; Gradle `8.11.1` via wrapper
  (cached under `android-app/.gradle-dist`), AGP `8.9.3`, Kotlin `2.1.10`.
- **Android libraries:** Jetpack Compose BOM `2025.03.01` (Material 3, UI, Material icons
  extended), `androidx.activity:activity-compose`, `androidx.lifecycle:lifecycle-runtime-ktx`
  and `lifecycle-viewmodel-compose`, `androidx.core:core-ktx`, CameraX `1.4.1`
  (`camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`), OkHttp `4.12.0`
  (REST + WebSocket), Kotlin coroutines. Test-only: JUnit 4, OkHttp MockWebServer, `org.json`.
  Build resolves these from Google Maven/Maven Central; no analytics/ads/cloud SDK is present.
- **SDK packaging repair:** the existing SDK tiny `package.xml` files in `platform-tools`,
  `build-tools/35.0.0` and `platforms/android-35` were zero-byte, causing AGP
  `UnmarshalException: Premature end of file`. Running
  `sdkmanager --sdk_root=/home/noxious/Android/Sdk "platform-tools" "platforms;android-35" "build-tools;35.0.0"`
  rewrote valid XML for the already-installed packages. No new SDK package or emulator system
  image was downloaded.
- **No Python/backend dependency change, no model/dataset download, no cloud call.** The
  backend was not modified in this phase.

## 3. Implementation

### 3.1 Project and manifest

- `android-app/` Gradle Kotlin DSL project (`settings.gradle.kts`, root `build.gradle.kts`,
  `gradle.properties`, `app/build.gradle.kts`, `app/proguard-rules.pro`, wrapper files).
  `local.properties` points at the machine SDK and is git-ignored; `.gitignore` now also excludes
  `android-app/.kotlin/` alongside existing Android build/Gradle/APK ignores.
- `app/build.gradle.kts`: application id/namespace `com.supervision.ai`, `compileSdk=35`,
  `targetSdk=35`, `minSdk=26`, version `0.1.0` (versionCode 1), Compose enabled, Java 17 target.
- `AndroidManifest.xml`: `INTERNET`, `ACCESS_NETWORK_STATE`, `CAMERA`, `RECORD_AUDIO` only;
  `allowBackup=false`, `fullBackupContent=false`,
  `dataExtractionRules="@xml/data_extraction_rules"` (excludes cloud backup and device transfer
  for all app domains), cleartext base config for local LAN development
  (`res/xml/network_security_config.xml`, Phase 14 TLS work), launcher activity
  `MainActivity` with `adjustResize`.

### 3.2 Source layout (`android-app/app/src/main/java/com/supervision/ai/`)

| File | Responsibility |
|---|---|
| `MainActivity.kt` | Sets Compose content with the shared `AppViewModel`; no token in saved state. |
| `data/Models.kt` | URL origin validation/`normalizeBaseUrl`, `buildWsUrl`, DTOs (`HealthInfo`, `ServerStatus`, `ChatReply`, `ChatHistoryMessage`, `OcrResult`, `AsrResult`, `Observation`, `ObservationPage`, `MemorySearchResult`), JSON parsing and `ApiException`. |
| `data/SettingsStore.kt` | App-private SharedPreferences for server URL, API token and a locally generated session id (8-char suffix); clear-token support. |
| `data/ApiClient.kt` | Authenticated OkHttp REST client: `/health`, `/api/v1/status`, chat, chat session history, OCR/ASR/TTS multipart/JSON submit + job polling (`/api/v1/jobs/{id}` with backoff and terminal error mapping), memory save/list/count/search/delete, FastAPI error-envelope parsing. Token only in `Authorization: Bearer`. |
| `data/ChatSocket.kt` | Authenticated `/ws/chat` client: protocol-1 `hello`/`reply`/`error`, header auth, generation-guarded reconnects with 1–30 s backoff, explicit disconnect. |
| `audio/WavFormat.kt` | 44-byte RIFF/WAVE PCM16 header builder/wrapper. |
| `audio/WavRecorder.kt` | `AudioRecord.Builder` with `VOICE_RECOGNITION`, 16 kHz mono PCM16, max 30 s, returns WAV bytes or null. |
| `audio/WavPlayer.kt` | Writes TTS WAV to app cache temp file, plays with `MediaPlayer`, completion callback, stop/cleanup. |
| `ui/AppViewModel.kt` | App-wide state flows and actions: connection settings/test, socket lifecycle, 60 s WS reply timeout, camera OCR, explicit save, chat/REST fallback, chat history load, voice record/transcribe, TTS play/stop, memory refresh/search/delete; changing endpoint/token resets remote state; cancels jobs and stops audio in `onCleared`. |
| `ui/SuperVisionApp.kt` | Material 3 scaffold, connection-status chip, four bottom tabs (Camera/Chat/Memory/Settings), Bengali/English resources. |
| `ui/CameraScreen.kt` | Runtime camera permission, CameraX preview + `ImageCapture` JPEG, explicit **Read text** and **Save to memory** confirmation dialog; OCR result/error display. |
| `ui/ChatScreen.kt` | Message list with route/latency/LLM/uncertainty metadata from server, input, send, mic record/stop + transcribing state, TTS buttons, reconnect/error banner. |
| `ui/MemoryScreen.kt` | Observation list, total count, search field, uncertainty/threshold note, delete confirmation dialog. |
| `ui/SettingsScreen.kt` | URL/token fields using `remember` (not saved instance state), reveal toggle, Save & test, Clear token, WS state/session id, health/status cards and privacy note. |
| `ui/Formats.kt`, `ui/theme/Theme.kt` | Confidence/latency/timestamp formatting; Material 3 light/dark color schemes. |

### 3.3 Backend contracts used (unchanged, Phase 9/10)

- `GET /health` (public), `GET /api/v1/status` (auth), `POST /api/v1/chat`,
  `GET /api/v1/chat/sessions/{id}?limit=`, `WS /ws/chat`.
- `POST /api/v1/ocr`, `/asr`, `/tts` → `202` job handle + `GET /api/v1/jobs/{id}` polling;
  job `result` fields `text`, `engine`, `language`, `latency_ms`, `confidence`,
  `audio_duration_s`, `audio_wav_base64`.
- `GET /api/v1/memory/stats`, `GET /api/v1/memory/observations?limit=`,
  `POST /api/v1/memory/observations` (multipart `file`, `confidence`, `confirm=true`,
  `source`, optional `description`/`tags`), `POST /api/v1/memory/search`,
  `DELETE /api/v1/memory/observations/{id}?confirm=true`.

## 4. Verification performed

### 4.1 Reproducible harness

`ai-research/evaluation/run_phase11_android_client_check.py` refuses to overwrite an existing
output directory, removes stale Gradle outputs, runs `./gradlew assembleDebug testDebugUnitTest
lintDebug --no-daemon`, copies APK/test XML/lint reports/badging into the output directory,
starts an isolated `uvicorn backend.main:app` on `127.0.0.1` with an ephemeral port, a generated
API token and data under the output directory, runs the opt-in `LiveBackendContractTest` with
`SUPERVISION_LIVE_URL`/`SUPERVISION_LIVE_TOKEN`, stops the server, scans all saved artifacts for
the token (and `.env`/`.pgpass`), and compares a metadata-only fingerprint of the real user
visual-memory store before/after.

Final run: `uv run python ai-research/evaluation/run_phase11_android_client_check.py --out-dir
/mnt/supervision-ai/experiments/phase11` → **13/13 checks PASS**, `phase11_summary.json` /
`phase11_summary.md`, logs, test XML, lint reports and `artifacts/app-debug.apk` preserved.

> An initial harness attempt is preserved at
> `/mnt/supervision-ai/experiments/phase11_attempt1/`: all build/test/lint/live checks passed
> there, but the harness's APK-badging parser looked for `sdkVersion:` instead of `minSdkVersion:`
> and wrongly reported `min=None`. The parser was fixed and the full harness re-run cleanly into
> `/mnt/supervision-ai/experiments/phase11/`.

### 4.2 Measured results (`phase11_summary.json`)

| Check | Result |
|---|---|
| Gradle `assembleDebug testDebugUnitTest lintDebug` | exit 0, 11.7 s (warm Gradle cache; earlier cold runs ~65–100 s) |
| Normal JVM unit tests | **29 passed, 0 failed, 1 skipped, 30 total** (1.15 s reported): `ApiClientTest` 13, `ModelsTest` 7, `WavFormatTest` 3, `ChatSocketTest` 3, `FormatsTest` 3; `LiveBackendContractTest` skipped as intended without live env vars |
| Live backend contract (`LiveBackendContractTest`) | **1 passed, 0 failed, 0 skipped** (0.31 s test; 8.0 s Gradle run) against isolated `127.0.0.1:38145` uvicorn: health, status (`sqlite`, healthy, schema current), memory stats/list, wrong-token `401` without token echo, REST `hello` chat persisted (`quick_reply`, `llm_used=false`) + session history, WebSocket `hello`/chat/`reply` + persisted WS history |
| Android lint (`lintDebug`) | **0 errors, 11 warnings, 0 informational**: 10 `GradleDependency` (newer library versions available; versions are pinned deliberately) and 1 `InsecureBaseConfiguration` (cleartext HTTP allowed for local LAN dev, documented for Phase 14 TLS) |
| Debug APK | `app-debug.apk`, **19,390,191 bytes**, SHA-256 `fb03cb487ff8eb9cb8022c2df137ace7c2a01cf677aeb6f41b47ddf27c4e86fa`; package `com.supervision.ai`, versionName `0.1.0`, versionCode `1`, minSdk `26`, targetSdk `35`, default label `সুপার ভিশন এআই`, `-en` label `Super Vision AI` |
| APK permissions | `INTERNET`, `ACCESS_NETWORK_STATE`, `CAMERA`, `RECORD_AUDIO` (+ AndroidX-internal `com.supervision.ai.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`); no storage/media/location/contacts/SMS/phone permissions |
| Token/secret hygiene | generated API token absent from all saved logs/artifacts (APK binaries excluded from text scan); no `.env`/`.pgpass` copied |
| Real user visual-memory store | absent before and after (`exists=False, entries=0`, metadata fingerprint sha256 `5ad38304b535c298…` unchanged) |

### 4.3 What is covered by which tests

- **MockWebServer JVM tests (`ApiClientTest`, `ChatSocketTest`)**: exact request paths/headers,
  bearer auth, error envelopes (`401`/`422`/plain/invalid JSON), OCR/ASR/TTS job submit + polling
  + terminal failure mapping, memory save multipart fields + `confirm=true`/`source`, list/stats/
  search/delete, chat history parsing, WebSocket handshake header auth, `hello`, chat/reply,
  errors, invalid URL no-ops and disconnect behavior.
- **Pure JVM tests (`ModelsTest`, `WavFormatTest`, `FormatsTest`)**: URL normalization edge cases
  (trim, default scheme, reject paths/query/fragment/userinfo/port overflow), WS URL mapping,
  reply parsing, RIFF/WAVE header/payload fields, confidence/latency/time formatting.
- **Live contract (`LiveBackendContractTest`)**: real backend auth/status/persistence and real
  WebSocket protocol using the actual Android Kotlin client code on the JVM.

## 5. Limitations and known gaps

- **No emulator or physical-device runtime test.** CameraX preview/capture, runtime permission
  flows, `AudioRecord`, `MediaPlayer` TTS playback, Compose layout/accessibility, real Wi-Fi
  latency and the Samsung Galaxy S21+ experience were not run; they are unverified beyond
  compilation and lint. Installing an emulator/system image would require an additional download
  and explicit user approval.
- **Live tests do not cover real OCR/ASR/TTS/memory model calls through the phone client.**
  Those HTTP contracts are MockWebServer-tested; the backend's real OCR/ASR/TTS/memory behavior is
  covered by Phases 4–10 evaluations. A later integration phase should exercise them end-to-end
  from a device/emulator.
- **Memory screen is metadata-only** because the backend has no observation image-fetch endpoint;
  saved images cannot be previewed in the app. Bengali text memory search remains unsupported by
  the CLIP embedder, so the Memory search screen is labeled English/ASCII; Bengali memory
  questions go through Chat.
- **Cleartext HTTP** is permitted for local LAN development; the token and media are not
  encrypted until Phase 14 (TLS/reverse-proxy hardening). Use only a trusted local network and
  never expose the server port to the internet.
- **No offline mode**: without the PC server the client shows connection errors and cannot do
  OCR, ASR, TTS, chat or memory operations.
- Android lint still reports dependency-update warnings (pinned versions) and the expected
  cleartext warning; both are known, not suppressed.
- Backend remains local SQLite; PostgreSQL integration was deferred.

## 6. Files added/modified in this phase

- Added `android-app/` Gradle project, manifest/resources (Bengali + English, theme, launcher
  drawable, network security config, data extraction rules), Kotlin sources under
  `app/src/main/java/com/supervision/ai/` (`MainActivity`, `data/`, `audio/`, `ui/`), and JVM
  tests under `app/src/test/java/com/supervision/ai/` (`data/`, `audio/`, `ui/`).
- Added `android-app/README.md` (build/install/connect/screens/source/tests/limits).
- Added `ai-research/evaluation/run_phase11_android_client_check.py`.
- Removed placeholder `android-app/.gitkeep`; updated `.gitignore` to ignore
  `android-app/.kotlin/`.
- Updated docs: `README.md`, `AGENTS.md`, `documentation/README.md`, `tests/README.md`,
  `scripts/README.md`, `ai-research/README.md`, `backend/README.md`, and this report.
- **Not committed:** APK, Gradle/build outputs, `local.properties`, live evaluation data/artifacts
  (all remain under `/mnt/supervision-ai/experiments/phase11/`).

## 7. Recommended next phase

Phase 12 — System integration: run the real server and app together on the target phone/PC over
local Wi-Fi (requires user approval for any emulator/system image or device setup), verify
camera/OCR, microphone/ASR, TTS playback, chat and memory save/search/delete end-to-end, then add
integration tests and fix any device-specific issues before Phase 13 performance work and Phase
14 LAN/TLS/privacy hardening.
