# Super Vision AI — Android client (Phase 11)

Bengali-first Android client for the local **Super Vision AI** PC server. The phone is
only the camera, microphone, speaker and UI: OCR, ASR, TTS, chat, visual memory and all
AI inference stay on the Ubuntu PC and are reached over authenticated local HTTPS and
WSS (TLS, with the public local CA bundled in the app as of Phase 14). No cloud endpoint
is configured, cleartext HTTP is blocked, and no image/audio is sent anywhere except the
local/LAN server URL the user enters.

## Stack

- Kotlin `2.1.10`, Jetpack Compose (BOM `2025.03.01`, Material 3), AGP `8.9.3`,
  Gradle `8.11.1`, JDK 17, `compileSdk`/`targetSdk` 35, `minSdk` 26.
- CameraX `1.4.1` preview + JPEG capture, OkHttp `4.12.0` REST + WebSocket, Android
  `AudioRecord` (16 kHz mono PCM16 WAV, max 30 s) and `MediaPlayer` for TTS WAV playback.
- Default UI strings are Bengali (`res/values/strings.xml`); English is in
  `res/values-en/strings.xml` and follows the device language.

## Build and install

The Android SDK is expected at `$HOME/Android/Sdk` (platform `android-35`,
`build-tools;35.0.0`); `local.properties` is machine-specific and git-ignored.

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
cd android-app
./gradlew assembleDebug testDebugUnitTest lintDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The APK is written to `app/build/outputs/apk/debug/app-debug.apk` and is not tracked.

## Connect the phone

1. Generate the local CA/server certificate once on the PC (re-run when the LAN IP
   changes; `--force-ca` requires rebuilding this APK because the bundled public CA
   changes):
   `./scripts/generate_tls_certs.sh --lan-ip <PC-LAN-IP>`. It writes
   `/mnt/supervision-ai/certs/{ca,server}.crt` + keys (mode 600) and copies only the
   public CA to `app/src/main/res/raw/supervision_local_ca.pem`. Set
   `SUPERVISION_PORT=8443`, `SUPERVISION_SSL_CERTFILE=/mnt/supervision-ai/certs/server.crt`,
   `SUPERVISION_SSL_KEYFILE=/mnt/supervision-ai/certs/server.key` in `.env`, then start the
   PC server on the same trusted Wi-Fi/LAN. The deployed setup runs the server as the
   enabled systemd user service `supervision-ai.service` with `SUPERVISION_HOST=0.0.0.0`
   (`./scripts/install_user_service.sh`; manual alternative
   `SUPERVISION_HOST=0.0.0.0 ./scripts/run_server.sh`). Never expose port 8443 to the
   internet; a firewall restricting it to the LAN is recommended (see
   `../documentation/phase_14_privacy_security.md` and
   `../documentation/phase_16_final_docs_deployment.md`; UFW was not applied
   automatically).
2. Put the PC's LAN IP and the current API token from `.env` into the app's **Settings**
   tab: `https://<PC-LAN-IP>:8443` (an emulator can use the default
   `https://10.0.2.2:8443`), then tap **Save & test**. `/health` is public; the test
   also calls `/api/v1/status` with `Authorization: Bearer <token>`. The UI rejects
   non-HTTPS URLs and non-local/LAN hosts (only loopback, private IPv4/IPv6, `.local`/
   `.lan`/`.home`/`.internal` or single-label LAN hostnames are accepted). The live token
   was rotated in Phase 14 — update the token in Settings before testing.
3. The app never prints or logs the token or puts it in a WebSocket URL. It is stored
   in app-private SharedPreferences, excluded from Android backup (`allowBackup=false`),
   and is never placed in saved-instance-state state.

## Screens

| Tab | What it does |
|---|---|
| **Camera (ক্যামেরা)** | CameraX preview; one explicit capture sends the JPEG to `/api/v1/ocr` (multipart `file`), polls `/api/v1/jobs/{id}` and displays OCR text, engine, confidence and latency. **Save to memory** opens a confirmation dialog (confidence slider + optional description) and posts the selected frame to `/api/v1/memory/observations` with `confirm=true`; routine frames are never saved or uploaded. |
| **Chat (চ্যাট)** | WebSocket `/ws/chat` (protocol 1) with bearer header, automatic bounded reconnect (1–30 s backoff) and REST `/api/v1/chat` fallback when the socket is not connected. Restores persisted session history via `/api/v1/chat/sessions/{id}`. Mic button records a 30 s-max WAV, posts `/api/v1/asr`, and inserts the recognized text for review before sending. Assistant bubbles offer local TTS via `/api/v1/tts` and speaker playback; route/latency/LLM/uncertainty notes are shown only when supplied by the server. |
| **Memory (স্মৃতি)** | Lists saved observations (metadata only; the backend exposes no image-fetch endpoint, so there are no thumbnails), shows count/confidence/time/tags, English text search via `/api/v1/memory/search` with threshold/uncertainty note, and confirmed per-item delete (`?confirm=true`). Bengali memory questions belong in Chat. |
| **Settings (সেটিংস)** | Server URL, masked token with explicit reveal, Save & test, clear token, live WebSocket state, session id, and server info from `/health` + `/api/v1/status` (version, SQLite backend/revision/health, queue counters, instantiated services). |

## Source layout

```
app/src/main/java/com/supervision/ai/
├── MainActivity.kt
├── data/
│   ├── Models.kt          # URL normalization, WS URL, API DTOs + JSON parsing
│   ├── SettingsStore.kt   # private SharedPreferences (URL/token/session id)
│   ├── ApiClient.kt       # authenticated REST + job polling + error mapping
│   └── ChatSocket.kt      # reconnecting /ws/chat client
├── audio/
│   ├── WavFormat.kt       # 44-byte PCM16 RIFF/WAVE header
│   ├── WavRecorder.kt     # AudioRecord capture (16 kHz mono, max 30 s)
│   └── WavPlayer.kt       # TTS WAV playback via speaker
└── ui/
    ├── AppViewModel.kt    # app state and actions
    ├── SuperVisionApp.kt  # scaffold, top bar connection chip, bottom tabs
    ├── CameraScreen.kt    # CameraX + OCR + explicit memory save
    ├── ChatScreen.kt      # messages, mic, REST/WS send, TTS controls
    ├── MemoryScreen.kt    # list, search, delete confirmation
    ├── SettingsScreen.kt  # URL/token, connection test, server info, privacy note
    ├── Formats.kt         # timestamp/percent/latency formatting
    └── theme/Theme.kt     # Material 3 light/dark color schemes
```

## Tests

JVM unit tests (no emulator or device required) live in `app/src/test/` and run with
`./gradlew testDebugUnitTest`:

- `ModelsTest` — URL origin validation/normalization (HTTPS default), HTTPS-only and local/LAN-only host rules, WS URL mapping, chat reply parsing.
- `WavFormatTest` — RIFF/WAVE header fields and payload wrapping.
- `FormatsTest` — confidence/latency/timestamp formatting.
- `ApiClientTest` — MockWebServer contract tests for `/health`, `/status`, chat, auth
  headers, error envelopes (`401`/`422`/plain/invalid JSON), OCR/ASR/TTS multipart/JSON
  job submit + polling + failure mapping, memory save/list/stats/search/delete and chat
  history. No real network or server is used.
- `ChatSocketTest` — MockWebServer WebSocket handshake header auth, hello, chat/reply,
  ping/error and disconnect behavior.
- `LiveBackendContractTest` — opt-in JVM smoke test against a real local backend when
  `SUPERVISION_LIVE_URL` and `SUPERVISION_LIVE_TOKEN` are set; skipped otherwise.

Example opt-in run against an isolated local server:

```bash
SUPERVISION_LIVE_URL=http://127.0.0.1:8765 SUPERVISION_LIVE_TOKEN=... \
  ./gradlew testDebugUnitTest --tests 'com.supervision.ai.data.LiveBackendContractTest'
```

## Privacy and current limits

- No cloud SDK, analytics, telemetry, ads or network endpoint other than the configured
  local/LAN server; `allowBackup=false`; cleartext HTTP is forbidden
  (`usesCleartextTraffic="false"` + `network_security_config.xml`
  `cleartextTrafficPermitted="false"` trusting system CAs plus the bundled local CA
  `@raw/supervision_local_ca`); Settings requires `https://` and a local/LAN host.
- Private keys for the local CA never enter the app or repository — only the public CA
  certificate is bundled. The TLS server leaf expiry (2029-04-04) can be renewed with
  `../scripts/generate_tls_certs.sh` without rebuilding the app as long as the CA is kept.
- Phase 14 unit tests/JVM build/lint succeeded (31 tests: 30 passed, 1 opt-in skipped;
  0 lint errors). The Phase 14 APK was installed and validated on the physical Galaxy
  S21+ in Phase 15 (HTTPS/WSS `https://192.168.0.104:8443`, rotated token, typed chat,
  real-mic ASR, TTS heard through `soundcore R50i` earbuds, camera OCR pipeline, memory
  save/search/delete, basic TalkBack, restart/reconnect). Verified APK + SHA-256 copy
  for local reinstall: `/mnt/supervision-ai/deploy/SuperVisionAI-0.1.0-debug.apk`; see
  `../documentation/phase_15_testing_validation.md` and
  `../documentation/phase_16_final_docs_deployment.md`.
- The app does not run detection/OCR/ASR/TTS/LLM models on the phone and does not request
  image storage or contacts permissions.
- Voice recording is capped at 30 seconds. The WAV is uploaded only when the user stops
  recording; it is not stored by the app.
- Device caveats carried forward: EasyOCR on curved/angled Bengali packaging is
  low-accuracy/partial; real code-mixed ASR and the 0.8B local LLM's Bengali chat quality
  are limited (the app shows server-supplied uncertainty/disclaimer notes); TalkBack was
  only basically checked. See `../documentation/phase_15_testing_validation.md`.
- No offline mode: without the PC server the app shows connection errors and cannot
  perform OCR, speech, chat or memory operations.
