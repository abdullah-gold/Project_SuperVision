# Super Vision AI — Android client (Phase 11)

Bengali-first Android client for the local **Super Vision AI** PC server. The phone is
only the camera, microphone, speaker and UI: OCR, ASR, TTS, chat, visual memory and all
AI inference stay on the Ubuntu PC and are reached over authenticated local HTTP and
WebSocket. No cloud endpoint is configured and no image/audio is sent anywhere except
the server URL the user enters.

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

1. Start the PC server on the same trusted Wi-Fi/LAN. For a physical phone the server
   must listen on a LAN-reachable address, for example
   `SUPERVISION_HOST=0.0.0.0 ./scripts/run_server.sh`, with a firewall restricting port
   8000 to the local network. **LAN/TLS hardening is Phase 14**; until then plain HTTP
   carries the token and media, so use only a trusted local network and never expose
   the port to the internet.
2. Put the PC's LAN IP and the API token from `.env` into the app's **Settings** tab:
   `http://<PC-LAN-IP>:8000` (an emulator can use the default
   `http://10.0.2.2:8000`), then tap **Save & test**. `/health` is public; the test
   also calls `/api/v1/status` with `Authorization: Bearer <token>`.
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

- `ModelsTest` — URL origin validation/normalization, WS URL mapping, chat reply parsing.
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
  local server; `allowBackup=false`; cleartext HTTP is allowed only to support local LAN
  development and is documented for Phase 14 TLS/reverse-proxy hardening.
- The app does not run detection/OCR/ASR/TTS/LLM models on the phone and does not request
  image storage or contacts permissions.
- Voice recording is capped at 30 seconds. The WAV is uploaded only when the user stops
  recording; it is not stored by the app.
- Real-device/emulator UI, camera, microphone and speaker playback have not been run in
  this phase (no emulator/system image installed); see
  `../documentation/phase_11_android_client.md` for what was and was not verified.
- No offline mode: without the PC server the app shows connection errors and cannot
  perform OCR, speech, chat or memory operations.
