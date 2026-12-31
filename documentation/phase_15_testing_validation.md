# Phase 15 — Testing and Validation Report (physical Galaxy S21+ against live HTTPS server)

Date: 2026-12-31 · Status: **PASS with documented model limitations.** The Phase 14 APK was
installed on the physical Samsung Galaxy S21+ (SM-G996U1, Android 14), configured for the
live local HTTPS/WSS server (`https://192.168.0.104:8443`, rotated token, bundled local CA),
and validated end-to-end: connection/settings, typed and real-voice chat, real-mic ASR,
TTS routed to and **heard in** the connected `soundcore R50i` Bluetooth earbuds, CameraX
OCR on real text, explicit visual-memory save/search/delete, basic TalkBack, and
restart/reconnect persistence. No application code changed in this phase; final results
are documentation and local artifacts only.

> **Scope and honesty note:** this session was run on the user's physical phone over ADB
> against the user's live LAN-only server (`development`, PID 27586, HTTPS `0.0.0.0:8443`,
> SQLite `0002_audit`). The real visual-memory store was used for one explicitly saved
> test observation that was then deleted through the app's confirm dialog; the user's two
> original observations remain unchanged. Token-free screenshots and a token-free
> `summary.json` are in `/mnt/supervision-ai/experiments/phase15_device/`. The token value
> is never printed here or stored in artifacts. The project remains private/personal;
> public deployment/showcase and firewall changes are intentionally deferred.

## 1. Objectives and outcome

| Phase 15 requirement | Outcome |
|---|---|
| Install Phase 14 APK, update Settings to HTTPS + rotated token | **PASS** — APK `com.supervision.ai 0.1.0` installed (`lastUpdateTime 2026-12-31 18:52:13`, sha256 `8df8baf27004…3d50`); app-private prefs updated to `https://192.168.0.104:8443` + rotated token (fingerprint `b10278961343`), verified by Settings **Save & test** → "Connected to server" and **Realtime connection: Connected**. |
| TLS-only / local-only settings validation on device | **PASS** — entering `http://192.168.0.104:8443` and Save & test → "Connection failed — HTTPS (TLS) is required for the server URL." (prefs unchanged); malformed URL → "Server URL is invalid."; HTTPS request to `example.com`/public hosts is rejected by `isLocalBaseUrl`, covered by Android unit tests (`ModelsTest`, 31 tests: 30 passed, 1 opt-in skipped). |
| Realtime chat + history persistence + reconnect | **PASS** — typed `hello` → quick reply in 6 ms; force-stop + relaunch auto-connected (`/health` 200, `/api/v1/status` 200, `/api/v1/chat/sessions/android-34e947af?limit=100` 200, WS `/ws/chat` accepted) and prior turns including the real-voice exchange were restored; **Reconnect** opened a fresh accepted WS. |
| Real microphone → ASR → reply | **PASS (pipeline) with quality caveat** — a 7.5 s real human utterance through the phone mic produced `POST /api/v1/asr` 202 → job `job_4b029cb7656249df99355cec` succeeded in 144.2 ms (`bangla_zipformer`, `bn`, decoded duration 7.5 s, RTF 0.0192) with text **`হ্যালো কে খবর`** inserted into the input box. Sent via the Send button → WS chat → `llm_chat` reply in 4.27 s with the required disclaimer. The local 0.8B reply content was unrelated/nonsensical (known Phase 8 limitation); no ground-truth transcript was recorded, so WER is not reported. |
| TTS through connected Bluetooth earbuds with explicit ear confirmation | **PASS** — `soundcore R50i` (`F4:B6:2D:A1:04:4D`) connected via A2DP (`bt_a2dp(80)`, `A2dpStateMachine: CONNECTED/Active`); Play speech on a quick reply → `POST /api/v1/tts` 202 → job `job_3cb33173742f4a828029d34b`, `MediaPlayer` started, logcat `A2dpStateMachine: started playing` / `BTAudioHalDeviceProxy: A2DP_SOFTWARE_ENCODING_DATAPATH ... STARTED`. The user explicitly confirmed **hearing the TTS in the earbuds** ("হ্যাঁ, শুনেছি"). Audio follows the Android media route; phone speaker stays silent while the earbuds are connected. |
| CameraX OCR on legible real text | **PASS (pipeline) with known accuracy limitation** — test 1 (earbuds case, no text) → 0% / 568 ms / "No text was detected in this image." Test 2 (angled real Bengali medicine tube, printed text) → EasyOCR `bn+en`, **39% confidence, 1.81 s**, returned garbled but partly real Bengali fragments (e.g. ব্যবহার, তাপনাত্রার, বাবস্থাপত্র, শুধুমাত্র) including the medicine name area; end-to-end capture→job→display works, accuracy on curved/angled Bengali packaging remains the known EasyOCR limitation. |
| Visual memory save / search / delete | **PASS** — OCR result → Save to memory dialog → `POST /api/v1/memory/observations` 200 created test observation `fbfc6f4cd52a4916a2f56ed9bb626bf4` (`description=None`, confidence 0.6, `#camera`, 2026-12-31 12:54:51 UTC). Memory tab listed it (total 3); English search `lighter` → `POST /api/v1/memory/search` 200, "Search results (2)" for the two original observations with the similarity/unverified note and timestamps; confirm-delete → `DELETE …/fbfc…?confirm=true` 200 removed only the test item. Final store: **count 2, images 2**, original IDs intact. |
| Basic TalkBack | **PASS (basic)** — TalkBack service enabled/bound with touch exploration; focusing app controls (Chat input focused with blue outline on screenshots) produced `SamsungTTS [Synthesize] … Caller[com.samsung.android.accessibility.talkback]` speech events; TalkBack was then disabled and accessibility settings restored (`enabled_accessibility_services=null`, `accessibility_enabled=0`). A full control-by-control spoken walkthrough was not performed. |
| Regression / hygiene | **PASS** — no app/backend code changed; earlier verification remains **291 pytest passed**, `ruff` clean, Android build/test/lint successful. During this session: 0 `FATAL EXCEPTION`, token absent from logcat, server log and all artifacts/screenshots, real store unchanged, server `/health` 200 on HTTPS `8443`, port `8000` closed. |

## 2. Setup

- Phone: `RFCNC0EC0JL` / `SM_G996U1`, Android 14 (API 34), Wi-Fi `192.168.0.101/24`;
  permissions `CAMERA` and `RECORD_AUDIO` granted; `soundcore R50i` paired and A2DP connected
  for the TTS test.
- APK: `android-app/app/build/outputs/apk/debug/app-debug.apk` (Phase 14 build, 0.1.0),
  sha256 `8df8baf27004515cf5c33e6501f4a73bdc9995094aecd7f6b2378d578cbe3d50`, installed via
  `adb -s RFCNC0EC0JL install -r` → `Success`.
- Server: live local server PID 27586, `scripts/run_server.sh` → `scripts/run_server.py`,
  HTTPS/WSS `0.0.0.0:8443`, local CA `/mnt/supervision-ai/certs/ca.crt`, environment
  `development`, DB `sqlite · 0002_audit · schema_current=true · ok=true`.
- App configuration: the old HTTP `:8000` URL and old token remained in app-private prefs
  after upgrade; ADB keyboard entry into the URL field was unreliable (appended instead of
  replacing), so the app-private `supervision_settings.xml` was rewritten with
  `https://192.168.0.104:8443` and the rotated token (never printed), then the app was
  relaunched and verified through the UI Settings **Save & test** button. This is a
  test-setup step, not an app defect.

## 3. Device session evidence

| Device check | Result | Evidence |
|---|---|---|
| Settings → Save & test | PASS | "Connected to server"; Server info version 0.1.0 (development), DB `sqlite · 0002_audit · schema_current=true · ok=true`, service queue counters 0, "Loaded services: -"; "Realtime connection: Connected"; header chip "Connected". |
| HTTP URL rejected | PASS | UI "Connection failed — HTTPS (TLS) is required for the server URL." for `http://192.168.0.104:8443` (screenshot `phase15_http_reject.png`). |
| Invalid/non-local URL | PASS (invalid on device; allow-list unit-tested) | Malformed URL → "Server URL is invalid."; `isLocalBaseUrl` rejects public hosts in `ModelsTest` (Phase 14). |
| Typed chat | PASS | `hello` → "Hello! I am Super Vision AI. What would you find or know? …" with `quick_reply · 6 ms`; persisted. |
| Force-stop + relaunch | PASS | Auto-connected; WS `/ws/chat` accepted, `/health` + `/api/v1/status` 200; Chat tab restored full history including `হ্যালো কে খবর` and the LLM reply; header "Connected". |
| Reconnect | PASS | Tap Reconnect → server log fresh `WebSocket /ws/chat [accepted]` + `/health` 200. |
| Mic recording → ASR job | PASS (pipeline) | Record voice started (UI icon `Stop recording`), ~5 s captured (job reported 7.5 s audio, 16 kHz mono WAV) → `POST /api/v1/asr` 202 → job `job_4b029cb7656249df99355cec`: engine `bangla_zipformer`, language `bn`, latency 144.229 ms, RTF 0.01923, text `হ্যালো কে খবর`, confidence null. Recognized text appeared in the chat input box. |
| ASR text → Send → LLM | PASS (pipeline) / content caveat | Reply in 4.27 s (`llm_chat · LLM`): "আপনি জানেন না, আমি এখন কোনো বার্ষিকী বা ছবি দেখা যাচ্ছি। আপনি কি আর কিছু জানতে চান?" plus disclaimer "No live visual input was supplied; this is general local-LLM output, not visual evidence." Content unrelated = known 0.8B limitation; no visual claim invented. |
| TTS quick reply → earbuds | PASS + ear confirmation | With `soundcore R50i` A2DP active: Play speech → `/api/v1/tts` 202 job `job_3cb33173742f4a828029d34b`; logcat `A2dpStateMachine: Connected: started playing`, `BTAudioHalDeviceProxy … state: STARTED`; `dumpsys audio` STREAM_MUSIC `Devices: bt_a2dp(80)`; user answered "হ্যাঁ, শুনেছি" for hearing "Hello! I am Super Vision AI…". |
| Camera OCR test 1 | PASS (no-text handling) | Frame of earbuds case: "No text was detected in this image.", `easyocr`, 0%, 568 ms. |
| Camera OCR test 2 | PASS (pipeline) / quality caveat | Real Bengali printed medicine tube at an angle: `easyocr`, confidence 39%, latency 1.81 s, garbled partial Bengali output (contains real words such as ব্যবহার, তাপনাত্রার, বাবস্থাপত্র, শুধুমাত্র). |
| Save to memory | PASS | OCR result → Save to memory dialog (confidence 60%) → Save → "Saved to memory · fbfc6f4cd52a4916a2f56ed9bb626bf4"; store count 3; image added. |
| Memory list/search/delete | PASS | List showed new test item + original 2; search `lighter` → "Search results (2)" with similarity note, timestamps, confidence 100%, `#camera`; confirm-delete removed only `fbfc…`, "Total memories: 2". |
| Original observations preserved | PASS | Final store: count 2, IDs `14794b142284498ebed1d4ee78419f1e` and `4b748abbd9524ccdb657342028c3d6c4`, descriptions `Lighter ( brand : sunlight)`, confidence 1.0, images 2 × 16,955,628 bytes. |
| TalkBack basic | PASS (basic) | Service `com.samsung.android.accessibility.talkback/com.samsung.android.marvin.talkback.TalkBackService` bound (`dumpsys accessibility`), touch exploration true; focus highlight and TalkBack TTS synthesis (caller `com.samsung.android.accessibility.talkback`) while swiping on Chat screen; then fully disabled and accessibility settings restored. |
| Crash/token hygiene | PASS | 0 `FATAL EXCEPTION`; token absent from logcat, `/mnt/supervision-ai/logs/local_server.log`, all saved screenshots and `summary.json`; app-private prefs only hold URL/token/session. |

## 4. Issues, fixes and observations

- **No app/backend code changed.** The Phase 14 APK and Phase 14 backend passed the
  physical-device validation; only prefs/setup and documentation were touched.
- **Setup fix (not app code):** the phone still had `http://192.168.0.104:8000` and the
  pre-rotation token from Phase 12, so it could not connect to the Phase 14 HTTPS server.
  App-private prefs were rewritten with the HTTPS URL + rotated token (never printed);
  Save & test then passed.
- **Known model limits confirmed on device:** EasyOCR struggles on curved/angled Bengali
  packaging (garbled low-confidence output); the 0.8B local LLM gave an unrelated Bengali
  reply to a short real-speech utterance, correctly accompanied by the "no live visual
  input" disclaimer. No fake visual claims were made.
- **ASR scope:** one real-human utterance (7.5 s) was recognized cleanly enough to send;
  no reference transcript was captured, so no WER/accuracy score is claimed. Real
  code-mixed/English accuracy remains a Phase 5 limitation.
- **TalkBack scope:** basic service/focus/TTS check only; not a full accessibility audit.
- **UFW:** intentionally not applied while the project remains private/LAN-only; Phase 14
  recommends LAN-only rules if the user later approves.
- **Public release/showcase:** deferred per user note (`just a project now`); nothing was
  exposed to the internet.

## 5. Final verification after session

- Live server: `curl --cacert /mnt/supervision-ai/certs/ca.crt https://127.0.0.1:8443/health`
  → `{"status":"ok","app":"Super Vision AI","version":"0.1.0","environment":"development"}`;
  listener only `0.0.0.0:8443` (port `8000` closed).
- Real visual-memory store: count 2, original IDs/images unchanged as listed above.
- Token-free artifacts: `/mnt/supervision-ai/experiments/phase15_device/` (9 screenshots +
  `summary.json`), confirmed token-absent.
- Regression baseline unchanged: 291 pytest passed, `ruff` clean, Android build/test/lint
  successful (31 tests: 30 passed, 1 opt-in skipped, 0 lint errors), `scripts/security_scan.py`
  ALL CHECKS PASSED.

## 6. Remaining items

1. Optional: if the user wants a cleaner OCR showcase, repeat Camera OCR on flat,
   well-lit printed English/Bengali text; model accuracy on difficult packaging is a
   known Phase 4 limitation and no code change was made.
2. Optional: apply UFW LAN-only rules for `8443` only if the user approves (project is
   private/personal; no public exposure now).
3. Phase 16 — final documentation/deployment for the private local setup (public showcase
   deferred until requested).
