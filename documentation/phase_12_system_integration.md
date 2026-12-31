# Phase 12 — System Integration Report (PC preflight + real Galaxy S21+ device session)

Date: 2026-12-31 · Status: **PC-side integration preflight 23/23 PASS; real Android device session
performed on the Samsung Galaxy S21+ (SM-G996U1, Android 14/API 34) against the live local LAN
server — end-to-end OCR, ASR, TTS, chat, memory, settings and reconnect paths exercised,
including real human speech through the phone microphone and TTS routed to the user's Bluetooth
earbuds. Open caveats: explicit confirmation of hearing the earbuds output by ear is pending,
real-speech ASR recognized only part of one utterance (known code-mixing limit), and
TalkBack/narration was not walked through. No application code changed in this phase.**

> **Scope and honesty note:** all numbers below were measured on this machine by
> `ai-research/evaluation/run_phase12_system_integration_check.py`
> (`phase12-pc-preflight-v2`, artifacts in `/mnt/supervision-ai/experiments/phase12_preflight_v2/`;
> the earlier v1 run with 20/20 checks is preserved in `/mnt/supervision-ai/experiments/phase12_preflight/`)
> and by an ADB-driven session on the physical phone against the user's live server on
> `0.0.0.0:8000` (artifacts and 37 token-free screenshots in
> `/mnt/supervision-ai/experiments/phase12_device/`). The harness uses an isolated `uvicorn`
> process, isolated data directory, ephemeral port and generated token; it never reads or writes
> the real user visual-memory store and calls no cloud API. The device session used the user's
> existing 2 saved observations plus one temporary test observation that was created and then
> deleted through the app's own confirm dialog. The token value is never printed in this report.

## 1. Objectives and outcome

| Phase 12 requirement | Outcome |
|---|---|
| Backend + Android contracts exercised with real local models (no phone needed) | **PASS 23/23** in `phase12-pc-preflight-v2` (10.9 s): health/auth/WS rejection, lazy services, OCR, Bengali+English TTS, 16 kHz WAV ASR round-trip, REST+WS chat + persistence, unknown-session 404, memory save/list/search/delete and secret/store hygiene — using app-exact requests (no optional `language` field, app's WAV format, blank memory description). |
| Real phone ↔ PC server on the local LAN | **PASS** — Samsung SM-G996U1 (Android 14) on Wi-Fi `192.168.0.101/24` reached the PC server at `192.168.0.104:8000` (`development`); WebSocket `/ws/chat` accepted, REST/status/history 200. |
| Camera → OCR on device | **PASS (pipeline)** — two live CameraX captures uploaded and OCR jobs succeeded (`easyocr`, `bn+en`, 3.7–4.5 s). Accuracy on real scenes is still the known Phase 4 limitation: a blurry switchboard close-up returned `"$"` at 19% confidence and an earlier cable/label scene returned garbled text; the clean synthetic label in preflight reads `"SUPER VISION 123"`. |
| Explicit save to visual memory + list/search/delete | **PASS** — Save to memory dialog wrote test observation `5fcfb1fd00c3418fa93906749c61ba26` (blank description, confidence 0.6, `source=android_camera`, tags `['camera']`, 3024×4032); English search `"lighter"` returned 2 matches (best displayed similarity 0.272) with similarity/unverified note, timestamps and confidence; confirmed delete removed only the test item. Final store: **count 2, image_files 2, image_bytes 33,911,256**; original observation IDs intact. |
| Chat: typed text, voice input, spoken replies | **PASS (pipeline) with caveats** — typed English `hello` and Bengali `হ্যালো` produced persisted quick replies over WS/REST; history reloaded after `force-stop`; assistant buttons triggered `shobdo_voice` TTS jobs (24 kHz WAV, 2.2 s / 3.26 s / 10.65 s) and `MediaPlayer` played to completion / stopped on demand. Audio follows the Android media route: with the user's **soundcore R50i Bluetooth earbuds** connected (the user's preferred route for outside noise) TTS plays to A2DP (`deviceId 6027`); with Bluetooth off it played to the phone speaker (`deviceId 3`). Mic recorded 5.5 s / 7.5 s / 7.5 s clips; later a **real human utterance** was captured (9.04 s, 16 kHz mono WAV) and recognized as `"হ্যালো হাওয়ার ইউ"` in 193 ms (`bangla_zipformer`), sent to chat → LLM reply in 3.51 s with the required disclaimer → TTS via earbuds. Recognition of the real utterance was partial/code-mixed (known Phase 5 limit); explicit ear confirmation of earbuds audio is pending. |
| Settings: Save & test, error paths, token hygiene | **PASS** — valid URL+token connects and shows DB `0002_audit`/schema current/queue counters/lazy services; cleared token → UI "Authentication required: send a bearer token." with server 401/403; wrong token → "Authentication failed: invalid token." with 401/403; unreachable port → "Cannot reach the local server (ConnectException)."; restoring the original config reconnects (WS accepted, 200 status/history). Token is app-private (`allowBackup=false`), absent from logcat, and not present in any saved screenshot/artifact (see §5 incident note). |
| Camera lifecycle / reconnect | **PASS** — HOME + relaunch resumed CameraX preview; Reconnect button opened a fresh WebSocket; background/foreground history and WS re-established. |
| Regression suite | **PASS** — `ruff check .` clean, `pytest -q` **274 passed** (1 `torch.jit.load` deprecation warning). |

## 2. PC-side preflight (`phase12-pc-preflight-v2`)

- Run: `.venv/bin/python ai-research/evaluation/run_phase12_system_integration_check.py --out-dir /mnt/supervision-ai/experiments/phase12_preflight_v2`
  (the script refuses to overwrite an existing output directory; v1 artifacts were kept).
- Environment: isolated `uvicorn backend.main:app` on `127.0.0.1:40497`, data under the output
  folder, generated 64-char token, `SUPERVISION_ENVIRONMENT=evaluation`; real local models from
  `/mnt/supervision-ai/models` linked read-only. Artifacts: `server_data/`, `logs/`,
  `artifacts/`, `predictions.jsonl`, `metrics.json`, `phase12_summary.{md,json}` (940 KB).
- Result: **23/23 checks PASS, 10.9 s**.

| Check | Result | Measured detail |
|---|---|---|
| isolated server healthy / public `/health` | PASS | `{"status":"ok","app":"Super Vision AI","version":"0.1.0","environment":"evaluation"}` |
| protected route rejects missing token | PASS | HTTP 401 |
| status: SQLite schema current + lazy services | PASS | `0002_audit`; all services `False` before use |
| OCR job (app-exact request, no `language`) | PASS | `easyocr`, `bn+en`, `"SUPER VISION 123"`, inference 838.0 ms |
| TTS Bengali request (no `language`) | PASS | `shobdo_voice`, 24 kHz mono PCM16 WAV, 2.155 s, 103,468 bytes |
| TTS English quick reply | PASS | `shobdo_voice`, 24 kHz, 3.264 s, 156,716 bytes |
| ASR job (app-style 16 kHz mono PCM16 WAV, no `language`) | PASS | `bangla_zipformer`, `bn`, 2.155 s input, text `হ্যালো আমি সুপার ভীষণ` |
| REST chat greeting + persistence | PASS | `quick_reply`, `llm_used=False`, 6.6 ms; user+assistant turns persisted |
| unknown chat session | PASS | `404 {"code":"session_not_found",...}` (client treats as empty history) |
| WebSocket `/ws/chat` hello + chat/reply | PASS | protocol 1 `hello`; reply persisted (114 chars), 14.4 ms |
| WebSocket without token | PASS | rejected, HTTP 403 |
| Memory save (no description, `tags=camera`, `source=android_camera`) | PASS | isolated store count 1 |
| Memory English search | PASS | best cosine similarity 0.230431, threshold 0.2, `uncertain=False`, 47.2 ms |
| Memory search uncertainty note + timestamp/confidence | PASS | non-calibrated similarity note present |
| Confirmed delete | PASS | deleted, count back to 0 |
| Services lazy-load then loaded | PASS | `memory/brain/ocr/asr/tts` all `True` after use |
| Job queue | PASS | 8 submitted / 8 succeeded / 0 failed, 1 worker |
| Real user store metadata fingerprint unchanged | PASS | `entries=6 sha256=54e9f54a15baf93e` before and after preflight |
| Token / secret hygiene | PASS | generated token absent from all artifacts; no `.env`/`.pgpass` copied |

## 3. Device session (Samsung Galaxy S21+ vs live PC server)

**Setup:** phone `RFCNC0EC0JL` / `SM_G996U1`, Android 14 (API 34), Wi-Fi `192.168.0.101/24`;
PC `192.168.0.104:8000` (`0.0.0.0` bind, `development`, SQLite `0002_audit`); installed debug APK
`com.supervision.ai 0.1.0` (SHA-256 `fb03cb48…e86fa`, Phase 11 build, unchanged). App-private prefs
hold `http://192.168.0.104:8000`, the 64-char `.env` token (no longer logged/printed) and session
`android-34e947af`. The earlier manual ADB entry had left 3 trailing spaces in the stored token;
the prefs were corrected to the exact token before this session (the app itself trims tokens on
Save & test, so this was a test-setup artifact, not an app bug).

| Device check | Result | Evidence |
|---|---|---|
| Launch + auto-connect | PASS | WS `/ws/chat` accepted, `/health` + `/api/v1/status` 200, header chip "Connected" |
| Settings → Save & test (valid) | PASS | "Connected to server", version 0.1.0 (development), DB `sqlite · 0002_audit · schema_current=true · ok=true`, queue counters, "Loaded services: memory, brain, ocr, asr, tts" |
| Settings → Clear token + Save & test | PASS | UI "Connection failed — Authentication required: send a bearer token."; server log 401 on status/history, 403 on WS handshake |
| Wrong token (prefs-injected, equivalent to UI entry) | PASS | UI "Authentication failed: invalid token."; server 401/403 |
| Server unreachable (URL port 8999) | PASS | UI "Cannot reach the local server (ConnectException)." |
| Restore original settings | PASS | WS accepted, status/history 200, Connected again |
| Chat typed English | PASS | `hello` → quick reply shown with `quick_reply · 7 ms`; server persisted both turns |
| Chat typed Bengali | PASS | `হ্যালো` → Bengali quick reply persisted and visible |
| Chat history after force-stop/relaunch | PASS | `GET /api/v1/chat/sessions/android-34e947af?limit=100` 200; prior turns restored in UI |
| Assistant TTS (quick reply) | PASS (pipeline) | job `job_4608005384cd45b3aeaa7287`, `shobdo_voice` 24 kHz; UI "Preparing audio…" → playing; logcat `MediaPlayer` created, `NuPlayer` played to completion and released; Stop button ended a second playback. Audibility confirmation by ear pending. |
| TTS routing: Bluetooth earbuds (follow-up) | PASS | soundcore R50i (`F4:B6:2D:A1:04:4D`) connected via A2DP; Bengali quick-reply TTS job `job_8d33b5df2c5b42a0bfb051bd` and LLM-reply TTS job `job_a8610a0192bc445eab6edab8` both showed `MediaPlayer state:started deviceId:6027` (A2DP, 24 kHz, usage accessibility); `dumpsys audio` STREAM_MUSIC `Devices: bt_a2dp(80)`. |
| Phone speaker route check (follow-up) | PASS (route) | With Bluetooth temporarily disabled, `dumpsys audio` showed `Devices: speaker(2)` and TTS job `job_7b2208fb179b458bbec1d071` played with `deviceId:3`; a simultaneous 7.48 s mic capture recognized only `"কষ্ট"` (fragment) because `VOICE_RECOGNITION` echo suppression overlaps speaker playback — not an accuracy measure. Bluetooth was restored ON with earbuds connected as the user prefers. |
| Mic record → ASR (automated clip, no speaker) | PASS (pipeline) / no human speech | 5.5 s recording, `POST /api/v1/asr` 202 → job `job_9ed29c417e1d4f8493fcee78` succeeded (`bangla_zipformer`, 136 ms, `text="বন।"`); recognized text inserted into input box; no human speech was present during this automated capture |
| Mic record → ASR (real human speech, follow-up) | PASS (pipeline) / partial recognition | 9.04 s recording → `POST /api/v1/asr` 202 → job `job_1fce6d2f3bc743b79eb7d29e` succeeded (`bangla_zipformer`, 193 ms, `text="হ্যালো হাওয়ার ইউ"`); recognized text appeared in the input box and was sent via WS by the user; real human voice through the phone mic is proven end-to-end. First word correct, remainder garbled/code-mixed (to confirm with user what was spoken). |
| Send ASR text → LLM reply → TTS | PASS (pipeline) with quality caveat | First automated clip: reply in 4.59 s (`llm_chat · LLM`) with disclaimer "No live visual input was supplied; this is general local-LLM output, not visual evidence."; content poor for the noisy 2-character input (`"বন (বাংলাদেশ) কেন্দ্রীয় রাজধানী…"` — factually wrong, known 0.8B limitation); TTS job `job_65035dd29ac7470a8a43ea59` (511,020 bytes, 10.645 s) played without error. Human-speech clip: reply in 3.51 s with the same disclaimer; LLM misread `"হাওয়ার ইউ"` as Europe (`"ইউরোপে কোনো স্থান বা দেশ…"` — known limitation); TTS job `job_a8610a0192bc445eab6edab8` played via earbuds. |
| Camera preview + OCR | PASS (pipeline) | Two live captures: job `job_b162337df4214b5bbbbf718d` (garbled text, conf 0.3855, 4.46 s) and job `job_5d17d6ecb277454fa21c68da` (`"$"`, conf 0.1948, 3.68 s) — both frames lacked legible text; app displayed text, engine, confidence, latency. |
| Save to memory (confirm dialog) | PASS | Dialog accepted → observation `5fcfb1fd00c3418fa93906749c61ba26`, `description=None`, confidence 0.6, `source=android_camera`, `tags=['camera']`, 3024×4032, timestamp `2026-12-31T11:39:59.891478Z`; list/stats refreshed (count 3) |
| Memory English search | PASS | Query `lighter` → `POST /api/v1/memory/search` 200; 2 results shown with similarity `0.272`, timestamps, confidence 100%, `#camera`, threshold/uncertainty note and Bengali-CLIP hint |
| Memory confirmed delete | PASS | Confirm dialog → `DELETE …/5fcfb1fd00c3418fa93906749c61ba26?confirm=true` 200; UI "Memory deleted"; stats back to count 2, image_files 2, image_bytes 33,911,256 |
| Original user observations preserved | PASS | IDs `14794b142284498ebed1d4ee78419f1e` and `4b748abbd9524ccdb657342028c3d6c4` still listed with description `Lighter ( brand : sunlight)`, stored PNGs (16,955,628 bytes each) untouched. Only `visual_memory.sqlite3`/`-wal` mtime changed from the temporary insert+delete. |
| Camera lifecycle | PASS | HOME + relaunch returned to live preview; capture and save still worked afterwards |
| Reconnect control | PASS | Tapping Reconnect created a new `/ws/chat` connection (accepted) |
| Crash / log hygiene | PASS | 0 `FATAL EXCEPTION` during the session; 0 token hits in the captured logcat buffer; token never in URL (`?token=` absent); prefs file `-rw-rw----` app-private |

## 4. Issues, fixes and observations

- **No backend or Android application code changes were required or made in Phase 12.** The
  existing Phase 9–11 implementation satisfied every integration contract tested on the PC and
  on the phone.
- **Test-setup fix (not app code):** the phone's stored API token had 3 trailing spaces from the
  earlier manual ADB entry; it was rewritten with the exact token via the app's private prefs
  (never printed) and confirmed with a token-hash prefix check.
- **Known model limits confirmed on device (not regressions):** EasyOCR on real phone frames with
  no/low-contrast text returns low-confidence junk; the local 0.8B LLM gives poor Bengali answers
  for a noisy 2-character ASR string (the UI correctly shows the general-output disclaimer and
  never claims visual evidence).
- **TTS default language** remains `bn` (Shobdo Voice handled both Bengali and English replies);
  Phase 6/11 behavior unchanged.
- **Audio output follows the Android media route (operational note):** while a Bluetooth earbuds
  device (here soundcore R50i) is connected, TTS plays to the earbuds and the phone speaker stays
  silent — this matches the user's preference for hearing replies through earbuds when outside
  noise is a concern. For speaker playback the user can disconnect Bluetooth or switch the media
  output; the app itself needs no change. During the follow-up test the media volume was raised
  for playback and later showed 6 (A2DP absolute-volume sync); Bluetooth was restored ON.
- **Saved images are PNG**: each 3024×4032 phone frame occupies ~17 MB in the visual-memory store
  (33.9 MB for 2 saved observations). Storage/retention policy remains user-controlled; no
  compaction was applied in this phase.

## 5. Security / privacy note

- During the bad-URL settings test, the token reveal toggle had been activated and one
  screenshot (`/tmp/opencode/phase12_settings_badurl.png`) captured the token field in plaintext.
  That file was deleted immediately and **never copied** into `/mnt/supervision-ai/experiments/`,
  git, or the docs. All 37 preserved screenshots were scanned byte-wise for the token (0 hits).
  **Recommendation:** rotate `SUPERVISION_API_TOKEN` in `.env` and update the phone's Settings
  token field once convenient.
- No token value appears in this report, in any committed file, in logcat, or in request URLs.
- The LAN server remains bound to `0.0.0.0:8000` for local-network device testing with the
  configured bearer token; `ufw` is inactive. Cleartext HTTP is for the trusted local LAN only
  (TLS is Phase 14).

## 6. Remaining gaps / not verified

1. **Audible TTS confirmation by ear** — playback pipeline and the A2DP earbuds route are verified
   (`MediaPlayer state:started`, `deviceId 6027`), but the user's explicit "I heard it in the
   earbuds" confirmation is still pending.
2. **Real speech ASR accuracy across varied speech** — one real human utterance was captured
   through the phone mic and recognized end-to-end (9.04 s → `"হ্যালো হাওয়ার ইউ"`, 193 ms), with
   partial/code-mixed accuracy; confirm the intended phrase with the user and test more sentences
   (pure Bengali and pure English) in Phase 15 validation.
3. **TalkBack / screen-reader accessibility** — UI nodes expose text/labels and touch targets
   responded to ADB taps, but a TalkBack walkthrough was not performed.
4. **OCR on real, clearly legible text** — only a clean synthetic label was read correctly
   (preflight); real phone frames tested so far had no legible text.
5. **Other devices / Android versions / network topologies** (cellular, VPN, AP isolation) and
   **TLS** are out of scope for this phase.

## 7. Files, commands and artifacts

- **Added (git):** `ai-research/evaluation/run_phase12_system_integration_check.py` (executable,
  868 lines, `phase12-pc-preflight-v2`; refuses to overwrite output dir; isolated server/data,
  real local models, app-exact requests, secret scan, real-store fingerprint; ruff clean).
- **Added (docs):** `documentation/phase_12_system_integration.md`; updated `README.md`,
  `CLAUDE.md`, `documentation/README.md`, `ai-research/README.md`.
- **Not modified:** backend, Android app, `.env` settings, database, real user observations
  (apart from the temporary test observation created and deleted via the app UI).
- **Commands:** `.venv/bin/python ai-research/evaluation/run_phase12_system_integration_check.py
  --out-dir /mnt/supervision-ai/experiments/phase12_preflight_v2`; device session via
  `adb shell input tap/text`, `adb exec-out screencap -p`, `adb logcat -d` and server log
  inspection; `.venv/bin/ruff check .`; `.venv/bin/pytest -q`.
- **Artifacts (outside git):**
  - `/mnt/supervision-ai/experiments/phase12_preflight/` — v1 PC preflight, 20/20 PASS (preserved).
  - `/mnt/supervision-ai/experiments/phase12_preflight_v2/` — v2 PC preflight, 23/23 PASS,
    summary/logs/generated media.
  - `/mnt/supervision-ai/experiments/phase12_device/` — `phase12_device_summary.json` and
    `screenshots/` (37 token-free PNGs, including earbuds-routing and human-speech mic captures).
  - `/mnt/supervision-ai/logs/local_server.log` — live LAN server request log.

## 8. Next steps

- **Phase 13:** real-time performance optimization (measured) per the `CLAUDE.md` roadmap
  (phone-independent work first).
- Optional user confirmations before/alongside Phase 13: confirm earbuds playback is audible,
  rotate the API token, and try TalkBack; broader real-speech ASR validation and final device
  checks move to Phase 15.
- **Phase 14 (privacy and security)** remains the place for TLS/HTTPS hardening before any
  network beyond the trusted local LAN.
