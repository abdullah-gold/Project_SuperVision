# ai-research

Research workspace for data preparation, experiments, training, and evaluation. Code
lives here in git; large data and weights stay on the NVMe disk under
`/mnt/supervision-ai` (symlinked as `ai-research/datasets` and `../models`).

| Folder | Purpose |
|---|---|
| `preprocessing/` | Manifest schema, hashing, audits, dataset builders/fetchers (see its README) |
| `training/` | Fine-tuning scripts and training configs (Phase 3+: `finetune_yolo_coco128.py`) |
| `evaluation/` | Detection/robustness/tracking benchmark runners + `analyze_phase3_results.py` (Phase 3); `run_ocr_eval.py` + `analyze_phase4_results.py` (Phase 4); `run_asr_eval.py` + `analyze_phase5_results.py` (Phase 5); `run_tts_eval.py` + `run_tts_roundtrip.py` + `analyze_phase6_results.py` (Phase 6); `run_visual_memory_eval.py` + `analyze_phase7_results.py` (Phase 7); `run_brain_eval.py` + `analyze_phase8_results.py` (Phase 8); `run_phase9_server_eval.py` + `analyze_phase9_results.py` (Phase 9); `run_phase10_database_storage_eval.py` + `analyze_phase10_results.py` (Phase 10); `run_phase11_android_client_check.py` (Phase 11: Gradle build/JVM/lint + isolated live backend contract check); `run_phase12_system_integration_check.py` (Phase 12: app-exact PC-side integration preflight against an isolated real `uvicorn` + real local models; device session run separately via ADB) |
| `tracking/` | ByteTrack wrapper, IoU/centroid baselines, CLEAR-MOT metrics, `AlertGate` (Phase 3) |
| `experiments/` | Run logs and notes for individual experiments (not bulk checkpoints) |
| `notebooks/` | Exploratory notebooks only; reproducible code moves into scripts (`phase3_computer_vision_eval.ipynb`, `phase4_ocr_eval.ipynb`, `phase5_asr_eval.ipynb`, `phase6_tts_eval.ipynb`, `phase7_visual_memory_eval.ipynb`, `phase8_brain_eval.ipynb`, `phase9_backend_server_eval.ipynb`, `phase10_database_storage_eval.ipynb`) |
| `datasets/` | Symlink to `/mnt/supervision-ai/datasets` (git-ignored) |

Rules:

- Never commit datasets, model weights, experiment outputs, or private captures.
- Every result must come from an executed script with recorded metrics and environment.
- Only evaluation splits (COCO val, Open Images val subset, FLEURS bn test, FLEURS en
  test, LibriSpeech dummy smoke set, BanglaWild) and tiny synthetic OCR/speech sets are
  present so far; do
  not train/fine-tune on eval splits. BanglaWild is CC-BY-NC-4.0 and evaluation-only;
  the synthetic TTS sets are pipeline checks, not real-world evidence. Phase 6 TTS
  evaluations use the repo seed-phrase prompt files (63 bn / 59 en / 40 mix) and save
  synthesized WAVs under `/mnt/supervision-ai/experiments/phase6/`; MMS-TTS weights are
  CC-BY-NC-4.0 and round-trip WER is only an intelligibility proxy, not MOS. Phase 7
  visual-memory evaluation reuses existing COCO val2017 images (no download) in an
  evaluation-only store under `/mnt/supervision-ai/experiments/phase7/` (never the real
  user store); relevance is a COCO class-membership/overlap proxy, and CLIP ViT-B/32
  Bengali text search is measured as unsupported (English-only text encoder). Phase 8
  brain evaluation uses local Ollama `qwen3.5:0.8b` (loopback only, no cloud calls) on a
  56-image existing-COCO evaluation store under
  `/mnt/supervision-ai/experiments/phase8/` (real user store untouched); it reports
  measured model limits (flaky English tool calls, poor out-of-lexicon Bengali
  translation, weak Bengali chat/multi-turn recall, weak OOD flag at threshold 0.20).
  No datasets were downloaded in Phase 8. Phase 9 API/server evaluation launches real
  local `uvicorn` subprocesses on `127.0.0.1` (main, guard, no-token dev-mode) with
  isolated data dirs under `/mnt/supervision-ai/experiments/phase9/` and the real
  local EasyOCR/Bangla Zipformer/Shobdo Voice/CLIP models plus loopback Ollama
  `qwen3.5:0.8b`; it downloads nothing, makes no cloud call, never touches the real
  user store, and its independent analyzer recomputes counts/latency/jobs/signature/
  code hash/TTS WAV and secret checks. Measured caveats: 0.8B Bengali general chat
  was factually wrong, held-out dog image search's top-1 was a cat (dog in top-3),
  and jobs were in-memory only in Phase 9. Phase 10 database/storage evaluation launches
  real local `uvicorn` subprocesses (main, restart on the same data dir, retention days=1,
  quota 1-byte) plus real `python -m backend.database` CLI and standalone Alembic commands
  against isolated data dirs under `/mnt/supervision-ai/experiments/phase10/`; it uses the
  existing local CLIP weights for two synthetic observations and generated chat text, makes
  no cloud call/download, never touches the real user visual-memory store, and the
  independent analyzer re-verifies counts/latency/signature/code hash, SQLite integrity/
  counts, backup manifests/hashes, restore/retention/quota disk facts, server logs,
  secrets and the real-user-store fingerprint (92/92 cases, 0 verification errors).
  Phase 11 Android verification runs the Gradle wrapper (`assembleDebug`,
  `testDebugUnitTest`, `lintDebug`) and an opt-in JVM contract test against an isolated
  loopback `uvicorn` with generated token/data under
  `/mnt/supervision-ai/experiments/phase11/`; artifacts (APK, JUnit XML, lint reports,
  logs, summary) are preserved there, no cloud call/download occurs, and the real user
  visual-memory store fingerprint is unchanged. It does not run an emulator/device, so
  CameraX/mic/speaker/Compose runtime behavior is not covered.
  Phase 12 system-integration preflight
  (`run_phase12_system_integration_check.py`, `phase12-pc-preflight-v2`) launches an
  isolated `uvicorn` on an ephemeral loopback port with isolated data and a generated token
  under `/mnt/supervision-ai/experiments/phase12_preflight_v2/`, links the local models
  read-only, and runs 23 checks with the exact payloads the Android app sends (no optional
  `language`, 16 kHz mono PCM16 WAV, blank memory description): OCR, Bengali+English TTS,
  ASR round-trip, REST/WS chat + persistence + unknown-session 404, WS auth rejection,
  isolated memory save/list/search/delete, lazy services, token scan and real-store
  fingerprint (23/23 passed; 940 KB artifacts). A separate manual ADB session on the
  physical Galaxy S21+ against the live LAN server exercised the device pipeline (camera
  OCR, mic ASR, TTS playback, chat/history, memory save/search/delete, settings error
  paths); screenshots and `phase12_device_summary.json` are kept under
  `/mnt/supervision-ai/experiments/phase12_device/`. Follow-up device checks confirmed TTS
  routing to the connected Bluetooth earbuds (A2DP `deviceId 6027`) and to the phone speaker
  (`deviceId 3`) with Bluetooth off, and captured one real human utterance via the phone mic
  (9.04 s → `"হ্যালো হাওয়ার ইউ"`, 193 ms, partial/code-mixed) through chat to TTS. No cloud
  call or download occurs; explicit ear confirmation of earbuds audio, a TalkBack walkthrough
  and broader real-speech ASR validation remain to be done.
  Phase 13 performance evaluation (`run_phase13_performance_eval.py`,
  `phase13-performance-eval-v1`) runs an identical real-model workload against three isolated
  servers (baseline CPU/no-draft, GPU/full-decode, optimized GPU+JPEG-draft) with a synthetic
  12.1 MP label JPEG, a 16 kHz FLEURS Bengali clip, short/long Bengali TTS, WS rapid/LLM chat
  (Ollama model unloaded before the cold call), 12 MP memory save/search/delete, a local
  decode microbenchmark, VRAM sampling and server RSS. Artifacts are preserved under
  `/mnt/supervision-ai/experiments/phase13/` (43/43 checks PASS, OCR warm e2e 4,270 → 964 ms,
  engine 4,046 → 725 ms, decode+resize 164.8 → 56.8 ms, identical OCR text, real user store
  fingerprint unchanged, generated token absent); no cloud call/download occurs.
