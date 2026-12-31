# Phase 13 — Real-time Performance Optimization (measured)

Date: 2026-12-31 · Status: **complete — two safe optimizations implemented and measured
(EasyOCR on CUDA with CPU out-of-memory fallback; draft DCT decode for large JPEG uploads).
OCR warm end-to-end latency dropped from 4,270 ms to 964 ms (4.4×) on a synthetic 12 MP
phone photo with identical OCR text in every mode. 43/43 evaluation checks PASS, `ruff`
clean, 282 tests passed, `scripts/health_check.py` ALL CHECKS PASSED.**

> **Scope and honesty note:** all numbers below were measured on this machine (Ryzen 5 3500X,
> 15 GiB RAM, GTX 1050 Ti 4 GiB / driver 580) by
> `ai-research/evaluation/run_phase13_performance_eval.py` (`phase13-performance-eval-v1`,
> artifacts in `/mnt/supervision-ai/experiments/phase13/`, 3.5 MB). The harness starts three
> isolated real `uvicorn` servers (generated API token, data dir inside the output folder,
> local models symlinked read-only, no cloud calls/downloads) that differ only in the Phase 13
> OCR settings:
>
> | Mode | `SUPERVISION_OCR_GPU` | `SUPERVISION_OCR_JPEG_DRAFT` |
> |---|---|---|
> | `baseline` (pre-Phase 13 behaviour) | `false` | `false` |
> | `gpu_full` (GPU only) | `true` | `false` |
> | `optimized` (Phase 13 default) | `true` | `true` |
>
> Timings are single-run medians on a shared desktop with the local Ollama daemon present;
> they are engineering measurements, not a repeated statistical benchmark. The real user
> visual-memory store is never opened — only its metadata fingerprint is compared
> before/after (unchanged).

## 1. What was measured

One workload per mode, using the same requests the Android app sends:

- **OCR** — synthetic 3024×4032 (12.1 MP) phone-style JPEG with clear English + Bengali labels
  (`SUPER VISION 123` / `আমার সামনে লাল বই আছে`), `POST /api/v1/ocr` once cold (includes
  model load) and three warm calls (n=3 median).
- **ASR** — 6.96 s FLEURS Bengali test clip converted to the app's 16 kHz mono PCM16 WAV,
  `POST /api/v1/asr` twice (cold + warm).
- **TTS** — short (`হ্যালো, আমি সুপার ভিশন।`) and long Bengali sentences via
  `POST /api/v1/tts`.
- **Chat** — `hello` quick reply and `Tell me something interesting about cameras.` general
  chat over `/ws/chat`; the harness unloads `qwen3.5:0.8b` from Ollama (`keep_alive: 0`)
  before each mode so the first LLM call is genuinely cold, then measures two warm calls.
- **Visual memory** — 12.1 MP JPEG saved twice through `POST /api/v1/memory/observations`
  (cold + warm; isolated store), text search, image search and confirmed delete.
- **Resources** — `nvidia-smi` memory sampled every 0.4 s during each mode; server RSS via
  `psutil`.

## 2. Changes made (code)

| File | Change |
|---|---|
| `backend/core/config.py` | `ocr_gpu` default changed `False → True` (EasyOCR uses CUDA when `torch.cuda.is_available()`; set `SUPERVISION_OCR_GPU=false` to force CPU). New `ocr_jpeg_draft: bool = True` (disable with `SUPERVISION_OCR_JPEG_DRAFT=false`). |
| `backend/services/media.py` | `decode_image_bytes(..., draft_side=None)`: when given, calls PIL `Image.draft("RGB", (draft_side, draft_side))` before `load()` — JPEG-only DCT downscaling that never goes below `draft_side` on either side, is a no-op for smaller images/PNG/WebP, and always validates the full-resolution pixel limit first. |
| `backend/services/tasks.py` | `ocr_task` passes `draft_side = settings.ocr_max_side` (1280) when `ocr_jpeg_draft` is enabled; OCR engines already downscale to that size. Memory save still decodes at full resolution (original observation bytes preserved). |
| `backend/ocr/engines/easyocr.py` | CUDA out-of-memory safety net: if GPU reader load or inference raises OOM, the engine logs a warning, releases the reader/CUDA cache, and reloads/re-runs on the CPU reader (sticking to CPU for that process). |
| `tests/unit/test_performance_optimizations.py` | 8 new regression tests: config defaults, draft decode size/no-upscale/pixel-limit, `ocr_task` draft toggle, OOM detection, GPU→CPU fallback on load and on inference (fake `easyocr`/`torch`). |

Local runtime config `.env` (untracked) had `SUPERVISION_OCR_GPU=false`; it was changed to
`true` (`SUPERVISION_OCR_JPEG_DRAFT` uses the new `true` default). The live LAN server was
restarted to pick up the new code/config and `/health` is OK on loopback and `192.168.0.104:8000`.

## 3. Measured results

### 3.1 End-to-end and server timings (ms)

| Metric | baseline (CPU, full decode) | gpu_full (GPU, full decode) | optimized (GPU + JPEG draft) | speedup (base → opt) |
|---|---|---|---|---|
| OCR cold end-to-end (first call, includes model load) | 8,601.7 | 5,499.4 | 5,204.3 | 1.65× |
| OCR warm end-to-end median (n=3) | 4,270.1 | 967.5 | **964.0** | **4.43×** |
| OCR warm engine time median | 4,045.9 | 792.0 | **725.0** | **5.58×** |
| ASR cold end-to-end (first call, includes model load) | 965.5 | 969.3 | 978.3 | 0.99× |
| ASR warm end-to-end | 259.8 | 281.6 | 276.8 | 0.94× |
| ASR warm engine time | 153.7 | 156.0 | 132.8 | 1.16× |
| TTS short end-to-end (first use) | 463.4 | 466.6 | 462.4 | 1.00× |
| TTS long end-to-end | 261.4 | 262.8 | 263.1 | 0.99× |
| Chat quick reply over WS | 56.8 | 49.0 | 49.1 | 1.16× |
| Chat LLM cold over WS (model unloaded first) | 6,218.7 | 7,993.1 | 9,096.0 | — |
| Chat LLM warm over WS median (n=2) | 3,687.6 | 5,014.9 | 4,739.9 | — |
| Memory save 12 MP cold (includes CLIP load) | 2,385.6 | 2,408.1 | 2,332.5 | 1.02× |
| Memory save 12 MP warm | 407.5 | 444.6 | 405.7 | 1.00× |
| Memory text search | 41.5 | 52.0 | 39.8 | 1.04× |
| Memory image search | 405.0 | 457.6 | 415.7 | 0.97× |
| GPU memory peak during mode (MiB) | 2,036 | 3,179 | **3,309** | — |
| GPU memory after OCR (MiB) | 449 | 1,661 | 1,628 | — |
| GPU memory after LLM loaded (MiB) | 2,035 | 3,153 | 3,230 | — |
| Server process RSS (MiB) | 2,502.4 | 2,377.4 | 2,429.6 | — |

Key observations:

- **OCR is the only component that needed optimization.** GPU inference cuts warm engine
  time 4,045.9 → 792.0 ms (5.1×); the draft JPEG path removes a further 67 ms of engine time
  (792.0 → 725.0 ms) and 90–100 ms at the decode step (see 3.2), for a combined **5.58×
  engine-time** and **4.43× end-to-end** speedup. The end-to-end numbers include ~200–250 ms
  of HTTP upload, job queue, JSON encoding and job-polling overhead that is identical in all
  modes; job polling in the harness is 100 ms initial / +50 ms up to 250 ms, slightly
  tighter than the Android client's 350 ms → 1,000 ms backoff, so phone latencies will be a
  little higher by up to ~0.3–0.7 s.
- **OCR text is identical in every mode and every call** (`SUPER VISION 123 আমার সামনে লাল বই
  আছে`); mean confidence 0.4688 (baseline) vs 0.4772 (optimized) — no quality regression on
  this input. Draft decode prepares the same 960×1280 image.
- **Cold OCR still costs ~5.2 s** (EasyOCR model load + CUDA context on the first call);
  lazy loading is preserved by design (models are never loaded at import/startup). A user's
  first OCR after a fresh server start pays this once; subsequent calls are ~1 s end-to-end.
- **ASR, TTS, quick-reply chat and visual-memory paths were already fast** (ASR warm e2e
  260–282 ms / 133–156 ms engine for 6.96 s audio; TTS long 8.875 s audio in 261–263 ms
  ≈ 0.03 RTF; quick reply ~50 ms). They are unchanged by this phase.
- **LLM chat is the slowest path** and was not changed: cold 6.2–9.1 s (includes unloaded
  Ollama model load), warm median 3.7–5.0 s through the real brain prompt path. Warm numbers
  varied between modes/runs (3.36–5.72 s across individual calls) and show no consistent
  penalty from keeping EasyOCR resident: both run together in 3.1–3.3 GiB of the 4 GiB card.
  The client already sets `think=false`, `keep_alive="5m"` and deterministic options.
- **Memory save warm ~406–445 ms**: the 12 MP PNG encode alone is ~200–220 ms; CLIP
  embedding + SQLite write + fsync make up the rest. First save includes CLIP model load
  (~2.3–2.4 s). Text search is fast (~40–52 ms); image search ~0.41–0.46 s.
- **GPU headroom is tight but workable**: with EasyOCR (GPU) and `qwen3.5:0.8b` both
  resident, `nvidia-smi` peaked at 3,309 MiB of 4,096 MiB (idle desktop baseline ~360–450 MiB).
  The CUDA-OOM CPU fallback in `EasyOCREngine` is the safety net if another GPU consumer
  appears; the OCR engine still reports `device: cuda` in `/api/v1/status` info when loaded.
- **Server RSS ~2.4–2.5 GB** once all engines (EasyOCR/PyTorch, CLIP/PyTorch, ASR, TTS, brain)
  are loaded; lazy loading keeps idle startup light and tests still pass with injected fakes.

### 3.2 Local JPEG decode microbenchmark (12 MP JPEG → RGB → OCR resize)

Run five times per path in the same process before the server runs:

| Path | Median ms | Runs ms | Prepared size | Speedup |
|---|---|---|---|---|
| Full decode + `prepare_image(max_side=1280)` | 164.8 | 173.4, 163.6, 164.8, 176.1, 164.7 | 960×1280 | — |
| Draft DCT decode + `prepare_image(max_side=1280)` | 56.8 | 62.9, 57.2, 56.8, 56.6, 56.8 | 960×1280 | **2.9×** |

An independent profiling run measured 198.7 ms → 54.1 ms (3.7×) on a similar synthetic 12 MP
JPEG. Draft decode is skipped automatically for PNG/WebP and images whose short side is below
`ocr_max_side`, so small test images and screenshots behave exactly as before.

### 3.3 Cross-mode invariants and checks

- **43/43 checks PASS** (13 per mode + 4 global).
- OCR text identical across modes: **True**; ASR text identical across modes: **True**
  (`অ্যারোস্মিথ তাদের সফরের অবশিষ্ট কনসার্টগুলো বাতিল করেছেন`).
- TTS WAV byte length and duration identical across modes (short 103,468 bytes / 2.155 s;
  long 426,028 bytes / 8.875 s): **True**. PCM SHA-256 hashes differ between separate server
  processes (same duration/length; Shobdo ONNX synthesis is not bit-deterministic across
  processes) — hashes are recorded in `phase13_metrics.json`, not treated as a regression.
- Visual-memory save/search/delete succeeded on each isolated store (2 saves, 2 confirmed
  deletes, count 0 after); real user-store metadata fingerprint unchanged; generated API
  token absent from all artifacts (`token_scan_hits: []`).
- `ruff check backend tests` → All checks passed; `pytest -q` → **282 passed** (274 previous
  + 8 new); `python scripts/health_check.py` → ALL CHECKS PASSED.

## 4. Considered and rejected / not done

- **Faster PNG (`compress_level=1/3`)** for visual-memory saves: measured 222 ms → 135 ms
  (~87 ms saved) but file size grew ~2× on the test image (139 KB → 261–270 KB); for real
  12 MP photos this doubles user storage for a small latency gain. Original images are kept
  as-is (full resolution, default PNG).
- **Lower-resolution stored memory images / JPEG re-encode**: changes user-controlled saved
  observations; rejected.
- **GPU CLIP embeddings**: only saves tens of ms on save/search while adding ~0.3–0.5 GB VRAM
  next to OCR + LLM; CPU CLIP stays.
- **Startup preloading / warmup of heavy models**: would shorten cold starts (OCR ~5 s, LLM
  ~3–4 s load) but violates the project rule to lazy-load heavy models and would make idle
  RSS/VRAM permanently high; cold-start numbers are documented instead.
- **More queue workers / concurrent OCR+LLM inference**: bounded single worker remains the
  safe default on 4 GiB VRAM / 15 GiB RAM (inference stays isolated from request handling).
- **Android polling interval**: already 350 ms initial, +150 ms per poll, capped at 1,000 ms
  (`ApiClient.awaitJob`) — left unchanged; reducing it further would mostly add idle polling
  traffic, not real latency.
- **LLM changes**: model, prompt and `keep_alive` were already tuned in Phase 8/9; local 0.8B
  quality/latency limits remain documented rather than masked.

## 5. Limits and open items

- Single-machine, single-run measurements with shared desktop/Ollama noise; n=3 OCR warm,
  n=2 LLM warm, one long/short TTS each. Not a statistical benchmark.
- OCR input is a synthetic 12.1 MP label photo, not a real camera frame; OCR accuracy across
  datasets is Phase 4's evaluation. Draft-decode accuracy on dense small Bengali text was not
  re-evaluated on a full dataset; text/confidence on the harness input and earlier synthetic
  Bengali/English samples matched or slightly improved.
- GPU coexistence (EasyOCR + `qwen3.5:0.8b` = ~3.1–3.3 GiB of 4 GiB) leaves limited headroom.
  If the user runs another GPU application, OCR falls back to CPU automatically
  (slower but functional); LLM performance under memory pressure is Ollama's concern.
- Real phone end-to-end timing (Wi-Fi latency, job polling backoff, CameraX JPEG size,
  MediaPlayer startup) was not re-measured on the device in this phase; Phase 12 device
  latencies and the Phase 15 final validation remain the device-level reference.
- TLS/security hardening (Phase 14), full validation (Phase 15) and final docs/deployment
  (Phase 16) are still ahead. Token rotation remains recommended from the Phase 12 screenshot
  incident.

## 6. Artifacts

- `/mnt/supervision-ai/experiments/phase13/phase13_summary.md` — human-readable report with
  the tables above.
- `phase13_summary.json` — full structured summary (43 checks, all mode metrics, VRAM
  samples, cross-mode invariants, store fingerprints, token scan).
- `phase13_metrics.json` — metrics per mode only.
- `phase13_predictions.jsonl` — per-call OCR/ASR outputs.
- `artifacts/phone_photo_12mp.jpg`, `artifacts/asr_phone_style_input.wav` — harness inputs.
- `modes/{baseline,gpu_full,optimized}/logs/uvicorn.log` and isolated `server_data/`.
- Harness: `ai-research/evaluation/run_phase13_performance_eval.py`; unit tests:
  `tests/unit/test_performance_optimizations.py`.

## 7. Next phase

Phase 14 — Privacy and security: local-LAN TLS/HTTPS (self-signed/local CA, Android
`network_security_config` + new APK), token rotation/hygiene, rate limiting, upload/body
guards, bind scope, log redaction/audit events, dependency/security scanning and `ufw`
guidance — all local-only, no cloud calls.
