# Phase 6 — Text-to-Speech Report (Bengali + English + mixed)

Date: 2026-12-30 · Status: **five local CPU TTS engines implemented and evaluated on 162
synthetic Bengali/English/mixed seed phrases (810 engine×phrase pairs), with streaming
and barge-in probes and an ASR round-trip intelligibility proxy; guarded cloud TTS
adapters prepared but never called; no naturalness/MOS or human-listener evaluation;
no real phone playback test yet**

> **Scope and honesty note:** every number in this report was measured on this machine
> (GTX 1050 Ti 4 GiB kept free + 6-core Ryzen 5 3500X + 15 GiB RAM) with the scripts in
> `ai-research/evaluation/` and the engines in `backend/tts/`. Prompts are 162 short
> synthetic seed phrases reused from the OCR preprocessing lists — they are **not** a
> speech corpus and no human listener rated the output. Naturalness, prosody, voice
> similarity and listener preference were **not** measured; ASR round-trip WER/CER is
> only an intelligibility proxy and is confounded for code-mixed prompts. MMS-TTS
> weights are CC-BY-NC-4.0 (non-commercial); Piper bn voice card carries dataset
> obligations. No cloud TTS API was called (no keys were provided and cloud TTS is off
> by default). No model weights or datasets were trained/tuned on these prompts, and
> model-card numbers are not repeated as our results.

## 1. Objectives and outcome

| Phase 6 requirement | Outcome |
|---|---|
| Bengali TTS | 4 engines attempt Bengali: `shobdo_voice` (ONNX INT8, CPU, 24 kHz, default `bd_female`), `piper_bn` (`bn_BD-google-medium`, ONNX CPU, 22.05 kHz, speaker 0 of 16), `piper_en` (cross-lingual, Latin phonemiser), `mms_tts_bn` (VITS via Transformers, CPU, 16 kHz). Also `mms_tts_eng` is run on Bengali to document its script limitation (0/63) |
| English TTS | 4 engines attempt English: `piper_en` (`en_US-lessac-medium`, ONNX CPU, 22.05 kHz), `shobdo_voice` (supports en-US per metadata), `mms_tts_eng` (VITS, CPU, 16 kHz), `piper_bn` and `mms_tts_bn` (cross-lingual/single-script probes) |
| Bengali-English mixed | All 5 engines attempt the 40 code-mixed seed phrases (including English tokens/numbers in Bengali script), with explicit script-error counting |
| Clarity proxy | ASR round-trip on saved PCM16 WAVs: `bn` + `mix` → `bangla_zipformer` (CPU), `en` → `whisper_small` (CUDA INT8). **Not** a naturalness/MOS score; mixed round-trip is confounded by Phase 5 ASR code-mixing limits |
| Latency / resources | Median/p95/min/max synthesis latency, median/mean RTF, audio-seconds per wall-second, load time, peak CPU RSS (one engine per process), model size, native sample rate; no GPU context created |
| Streaming & interruption | Sentence/clause chunking (`split_text_for_tts`), `TTSService.stream` + `InterruptToken`/`InterruptibleStream`; probes for 3-sentence streaming, pre-cancel, cancel-after-first-chunk and in-flight cancel (barge-in during a non-preemptible neural synthesis call) |
| Audio sanity | Peak limit 0.95 applied before PCM16 export; peak/RMS/clipping/silence fraction per clip (objective only) |
| Optional cloud adapter | Guarded Google Cloud TTS / Azure AI Speech adapters in `backend/tts/cloud.py`; disabled by default, mocked-HTTP unit tests only, **never called live** |
| Reproducible pipeline | `run_tts_eval.py` (resumable JSONL + WAV export, config signatures), `run_tts_roundtrip.py` (resumable ASR proxy), `analyze_phase6_results.py`, `phase6_tts_eval.ipynb`, 14 new unit tests |

## 2. Environment and dependencies

- Hardware unchanged: GTX 1050 Ti 4 GiB (`sm_61`, Pascal, driver 580.196.07), 6C CPU,
  ~15 GiB RAM; PyTorch stayed pinned at `2.14.1+cu126` (verified by health check).
  All five TTS engines are **CPU-first** and ran with `device=cpu`, 4 threads; the GPU
  was left free for vision/OCR/English ASR.
- Python dependency added with `uv add`: **`piper-tts 1.9.3`** (MIT; also added its
  transitive `pathvalidate 3.3.1`). It brings the ONNX Runtime Piper inference API.
- Existing dependencies used: `transformers 5.27.1` + `torch 2.14.1+cu126` for MMS VITS
  (`VitsModel`/`AutoTokenizer`), `onnxruntime`, `scipy` (polyphase resampling),
  `soundfile` (WAV I/O), `numpy`, `psutil`, `httpx` (cloud adapters).
- Model weights stored on the NVMe data disk (not in git), under
  `/mnt/supervision-ai/models/tts/` (~434 MiB total including the sparse upstream clone):
  - `piper/bn_BD-google-medium/` — `bn_BD-google-medium.onnx` (73.2 MB) + `.onnx.json`
    + `MODEL_CARD` + `SHA256SUMS`; 16 speakers, 22.05 kHz, default inference settings
    `noise_scale=0.5, noise_w=0.333`, requires Piper >= 1.5.
  - `piper/en_US-lessac-medium.onnx/.json` (60.3 MB) + `MODEL_CARD`; 1 speaker, 22.05 kHz.
  - `mms_tts_ben/` and `mms_tts_eng/` — Hugging Face snapshots of
    `facebook/mms-tts-ben` and `facebook/mms-tts-eng` (138.5 MB each: `model.safetensors`,
    `config.json`, tokenizer files, `README.md`), 16 kHz VITS, CC-BY-NC-4.0.
  - `shobdo/upstream/` — sparse clone of `github.com/muhib-karim/shobdo` pinned to
    commit `db650b3f92f6af3b5e00f08e4392f2c08493b72f` (Apache-2.0) with the required
    `shobdo*` package dirs, plus `web/models/shobdo-voice-v2-pro-int8.onnx` (9.0 MB
    binary; 9.5 MB decimal) + `.json` sidecar + `LICENSE`. Not vendored into this repo.
  - Provenance: `SOURCES.json` written for `piper/`, `mms_tts_ben/`, `mms_tts_eng/`,
    `shobdo/`; `sha256sum` manifests written (`piper/bn_BD-google-medium/SHA256SUMS`,
    `mms_tts_*/SHA256SUMS`, `shobdo/SHA256SUMS`).
- Small model-weight downloads (no large dataset download was needed or made): Piper bn
  voice (~74 MB), MMS snapshots (~139 MB each), Shobdo sparse clone + 9.5 MB model
  (~22 MB total). Files live outside git on `/mnt/supervision-ai`.
- Licensing (verify before distribution/commercial use; not legal advice): `piper-tts`
  MIT; Piper bn voice is derived from OpenSLR 37 (CC-BY-SA 4.0) and CMU Indic (see
  `MODEL_CARD` — share-alike/attribution obligations); Piper en voice card on
  rhasspy/piper-voices; MMS-TTS weights **CC-BY-NC-4.0 (non-commercial)** with
  Transformers Apache-2.0; Shobdo repo/weights Apache-2.0.
- No model weight was trained or fine-tuned in Phase 6.

## 3. Evaluation data

| Prompt set | Count | Source | Use |
|---|---|---|---|
| `bn` | 63 | `ai-research/preprocessing/data/bn_seed_phrases.txt` (comments stripped) | Bengali synthesis + round-trip proxy |
| `en` | 59 | `ai-research/preprocessing/data/en_seed_phrases.txt` | English synthesis + round-trip proxy |
| `mix` | 40 | `ai-research/preprocessing/data/mix_seed_phrases.txt` | Bengali-English code-mixed synthesis + confounded round-trip check |

Total: 162 unique prompts (`bn_001…`, `en_001…`, `mix_001…`), 5 engines × 3 sets = 810
engine×phrase pairs. These are short synthetic prompt strings (navigation/signage/
assistant phrases, a few with digits and English terms), not human speech; they were
already in the repo from Phase 1/2 and no new dataset was downloaded. Streaming probes
use a separate synthetic 3-sentence mixed passage and one long Bengali sentence embedded
in `run_tts_eval.py`.

## 4. Protocol

### 4.1 Text preparation, audio post-processing and metrics

Implemented in `backend/tts/text.py` and `backend/tts/audio.py`:

1. `normalize_tts_text`: Unicode **NFC**, collapse whitespace runs to single spaces, strip.
2. Evaluation engine calls use the prompt lines **verbatim** after that collapse — no
   phonetic/number expansion, transliteration or language detection; engines receive the
   prompt text and the prompt's `language` field (`bn`, `en`, `bn+en`).
3. `split_text_for_tts` (streaming only): split after sentence punctuation `। ॥ ? ! . ;`
   first, then at comma/semicolon clauses, then whitespace; over-long tokens are
   hard-split; default `max_chars=180` (minimum 8); punctuation stays attached.
4. `finalize_audio`: mono float32, non-finite samples → 0, peak-normalise to at most
   `0.95` if needed (prevents 16-bit clipping; quiet clips untouched).
5. Saved WAV: native engine sample rate (Shobdo 24 kHz; Piper 22.05 kHz; MMS 16 kHz),
   mono PCM16 via `soundfile.write`. Round-trip ASR reloads via
   `backend.asr.audio.load_audio` (resamples to 16 kHz mono float32).
6. **Latency** = wall time around the engine's `synthesize()` call (excludes CSV/JSON
   bookkeeping and WAV writing; `wall_ms` in prediction rows includes post-processing).
   **RTF** = latency / synthesized audio duration (lower is faster; <1 is faster than
   real time). **Audio s / wall s** = throughput over the dataset run.
7. Each engine process loads once, performs one warm-up call (`হ্যালো` or `Hello`; can be
   disabled with `--no-warmup`) and then synthesizes all prompts in ascending manifest
   order. Peak RSS is the process high-water mark (`psutil`), one engine per process for
   clean attribution. No GPU context is created by TTS engines.

### 4.2 Engines and fixed configurations

Configurations were fixed before the full runs (speed 1.0; 4 CPU threads; one voice per
engine):

| Engine | Model / format | Language / voice | Device | Notes |
|---|---|---|---|---|
| `shobdo_voice` | `muhib-karim/shobdo` Voice v2 Pro INT8 ONNX, 9.0 MB, 24 kHz, 4 voices (`in_female`, `in_male`, `bd_female`, `bd_male`) | default `bd_female`; `speed=1.0` | CPU ONNX | Loaded from pinned upstream snapshot `db650b3f` via `sys.path`; `VoiceONNX.speak` |
| `piper_bn` | `bn_BD-google-medium` ONNX, 73.2 MB, 22.05 kHz, 16 speakers | speaker 0 (`bn_BD-google-medium:speaker0`), `speed=1.0` | CPU ONNX | `piper-tts 1.9.3`, `SynthesisConfig(speaker_id=0, length_scale=1.0, normalize_audio=True, volume=1.0)`; onnx path resolves flat or nested layout |
| `piper_en` | `en_US-lessac-medium` ONNX, 60.3 MB, 22.05 kHz, 1 speaker | single voice, `speed=1.0` | CPU ONNX | Same Piper class; `length_scale=1.0` |
| `mms_tts_bn` | `facebook/mms-tts-ben` VITS safetensors, 138.5 MB, 16 kHz | single speaker, fixed model speaking rate | CPU PyTorch | `VitsModel` + `AutoTokenizer`; `torch.manual_seed(0)` per call for reproducible sampling; unsupported script raises `TTSInputError` |
| `mms_tts_eng` | `facebook/mms-tts-eng` VITS safetensors, 138.5 MB, 16 kHz | single speaker, fixed model speaking rate | CPU PyTorch | Same MMS class; unsupported Bengali script raises `TTSInputError` |

### 4.3 ASR round-trip intelligibility proxy

`run_tts_roundtrip.py` reads the TTS prediction rows and saved WAVs for each
engine×dataset and transcribes each successful clip with a local Phase 5 ASR engine:

- `bn` and `mix` prompts → **`bangla_zipformer`** (CPU ONNX INT8, 4 threads,
  `modified_beam_search`, beam 4, 18 s chunk limit) — the best Phase 5 Bengali engine.
- `en` prompts → **`whisper_small`** (CUDA GTX 1050 Ti, CTranslate2 INT8, beam 5,
  temperature 0.0, `language=None` auto-detect, 4 CPU threads) — the only usable Phase 5
  English engine.
- Metrics reuse `backend.asr.evaluate_asr_pairs` with Phase 5 text normalisation (NFC,
  Bengali nukta precompose, remove ZWJ/ZWNJ/BOM/soft hyphen, delete punctuation/symbols
  while keeping digits, casefold, collapse spaces). WER is Levenshtein over normalised
  whitespace words; CER is over Unicode code points; exact match is strict normalised
  string equality. Micro pools edits over all prompts; macro averages per-utterance
  rates. WER/CER can exceed 100% with insertions.
- TTS script-error clips are **excluded** from WER/CER and counted separately (their
  count is reported in the round-trip table as `TTS err`). If an engine produced zero
  audio clips for a set (`mms_tts_eng` on `bn`), round-trip is not applicable and no
  round-trip file is created.
- **Caveat:** WER/CER include ASR errors and formatting mismatches (digits read as words
  like `১০৫` → `একশ পাঁচ`, spelling variants, English/Bengali script mixing). In
  particular Phase 5 already showed local ASR cannot transcribe code-mixed English
  inserts (Zipformer 80.49% WER on the synthetic mixed set), so the `mix` round-trip
  column is a pipeline sanity check, **not** a TTS clarity verdict. No naturalness, MOS,
  prosody or speaker-similarity rating was collected.

### 4.4 Streaming and interruption probes

Per engine, after the phrase sets (`max_chunk_chars=40` for the short streaming probe):

- **Streaming:** `TTSService.stream` on
  `"আপনার সামনে একটি সিঁড়ি আছে। Wi-Fi পাসওয়ার্ড 12345 জানতে হবে। দরজাটি বন্ধ আছে।"`
  → 3 sentence chunks; record chunks, `first_chunk_ms`, stream total, audio duration
  and wall time, or error.
- **Pre-cancel:** `stream.cancel()` before iteration → expect 0 chunks, cancelled=True,
  cancel latency measured from `cancel()` to iterator completion.
- **After-first-chunk cancel:** consume exactly one chunk, then call `cancel()`; record
  chunks yielded (1), first-chunk latency and cancel latency (next loop check should stop
  before another synthesis call).
- **In-flight cancel:** wrap the engine with a signalling proxy, stream one long Bengali
  sentence as a single chunk (`max_chunk_chars=400`), start consumption in a thread,
  wait until synthesis has started, call `stream.cancel()`, join the worker, record
  `hit_in_flight`, chunks yielded, `cancel_latency_ms` and the caller's wall join time.
  A single neural network call is not preemptible, so in-flight cancel discards the
  in-progress chunk and latency is bounded by one chunk's synthesis time. `mms_tts_eng`
  fails the mixed probe because the passage/chunks contain Bengali script.

## 5. Results

All results below are from `/mnt/supervision-ai/experiments/phase6/` (see also
`phase6_summary.json` / `phase6_summary.md` and the executed notebook).

### 5.1 Coverage and script errors

| Engine | Set | OK/Total | Error rate | Error types |
|---|---|---|---|---|
| Shobdo Voice v2 Pro INT8 | bn | 63/63 | 0.00% | — |
| Shobdo Voice v2 Pro INT8 | en | 59/59 | 0.00% | — |
| Shobdo Voice v2 Pro INT8 | mix | 40/40 | 0.00% | — |
| Piper bn_BD-google-medium | bn | 63/63 | 0.00% | — |
| Piper bn_BD-google-medium | en | 59/59 | 0.00% | — |
| Piper bn_BD-google-medium | mix | 40/40 | 0.00% | — |
| Piper en_US-lessac-medium | bn | 63/63 | 0.00% | — |
| Piper en_US-lessac-medium | en | 59/59 | 0.00% | — |
| Piper en_US-lessac-medium | mix | 40/40 | 0.00% | — |
| MMS-TTS Bengali (VITS) | bn | 63/63 | 0.00% | — |
| MMS-TTS Bengali (VITS) | en | 12/59 | 79.66% | TTSInputError×47 |
| MMS-TTS Bengali (VITS) | mix | 39/40 | 2.50% | TTSInputError×1 |
| MMS-TTS English (VITS) | bn | 0/63 | 100.00% | TTSInputError×63 |
| MMS-TTS English (VITS) | en | 59/59 | 0.00% | — |
| MMS-TTS English (VITS) | mix | 39/40 | 2.50% | TTSInputError×1 |

`shobdo_voice`, `piper_bn` and `piper_en` synthesized all 162/162 prompts with zero
errors. `mms_tts_bn`'s 12 "ok" English clips are degenerate short clips (0.13–0.70 s
for full prompts, RMS 0.0006–0.090, some near-silent) — see §5.4. `mms_tts_eng` produced
no Bengali audio at all. MMS errors are caught per phrase (`status: "error"` rows) and
reported, not hidden.

### 5.2 Synthesis latency, throughput and resources

| Engine | Set | Model | Load s | Median ms | p95 ms | Median RTF | Mean RTF | Audio s / wall s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| Shobdo Voice v2 Pro INT8 | bn | 9.0 MB | 0.26 | 17.8 | 28.5 | 0.013 | 0.013 | 75.4 | 123 |
| Shobdo Voice v2 Pro INT8 | en | 9.0 MB | 0.26 | 18.9 | 42.0 | 0.013 | 0.013 | 79.8 | 128 |
| Shobdo Voice v2 Pro INT8 | mix | 9.0 MB | 0.26 | 24.5 | 43.9 | 0.012 | 0.013 | 80.0 | 128 |
| Piper bn_BD-google-medium | bn | 73.2 MB | 0.30 | 61.4 | 112.0 | 0.050 | 0.051 | 19.6 | 241 |
| Piper bn_BD-google-medium | en | 73.2 MB | 0.30 | 58.2 | 114.2 | 0.051 | 0.052 | 19.1 | 244 |
| Piper bn_BD-google-medium | mix | 73.2 MB | 0.30 | 69.8 | 135.2 | 0.050 | 0.050 | 20.0 | 259 |
| Piper en_US-lessac-medium | bn | 60.3 MB | 0.33 | 54.3 | 97.2 | 0.056 | 0.056 | 18.3 | 228 |
| Piper en_US-lessac-medium | en | 60.3 MB | 0.33 | 49.1 | 165.5 | 0.050 | 0.059 | 17.1 | 234 |
| Piper en_US-lessac-medium | mix | 60.3 MB | 0.33 | 74.2 | 128.8 | 0.051 | 0.051 | 19.5 | 249 |
| MMS-TTS Bengali (VITS) | bn | 138.5 MB | 4.13 | 553.1 | 1131.9 | 0.378 | 0.413 | 2.5 | 1099 |
| MMS-TTS Bengali (VITS) | en | 138.5 MB | 4.13 | 333.1 | 548.0 | 0.868 | 0.923 | 1.3 | 1100 |
| MMS-TTS Bengali (VITS) | mix | 138.5 MB | 4.13 | 410.6 | 773.1 | 0.396 | 0.466 | 2.4 | 1100 |
| MMS-TTS English (VITS) | bn | — | — | — | — | — | — | — | — |
| MMS-TTS English (VITS) | en | 138.5 MB | 4.27 | 500.0 | 800.4 | 0.367 | 0.443 | 2.6 | 1051 |
| MMS-TTS English (VITS) | mix | 138.5 MB | 4.27 | 263.9 | 567.9 | 0.336 | 0.350 | 3.1 | 1056 |

Load time is in-process engine load measured during the evaluation run (includes model
file read and framework import warm-up per process); peak RSS is per-engine process
high-water mark. GPU memory: 0 MB (no CUDA context created; `gpu_memory` is null in all
TTS metric files).

### 5.3 Objective audio signal stats (not perceptual quality)

| Engine | Set | Clips | SR | Dur mean s | Dur min–max s | Peak max | RMS mean | Clip frac max | Silence mean |
|---|---|---|---|---|---|---|---|---|---|
| Shobdo Voice v2 Pro INT8 | bn | 63 | 24000 | 1.44 | 0.71–2.63 | 0.950 | 0.1018 | 0.0000 | 0.224 |
| Shobdo Voice v2 Pro INT8 | en | 59 | 24000 | 1.63 | 0.75–3.66 | 0.950 | 0.1084 | 0.0000 | 0.217 |
| Shobdo Voice v2 Pro INT8 | mix | 40 | 24000 | 2.10 | 1.14–3.75 | 0.950 | 0.1112 | 0.0000 | 0.186 |
| Piper bn_BD-google-medium | bn | 63 | 22050 | 1.28 | 0.78–1.93 | 0.950 | 0.1134 | 0.0000 | 0.456 |
| Piper bn_BD-google-medium | en | 59 | 22050 | 1.14 | 0.57–2.30 | 0.950 | 0.1203 | 0.0000 | 0.485 |
| Piper bn_BD-google-medium | mix | 40 | 22050 | 1.54 | 0.88–3.01 | 0.950 | 0.1235 | 0.0000 | 0.400 |
| Piper en_US-lessac-medium | bn | 63 | 22050 | 1.08 | 0.40–2.24 | 0.950 | 0.1657 | 0.0000 | 0.261 |
| Piper en_US-lessac-medium | en | 59 | 22050 | 1.09 | 0.52–2.86 | 0.950 | 0.1679 | 0.0000 | 0.224 |
| Piper en_US-lessac-medium | mix | 40 | 22050 | 1.52 | 0.78–3.32 | 0.950 | 0.1633 | 0.0000 | 0.186 |
| MMS-TTS Bengali (VITS) | bn | 63 | 16000 | 1.49 | 0.59–2.98 | 0.931 | 0.1252 | 0.0000 | 0.395 |
| MMS-TTS Bengali (VITS) | en | 12 | 16000 | 0.44 | 0.13–0.70 | 0.474 | 0.0306 | 0.0000 | 0.265 |
| MMS-TTS Bengali (VITS) | mix | 39 | 16000 | 1.04 | 0.13–1.95 | 0.937 | 0.1050 | 0.0000 | 0.323 |
| MMS-TTS English (VITS) | bn | 0 | — | — | — | — | — | — | — |
| MMS-TTS English (VITS) | en | 59 | 16000 | 1.30 | 0.22–2.18 | 0.939 | 0.1035 | 0.0000 | 0.265 |
| MMS-TTS English (VITS) | mix | 39 | 16000 | 0.94 | 0.22–2.24 | 0.900 | 0.0958 | 0.0000 | 0.208 |

Objective stats only: no clipping was detected anywhere (peak hard limit 0.95, clipping
fraction 0.0). Piper bn shows a higher silence fraction (~0.40–0.49 mean), consistent
with padding/pauses; this is not a quality judgement. `mms_tts_bn` English clips are
anomalously short/low-level (`dur mean 0.44 s`, `RMS 0.031`).

### 5.4 ASR round-trip intelligibility proxy (NOT naturalness/MOS)

Round-trip = synthesize prompt → transcribe with local Phase 5 ASR → WER/CER vs prompt.
TTS error clips excluded. `mix` is confounded by local ASR code-mixing limits.

| TTS engine | Set | ASR engine | Eval n | TTS err | micro WER | macro WER | micro CER | macro CER | exact | empty | per-utt WER med/p90/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shobdo Voice v2 Pro INT8 | bn | bangla_zipformer | 63 | 0 | 11.28% | 8.41% | 5.82% | 4.91% | 82.54% | 0.00% | 0.00% / 40.00% / 100.00% |
| Shobdo Voice v2 Pro INT8 | en | whisper_small | 59 | 0 | 63.50% | 62.57% | 32.88% | 33.56% | 30.51% | 0.00% | 50.00% / 150.00% / 200.00% |
| Shobdo Voice v2 Pro INT8 | mix | bangla_zipformer | 40 | 0 | 79.67% | 80.83% | 79.13% | 78.42% | 0.00% | 0.00% | 66.67% / 133.33% / 166.67% |
| Piper bn_BD-google-medium | bn | bangla_zipformer | 63 | 0 | 17.29% | 16.88% | 7.66% | 7.26% | 76.19% | 0.00% | 0.00% / 66.67% / 200.00% |
| Piper bn_BD-google-medium | en | whisper_small | 59 | 0 | 94.89% | 92.23% | 65.35% | 62.46% | 13.56% | 0.00% | 100.00% / 150.00% / 300.00% |
| Piper bn_BD-google-medium | mix | bangla_zipformer | 40 | 0 | 78.05% | 79.17% | 73.03% | 73.04% | 0.00% | 0.00% | 66.67% / 100.00% / 166.67% |
| Piper en_US-lessac-medium | bn | bangla_zipformer | 63 | 0 | 101.50% | 107.80% | 61.70% | 61.86% | 7.94% | 0.00% | 100.00% / 200.00% / 300.00% |
| Piper en_US-lessac-medium | en | whisper_small | 59 | 0 | 5.84% | 5.37% | 3.55% | 3.08% | 91.53% | 0.00% | 0.00% / 0.00% / 100.00% |
| Piper en_US-lessac-medium | mix | bangla_zipformer | 40 | 0 | 126.83% | 126.25% | 111.56% | 108.09% | 0.00% | 0.00% | 100.00% / 200.00% / 300.00% |
| MMS-TTS Bengali (VITS) | bn | bangla_zipformer | 63 | 0 | 45.11% | 57.57% | 23.26% | 32.72% | 34.92% | 0.00% | 50.00% / 100.00% / 200.00% |
| MMS-TTS Bengali (VITS) | en | whisper_small | 12 | 47 | 265.62% | 319.44% | 253.99% | 404.84% | 0.00% | 33.33% | 100.00% / 133.33% / 2700.00% |
| MMS-TTS Bengali (VITS) | mix | bangla_zipformer | 39 | 1 | 85.95% | 86.32% | 73.20% | 73.26% | 0.00% | 7.69% | 100.00% / 100.00% / 100.00% |
| MMS-TTS English (VITS) | bn | not applicable | 0 | 63 | — | — | — | — | — | — | — |
| MMS-TTS English (VITS) | en | whisper_small | 59 | 0 | 72.99% | 78.95% | 37.65% | 42.48% | 23.73% | 0.00% | 100.00% / 150.00% / 300.00% |
| MMS-TTS English (VITS) | mix | bangla_zipformer | 39 | 1 | 101.67% | 102.56% | 93.78% | 94.40% | 0.00% | 0.00% | 100.00% / 100.00% / 200.00% |

Selected worst examples (highest per-utterance WER; illustrative of failure modes, not a
random sample — full examples are in `phase6_summary.md` and the notebook):

| Set | TTS engine | Prompt | ASR transcription | WER |
|---|---|---|---|---|
| bn | Shobdo Voice | রসিদ | রশিদ | 100.00% |
| bn | Shobdo Voice | কক্ষ নম্বর ১০৫ | কক্ষ নম্বর একশ পাঁচ | 66.67% |
| bn | Piper bn | মোটরসাইকেল | মোটর সাইকেল | 200.00% |
| bn | Piper bn | সিঁড়ি | সে | 100.00% |
| en | Piper en | Use Stairs | You stares. | 100.00% |
| en | Piper en | Discount 20 Percent | Discal 20% | 66.67% |
| en | Shobdo Voice | Bank | Thank you. | 200.00% |
| en | MMS-TTS English | Hospital | past is all. | 300.00% |
| en | MMS-TTS Bengali | Floor 3 | "Thank you." ×27 | 2700.00% |
| mix | Shobdo Voice | Wi-Fi পাসওয়ার্ড 12345 | ঐশি পাসওয়ার্ড বারো হাজার তিনশো পঁয়তাল্লিশ | 166.67% |
| mix | Piper bn | Wi-Fi পাসওয়ার্ড 12345 | ওয়াইফা পাসওয়ার্ড বারহার তিনশো পঁয়তাল্লিশ। | 133.33% |
| mix | Piper en | Wi-Fi পাসওয়ার্ড 12345 | ওয়াই ফাইভ হাজর অট ওয়াজেন্ড থ্রি হান্ড্রেড ফোরি ফাইভ। | 300.00% |

Reading the round-trip numbers:

- **Bengali:** `shobdo_voice` has the best measured Bengali intelligibility proxy
  (11.28% micro WER / 5.82% CER / 82.54% exact), followed by `piper_bn` (17.29% /
  7.66% / 76.19%) and `mms_tts_bn` (45.11% / 23.26% / 34.92%). `piper_en` is not
  usable for Bengali (101.50% WER).
- **English:** `piper_en` is far ahead (5.84% micro WER / 3.55% CER / 91.53% exact);
  `shobdo_voice` (63.50% / 32.88% / 30.51%) and `mms_tts_eng` (72.99% / 37.65% /
  23.73%) are much worse on this proxy; `piper_bn` is not usable for English (94.89%).
  `mms_tts_bn`'s 12 clips are degenerate (265.62% WER; 33.33% empty transcriptions).
- **Mixed:** all engines fail exact match (0%); micro WER spans 78–127%. As Phase 5
  already showed local ASR loses code-mixed English inserts and digit/English spellings,
  this column cannot rank TTS clarity. The ordering (`piper_bn` 78.05% best, `piper_en`
  126.83% worst) is not a naturalness or mixed-speech quality verdict.

### 5.5 Streaming and interruption (barge-in) probes

| Engine | Streaming status | Chunks | First chunk ms | Stream total ms | Audio s | Wall ms | Error (if any) |
|---|---|---|---|---|---|---|---|
| Shobdo Voice v2 Pro INT8 | ok | 3 | 27.5 | 99.3 | 8.66 | 99.3 | — |
| Piper bn_BD-google-medium | ok | 3 | 106.4 | 347.8 | 7.01 | 347.8 | — |
| Piper en_US-lessac-medium | ok | 3 | 97.9 | 348.2 | 7.88 | 348.2 | — |
| MMS-TTS Bengali (VITS) | ok | 3 | 1190.5 | 3070.7 | 7.33 | 3070.7 | — |
| MMS-TTS English (VITS) | error | — | — | — | — | — | `mms_tts_eng cannot synthesize this text/script (ValueError)` |

| Engine | Pre-cancel status/chunks | Pre-cancel latency ms | After-1st status/chunks | After-1st first chunk ms | After-1st cancel latency ms | In-flight status | Hit in-flight | In-flight cancel latency ms | In-flight wall cancel ms |
|---|---|---|---|---|---|---|---|---|---|
| Shobdo Voice v2 Pro INT8 | ok/0 | 0.04 | ok/1 | 23.5 | 0.008 | ok | True | 181.4 | 181.4 |
| Piper bn_BD-google-medium | ok/0 | 0.04 | ok/1 | 86.4 | 0.009 | ok | True | 392.2 | 392.3 |
| Piper en_US-lessac-medium | ok/0 | 0.04 | ok/1 | 101.2 | 0.008 | ok | True | 429.8 | 429.9 |
| MMS-TTS Bengali (VITS) | ok/0 | 0.04 | ok/1 | 1092.8 | 0.011 | ok | True | 3386.4 | 3386.4 |
| MMS-TTS English (VITS) | ok/0 | 0.02 | error/— | — | — | error | False | 0.6 | 0.6 |

`cancel_latency_ms` is measured by `InterruptibleStream` from `cancel()` to iterator
completion; `wall_cancel_ms` adds the caller thread join overhead. Pre-cancel yields no
audio. Cancel after the first chunk stops before the next synthesis call (0.008–0.011
ms) and yields only the chunk already delivered. In-flight cancel hits during
synthesis for the four capable engines, discards the in-progress chunk, yields no
audio, and takes one chunk's non-preemptible synthesis time (Shobdo 181 ms, Piper bn
392 ms, Piper en 430 ms, MMS bn 3386 ms). `mms_tts_eng` fails the probes whose
sentences/clauses are Bengali (`TTSInputError`), hence error/False for after-first and
in-flight.

## 6. Known gaps and blockers

- **No naturalness / MOS / native-listener evaluation.** There is no human rating of
  pronunciation, prosody, emotion, voice pleasantness, intelligibility in noise or
  speaker similarity. ASR round-trip is a proxy only and inherits every Phase 5 ASR
  limitation (number/abbreviation/script formatting, spelling variants, code-mixing).
- **No real Bengali-English mixed speech/listening test.** All prompts are short
  synthetic seed phrases (162); mixed round-trip is confounded by local ASR (Phase 5).
  Long-form narration, multi-sentence paragraphs (beyond the 3-sentence probe), questions,
  SSML/pauses, numerals/units beyond seed phrases and Bengali dialect variation are
  unmeasured.
- **One voice per engine, speed fixed at 1.0.** Shobdo `bd_female` only (other three
  Shobdo voices untested); Piper bn speaker 0 of 16 (other speakers untested); Piper en
  and both MMS models single-speaker; no speed/pitch/volume sweep; no seed sweep for
  stochastic MMS (fixed seed 0 per call for reproducibility).
- **No real phone playback / LAN audio path.** No Galaxy S21+ speaker, Bluetooth or
  wired audio-route test, no Android audio focus/ducking, no WebSocket streaming/over-
  the-air latency, jitter/underrun/buffering test, no AEC/VAD catch (the interruption
  probes call `cancel()` programmatically, they do not detect user speech). Streaming
  measurements are in-process and CPU-only.
- **In-flight cancellation is not preemptive.** A single neural synthesis call cannot be
  interrupted mid-call; cancel latency is bounded by one chunk's synthesis time, which
  is hundreds of ms for Piper/Shobdo and ~3.4 s for MMS on the long probe chunk. Real
  barge-in responsiveness needs small chunks or a process/thread-kill strategy (not
  implemented).
- **Cloud TTS is untested live.** No keys were provided and no request was made. Live
  Bengali/Banglish voice quality, latency, streaming support, quotas and billing for
  Google Cloud TTS / Azure AI Speech are unknown.
- **Licensing constraints.** MMS-TTS weights are CC-BY-NC-4.0 (non-commercial) and
  single-script (MMS bn rejects English script; MMS en rejects Bengali); Piper bn voice
  model card carries OpenSLR 37 CC-BY-SA 4.0 + CMU Indic obligations; Shobdo repo/weights
  are Apache-2.0 but loaded from a pinned external snapshot under `/mnt/supervision-ai`
  (not vendored in git, so reproducing requires fetching commit `db650b3f`).
- **No backend API/service wiring yet.** `backend/tts` is a library package (engines,
  service, streaming, cloud adapters) with unit tests; there is no FastAPI TTS endpoint
  or WebSocket audio streaming route (API/WebSocket work is Phase 9+), and the default
  settings are not yet exercised by the server.
- **Signal/quality caveats.** Objective stats only detect clipping/silence/sample-rate
  anomalies; Piper bn output has noticeably more silence fraction (0.40–0.49), which
  could be padding/pauses but was not judged by listening. Output sample rates differ
  (16 / 22.05 / 24 kHz) and only peak-limiting (0.95) is applied — no perceptual
  loudness normalisation or resampling policy for the phone player yet.
- **Evaluation runner limitations.** No single-writer lock or truncated-last-line
  tolerance (same as Phase 5; resume keys on `config_signature`); `manifest_tts_eval.json`
  is overwritten by each run with that run's prompt rows (here the final 162-row manifest
  from the last engine invocation); no `--tag` runs were made in Phase 6.

## 7. Cloud TTS adapters (prepared, not used)

`backend/tts/cloud.py` adds the same guard rails as the Phase 4/5 cloud adapters:

- `SUPERVISION_TTS_CLOUD_ENABLED=false` by default (config default and `.env.example`).
  Even when credentials are present, `load()`/`synthesize()` raises `CloudTTSDisabled`
  before any network call unless cloud TTS is explicitly enabled.
- Missing/invalid credentials raise `CloudTTSNotConfigured` before any network call
  (Google: `SUPERVISION_GOOGLE_CLOUD_TTS_API_KEY`; Azure:
  `SUPERVISION_AZURE_TTS_REGION` (validated `^[a-z0-9]{2,32}$`) +
  `SUPERVISION_AZURE_TTS_KEY`).
- HTTP/decoding errors raise `CloudTTSRequestError` without echoing API keys or full
  request URLs.
- Supported adapters: **Google Cloud Text-to-Speech v1** `text:synthesize` (JSON,
  `LINEAR16`, 16 kHz request, key passed as query parameter) and **Azure AI Speech**
  text-to-speech REST (SSML with XML-escaped text, `riff-16khz-16bit-mono-pcm` WAV,
  `Ocp-Apim-Subscription-Key` header).
- `_decode_cloud_audio` accepts RIFF WAV (decoded via soundfile, mono-mixed/resampled
  to 16 kHz) or raw little-endian PCM16; results carry `meta.billed_call=True`.
- Language mapping (`bn`/`ben`/`bengali`/`bn+en` → `bn-IN`, `bn-bd` → `bn-BD`, `en` →
  `en-US`, etc.) with default Azure voices (`bn-IN-TanishaaNeural`,
  `bn-BD-NabanitaNeural`, `en-US-AriaNeural`, `en-GB-SoniaNeural`).
- Unit-tested with `httpx.MockTransport` only: disabled-by-default/no-network guard,
  missing config, mocked Google and Azure responses, WAV/PCM16 decoding, error key
  redaction. **No live request was made**; `run_tts_eval.py` evaluates local engines
  only and cloud providers are not wired into the evaluation runner.

## 8. Files added/modified

Code (new `backend/tts/` package):
- `backend/tts/__init__.py` — public exports (engines, service, cloud adapters, types).
- `backend/tts/types.py` — `TTSResult`, `TTSChunk`, `StreamStats` dataclasses.
- `backend/tts/text.py` — `normalize_tts_text`, `split_text_for_tts` (Bengali danda +
  English punctuation/clause/whitespace splitting, hard-split long tokens).
- `backend/tts/audio.py` — `TARGET_SR=16000`, `finalize_audio` (peak limit 0.95,
  NaN/inf cleanup), `resample_audio` (SciPy polyphase), `audio_stats`.
- `backend/tts/service.py` — `InterruptToken`, `InterruptibleStream`, `TTSService`
  (`synthesize`, `stream`, `synthesize_chunks`, `concatenate_chunks`) with cancellation
  checks before/after each chunk and in-flight chunk discard.
- `backend/tts/cloud.py` — guarded Google Cloud TTS and Azure TTS adapters,
  `create_cloud_engine`, audio decoding/redaction helpers.
- `backend/tts/engines/__init__.py` — registry `ENGINES` (`shobdo_voice`, `piper_bn`,
  `piper_en`, `mms_tts_bn`, `mms_tts_eng`) and lazy `create_engine`.
- `backend/tts/engines/shobdo_voice.py` — Shobdo Voice v2 Pro INT8 engine (pinned
  upstream snapshot `sys.path` import, voices, speed, lazy `info()` via JSON sidecar).
- `backend/tts/engines/piper_engine.py` — Piper ONNX CPU engine (speaker/voice parsing,
  speed → `length_scale`, optional resample, flat or nested path resolution, `info()`).
- `backend/tts/engines/mms_tts.py` — MMS VITS engine via Transformers (`TTSInputError`
  for unsupported script/failures, fixed `torch.manual_seed(seed)`, optional CUDA,
  `info()`).

Tests:
- `tests/unit/test_tts.py` — 14 tests: text normalize/split, finalize/resample/stats,
  registry/settings, service streaming, pre-cancel/after-first cancel, in-flight chunk
  discard (thread + fake slow engine), cloud disabled/no-network guard, `_decode_cloud_audio`,
  Google/Azure mocked HTTP responses, API-key redaction, and 3 local-engine smoke tests
  covering Shobdo, Piper bn/en and MMS bn/eng (determinism + script errors). Smoke tests
  load weights from `/mnt/supervision-ai/models/tts/` on CPU and skip if absent.

Evaluation/research:
- `ai-research/evaluation/run_tts_eval.py` — resumable synthesis evaluation runner
  (`--engine`, `--dataset`, `--threads`, `--probe-chunk-chars`, `--no-warmup`,
  `--no-resume`, `--skip-probes`, `--tag`; per-engine/dataset `preds_tts_*.jsonl`,
  `metrics_tts_*.json`, WAVs under `audio/<engine>/<dataset>/`, per-engine
  `metrics_tts_<engine>_probes.json`, `manifest_tts_eval.json`).
- `ai-research/evaluation/run_tts_roundtrip.py` — resumable ASR round-trip runner
  (`--tts-engine`, `--dataset`, `--threads`, `--device`, `--compute-type`, `--no-resume`,
  `--tag`); reuses Phase 5 ASR engines and `evaluate_asr_pairs`.
- `ai-research/evaluation/analyze_phase6_results.py` — aggregates metrics, per-utterance
  WER percentiles, worst examples and verification into `phase6_summary.json` /
  `phase6_summary.md`.
- `ai-research/notebooks/phase6_tts_eval.ipynb` — executed results notebook.

Config/docs:
- `backend/core/config.py` — TTS settings (`tts_engine`, `tts_language`, `tts_voice`,
  `tts_cloud_enabled`, Google/Azure TTS credentials) and `tts_models_dir`
  (`data_dir/models/tts`).
- `.env.example` — TTS env vars with cloud disabled and empty credentials.
- `pyproject.toml`, `uv.lock` — `piper-tts>=1.9.3` addition.
- `documentation/phase_6_text_to_speech.md`, `documentation/README.md`, `README.md`,
  `AGENTS.md`, `backend/README.md`, `ai-research/README.md`, `tests/README.md`.
- `configs/datasets.yaml` — intentionally unchanged: no new dataset was downloaded;
  Phase 6 prompts reuse the existing seed-phrase files and model provenance lives in
  `/mnt/supervision-ai/models/tts/**/SOURCES.json`.

Data disk (outside git):
- `/mnt/supervision-ai/models/tts/` — `piper/` (bn + en voices, model cards,
  `SOURCES.json`, `SHA256SUMS`), `mms_tts_ben/`, `mms_tts_eng/` (snapshots + provenance
  + checksums), `shobdo/upstream/` (pinned sparse clone + model + license +
  `SOURCES.json` + checksums). Existing `piper/en_US-lessac-medium` from Phase 5 reused.
- `/mnt/supervision-ai/experiments/phase6/` — 15 TTS metrics JSON, 5 probe metrics JSON,
  14 round-trip metrics JSON, 36 JSON files checked, 15 TTS prediction JSONL (810 rows),
  14 round-trip prediction JSONL (698 rows), 698 WAVs under `audio/`, `manifest_tts_eval.json`,
  `phase6_summary.json/.md`, `phase6_findings.md`, logs under `logs/`
  (`tts_eval_all.log`, `tts_roundtrip.log`). Phase 5 outputs were not modified.

## 9. Reproduce

```bash
cd /home/noxious/Documents/SuperVisionAI

# 0) Dependencies (already installed in Phase 6): uv sync
#    (piper-tts 1.9.3 + pathvalidate 3.3.1 added; transformers 5.27.1, onnxruntime,
#     scipy, soundfile, torch 2.14.1+cu126 already present)

# 1) Weights already on NVMe under /mnt/supervision-ai/models/tts/ (outside git):
#    piper/bn_BD-google-medium, piper/en_US-lessac-medium, mms_tts_ben,
#    mms_tts_eng, shobdo/upstream (commit db650b3f92f6af3b5e00f08e4392f2c08493b72f,
#    model web/models/shobdo-voice-v2-pro-int8.onnx). No dataset download needed:
#    prompts are the repo seed-phrase files under ai-research/preprocessing/data/.

# 2) Synthesis evaluation: one engine per process (clean peak RSS, GPU free)
mkdir -p /mnt/supervision-ai/experiments/phase6/logs
for e in shobdo_voice piper_bn piper_en mms_tts_bn mms_tts_eng; do
  uv run python ai-research/evaluation/run_tts_eval.py --engine "$e" --no-resume
done

# Long runs should be launched detached so an agent/IDE restart cannot kill them, with
# logs on the NVMe disk, e.g.:
#   setsid nohup bash -c 'for e in shobdo_voice piper_bn piper_en mms_tts_bn mms_tts_eng; do
#     uv run python -u ai-research/evaluation/run_tts_eval.py --engine "$e" --no-resume
#   done >> /mnt/supervision-ai/experiments/phase6/logs/tts_eval_all.log 2>&1' \
#   </dev/null >/dev/null 2>&1 &
# The runner resumes from flushed JSONL rows only when config_signature matches and
# skips rows whose WAV is missing when resuming (missing WAV -> regenerate).

# 3) ASR round-trip intelligibility proxy (bn/mix -> bangla_zipformer CPU;
#    en -> whisper_small CUDA INT8; loads Phase 5 ASR weights from
#    /mnt/supervision-ai/models/asr/)
setsid nohup bash -c 'uv run python -u ai-research/evaluation/run_tts_roundtrip.py \
  --no-resume >> /mnt/supervision-ai/experiments/phase6/logs/tts_roundtrip.log 2>&1; \
  echo "EXIT=$?" >> /mnt/supervision-ai/experiments/phase6/logs/tts_roundtrip.log' \
  </dev/null >/dev/null 2>&1 &

# 4) Aggregate
uv run python ai-research/evaluation/analyze_phase6_results.py

# 5) Notebook rebuild/execute (15 cells, 7 code cells)
#    (Phase 6 used a small in-process cell runner because nbconvert/ipykernel are not
#     project dependencies; outputs were captured as stream outputs and execution
#     counts 1-7 with 0 errors.)

# 6) Verification
uv run pytest -q
uv run ruff check .
uv run ruff check ai-research/evaluation/run_tts_eval.py \
  ai-research/evaluation/run_tts_roundtrip.py \
  ai-research/evaluation/analyze_phase6_results.py
uv run python scripts/health_check.py
```

## 9.1 Verification record (2026-12-30)

- **Metrics/artifacts:** 15 TTS metric files (5 engines × 3 sets), 5 probe files,
  14 round-trip metric files (15 expected minus `mms_tts_eng/bn`, not applicable
  because that engine produced 0/63 Bengali clips). 36 JSON files parsed with **0 bad
  JSON**; no missing metric entries in `phase6_summary.json`.
- **Prediction rows and signatures:** TTS prediction JSONL has **810 rows** = 63+59+40
  per engine, exactly the manifest selection in order for every engine/set (unique IDs,
  no missing/extra rows), 698 `status="ok"` + 112 `status="error"` (47+1+63+1 MMS
  script errors); every file has a single `config_signature` equal to its metrics file
  (0 mismatches across 15 files). Prompt manifest has 162 rows. Round-trip prediction
  JSONL has **698 rows** = exactly the 698 successful TTS clips (0 ASR error rows, 0
  missing), each with the expected single `config_signature`, and every
  `metrics_roundtrip_*.json` `tts_config_signature` matches its TTS metrics signature
  (0 mismatches). `phase6_summary.md` verification block reproduces these counts.
- **Audio integrity:** 698 WAV files on disk under `audio/` = 698 ok TTS rows (0 missing
  audio rows); all 698 WAVs are readable by `soundfile.info`, mono, sample rate equals
  the recorded `sample_rate` (24000/22050/16000 by engine), and file duration matches
  `audio_duration_s` within 0.02 s; 0 unreadable/mismatched files.
- **Logs:** `logs/tts_eval_all.log` has 5 `=== END <engine> rc=0 ===` markers and
  `ALL_DONE` (5 detached-engine runs); `logs/tts_roundtrip.log` ends with `EXIT=0`.
  Only `--no-resume` clean runs were used; no partial/overwritten results are included.
- **Tests:** `uv run pytest -q` → **70 passed in 16.20 s** (56 existing + 14 new Phase 6
  tests; includes 3 local-engine smoke tests on CPU; no GPU needed).
- **Lint:** `uv run ruff check .` → All checks passed; explicit ruff run on
  `run_tts_eval.py`, `run_tts_roundtrip.py`, `analyze_phase6_results.py` → All checks
  passed.
- **Health check:** `uv run python scripts/health_check.py` → **ALL CHECKS PASSED**
  (Python 3.12.16, `/mnt/supervision-ai` 98.1 GiB free, PyTorch 2.14.1+cu126, CUDA
  available on GTX 1050 Ti `sm_61`, GPU tensor test sums match CPU).
- **Notebook:** `ai-research/notebooks/phase6_tts_eval.ipynb` — 15 cells total, 7 code
  cells executed with execution counts 1–7 and **0 errors**; outputs include coverage,
  latency/resources, audio stats, round-trip, worst examples, streaming/interruption
  and verification tables plus the findings section.
- **No cloud calls / no new datasets:** no network request to Google Cloud TTS or Azure
  AI Speech was made (cloud TTS disabled by default; adapters tested with mocked HTTP
  only). No dataset was downloaded; only TTS model weights (~434 MiB total, outside git)
  were fetched to `/mnt/supervision-ai/models/tts/` after explaining intent. Phase 5
  artifacts under `/mnt/supervision-ai/experiments/phase5/` were left untouched.
- **Process note:** the detached synthesis loop (`/tmp/opencode/run_phase6_tts.sh`) ran
  engine-by-engine on CPU; no harness shell loss or machine reboot affected Phase 6
  runs. A small pre-run smoke test (`shobdo_voice/mix` into `/tmp/opencode/tts_smoke_out`)
  verified the evaluator and probe outputs before the full detached runs; it is not
  included in the reported results.

## 10. Recommendation and next phase

- **Default local TTS:** keep **`shobdo_voice`** as the default CPU engine
  (`SUPERVISION_TTS_ENGINE=shobdo_voice`, `bd_female`, already set). On this machine and
  prompt set it is the fastest (17.8–24.5 ms median, 0.012–0.013 RTF), smallest (9.0 MB
  model, 123–128 MB peak RSS), covers all 162 Bengali/English/mixed prompts without
  script errors, and has the best measured Bengali ASR round-trip proxy (11.28% WER /
  5.82% CER / 82.54% exact). It leaves the GPU free.
- **English-only replies:** use **`piper_en`** (`en_US-lessac-medium`, 5.84% micro WER /
  3.55% CER / 91.53% exact on English round-trip, 49.1 ms median, 228–249 MB RSS, MIT
  Piper code; check the voice model card). Route language selection before synthesis
  (e.g. `tts_language` / assistant reply language) rather than using a Bengali-model
  voice for English or vice versa.
- **Bengali alternative / fallback:** keep **`piper_bn`** as the strong Bengali
  alternative for human listening tests (17.29% WER / 7.66% CER, 61–70 ms median,
  241–259 MB RSS). Do **not** use `piper_en` for Bengali or `piper_bn` for English
  (both ~95–102% round-trip WER).
- **Do not make MMS-TTS the default:** `mms_tts_bn`/`mms_tts_eng` are slow (500–553 ms
  median, ~1.1 GB RSS, 4.1–4.3 s load), single-script (hundreds of script failures),
  `mms_tts_bn` produces degenerate English clips, and MMS weights are CC-BY-NC-4.0
  (non-commercial). Keep them as evaluated baselines only unless licensing/need changes.
- **Streaming/barge-in:** the chunked `TTSService.stream` + `InterruptibleStream`
  design works as specified (pre-cancel/after-chunk cancel ~0.01 ms; in-flight cancel
  bounded by one chunk, 0.18–3.4 s depending on engine). For the phone client, prefer
  Shobdo/Piper with small `max_chunk_chars` (40 chars ≈ 24–106 ms first chunk) so
  barge-in reacts quickly; integrate real VAD/energy detection and process-level
  cancellation policy when the service layer is built.
- **Still needed before claiming production TTS quality:** native-listener MOS/
  naturalness/preference study (Bengali + English + code-mixed, ideally with the
  Galaxy S21+ speaker and real room playback), multi-voice/speed evaluation, long-form
  and real mixed-language sentences, phone/S21+ playback and LAN WebSocket audio-route
  tests, cloud TTS live comparison only if the user supplies keys and approves cost,
  and a resolution of the MMS non-commercial / Piper bn share-alike licensing
  constraints if voices are distributed.
- **Next phase:** **Phase 7 — Visual memory** (save/search/delete observations,
  embeddings) as listed in the roadmap. Do not start Phase 7 or purchase/download any
  additional data/models without user approval. Cloud TTS keys can be added later under
  the existing opt-in guard rails when the user approves live testing.
