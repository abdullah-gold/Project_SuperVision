# Phase 5 — Speech Recognition Report (Bengali + English + mixed)

Date: 2026-12-30 · Status: **local ASR baselines implemented and evaluated on FLEURS
Bengali test (all 920 utterances) and FLEURS English test (all 647 utterances), plus a
tiny real-English smoke set, synthetic English/mixed pipeline checks and a 7-condition
Bengali robustness proxy; cloud ASR adapters prepared but never called; real code-mixed
speech, English robustness and real phone-mic audio remain pending**

> **Scope and honesty note:** every number in this report was measured on this machine
> (GTX 1050 Ti 4 GiB + 6-core Ryzen 5 3500X + 15 GiB RAM) with the scripts in
> `ai-research/evaluation/` and the engines in `backend/asr/`. No engine was trained or
> tuned on the evaluation data. FLEURS (Bengali and English) is CC-BY-4.0 and
evaluation-only (split=test); FLEURS `en_us` was downloaded after explicit user approval.
> The synthetic TTS sets and the 73-utterance LibriSpeech dummy set are tiny pipeline/
> smoke checks, **not** real-world benchmarks. Model-card numbers are not repeated as
> our results; only our measured numbers are reported. No cloud ASR API was called (no
> keys were provided and cloud ASR is off by default).

## 1. Objectives and outcome

| Phase 5 requirement | Outcome |
|---|---|
| Bengali ASR | 4 local engines evaluated on all 920 FLEURS bn_in test utterances (3.43 h): `bangla_zipformer` (ONNX INT8, CPU), `shobdo_ear` (ONNX INT8 streaming CTC, CPU), `shobdo_v3_mobile` (Whisper-small CTranslate2 INT8, Bangla fine-tune, GPU), `whisper_small` (generic multilingual CTranslate2 INT8 baseline, GPU) |
| English ASR | Real English benchmark: all 647 FLEURS `en_us` test utterances (1.77 h), downloaded with explicit user approval, plus tiny real-English smoke test (`librispeech_dummy`, 73 utterances, 1 speaker) and synthetic Piper English TTS check (59 phrases) |
| Bengali-English mixed | Synthetic code-mixed TTS check (40 phrases, 2 voices, Shobdo Voice v2 Pro) run through all 4 engines; **no real code-mixed speech data yet** |
| Accuracy metrics | Normalised micro + macro WER and CER, exact-match rate, empty-prediction rate, substitution/insertion/deletion counts, duration-bucket breakdowns |
| Speed / resources | Median/p95 latency, median/mean RTF, throughput, model load time, peak CPU RSS, per-process GPU memory (via nvidia-smi), model sizes |
| Robustness | Same deterministic 100-utterance FLEURS subset under 7 conditions: clean, 20/10/5/0 dB additive white noise, 300–3400 Hz telephony band-pass, 0.15x low volume |
| Optional cloud adapter | Guarded Google Cloud Speech / Azure AI Speech adapters in `backend/asr/cloud.py`; disabled by default, unit-tested with mocked HTTP only, **never called live** |
| Reproducible pipeline | `run_asr_eval.py` (resumable per-prediction JSONL), `analyze_phase5_results.py`, notebook `phase5_asr_eval.ipynb`, 17 new unit tests (13 core + 4 parametrized engine smoke tests) |

## 2. Environment and dependencies

- Hardware unchanged: GTX 1050 Ti 4 GiB (`sm_61`, Pascal, driver 580.196.07), 6C CPU,
  ~15 GiB RAM; PyTorch stayed pinned at `2.14.1+cu126` (verified by health check).
- Python dependencies added with `uv add`:
  - `faster-whisper 1.2.1` (Whisper inference wrapper; brings `ctranslate2 4.9.5`)
  - `sherpa-onnx 2.0.4` (+ `sherpa-onnx-core 2.0.4`) for the Zipformer ONNX transducer
  - `soundfile 0.14.0`, `onnxruntime 1.32.0`, `scipy`, `av`, `torch` were already present.
- Extra research-only tooling used ephemerally (not added to project dependencies):
  - `piper-tts` (`uv run --with piper-tts`) to synthesize the English TTS check set.
  - `pyarrow` (`uv run --with pyarrow`) to extract the LibriSpeech dummy parquet.
  - Upstream Shobdo repository clone at `/tmp/opencode/shobdo_repo`
    (`github.com/muhib-karim/shobdo`, commit `db650b3f92f6af3b5e00f08e4392f2c08493b72f`,
    Apache-2.0) used for the Shobdo Voice v2 Pro synthetic mixed-TTS checks and as the
    reference for the Shobdo Ear frontend/decoder.
- Model weights stored on the NVMe data disk (not in git), under
  `/mnt/supervision-ai/models/asr/` (~800 MB total):
  - `bangla_zipformer/` — `SayedShaun/bangla-zipformer-onnx` `int8/{encoder,decoder,joiner}.onnx`
    + `tokens.txt`, `bpe.model`, `config.json`, README, LICENSE (~71 MB).
  - `shobdo_v3_mobile/ct2-int8/` — `muhib-karim/shobdo-v3-asr-mobile` CTranslate2 INT8
    `model.bin` + tokenizer/config files, README (~240 MB).
  - `whisper_small/` — `Systran/faster-whisper-small` CT2 `model.bin` + tokenizer/config/README (~464 MB).
  - `shobdo_ear/` — `shobdo-ear-fc22-int8.onnx` (23.3 MB), `shobdo-ear-meta.json`,
    `shobdo-ear-lm-v1.json` (present but not used for rescoring), upstream LICENSE/README.
    SHA-256 of the ONNX model `67e1f130…c08ca` and meta `a3f263d3…0d1a9` recorded at copy.
  - `SOURCES.json` records source repos for the Hugging Face snapshots.
- Synthetic-TTS-only weights (not runtime engines):
  `/mnt/supervision-ai/models/tts/piper/` — `en_US-lessac-medium.onnx` (63 MB) + json +
  MODEL_CARD + SOURCES.json (rhasspy/piper-voices).
- Licenses (verify before distribution/commercial use; not legal advice): Bangla Zipformer
  weights CC-BY-SA-4.0 (share-alike; sherpa-onnx Apache-2.0); Shobdo-ASR-v3-Mobile
  Apache-2.0 (base Whisper-small MIT); Systran/faster-whisper-small / Whisper MIT; Shobdo
  Ear/Shobdo Voice model and code Apache-2.0; FLEURS CC-BY-4.0; Piper MIT; LibriSpeech
  CC-BY-4.0 (dummy dataset card has no explicit license field → smoke-only use).
- CUDA note: CTranslate2 uses CUDA directly. On this machine `libcublas.so.12` was only
  discoverable after `torch` had loaded its bundled NVIDIA runtime libraries, so
  `FasterWhisperEngine.load()` imports `torch` before constructing `WhisperModel` on
  `device="cuda"`. Without this, a fresh process fails with
  `Library libcublas.so.12 is not found or cannot be loaded`.

## 3. Evaluation data

| Dataset | Split | Size | Source / license | Use |
|---|---|---|---|---|
| FLEURS bn_in | test (all) | 920 utterances, 12,360 s (3.43 h), median 12.78 s, max 34.56 s | Google FLEURS, CC-BY-4.0 | Primary real Bengali read-speech evaluation, eval-only. Gender column is all MALE (metadata quirk); no speaker ID |
| FLEURS en_us | test (all) | 647 utterances, 6,388 s (1.77 h), median 9.48 s, max 29.3 s; FEMALE 412 / MALE 235 | Google FLEURS, CC-BY-4.0; raw tar ~277 MiB (~290 MB) | Real English read-speech benchmark, eval-only. Downloaded 2026-12-30 with explicit user approval (`namaw`); no speaker ID |
| LibriSpeech dummy | validation→test | 73 utterances, 481 s (8.0 min), 1 speaker (1272) | `hf-internal-testing/librispeech_asr_dummy` (9.2 MB parquet; LibriSpeech-derived) | Tiny real-English smoke test only; NOT an English benchmark |
| synthetic_en_tts | test | 59 utterances, 65.1 s, 1 voice | Local Piper TTS `en_US-lessac-medium` from `data/en_seed_phrases.txt` | Synthetic English pipeline check only |
| synthetic_mixed_tts | test | 40 utterances, 82.3 s, 2 voices (`bd_female`/`bd_male`) | Local Shobdo Voice v2 Pro TTS from `data/mix_seed_phrases.txt` | Synthetic Bengali-English code-mixed pipeline check only |

Phase 5 added `ai-research/preprocessing/make_synthetic_speech.py` and
`extract_librispeech_dummy.py`; all three new manifests passed
`dataset_audit.py --hash-files` with **0 errors / 0 warnings** and are registered in
`configs/datasets.yaml`. FLEURS Bengali (Phase 2) was the only real Bengali speech set.
After the initial Phase 5 runs, the user approved and we downloaded FLEURS `en_us` test
(test.tsv + `test.tar.gz`, 647 utterances, 1.77 h) to
`/mnt/supervision-ai/datasets/speech/fleurs_en/`; `build_fleurs_manifest.py` gained
`--dataset-name`/`--language` support, its manifest passed `dataset_audit.py
--hash-files` with **0 errors / 0 warnings**, and it is registered as `fleurs_en`
(`status: downloaded_test`, `approval_required: false`) in `configs/datasets.yaml`.

## 4. Protocol

### 4.1 Text normalisation and metrics

Implemented in `backend/asr/text.py` and applied identically to every engine:

1. Unicode **NFC**.
2. Bengali nukta canonicalisation: `ড`+`়`→`ড়`, `ঢ`+`়`→`ঢ়`, `য`+`়`→`য়`.
3. Remove zero-width joiner/non-joiner/space, BOM and soft hyphen (ASR tokenizers do not
   model Bengali orthographic joiners reliably; FLEURS test text contains 3 ZWJ and 2 ZWNJ).
4. Delete Unicode punctuation (`P*`) and symbols (`S*`); letters, combining marks and
   digits are kept. Thus `রাজধানী।` → `রাজধানী`, `don't` → `dont`, `৳৫০০` → `৫০০`.
5. **casefold** (Latin only), collapse whitespace, strip ends.

**WER** = Levenshtein over whitespace-separated normalised words / reference words.
**CER** = Levenshtein over Unicode code points / reference code points (not a full
grapheme-cluster metric; a Bengali vowel sign counts as one code point). Micro pools edits
and reference units over all utterances; macro averages per-utterance rates. Exact match
= strict equality of normalised strings (no spelling repair, no numeral normalisation).
WER/CER can exceed 100% when a model emits many insertions.

### 4.2 Engines and fixed configurations

Configurations were fixed before the full runs (no test-set tuning; decoding choices follow
the model authors' recommendations where documented):

| Engine | Model / format | Language hint | Device / decoding |
|---|---|---|---|
| `bangla_zipformer` | SayedShaun/bangla-zipformer-onnx INT8, Zipformer2 transducer, 65.5M params, 71 MB | Bengali-only (ignores hint) | CPU, 4 threads, `modified_beam_search`, beam 4, sherpa-onnx 2.0.4. Audio > 18 s split at low-energy 50 ms frames into ~equal chunks (FLEURS max 34.56 s → up to 2 chunks) then texts joined |
| `shobdo_ear` | Shobdo Ear v1.3 (`shobdo-ear-fc22-int8.onnx`, 23.3 MB, 14-layer cache-aware streaming CTC, 1025 BPE pieces) | Bengali + Banglish (ignores hint) | CPU ONNX Runtime, 4 threads, CTC prefix beam search beam 8, **no LM rescoring**, chunk 32 mel frames (320 ms) with 16 kHz 80-bin causal log-mel (400/160/512, pre-emphasis 0.97, per-bin mean/inv-std from meta) |
| `shobdo_v3_mobile` | muhib-karim/shobdo-v3-asr-mobile `ct2-int8`, Whisper-small (244M) full fine-tune, 240 MB | `bn` for Bengali/mixed; `en` for English sets | CUDA (GTX 1050 Ti), CTranslate2 INT8, 4 CPU threads, beam 5, temperature 0.0, no VAD, no previous-text conditioning, no word timestamps |
| `whisper_small` | Systran/faster-whisper-small CT2 INT8, generic multilingual Whisper-small (244M), 464 MB | `bn` for Bengali/mixed; `en` for English sets | CUDA, CTranslate2 INT8, 4 CPU threads, beam 5, temperature 0.0, no VAD, no previous-text conditioning |

`shobdo_ear` is a faithful re-implementation of the upstream `EarONNX` frontend, cache
loop and CTC beam decoder without the optional n-gram LM rescoring (upstream reports small
FLEURS CER improvements from LM rescoring; those are the authors' numbers, not measured
here). On one FLEURS utterance the re-implementation produced essentially the same
hypothesis as the upstream wrapper at beam 8 without LM. `whisper_small` is a generic
multilingual baseline, not a Bengali-tuned model.

### 4.3 Robustness conditions

Applied deterministically to the original 16 kHz mono float audio of a fixed random sample
of 100 FLEURS test utterances (`--sample 100 --seed 42`, selection sorted by sample_id;
identical across engines and conditions):

- `clean` — unmodified audio.
- `noise_20db`, `noise_10db`, `noise_5db`, `noise_0db` — additive white Gaussian noise at
  the target SNR relative to each utterance's speech power (mean-square), seeded from
  `(seed, sample_id)`, clipped to [-1, 1].
- `telephony` — 4th-order Butterworth band-pass 300–3400 Hz (telephone channel proxy).
- `low_volume` — audio scaled by 0.15.

This is a synthetic noise/bandwidth/level proxy, not real phone-microphone, room-reverb,
codec or spontaneous-speech evaluation.

### 4.4 Timing, memory and fairness notes

- Latency is measured around `engine.transcribe()` only: WAV loading, resampling and
  corruption generation are outside the timer. Each engine is loaded once and warmed up
  with an untimed 0.5 s tone before the loop. Runs are sequential (no concurrent engines)
  so latency/RTF are not distorted by contention.
- RTF = latency seconds / audio duration seconds (lower is faster; < 1 is faster than
  real time). p95 is the nearest-rank 95th percentile.
- `bangla_zipformer` and `shobdo_ear` are CPU-only (no CUDA provider). Whisper-family
  engines ran on CUDA with INT8 on the 4 GiB GTX 1050 Ti; CPU timings for these two were
  only measured in a small pre-run check (not part of the full evaluation).
- CTranslate2 bypasses PyTorch's allocator, so `torch.cuda.max_memory_*` reports 0 for
  Whisper engines. GPU memory is measured via `nvidia-smi --query-compute-apps` filtered
  to the runner PID and `--query-gpu=memory.used,total` after each dataset.
- FLEURS Bengali audio is 16 kHz mono, so no resampling occurs on the primary benchmark.

## 5. Results

### 5.1 Real Bengali read speech — FLEURS bn_in test (n = 920, 3.43 h)

All 920 test utterances were evaluated by all four engines; every prediction file has
920 unique rows, one configuration signature, and 0 malformed JSON lines. Metrics use
the strict normalisation in §4.1 (no spelling repair, no numeral conversion).

| Engine | Device / compute | Model size | micro WER | macro WER | micro CER | macro CER | exact | empty pred | median ms | p95 ms | median RTF | total proc s | peak RSS | GPU proc peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bangla Zipformer INT8 | CPU | 70 MB | **7.41%** | **6.60%** | **1.95%** | **1.73%** | **44.89%** | 0.00% | 250.8 | 444.1 | 0.020 | 251.1 | 487 MB | — |
| Shobdo-ASR-v3-Mobile INT8 | CUDA INT8 | 240 MB | 37.27% | 33.01% | 23.54% | 18.03% | 3.91% | 0.00% | 2602.6 | 2805.9 | 0.191 | 2221.7 | 806 MB | 346 MB |
| Whisper-small INT8 (baseline) | CUDA INT8 | 464 MB | 120.11% | 121.87% | 100.74% | 102.36% | 0.00% | 0.54% | 2151.0 | 2685.9 | 0.142 | 1855.6 | 1156 MB | 346 MB |
| Shobdo Ear v1.3 INT8 | CPU | 22 MB | 70.72% | 71.35% | 46.50% | 46.47% | 0.00% | 0.87% | 218.6 | 368.6 | 0.017 | 211.7 | 323 MB | — |

- **Bangla Zipformer is the clear local winner on Bengali** at 7.41% micro WER /
  1.95% micro CER, 44.89% exact match, no empty outputs, ~49 s of audio processed per
  wall second (49.2× real time), and no GPU use. It also has the strongest duration
  stability (§5.2).
- **Shobdo-ASR-v3-Mobile** is second at 37.27% WER / 23.54% CER but exact match is only
  3.91%, and accuracy degrades sharply on longer clips (> 18 s: 57.27% WER / 46.49% CER)
  where Whisper's 30 s window and the fine-tune's insertion/repetition behaviour hurt.
  Its full-test score here is not comparable to the model card's 19.49% WER / 6.26% CER
  (100-utterance subset, different pipeline/normalisation — authors' numbers, not ours).
- **Whisper-small forced to Bengali (`language=bn`) is unusable on Bengali** with this
  decoding setup: 120.11% WER / 100.74% CER (insertions 3,552 and deletions 6,954;
  WER/CER exceed 100% because it emits long repetition loops and wrong-script output in
  Devanagari/Telugu/Latin). It remains the only engine that works on English (§5.3).
- **Shobdo Ear** is the lowest-latency and smallest engine (218.6 ms median, 22 MB), but
  70.72% WER / 46.50% CER without LM rescoring makes it unsuitable as a primary ASR.
- Latency excludes model loading (load wall times: Zipformer 0.74 s, Shobdo-v3 1.90 s,
  Whisper-small 0.63 s, Shobdo Ear 0.20 s) and audio I/O/corruption generation.
  `shobdo_v3_mobile` and `whisper_small` each used 346 MB as their own process GPU peak
  (device after run: 565–567 MB used of 4,096 MB); CPU-only engines used zero GPU.

### 5.2 FLEURS Bengali accuracy by audio duration (micro WER / CER / exact)

| Engine | < 8 s (n=80) | 8–12 s (n=312) | 12–18 s (n=389) | ≥ 18 s (n=139) |
|---|---|---|---|---|
| Bangla Zipformer INT8 | WER 3.06% / CER 0.65% / exact 76.25% | WER 4.77% / CER 1.30% / exact 54.17% | WER 5.89% / CER 1.25% / exact 42.67% | WER 14.03% / CER 4.22% / exact 12.23% |
| Shobdo-ASR-v3-Mobile INT8 | WER 18.12% / CER 4.01% / exact 16.25% | WER 22.07% / CER 7.20% / exact 6.73% | WER 37.53% / CER 22.51% / exact 0.51% | WER 57.27% / CER 46.49% / exact 0.00% |
| Whisper-small INT8 (baseline) | WER 115.30% / CER 112.69% / exact 0.00% | WER 121.98% / CER 104.33% / exact 0.00% | WER 122.10% / CER 98.78% / exact 0.00% | WER 115.22% / CER 98.31% / exact 0.00% |
| Shobdo Ear v1.3 INT8 | WER 62.18% / CER 37.52% / exact 0.00% | WER 65.67% / CER 40.37% / exact 0.00% | WER 71.58% / CER 46.61% / exact 0.00% | WER 76.31% / CER 54.49% / exact 0.00% |

`bangla_zipformer` splits clips > 18 s at low-energy points and still degrades on that
bucket (14.03% WER) but far less than the Whisper-family models. Shobdo-ASR-v3-Mobile's
error rate roughly triples from < 8 s to ≥ 18 s. Whisper-small is uniformly broken on
Bengali across all buckets. Shobdo Ear degrades steadily with duration.

### 5.3 Real English read speech — FLEURS en_us test (n = 647, 1.77 h)

Full FLEURS `en_us` test split (647 utterances, 6,388 s, median 9.48 s, max 29.3 s,
FEMALE 412 / MALE 235, no speaker ID), downloaded 2026-12-30 with explicit user approval
and audited with 0 errors / 0 warnings. Read speech only, not noisy/telephone/spontaneous
audio. Whisper-family engines were run with `language=en`; Bengali-specialised engines
ignore the language hint.

| Engine | Device | micro WER | macro WER | micro CER | macro CER | exact | empty pred | median ms | p95 ms | median RTF | total proc s | peak RSS | GPU proc peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bangla Zipformer INT8 | CPU | 100.24% | 100.38% | 91.57% | 91.64% | 0.00% | 0.00% | 194.9 | 347.1 | 0.021 | 133.9 | 903 MB | — |
| Shobdo-ASR-v3-Mobile INT8 | CUDA | 100.85% | 101.28% | 90.88% | 91.08% | 0.00% | 0.00% | 2612.8 | 2696.2 | 0.259 | 1567.4 | 1030 MB | 346 MB |
| **Whisper-small INT8 (baseline)** | CUDA | **6.83%** | **6.96%** | **2.69%** | **2.70%** | **37.71%** | 0.00% | 547.4 | 734.8 | 0.060 | 366.7 | 1244 MB | 346 MB |
| Shobdo Ear v1.3 INT8 | CPU | 100.00% | 100.00% | 98.23% | 98.16% | 0.00% | 52.40% | 178.8 | 306.3 | 0.019 | 120.4 | 730 MB | — |

- **Whisper-small is the only usable English engine on real data**: 6.83% micro WER /
  2.69% micro CER on all 647 FLEURS `en_us` utterances, with 37.71% strict exact matches
  (244/647), no empty outputs, 547.4 ms median latency, 0.060 median RTF (~17× real
  time), 366.7 s total for 1.77 h of audio, 1,244 MB peak RSS and 346 MB GPU process peak
  (load 0.58 s). Per-utterance WER percentiles: median 5.0%, p75 10.8%, p90 17.4%,
  p95 22.7%, p99 36.4%, max 52.4%. Error counts: 699 substitutions, 101 deletions,
  180 insertions over 14,342 reference words.
- **Duration:** Whisper-small stays reasonably stable: micro WER 6.14% (< 8 s, n=220),
  6.20% (8–12 s, n=285), 8.30% (12–18 s, n=120), 8.60% (≥ 18 s, n=22); exact match falls
  45.91% → 38.95% → 24.17% → 13.64% and CER is 2.61% / 2.28% / 3.35% / 3.33%.
- **Error character (qualitative, not a full taxonomy):** many remaining errors are
  numeral/ordinal formatting (`eleventh` vs `11th`, `km` vs `kilometers`), US-vs-UK
  spelling (`travellers`/`travelers`, `savannah`/`savanna`), punctuation/case insensitive
  but proper nouns (`Mitchell Gourley`), occasional hallucinated spans on hard clips
  (worst 52.4% WER: `Mitchell Gallery`, `Chet's competitor Ulrich Jucklin`), and
  deletions/insertions of short function words. No inverse text normalisation is applied,
  so these count as errors. Not directly comparable to published Whisper-small LibriSpeech
  clean WER numbers because the dataset, normalisation and decoding differ.
- **Bengali-specialised engines are unusable for English:** Zipformer 100.24% WER,
  Shobdo-v3 100.85% WER (it outputs English words in Bangla script, e.g. "হাসপাতাল
  হাসপাতাল ..."), Shobdo Ear 100.00% WER with 52.40% empty outputs. Their English output
  is transliteration/partial words, not English text.
- **Added after the initial Phase 5 report:** the earlier smoke results (§5.4) remain
  valid as pipeline checks; this FLEURS `en_us` test is the real English benchmark.

### 5.4 English (tiny smoke) and Bengali-English mixed checks

LibriSpeech dummy is 73 utterances from one speaker (8 min) and the two TTS sets are
synthetic pipeline checks; they are kept as smoke/integration checks alongside the real
FLEURS English benchmark above.

| Dataset / engine | Device | micro WER | micro CER | exact | empty pred | median ms | median RTF | mean conf |
|---|---|---|---|---|---|---|---|---|
| **LibriSpeech dummy (n=73, real English smoke)** | | | | | | | | |
| Bangla Zipformer INT8 | CPU | 100.09% | 90.89% | 0.00% | 0.00% | 125.3 | 0.022 | — |
| Shobdo-ASR-v3-Mobile INT8 | CUDA | 105.83% | 94.66% | 0.00% | 1.37% | 1807.4 | 0.297 | 0.799 |
| Whisper-small INT8 (baseline) | CUDA | **7.83%** | **3.49%** | **36.99%** | 0.00% | 484.3 | 0.084 | 0.759 |
| Shobdo Ear v1.3 INT8 | CPU | 100.00% | 92.75% | 0.00% | 0.00% | 124.6 | 0.021 | — |
| **synthetic_en_tts (n=59, Piper TTS)** | | | | | | | | |
| Bangla Zipformer INT8 | CPU | 124.09% | 120.87% | 0.00% | 0.00% | 43.1 | 0.044 | — |
| Shobdo-ASR-v3-Mobile INT8 | CUDA | 201.46% | 226.47% | 3.39% | 0.00% | 600.0 | 0.582 | 0.637 |
| Whisper-small INT8 (baseline) | CUDA | **7.30%** | **3.27%** | **86.44%** | 0.00% | 351.9 | 0.363 | 0.564 |
| Shobdo Ear v1.3 INT8 | CPU | 113.87% | 104.23% | 0.00% | 1.69% | 44.3 | 0.044 | — |
| **synthetic_mixed_tts (n=40, Shobdo Voice v2 Pro)** | | | | | | | | |
| Bangla Zipformer INT8 | CPU | 80.49% | 78.81% | 0.00% | 0.00% | 71.0 | 0.035 | — |
| Shobdo-ASR-v3-Mobile INT8 | CUDA | 104.88% | 121.19% | 0.00% | 0.00% | 684.5 | 0.349 | 0.882 |
| Whisper-small INT8 (baseline) | CUDA | 172.36% | 226.48% | 0.00% | 0.00% | 532.3 | 0.287 | 0.592 |
| Shobdo Ear v1.3 INT8 | CPU | 95.93% | 76.89% | 0.00% | 0.00% | 63.3 | 0.032 | — |

- **English smoke checks:** consistent with FLEURS `en_us` (§5.3), Whisper-small is
  dramatically better (7.83% WER on the real LibriSpeech dummy, 7.30% on Piper TTS;
  86.44% exact match on the simple short TTS phrases) and is the only usable English
  engine tested. The Bengali-specialised engines fail on English: Zipformer and Shobdo
  Ear produce Bengali-script transliterations/garbage (~100–200%), and Shobdo-ASR-v3-Mobile
  also outputs Bengali script (105.83% WER on LibriSpeech dummy) with repetition loops on
  TTS.
- **Bengali-English mixed:** no engine is good on the synthetic mixed set. Zipformer has
  the lowest WER (80.49%) but still fails on numbers, English tokens and code-switching;
  Shobdo Ear is 95.93%, Shobdo-ASR-v3-Mobile 104.88%, Whisper-small 172.36%. Part of the
  inflation is the reference mismatch: the Shobdo Voice TTS reads numerals and English
  words differently from the written Bangla-script reference (e.g. `১২৩৪৫`, `9:30`,
  `Bus`). This set only proves the pipeline runs end-to-end; real code-mixed speech is
  pending.

### 5.5 Robustness proxy — FLEURS bn 100-utterance subset, 7 conditions

All four engines were evaluated on the **same deterministic 100-utterance subset**
(`--sample 100 --seed 42`, one shared sample ID list for all 28 engine×condition runs;
each of the 28 files has exactly 100 unique rows, one config signature, 0 malformed JSON
lines, and the run exited 0). The subset clean baselines differ slightly from the full
920-utterance results (§5.1) because it is a random 100-utterance sample.

| Engine (micro WER) | clean | noise 20 dB | noise 10 dB | noise 5 dB | noise 0 dB | telephony | low volume |
|---|---|---|---|---|---|---|---|
| Bangla Zipformer INT8 | **7.69%** | **8.63%** | **12.87%** | **19.10%** | **29.62%** | **8.11%** | **7.90%** |
| Shobdo-ASR-v3-Mobile INT8 | 37.94% | 39.72% | 44.37% | 48.82% | 58.40% | 38.57% | 38.46% |
| Whisper-small INT8 (baseline) | 131.19% | 131.24% | 118.73% | 119.78% | 117.58% | 125.12% | 124.54% |
| Shobdo Ear v1.3 INT8 | 73.94% | 81.79% | 95.60% | 99.79% | 100.00% | 92.88% | 88.07% |

| Engine (micro CER) | clean | noise 20 dB | noise 10 dB | noise 5 dB | noise 0 dB | telephony | low volume |
|---|---|---|---|---|---|---|---|
| Bangla Zipformer INT8 | **1.69%** | **2.01%** | **4.28%** | **7.69%** | **14.31%** | **1.89%** | **1.74%** |
| Shobdo-ASR-v3-Mobile INT8 | 22.37% | 22.94% | 25.19% | 28.57% | 34.34% | 22.55% | 22.37% |
| Whisper-small INT8 (baseline) | 102.26% | 100.67% | 104.82% | 104.96% | 105.56% | 102.00% | 102.48% |
| Shobdo Ear v1.3 INT8 | 49.05% | 61.47% | 88.44% | 98.81% | 99.94% | 76.88% | 74.06% |

| Engine (Δ WER / Δ CER vs subset clean, percentage points) | noise 20 dB | noise 10 dB | noise 5 dB | noise 0 dB | telephony | low volume |
|---|---|---|---|---|---|---|
| Bangla Zipformer INT8 | +0.94 / +0.32 | +5.18 / +2.59 | +11.41 / +6.00 | +21.93 / +12.62 | +0.42 / +0.20 | +0.21 / +0.05 |
| Shobdo-ASR-v3-Mobile INT8 | +1.78 / +0.57 | +6.43 / +2.82 | +10.88 / +6.20 | +20.46 / +11.97 | +0.63 / +0.18 | +0.52 / +0.00 |
| Whisper-small INT8 (baseline) | +0.05 / −1.59 | −12.46 / +2.56 | −11.41 / +2.70 | −13.61 / +3.30 | −6.07 / −0.26 | −6.65 / +0.22 |
| Shobdo Ear v1.3 INT8 | +7.85 / +12.42 | +21.66 / +39.39 | +25.85 / +49.76 | +26.06 / +50.89 | +18.94 / +27.83 | +14.13 / +25.01 |

Findings:

- **Bangla Zipformer is the most robust engine** as well as the most accurate on clean
  Bengali. Additive white noise degrades it roughly monotonically: +0.94 pp WER at 20 dB,
  +5.18 pp at 10 dB, +11.41 pp at 5 dB, +21.93 pp at 0 dB (29.62% WER / 14.31% CER).
  The 300–3400 Hz telephony band-pass and 0.15x low volume barely change it (+0.42 and
  +0.21 pp WER; telephony can even help slightly by removing out-of-band energy/noise).
- **Shobdo-ASR-v3-Mobile shows a similar noise curve** on this subset (37.94% → 58.40% WER
  at 0 dB; +20.46 pp) and is also nearly unaffected by telephony/low volume, but its clean
  baseline is already high, so it remains a weak second choice.
- **Shobdo Ear is fragile under noise**: WER goes 73.94% → 99.79% at 5 dB and 100.00% at
  0 dB (CER 49.05% → 99.94%), and its telephony/low-volume CER worsens by ~25–28 pp.
  It is fast on clean read speech but not reliable under acoustic degradation.
- **Whisper-small's robustness numbers are not meaningful** because it already fails on
  clean Bengali (>100% WER/CER from insertion/repetition loops); noise sometimes lowers
  its WER slightly by reducing loop insertions, while CER stays around 100–106%.
- These are **synthetic corruptions of clean 16 kHz read speech**, not real phone
  microphone/codec/room-reverb/spontaneous-speech tests. The low-volume and telephony
  probes suggest the Zipformer pipeline handles level and bandwidth shifts gracefully,
  but no claim is made about real S21+ microphone audio until it is collected and tested.


### 5.6 Qualitative examples (FLEURS Bengali, clean)

Selected from the saved prediction JSONL files (exact/WER computed with
`backend.asr.text.word_error_rate`):

| Engine | Sample | WER | Reference (truncated) | Hypothesis (truncated) |
|---|---|---|---|---|
| Bangla Zipformer | `fleurs_bn:bn_in:test:10025278611427771211` (exact) | 0.0% | একজন শুধুমাত্র আশ্চর্য হতে পারে এই ভেবে যে যখন নতুন কিছু আসে তখন কী-বোর্ড কীরকম হবে | (identical) |
| Bangla Zipformer | `fleurs_bn:bn_in:test:13708303818107863688` | 88.2% | বেস স্টেশনটিতে ডুয়াল রেডিও থাকায় এটি 802.11a 802.11b and 802.11g এর সাথে ব্যাকওয়ার্ড কম্পেটিবল হিসেবে কাজ করবে | বেস স্টেশনটিতে ডুয়াল রেডিও থাকায় এটি এইট জিরো টু পয়েন্ট ইলেভেন এ এইট জিরো টু পয়েন্ট ইলেভেন বি অ্যান্ড 802.11 এর সাথে ব্যাকওয়ার্ড কম্পেটিবল হিসাবে |
| Shobdo-ASR-v3-Mobile | `fleurs_bn:bn_in:test:10564961555516770334` (exact) | 0.0% | অক্টোবরে শুরু হওয়া ক্ষমতাবানদের বিরুদ্ধে ব্যাপক বিক্ষোভে মার্টেলির প্রতিক্রিয়া হল এই কমিশন | (identical) |
| Shobdo-ASR-v3-Mobile | `fleurs_bn:bn_in:test:4870937027827269814` | 87.2% | "মার্কিন যুক্তরাষ্ট্রের জিওলজিকাল সার্ভের usgs জ্যোতির্বিজ্ঞান দল এবং আরিজোনার ফ্ল্যাংস্ট্যাফে অবস্থিত উত্তর অ্যারিজোনা বিশ্ববিদ্যালয়ের গ্লেন কুশিং ব… | মার্কিন যুক্তরাষ্ট্রের জিওলজিক্যাল সার্ভার ইউএসজিএস জ্যোতিবিজ্ঞান দল এবং আরেজনার ফ্লাঙ্ক স্টাফে অবস্থিত উত্তর |
| Whisper-small | `fleurs_bn:bn_in:test:16467563587558204467` (best row) | 90.9% | 802.11এন স্ট্যান্ডার্ডটি 2.4 গিগাহার্জ এবং 5.0 গিগাহার্জ কম্পাঙ্ক দুইটির উপরই কার্যকর | 820 MHz nsd 2.4 GHz 5.0 GHz 2.3 GHz |
| Whisper-small | `fleurs_bn:bn_in:test:16952654376026228871` (worst row) | 528.6% | এগুলিতে নিরাপদ সাঁতারের সাথে প্রায় সমস্ত বালুকাময় সৈকত এবং বেশিরভাগ পোহুতুকওয়া গাছের ছায়া রয়েছে | র র র র র র … (repetition loop) |
| Shobdo Ear | `fleurs_bn:bn_in:test:7830080481940744078` (best row) | 9.1% | কাঠামোতে গ্রাফিতি বা অন্য কিছু একে জায়গাটির সৌন্দর্য নষ্ট করবেন না | কাঠামো গ্রাফিতি বা অন্য কিছু একে জায়গাটির সৌন্দর্য নষ্ট করবেন না |
| Shobdo Ear | `fleurs_bn:bn_in:test:12124427462066580817` (worst row) | 145.5% | 802.11এন স্ট্যান্ডার্ডটি 2.4 গিগাহার্জ এবং 5.0 গিগাহার্জ কম্পাঙ্ক দুইটির উপরই কার্যকর | আট২.১ এনান্ডারটি ২ দশমিক ৪ গা হয় এবং ৫ দশমিক ০ হা কম কোম্পানি ক ২টির উপর্যকর |

Errors are dominated by English words/numbers transliterated into Bengali (Zipformer:
`802.11` → `এইট জিরো টু পয়েন্ট ইলেভেন`, `usgs` → `ইউএসজিএস`), spelling variation, and
for Shobdo-ASR-v3-Mobile/Whisper-small by truncation or repetition loops. Shobdo Ear's
best row shows that the CTC model can transcribe clean read speech reasonably when the
sentence is short, but it is inconsistent overall.


## 6. Known gaps and blockers

- **English evaluation is clean read speech only.** FLEURS `en_us` test (647 utterances,
  1.77 h, CC-BY-4.0) is now evaluated for all 4 engines after explicit user approval, but
  it is read speech at 16 kHz with no speaker ID metadata and no noise/telephone/phone-mic
  conditions; English robustness, spontaneous English and code-mixed English remain
  unmeasured. The 73-utterance LibriSpeech dummy and synthetic TTS sets are only smoke
  checks. No LibriSpeech `dev-clean`/`test-clean` run was made.
- **No real Bengali-English code-mixed speech.** `synthetic_mixed_tts` is 40 phrases
  from two synthetic Shobdo Voice v2 Pro voices, with Bangla-script references while
  the TTS reads numbers/English words aloud (e.g. `12` spoken as `বারো`, `Bus` written
  in Bangla script) — WER is inflated for every engine and is only a pipeline check.
- **No real phone-microphone or codec audio.** FLEURS is clean read speech at 16 kHz.
  The robustness proxy adds white Gaussian noise, a 300–3400 Hz band-pass, or 0.15x
  volume, but not room reverb, phone AGC/noise suppression, packet loss, spontaneous
  speech, accents, or S21+ microphone characteristics. None of those can be claimed.
- **Cloud ASR is untested live.** No keys were supplied; Google/Azure adapters are
  guard-tested with mocked HTTP only. Live Bengali/Banglish accuracy, latency, quotas,
  cost and data-handling terms are unknown and require explicit approval.
- **Metric definitions are strict and character-level.** CER counts Unicode code
  points, not grapheme clusters; exact match is strict normalised string equality.
  There is no inverse text normalisation or spelling repair, so numeral style
  (digit vs word), English-vs-Bangla script transliteration, and dialect spelling
  variants count as errors. `shobdo_v3_mobile` frequently outputs English words in
  Bangla script (Banglish), which is correct for a Bangla-script assistant but scores
  as errors against Latin references.
- **Model-card numbers are not comparable to ours.** The Shobdo-ASR-v3-Mobile card
  reports 19.49% WER / 6.26% CER on a 100-utterance FLEURS `bn_in` subset with its own
  evaluation pipeline; our measured result over all 920 utterances is 37.27% WER /
  23.54% CER with a different normalisation and sample. Do not mix the two.
  Similarly, upstream Shobdo Ear claims ~30.6% CER / ~61% WER zero-shot (their
  numbers); we measured 46.50% CER / 70.72% WER without LM rescoring.
- **Read-speech metadata quirk.** FLEURS `bn_in` TSV has `MALE` for all 920 rows and
  no speaker ID, so gender/speaker breakdowns are impossible; the sample is not
  speaker-balanced by metadata.
- **Large-audio handling is engine-specific.** `bangla_zipformer` chunk-splits audio
  longer than 18 s at low-energy 50 ms frames; Whisper-family engines pad to 30 s and
  decode each clip once. Clips longer than 30 s (FLEURS max is 34.56 s, so a few clips
  exceed 30 s) rely on faster-whisper's internal handling and were not separately
  ablated.
- **GPU footprint limits concurrency.** Each loaded Whisper-small CT2 engine used
  ~346 MB as its own process peak and left ~758 MB device-used after a run, on a
  4 GiB card shared with the desktop. Do not keep vision/OCR/ASR GPU models loaded
  together; prefer the CPU Zipformer as default ASR to leave GPU free.
- **Long-run process supervision.** Long evaluations must be launched detached
  (`setsid nohup ...` with logs on the NVMe disk). Harness-managed shells can be lost
  across restarts/reboots (we hit `Shell.NotFoundError` / HTTP 404 once after a
  server restart and a machine reboot); resumable flushed JSONL prevented data loss,
  but `read_jsonl` does not yet tolerate a truncated trailing line or enforce a
  single-writer lock.
- **No punctuation/capitalisation evaluation.** Normalisation deletes punctuation and
  casefolds, so punctuation/capitalisation quality is not measured; downstream
  response generation must not assume it.

## 7. Cloud ASR adapters (prepared, not used)

`backend/asr/cloud.py` adds the same guard rails as the Phase 4 OCR adapters:

- `SUPERVISION_ASR_CLOUD_ENABLED=false` by default (config default and `.env.example`).
  Even when API keys are present in the environment, `transcribe()` raises
  `CloudASRDisabled` before any network call unless cloud ASR is explicitly enabled.
- Missing/invalid credentials raise `CloudASRNotConfigured` before any network call
  (Google: `SUPERVISION_GOOGLE_CLOUD_SPEECH_API_KEY`; Azure:
  `SUPERVISION_AZURE_SPEECH_REGION` + `SUPERVISION_AZURE_SPEECH_KEY`).
- HTTP errors raise `CloudASRRequestError` without echoing API keys or full URLs.
- Supported adapters: Google Cloud Speech-to-Text v1 `speech:recognize` (base64 LINEAR16
  WAV) and Azure AI Speech short-audio REST (`format=detailed`, `Ocp-Apim-Subscription-Key`).
- Unit-tested with `httpx.MockTransport` only: disabled-by-default, missing config,
  mocked response parsing, error redaction. **No live request was made**; live accuracy,
  latency, billing and whether each provider has Bengali/Banglish support are untested.
- `run_asr_eval.py` evaluates local engines only; cloud providers are not wired into the
  evaluation runner.

## 8. Files added/modified

Code:
- `backend/asr/__init__.py`, `types.py`, `text.py`, `audio.py`, `cloud.py` — ASR result
  types, normalisation + WER/CER metrics, audio loading/resampling/corruptions/chunking,
  guarded cloud adapters.
- `backend/asr/engines/{__init__,bangla_zipformer,whisper_ct2,shobdo_ear}.py` —
  lazy-loading local engines (`BanglaZipformerEngine`, `ShobdoV3MobileEngine`,
  `WhisperSmallEngine`, `ShobdoEarEngine`) and registry.
- `ai-research/evaluation/run_asr_eval.py` — resumable ASR evaluation runner (predictions
  JSONL + metrics JSON, duration buckets, latency/RTF/RSS/GPU memory, conditions).
- `ai-research/evaluation/analyze_phase5_results.py` — writes `phase5_summary.json` and
  `phase5_summary.md`.
- `ai-research/preprocessing/make_synthetic_speech.py` — synthetic English (Piper) and
  Bengali-English mixed (Shobdo Voice v2 Pro) TTS pipeline check sets.
- `ai-research/preprocessing/extract_librispeech_dummy.py` — tiny real-English smoke set
  extraction from parquet to 16 kHz WAV + manifest.
- `ai-research/preprocessing/build_fleurs_manifest.py` — gained `--dataset-name` and
  `--language` options (defaults unchanged: `fleurs_bn`/`bn_in`) so the same builder
  produced `fleurs_en` (647 utterances). `tests/unit/test_preprocessing.py` still passes.
- `tests/unit/test_asr.py` — 17 tests (13 core: normalisation, WER/CER micro/macro, audio utils,
  noise/telephony/chunking, registry, CTC decoders, cloud guard rails; plus 4 parametrized
  local-engine smoke tests).
- `tests/unit/test_preprocessing.py` — one new test for the FLEURS manifest builder's
  `--language` / `--dataset-name` override (suite total 56 tests).

Config/docs:
- `backend/core/config.py` — ASR settings (`asr_engine`, `asr_language`,
  `asr_cloud_enabled`, Google/Azure speech credentials) and `asr_models_dir`.
- `.env.example` — ASR env vars with cloud disabled and empty credentials.
- `pyproject.toml`, `uv.lock` — `faster-whisper`, `sherpa-onnx` additions.
- `configs/datasets.yaml` — registered `librispeech_dummy`, `synthetic_en_tts`,
  `synthetic_mixed_tts`; `fleurs_en` updated to `status: downloaded_test`,
  `approval_required: false` after the approved download.
- `documentation/phase_5_speech_recognition.md`, `documentation/README.md`, `README.md`,
  `AGENTS.md`, `backend/README.md`, `ai-research/README.md`,
  `ai-research/preprocessing/README.md`, `tests/README.md`.
- `ai-research/notebooks/phase5_asr_eval.ipynb` — reproducible results notebook.

Data disk (outside git):
- `/mnt/supervision-ai/models/asr/{bangla_zipformer,shobdo_v3_mobile,whisper_small,shobdo_ear}/`
  + `SOURCES.json`; `/mnt/supervision-ai/models/tts/piper/` (synthetic TTS only).
- `/mnt/supervision-ai/datasets/speech/{synthetic_en_tts,synthetic_mixed_tts,librispeech_dummy}/`
  (audio + manifests + README).
- `/mnt/supervision-ai/datasets/speech/fleurs_en/` — FLEURS `en_us` test raw tar + TSV
  (SHA-256 in `raw/SHA256SUMS`), extracted WAVs in `raw/test/` (647 files, 392 MB), and
  `manifests/{manifest.jsonl,build_stats.json,audit_report.json,ATTRIBUTION.md}`
  (0 errors / 0 warnings). Outside git.
- `/mnt/supervision-ai/experiments/phase5/` — per-engine/dataset/condition prediction
  JSONL, metrics JSON, `phase5_summary.json`, `phase5_summary.md`.

## 9. Reproduce

```bash
cd /home/noxious/Documents/SuperVisionAI

# 0) Dependencies (already installed in Phase 5): uv sync
#    (faster-whisper, sherpa-onnx, ctranslate2 pinned in pyproject/lock)

# 1) FLEURS en_us test (downloaded 2026-12-30 with user approval; already on NVMe)
mkdir -p /mnt/supervision-ai/datasets/speech/fleurs_en/raw
curl -sS -L --fail -o /mnt/supervision-ai/datasets/speech/fleurs_en/raw/test.tsv \
  https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/test.tsv
curl -sS -L --fail -o /mnt/supervision-ai/datasets/speech/fleurs_en/raw/test.tar.gz \
  https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/audio/test.tar.gz
tar -xzf /mnt/supervision-ai/datasets/speech/fleurs_en/raw/test.tar.gz \
  -C /mnt/supervision-ai/datasets/speech/fleurs_en/raw
uv run python ai-research/preprocessing/build_fleurs_manifest.py \
  --fleurs-dir /mnt/supervision-ai/datasets/speech/fleurs_en \
  --language en_us --dataset-name fleurs_en
uv run python ai-research/preprocessing/dataset_audit.py \
  --manifest /mnt/supervision-ai/datasets/speech/fleurs_en/manifests/manifest.jsonl \
  --data-root /mnt/supervision-ai/datasets --hash-files \
  --report /mnt/supervision-ai/datasets/speech/fleurs_en/manifests/audit_report.json

# 2) Generate tiny English/mixed pipeline-check sets (already on NVMe)
uv run --with piper-tts python ai-research/preprocessing/make_synthetic_speech.py --mode en
# For mixed TTS, clone upstream github.com/muhib-karim/shobdo at db650b3f first:
#   git clone https://github.com/muhib-karim/shobdo /path/to/shobdo && git -C /path/to/shobdo checkout db650b3f
uv run python ai-research/preprocessing/make_synthetic_speech.py --mode mixed \
  --shobdo-repo /path/to/shobdo
uv run --with pyarrow python ai-research/preprocessing/extract_librispeech_dummy.py

# 3) Clean evaluations: CPU engines on all datasets
uv run python ai-research/evaluation/run_asr_eval.py \
  --engine bangla_zipformer --engine shobdo_ear \
  --dataset fleurs_bn --dataset fleurs_en --dataset librispeech_dummy \
  --dataset synthetic_en_tts --dataset synthetic_mixed_tts --device cpu

# 4) Clean evaluations: CTranslate2 engines on GPU (INT8)
#    Long runs: launch detached so an IDE/agent restart cannot kill them, and keep the
#    log on the data disk. The runner resumes from flushed JSONL rows (never overwrites
#    rows whose config_signature matches).
setsid nohup bash -c 'uv run python -u ai-research/evaluation/run_asr_eval.py \
  --engine shobdo_v3_mobile --engine whisper_small \
  --dataset synthetic_en_tts --dataset synthetic_mixed_tts \
  --dataset librispeech_dummy --dataset fleurs_en --dataset fleurs_bn \
  --device cuda --compute-type int8 >> /mnt/supervision-ai/experiments/phase5/gpu_clean.log 2>&1; \
  echo "EXIT=$?" >> /mnt/supervision-ai/experiments/phase5/gpu_clean.log' >/dev/null 2>&1 < /dev/null &

# 4b) FLEURS en follow-up (all 4 engines; CPU engines first, then GPU INT8)
setsid nohup bash -c 'uv run python -u ai-research/evaluation/run_asr_eval.py \
  --engine bangla_zipformer --engine shobdo_ear \
  --engine shobdo_v3_mobile --engine whisper_small \
  --dataset fleurs_en --device auto --compute-type int8 \
  >> /mnt/supervision-ai/experiments/phase5/fleurs_en_eval.log 2>&1; \
  echo "EXIT=$?" >> /mnt/supervision-ai/experiments/phase5/fleurs_en_eval.log' >/dev/null 2>&1 < /dev/null &

# 5) Robustness proxy: 100-utterance FLEURS subset, 7 conditions, all 4 engines
uv run python ai-research/evaluation/run_asr_eval.py \
  --engine bangla_zipformer --engine shobdo_ear \
  --engine shobdo_v3_mobile --engine whisper_small \
  --dataset fleurs_bn --sample 100 --seed 42 --tag rob100 \
  --conditions clean,noise_20db,noise_10db,noise_5db,noise_0db,telephony,low_volume

# 6) Aggregate
uv run python ai-research/evaluation/analyze_phase5_results.py

# 7) Verification
uv run pytest -q
uv run python scripts/health_check.py
uv run ruff check .
```

## 9.1 Verification record (2026-12-30)

- **Clean prediction files (20 = 4 engines × 5 datasets):** every file has exactly the
  expected rows (`fleurs_bn` 920, `fleurs_en` 647, `synthetic_en_tts` 59,
  `synthetic_mixed_tts` 40, `librispeech_dummy` 73 = 6,956 rows), all sample IDs unique
  and equal to the sorted manifest selection, 0 malformed JSON lines, and a single
  `config_signature` per file. `gpu_clean.log` and `fleurs_en_eval.log` end with
  `EXIT=0`; `shobdo_v3_mobile/fleurs_bn` and `whisper_small/fleurs_bn` were resumed from
  flushed JSONL rows after machine/IDE restarts and verified as contiguous sorted
  prefixes (no duplicates, no lost rows). The FLEURS `en_us` manifest passed
  `dataset_audit.py --hash-files` with 0 errors / 0 warnings and its 4 prediction files
  each have 647 unique rows matching the manifest order, `language == "en"`.
- **Robustness files (28 = 4 engines × 7 conditions):** every file has 100 rows, 100
  unique sample IDs, the exact same deterministic 100-ID selection across all engines
  and conditions, 0 malformed JSON lines, one `config_signature`, `tag == "rob100"`,
  `requested_sample == 100`; `robustness_rob100.log` ends with `EXIT=0`. Total saved
  predictions across clean + robustness: **9,756 rows** (6,956 + 2,800); 48 metric JSON
  files in total (20 clean + 28 robustness).
- **Tests:** `uv run pytest -q` → **56 passed in 11.99 s** (includes the 4 parametrized
  local-engine smoke tests on CPU; no GPU needed).
- **Lint:** `uv run ruff check .` → All checks passed; explicit ruff run on the four
  new research scripts (`run_asr_eval.py`, `analyze_phase5_results.py`,
  `make_synthetic_speech.py`, `extract_librispeech_dummy.py`) → All checks passed.
- **Health check:** `uv run python scripts/health_check.py` → **ALL CHECKS PASSED**
  (Python 3.12.16, `/mnt/supervision-ai` 98.5 GiB free, PyTorch 2.14.1+cu126, CUDA
  available on GTX 1050 Ti `sm_61`, GPU tensor test sums match CPU).
- **Notebook:** `ai-research/notebooks/phase5_asr_eval.ipynb` rebuilt and executed via
  `uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute
  --inplace ...` after adding FLEURS `en_us` → 15 cells, 7 code cells with execution
  counts 1–7, **0 errors** (includes the FLEURS `en_us` table and the updated findings
  section).
- **No cloud calls:** no network request to Google/Azure speech was made; cloud ASR is
  disabled by default and not imported by the evaluation runner.
- **Process note:** long GPU jobs were launched detached with logs on the NVMe disk.
  Two machine reboots / harness shell losses interrupted monitoring; the detached jobs
  or resumes completed with verified contiguous rows and zero corruption. No valid
  predictions were overwritten or deleted. `run_asr_eval.py` still lacks a single-writer
  lock and truncated-last-line tolerance (documented in §6).



## 10. Recommendation and next phase

- **Default local ASR:** keep **`bangla_zipformer`** as the default Bengali engine
  (`SUPERVISION_ASR_ENGINE=bangla_zipformer`, already set). It is the most accurate on
  FLEURS Bengali (7.41% WER / 1.95% CER), the fastest CPU engine besides the much less
  accurate Shobdo Ear, uses ~487 MB RSS and **no GPU**, and is the most robust to noise,
  telephony band-limiting and low volume. It leaves the 4 GiB GPU free for vision/OCR
  and for English Whisper when needed.
- **English:** use `whisper_small` (GPU INT8, lazy-loaded) for English speech with
  `language=en`; on FLEURS `en_us` it reached 6.83% WER / 2.69% CER / 37.71% exact at
  547 ms median (0.060 RTF) and 346 MB GPU, the only engine that produced real English
  (the others scored ~100% WER). Do not use the Bengali-specialised engines for English.
- **Fallbacks / not primary:** `shobdo_v3_mobile` can serve as a Bangla/Banglish fallback
  when Bangla-script English output is wanted, but on this hardware/data it is slower and
  much less accurate (37.27% WER). `shobdo_ear` is only suitable as a very fast rough
  draft or a future streaming component if an n-gram LM and noise handling are added.
- **Data still needed before claiming broad accuracy:** real Bengali-English code-mixed
  speech recordings, real Galaxy S21+ microphone/room/codec captures, and English
  robustness/noise evaluation (FLEURS `en_us` clean read speech is now done). Cloud ASR
  keys can be added later under the existing opt-in guard rails when approved.
- **Next phase:** **Phase 6 — Text-to-Speech (Bengali/English)** as listed in the roadmap:
  local TTS engine(s), Bengali/English clarity checks, latency, interruption/barge-in
  handling and resource footprint on this PC (CPU-preferred so the GPU stays available).
  Do not start Phase 6 work until the user confirms and supplies any needed approvals.

