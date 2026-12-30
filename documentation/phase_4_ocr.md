# Phase 4 — OCR Report (Bengali + English)

Date: 2026-12-30 · Status: **local OCR baseline implemented and evaluated on all
available data; real-world Bengali scene accuracy is still far from deployment quality;
real English benchmark and live cloud APIs remain pending**

> **Scope and honesty note:** every number below was measured on this machine
> (GTX 1050 Ti 4 GiB + 6-core CPU) with the scripts in `ai-research/evaluation/` and
> `backend/ocr/`. No engine was trained or tuned on the evaluation data. BanglaWild is
> CC-BY-NC-4.0 and evaluation-only. The synthetic Bengali/English/mixed sets are tiny
> pipeline checks, **not** real-world evidence. No cloud OCR API was called (no keys
> were provided and cloud OCR access is off by default).

## 1. Objectives and outcome

| Phase 4 requirement | Outcome |
|---|---|
| Bengali OCR (printed + real scene) | Tesseract 5.5 (`ben+eng`), EasyOCR 1.7.2 (`bn+en`), plus lightweight Shobdo Read v2.2 ONNX INT8 evaluated on all 2,535 BanglaWild test images |
| English OCR | Tesseract 5.5 (`eng`) and EasyOCR 1.7.2 (`en`) evaluated on a new local synthetic English set (16 test images); **no real English benchmark yet** |
| Bengali-English mixed | Local synthetic mixed-script set (12 test images) checks shaping + mixed reading order; EasyOCR/Tesseract both 100% exact on this tiny clean set |
| Accuracy, speed, VRAM/RAM | CER/WER/exact match (micro + macro), latency median/p95, throughput, peak GPU memory, peak CPU RSS, model sizes/load times |
| Difficult conditions / breakdowns | BanglaWild breakdowns by font style, context, occlusion, curved text, background complexity |
| Optional cloud adapter | Guarded adapters for Google Cloud Vision and Azure AI Vision Read implemented in `backend/ocr/cloud.py`; disabled by default, unit-tested with mocked HTTP only, **never called live** |
| Reproducible pipeline | `run_ocr_eval.py` (resumable per-prediction JSONL), `analyze_phase4_results.py`, notebook `phase4_ocr_eval.ipynb`, 13 new unit tests |

## 2. Environment and dependencies

- Hardware unchanged: GTX 1050 Ti 4 GiB (`sm_61`, Pascal, driver 580.196.07), 6C CPU,
  ~15 GiB RAM; PyTorch stayed pinned at `2.14.1+cu126` (verified by health check).
- System packages installed (apt, explained before install):
  `tesseract-ocr`, `tesseract-ocr-ben`, `tesseract-ocr-eng` → **Tesseract 5.5.0**
  with languages `ben`, `eng`, `osd`.
- Python dependencies added with `uv add` (explained before install):
  - `pytesseract 0.3.13` (Tesseract wrapper)
  - `easyocr 1.7.2` (brings `scikit-image 0.26.0`, `python-bidi 0.7.0`,
    `shapely 2.2.0`, etc.)
  - `onnxruntime 1.32.0` (CPU; brings `flatbuffers`, `protobuf`) for Shobdo Read
  - `easyocr` and `onnxruntime` were added after the initial plan to test a
    lightweight Bengali ONNX option recommended by the Phase 0 audit.
- Model weights stored on the NVMe data disk (not in git):
  - `/mnt/supervision-ai/models/ocr/easyocr/` — `craft_mlt_25k.pth` (80 MB),
    `bengali.pth` (206 MB), `english_g2.pth` (15 MB); ~300 MB total. Downloaded on
    first use into the data disk, not project-local `weights/`.
  - `/mnt/supervision-ai/models/ocr/shobdo_read/` — `shobdo-read-det-int8.onnx`
    (1.5 MB), `shobdo-read-rec-int8.onnx` (4.5 MB), `shobdo-read-meta.json`, plus
    upstream `README.md`, `LICENSE`, `SHA256SUMS.txt`; ~6 MB total. SHA-256 of the
    three runtime files matched the upstream `SHA256SUMS.txt` during download.
- Licenses (verify before distribution/commercial use; not legal advice):
  Tesseract code Apache-2.0 (traineddata licenses per tessdata), EasyOCR code
  Apache-2.0 (model checkpoints see EasyOCR model card), Shobdo v1.0.0 suite
  Apache-2.0 (clean-room ONNX weights; our engine wrapper is adapted from the upstream
  ReadONNX logic).

## 3. Evaluation data

| Dataset | Split | Size | Source / license | Use |
|---|---|---|---|---|
| BanglaWild | test (all records) | 2,535 images, 69,409 reference code points, 11,671 words | Real in-the-wild Bengali scene text; CC-BY-NC-4.0 | Primary real-scene Bengali evaluation, eval-only |
| Synthetic Bengali printed | test | 20 images | Local Pillow + Raqm, Noto Bengali (OFL-1.1) | Pipeline check only |
| Synthetic English printed | test | 16 images (236 total: 188/32/16) | Local Pillow + Raqm, DejaVu / Liberation fonts | Pipeline check only; no real English benchmark yet |
| Synthetic Bengali-English mixed | test | 12 images (160 total: 128/20/12) | Local Pillow + Raqm, per-script Noto Bengali + DejaVu/Liberation on a shared baseline | Pipeline check for mixed script + reading order |

Phase 4 added `ai-research/preprocessing/make_synthetic_en_mixed_ocr.py` with seed
phrase lists `data/en_seed_phrases.txt` (59 phrases) and `data/mix_seed_phrases.txt`
(40 phrases). Both new manifests passed `dataset_audit.py --hash-files` with
**0 errors / 0 warnings**; datasets are registered in `configs/datasets.yaml`.

BanglaWild composition: Handwritten 1,433 / Printed 643 / Artistic 459; contexts Wall
1,417, Vehicle 344, Signboard 319, Printed Material 258, Packaging 197; partial
occlusion 503, heavy 23; curved text 200; background Clean 2,158 / Moderate 279 /
Cluttered 98. No new external dataset was downloaded in Phase 4.

## 4. Protocol

### 4.1 Text normalization and metrics

Primary normalization (implemented in `backend/ocr/text.py`):

1. Unicode **NFC**.
2. Bengali nukta canonicalisation: `ড`+`়`→`ড়`, `ঢ`+`়`→`ঢ়`, `য`+`়`→`য়`
   (handles precomposed/decomposed inconsistency from fonts and recognizers).
3. **casefold** (Latin only; Bengali has no case).
4. Collapse whitespace runs to one space and strip ends.

Punctuation is kept in the primary metrics. **CER** = Levenshtein edit distance over
Unicode code points divided by reference code points; **WER** = token-level Levenshtein
divided by reference words. Micro = total edits / total reference units; macro = mean
of per-image rates. Exact match compares normalized strings. Limitation: CER over code
points is not a full Unicode grapheme-cluster metric, so a Bengali vowel sign is one
unit even when combining; this is documented and applied identically to all engines.
CER can exceed 100% when an engine produces many insertions.

### 4.2 Engines and fixed configurations

Configurations were fixed before the full run (no test-set tuning):

| Engine | Config | Language | Device / decoder |
|---|---|---|---|
| Tesseract 5.5.0 | `--oem 3`; `--psm 6` full-scene images, `--psm 7` synthetic single-line; `max_side=1280`; word boxes grouped into lines and read in reading order | `ben+eng` (Bengali/mixed); `eng` (English) | CPU |
| EasyOCR 1.7.2 | `Reader(['bn','en'])` / `['en']`; greedy decoder; `batch_size=1`; `canvas_size=1600`; `max_side=1280`; line boxes sorted top-to-bottom/left-to-right | `bn+en` / `en` | CUDA GPU (GTX 1050 Ti) when available |
| Shobdo Read v2.2 | ONNX Runtime INT8; `max_side=1280`; 4 CPU threads; `min_line_confidence=0.6`; DBNet-Lite detector + SVTR-LCNet recognizer, 188-symbol vocabulary | universal `bn` + Banglish | CPU |

All full-scene inputs are RGB and downsampled to max side 1280 px before inference to
bound memory on the 4 GiB GPU (an uncapped 3425×2170 image used ~2.7 GB with EasyOCR in
the initial smoke test). Synthetic line images are smaller and are not resized.
Latency excludes one-time model loading and, for EasyOCR, includes
`torch.cuda.synchronize()` before stopping the timer. Model loading was excluded from
per-image latency. All runs are full evaluation files; long runs were resumed in
chunks from flushed prediction JSONL rows (2 chunks EasyOCR, 3 chunks Tesseract;
verification asserted the final prediction count is 2,535 for every engine).

### 4.3 Reading order fix

Initial synthetic mixed-script testing showed EasyOCR's Bengali+Latin line got split by
an early fixed-row-grid sort (it returned `উঠুন Floor 3 এ` instead of `Floor 3 এ উঠুন`).
The final `sort_reading_order` groups boxes into visual rows using vertical-centre
distance (≤ half the taller box height), then sorts left-to-right; mixed exact match
went from 0/2 failures to 100% on the 12-image synthetic test. All reported metrics use
the corrected code.

## 5. Real in-the-wild Bengali results — BanglaWild test (n = 2,535)

Primary metric normalization as above. Every engine processed all 2,535 test images.

| Engine | Device | micro CER | macro CER | micro WER | exact match | median ms | p95 ms | throughput (img/s) | total processing s | peak CPU RSS MB | GPU peak alloc / reserved MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tesseract 5.5 (`ben+eng`, psm 6) | CPU | 180.48% | 284.53% | 323.95% | 0.59% | 441.7 | 1,212.9 | 1.85 | 1,370 | 89.4 | — |
| **EasyOCR 1.7.2 (`bn+en`, GPU)** | CUDA | **37.94%** | **45.63%** | **76.65%** | **6.31%** | 359.2 | 848.9 | 2.42 | 1,046 | 1,375.0 | 1,202 / 3,156 |
| Shobdo Read v2.2 INT8 (CPU) | CPU | 85.61% | 83.15% | 97.00% | 1.58% | **60.0** | **190.1** | **12.98** | **195** | **197.3** | — |

- Total processing seconds = mean latency × 2,535 (excludes model load). EasyOCR model
  load was ~4.1 s; Shobdo load ~0.065 s. Tesseract process RSS stayed at 89 MB; EasyOCR
  RSS 1,375 MB plus GPU memory. EasyOCR GPU reserved peaked at **3,156 MB** on a 4 GiB
  card (allocated 1,202 MB); it fits when run alone but is tight alongside the desktop,
  so OCR must be lazy-loaded/unloaded before other GPU models.
- **Coverage check:** EasyOCR was also the only engine with meaningful coverage:
  empty-prediction rate **1.1%** (29/2,535), images with CER ≤ 25% = 35.7% (906/2,535),
  CER ≤ 50% = 60.1% (1,524/2,535), CER ≤ 10% = 16.2% (411/2,535).
  Tesseract was empty on 24.3% (616/2,535) and emitted 108,465 predicted code points
  vs 69,409 reference (58% more characters — many scene-noise insertions inflate CER
  past 100%). Shobdo was empty on 50.7% (1,285/2,535) because its DBNet-Lite line
  detector produced no line above the 0.6 confidence filter on many cluttered scenes;
  total predicted text was only 16,244 code points.
- **EasyOCR is still not deployable for a blind/low-vision assistant:** only 6.31% of
  in-the-wild images are transcribed exactly, and even CER ≤ 25% covers just 35.7%.
  Real OCR accuracy on clean cropped signs is likely better than these full-scene
  numbers, but cropping/text-region detection is not yet part of the Phase 4 pipeline.

### 5.1 BanglaWild breakdowns (micro CER / exact match, sample counts in parentheses)

| Subset | Tesseract | EasyOCR | Shobdo |
|---|---|---|---|
| Handwritten (1,433) | 222.6% / 0.28% | 43.9% / 2.86% | 88.8% / 0.56% |
| Printed (643) | 118.7% / 0.78% | **27.7% / 14.46%** | 80.6% / 3.42% |
| Artistic (459) | 142.1% / 1.31% | 34.1% / 5.66% | 83.1% / 2.18% |
| Context: Printed Material (258) | 117.1% / 1.16% | **24.3% / 17.83%** | 81.5% / 3.88% |
| Context: Signboard (319) | 102.6% / 0.63% | 34.4% / 11.60% | 73.3% / 2.82% |
| Context: Packaging (197) | 142.5% / 0.00% | 32.7% / 9.14% | 92.3% / 3.05% |
| Context: Vehicle (344) | 175.0% / 0.87% | 51.4% / 6.10% | 83.2% / 0.58% |
| Context: Wall (1,417) | 210.3% / 0.49% | 39.9% / 2.68% | 88.2% / 0.92% |
| Curved text: No (2,335) | 176.1% / 0.64% | 36.3% / 6.77% | 85.0% / 1.71% |
| Curved text: Yes (200) | 243.9% / 0.00% | 61.9% / 1.00% | 94.7% / 0.00% |
| Occlusion: none (2,009) | 168.0% / 0.75% | 35.6% / 7.52% | 84.4% / 1.99% |
| Occlusion: Partial (503) | 224.6% / 0.00% | 47.3% / 1.79% | 90.1% / 0.00% |
| Occlusion: Heavy (23) | 283.2% / 0.00% | 38.6% / 0.00% | 96.1% / 0.00% |
| Background: Clean (2,158) | 160.6% / 0.70% | 35.9% / 7.32% | 84.3% / 1.85% |
| Background: Moderate (279) | 264.9% / 0.00% | 45.2% / 0.72% | 90.6% / 0.00% |
| Background: Cluttered (98) | 308.0% / 0.00% | 54.0% / 0.00% | 95.9% / 0.00% |

Full per-engine breakdown JSON (including WER) is in
`/mnt/supervision-ai/experiments/phase4/phase4_summary.json` and
`phase4_summary.md`. Heavy occlusion (23) and cluttered background (98) are small
subsets, so treat those rows as indicative only. Consistent patterns across all three:
printed text is easier than handwriting/artistic fonts; clean backgrounds beat
moderate/cluttered; curved text and partial occlusion hurt; Vehicle and Wall contexts
are hardest for EasyOCR.

## 6. Synthetic pipeline-check results (NOT real-world accuracy)

| Dataset (test split) | Engine | micro CER | micro WER | exact match | median ms |
|---|---|---|---|---|---|
| Bengali printed (n=20) | Tesseract | 29.35% | 23.08% | 85.00% | 94.6 |
| Bengali printed (n=20) | EasyOCR | **1.45%** | 7.69% | 80.00% | 84.6 |
| Bengali printed (n=20) | Shobdo | 5.43% | 7.69% | **85.00%** | **30.5** |
| English printed (n=16) | Tesseract | **0.00%** | **0.00%** | **100.00%** | 85.0 |
| English printed (n=16) | EasyOCR | **0.00%** | **0.00%** | **100.00%** | **29.6** |
| English printed (n=16) | Shobdo | 22.00% | 65.00% | 0.00% | 28.9 |
| Bengali-English mixed (n=12) | Tesseract | **0.00%** | **0.00%** | **100.00%** | 96.8 |
| Bengali-English mixed (n=12) | EasyOCR | **0.00%** | **0.00%** | **100.00%** | 84.1 |
| Bengali-English mixed (n=12) | Shobdo | 19.77% | 34.09% | 8.33% | 30.7 |

Notes:
- Tesseract's synthetic Bengali micro CER (29.35%) is dominated by 3 blank predictions
  for one phrase (`আমার চাবিটা কোথায় রেখেছিলাম`); the other 17/20 were exact. That is a
  real failure mode on some blurred/rotated variants, not hidden.
- EasyOCR made a few visually similar Bengali vowel-sign errors (`া` ↔ `ী`, `য়` ↔ `য`)
  and 4/20 non-exact; Shobdo added junk line fragments on some clean lines.
- Shobdo is a Bangla+Banglish model and is not expected to read pure English; its
  English results are included only to show the language mismatch.
- These sets are rendered locally from fixed seed phrases and fonts. Do not cite these
  numbers as real OCR accuracy.

## 7. Cloud OCR adapters (prepared, not used)

`backend/ocr/cloud.py` defines a guarded adapter interface for later testing when API
keys are supplied:

| Provider | Env vars (all empty by default) | REST call |
|---|---|---|
| `google_cloud_vision` | `SUPERVISION_OCR_CLOUD_ENABLED=true`, `SUPERVISION_GOOGLE_CLOUD_VISION_API_KEY` | Cloud Vision `DOCUMENT_TEXT_DETECTION` |
| `azure_ai_vision` | `SUPERVISION_OCR_CLOUD_ENABLED=true`, `SUPERVISION_AZURE_VISION_ENDPOINT`, `SUPERVISION_AZURE_VISION_KEY` | Image Analysis 4.0 `features=read` |

Safety guards: cloud OCR is disabled by default even if keys exist; `load()` raises
`CloudOCRDisabled` / `CloudOCRNotConfigured` before any network call; error messages
never include keys; local evaluation runner does not import cloud adapters. Unit tests
use `httpx.MockTransport` to verify request shape, parsing, and the disabled/missing-key
errors. **No live cloud call has been made** because no keys were provided; live
accuracy, quotas, data-handling terms, and cost remain unverified. When keys are ready,
run a separate approval-gated comparison rather than putting keys in git or `.env`
shared to others.

## 8. Known gaps and blockers

- **Real English OCR benchmark:** none downloaded yet. `english_ocr/` has only the
  README plus the Phase 4 synthetic set. TextOCR (`CC-BY-4.0`), DocLayNet
  (`CDLA-Permissive-1.0`), and HierText (`CC-BY-SA-4.0`) remain un-downloaded and
  require explicit approval (network/disk budget + license choice); synthetic English
  100% exact is not evidence of real-world English accuracy.
- **Real-scene Bengali accuracy:** EasyOCR 37.9% micro CER / 6.3% exact on BanglaWild
  is not suitable for a navigation/reading assistant without human confirmation. The
  pipeline currently feeds whole scene images to OCR; text-region detection/cropping
  (e.g., reusing scene detection or a text detector), multiple crops/zoom, and
  confidence-based "cannot read" responses are needed. No test-set tuning was done;
  any future improvement must be validated on a held-out real set, not tuned on
  BanglaWild.
- **No training split for Bengali OCR:** BanglaWild is eval-only and CC-BY-NC; synthetic
  data is tiny and not real-world. A production Bengali OCR fine-tune needs an approved
  real training corpus (and license check), plus CPU/GPU budget.
- **Tesseract is the wrong tool for full-scene photos:** it is accurate on clean
  synthetic lines/English but emits heavy scene-noise insertions on BanglaWild. Keep it
  for document/clean-crop OCR, not wild scene images.
- **Shobdo Read** is tiny/fast on CPU (6 MB ONNX, 60 ms median) but misses half of
  BanglaWild images after the 0.6 confidence filter and is weak on English; useful only
  as an experimental on-device/CPU fallback, not the primary scene OCR.
- **GPU memory headroom:** EasyOCR reserved 3.16 GB on the 4 GiB card during full-scene
  runs; only one GPU OCR model should be loaded at a time. No test yet with the phone
  camera/backend service resident.
- **Real phone captures:** none yet (Galaxy S21+ integration is later); real
  lighting/angle/motion-blur/glare tests must be run when capture exists.
- **Cloud keys:** user will provide API keys during testing; no paid/cloud data
  transfer has happened. Cloud providers' Bengali quality is unknown and requires
  explicit permission to test with any non-public image.
- **Noise/format edge case:** reading-order grouping and line joining still use simple
  heuristics; right-to-left/vertical/multi-column layouts are not handled specially.

## 9. Files added/modified

Code:
- `backend/ocr/__init__.py`, `types.py`, `text.py`, `preprocess.py`, `cloud.py` — shared
  OCR types, normalization/CER/WER, image prep + reading order, guarded cloud adapters.
- `backend/ocr/engines/{__init__,tesseract,easyocr,shobdo}.py` — lazy-loading local
  engine wrappers and registry.
- `ai-research/evaluation/run_ocr_eval.py` — resumable evaluation runner (JSONL
  predictions + metrics JSON, breakdowns, latency/VRAM/RSS).
- `ai-research/evaluation/analyze_phase4_results.py` — writes `phase4_summary.json`
  and `phase4_summary.md`.
- `ai-research/preprocessing/make_synthetic_en_mixed_ocr.py` +
  `ai-research/preprocessing/data/{en_seed_phrases,mix_seed_phrases}.txt`.
- `tests/unit/test_ocr.py` — 13 tests (normalization, CER/WER, reading order, registry,
  Tesseract/Shobdo smoke, cloud adapters mocked).

Config/docs:
- `backend/core/config.py` — OCR defaults + cloud placeholders, `ocr_models_dir`.
- `.env.example` — OCR env vars with cloud disabled and empty credentials.
- `pyproject.toml`, `uv.lock` — pytesseract, easyocr, onnxruntime additions.
- `configs/datasets.yaml` — registered synthetic English + mixed OCR datasets.
- `documentation/phase_4_ocr.md`, `documentation/README.md`, `README.md`, `CLAUDE.md`,
  `backend/README.md`, `ai-research/README.md`,
  `ai-research/preprocessing/README.md`.
- `ai-research/notebooks/phase4_ocr_eval.ipynb` — reproducible results notebook.

Data disk (outside git):
- `/mnt/supervision-ai/models/ocr/easyocr/` and `.../shobdo_read/` weights.
- `/mnt/supervision-ai/datasets/english_ocr/synthetic_english_printed/` and
  `/mnt/supervision-ai/datasets/bengali_ocr/synthetic_banglish_mixed/` (manifests +
  audit report + attribution + images).
- `/mnt/supervision-ai/experiments/phase4/` — per-engine prediction JSONL, metrics
  JSON, `phase4_summary.json`, `phase4_summary.md`.

## 10. Reproduce

```bash
cd /home/noxious/Documents/SuperVisionAI

# 0) System packages (already installed in Phase 4, requires sudo):
#    sudo apt-get install -y tesseract-ocr tesseract-ocr-ben tesseract-ocr-eng
#    python deps: uv sync (pytesseract, easyocr, onnxruntime pinned in pyproject/lock)

# 1) Generate synthetic pipeline-check data (already generated on NVMe):
uv run python ai-research/preprocessing/make_synthetic_en_mixed_ocr.py --variants 4 --seed 42

# 2) Synthetic test splits (pipeline check only)
uv run python ai-research/evaluation/run_ocr_eval.py \
  --engine tesseract --engine easyocr --engine shobdo \
  --dataset synthetic_bangla_printed \
  --dataset synthetic_english_printed \
  --dataset synthetic_banglish_mixed \
  --no-resume

# 3) Full BanglaWild test split (resumable; chunk with timeout if needed)
uv run python ai-research/evaluation/run_ocr_eval.py --engine shobdo --dataset banglawild --no-resume
uv run python ai-research/evaluation/run_ocr_eval.py --engine tesseract --dataset banglawild
uv run python ai-research/evaluation/run_ocr_eval.py --engine easyocr --dataset banglawild

# 4) Aggregate
uv run python ai-research/evaluation/analyze_phase4_results.py

# 5) Verification
uv run pytest -q
uv run python scripts/health_check.py
uv run ruff check .
```

Verification actually run at the end of Phase 4: `uv run pytest -q` → **38 passed**
(25 existing + 13 new OCR tests); `uv run python scripts/health_check.py` →
**ALL CHECKS PASSED**; `uv run ruff check .` → **All checks passed!**; notebook code cells
executed against the saved summary with no errors.

## 11. Recommendation and next phase

- **Default local OCR baseline for Phase 4+ integration:** EasyOCR (`bn+en`, GPU)
  because it is clearly most accurate on real Bengali scene text and handles mixed
  script; lazy-load it, keep `max_side=1280`/`canvas_size=1600`, unload before other
  GPU models. Do not present raw OCR output without confidence/uncertainty handling.
- **Shobdo Read** stays as a fast CPU experiment/fallback for clean line crops; it is
  not accurate enough as a primary scene OCR. **Tesseract** stays for document/clean
  printed-line OCR (and is an English baseline), not full-scene photos.
- Before shipping OCR to the user, add text-region detection/cropping + confidence
  gating, and evaluate on a real held-out set (and on real S21+ captures when available).
- **API keys needed later for testing:** `SUPERVISION_GOOGLE_CLOUD_VISION_API_KEY` (for
  Google Cloud Vision) and/or `SUPERVISION_AZURE_VISION_ENDPOINT` +
  `SUPERVISION_AZURE_VISION_KEY` (for Azure AI Vision Read), plus explicit
  `SUPERVISION_OCR_CLOUD_ENABLED=true` at test time only. Do not commit keys; never
  send private images to cloud OCR without permission.
- **Next phase:** **Phase 5 — Speech recognition** (Bengali/English/mixed ASR, WER,
  latency) using the FLEURS Bengali test data and a local-first evaluation, while OCR
  baseline code is ready for later backend/phone integration.
