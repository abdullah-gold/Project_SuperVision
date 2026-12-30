# preprocessing

Dataset manifest, duplication/leakage checks, and reproducible builders for Super
Vision AI. All data outputs go to `/mnt/supervision-ai/datasets/<category>/<dataset>/`
(`raw/`, `interim/`, `processed/`, `manifests/`); nothing is edited inside `raw/`.

## Core library

| File | Purpose |
|---|---|
| `manifest.py` | Manifest schema constants, JSONL read/write, validation, grouped hash splits |
| `hashing.py` | SHA-256 file hash, 64-bit dHash, Hamming distance |
| `dataset_audit.py` | CLI audit: schema, missing files, bbox bounds, OCR/ASR fields, duplicates, leakage, class balance |

Run an audit:

```bash
uv run python ai-research/preprocessing/dataset_audit.py \
  --manifest /mnt/supervision-ai/datasets/objects/coco_2017/manifests/manifest.jsonl \
  --data-root /mnt/supervision-ai/datasets --hash-files \
  --report /mnt/supervision-ai/datasets/objects/coco_2017/manifests/audit_report.json
```

## Dataset builders / fetchers

| File | Dataset | Output manifest |
|---|---|---|
| `build_coco_manifest.py` | COCO 2017 val (uses JSON; skips crowd boxes) | `objects/coco_2017` |
| `extract_coco_from_parquet.py` | Extracts val2017 JPEGs from HF parquet mirror (`uv run --with pyarrow`) | `objects/coco_2017/raw/val2017` |
| `build_fleurs_manifest.py` | FLEURS test manifest (default Bengali; `--language en_us --dataset-name fleurs_en` for the approved English test download; uses `soundfile` for FLOAT WAVs) | `speech/fleurs_bn`, `speech/fleurs_en` |
| `make_synthetic_speech.py` | Phase 5 synthetic ASR pipeline checks: `--mode en` (Piper TTS, needs `uv run --with piper-tts`) and `--mode mixed` (Shobdo Voice v2 Pro via local upstream repo clone) → 16 kHz mono WAV | `speech/synthetic_en_tts`, `speech/synthetic_mixed_tts` |
| `extract_librispeech_dummy.py` | Tiny real-English smoke set from `hf-internal-testing/librispeech_asr_dummy` parquet (9.2 MB; needs `uv run --with pyarrow`) | `speech/librispeech_dummy` |
| `build_banglawild_manifest.py` | BanglaWild CSV + images (PNG fallback, NFC text, stem IDs) | `bengali_ocr/banglawild` |
| `make_synthetic_bn_ocr.py` | Synthetic printed Bengali OCR (deterministic, grouped splits) | `bengali_ocr/synthetic_bangla_printed` |
| `make_synthetic_en_mixed_ocr.py` | Synthetic English + Bengali-English mixed OCR pipeline checks (deterministic, grouped splits) | `english_ocr/synthetic_english_printed`, `bengali_ocr/synthetic_banglish_mixed` |
| `fetch_open_images_subset.py` | Streams HF Open Images val shards, keeps Door/Stairs/Ladder/Door handle rows (`uv run --with pyarrow`; needs scratch space on NVMe) | `obstacles/open_images_v7/raw` |
| `build_open_images_manifest.py` | Matched rows + per-image license metadata → manifest | `obstacles/open_images_v7` |

## Data files

- `data/bn_seed_phrases.txt` — 63 hand-written Bengali phrases used by
  `make_synthetic_bn_ocr.py` (same phrase never crosses train/val/test).
- `data/en_seed_phrases.txt` — 59 English phrases for `make_synthetic_en_mixed_ocr.py`
  and the `synthetic_en_tts` speech pipeline check.
- `data/mix_seed_phrases.txt` — 40 Bengali-English mixed phrases (same never-cross rule),
  also used for the `synthetic_mixed_tts` speech pipeline check.
- `speech/fleurs_en/` (647 utterances, 1.77 h) is the real English read-speech eval set,
  downloaded 2026-12-30 with explicit user approval; see its `manifests/ATTRIBUTION.md`.
- `speech/synthetic_*` and `speech/librispeech_dummy` are tiny (40-73 utterances)
  generated/evaluation-only test sets; see each dataset's `README.md` on the data disk.
  Piper TTS voice weights are kept under `/mnt/supervision-ai/models/tts/piper/` (not a
  runtime engine).

## Typical order per dataset

1. Fetch/extract raw files into `raw/` (keep untouched).
2. Run the builder → `manifests/manifest.jsonl`, `manifests/build_stats.json`.
3. Run `dataset_audit.py --hash-files` → `manifests/audit_report.json`.
4. Write `manifests/ATTRIBUTION.md` (source, license, quirks, limitations).
5. Update `configs/datasets.yaml` and the phase documentation.

Unit tests: `tests/unit/test_preprocessing.py` (temp-dir fixtures only; no network).
