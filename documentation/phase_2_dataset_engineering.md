# Phase 2 — Dataset Engineering Report

Date: 2026-12-29 · Status: **complete for approved Tier 1 data (5 datasets prepared, 5 audits passing)**

> **Approval & licensing:** Tier 1 downloads were explicitly approved by the user
> ("ok do phase 2"). No large dataset was downloaded without approval. Licenses below
> were read from public dataset pages/papers/archives on 2026-12-29 and must be
> re-verified before any redistribution or commercial use; this is not legal advice.
> No user-private data was collected or uploaded.

## 1. Objectives

- Define what data each AI component needs (objects, obstacles, OCR, ASR, TTS, scenes).
- Identify public datasets, licenses, and download sources.
- Download an approved evaluation-focused starter set into the NVMe data partition.
- Check class balance, data quality, duplicates, annotation alignment, and leakage.
- Provide reproducible preprocessing/manifest/audit scripts and grouped splits.
- Define consent-based custom capture needs that public data cannot cover.

## 2. Data requirements

| Domain | Requirement | Public candidates | Custom / synthetic need |
|---|---|---|---|
| General objects | person, furniture, vehicles, animals, everyday items | COCO 2017, Open Images V7 | — |
| Obstacles / navigation | **door, stairs, ladder, door handle, obstacles, step edges** | Open Images V7 (has Door, Stairs, Ladder, Door handle). No handrail/step-edge class. | Custom phone-camera captures of real stairs/doors/obstacles |
| Keys / small objects | key, keyring, phone, wallet | **Not in COCO or Open Images V7.** Roboflow Universe key datasets (licenses vary) | Custom captures + careful small-object annotation; hardest task |
| Bengali printed OCR | lines/words from signs, labels, documents | Synthetic Bengali fonts; BanglaWild (real scene eval, CC-BY-NC) | Real printed-document corpus; synthetic is only a starter |
| Bengali handwritten OCR | optional stretch goal | BanglaWild contains handwriting (1,433 images); BN-HTRd (Mendeley, verify terms) | — |
| English OCR | scene text + documents | TextOCR, DocLayNet, HierText (not downloaded yet) | Synthetic renders if needed |
| Bengali ASR | read + conversational + noisy phone-mic speech | FLEURS bn (downloaded eval); Common Voice bn, OpenSLR 37/53, SUBAK.KO (not downloaded) | Scripted Bengali/English/Banglish commands on target phone |
| English ASR | command vocabulary | LibriSpeech dev-clean, FLEURS en (not downloaded) | Same scripted command set |
| Mixed Bengali-English (Banglish) | code-mixed commands | Limited in public corpora | **Custom scripted + spontaneous recordings with consent** |
| TTS evaluation | reference audio + text for pronunciation checks | FLEURS bn references; OpenSLR 37 (not downloaded) | Native-speaker listening checks |
| Scene understanding | indoor/outdoor scenes | COCO/Open Images cover many indoor/outdoor objects; COCO-Stuff/ADE20K optional (not downloaded) | Custom phone captures |

Full machine-readable registry: `configs/datasets.yaml` (23 candidate datasets with URLs,
licenses, scale, priority, status, approval flag).

## 3. Datasets actually prepared (Tier 1)

All data lives under `/mnt/supervision-ai/datasets` (dedicated NVMe partition). Every
dataset has `manifests/manifest.jsonl`, `manifests/audit_report.json`, and
`manifests/ATTRIBUTION.md`.

| Dataset | Location | Records | Split | License | Size | Audit |
|---|---|---|---|---|---|---|
| COCO 2017 val | `objects/coco_2017` | 4,952 images, 36,335 boxes, 80 classes | `val` (eval only) | Annotations CC-BY-4.0; per-image Flickr licenses vary | 1.6 GB | 0 errors, 0 warnings |
| Open Images V7 val obstacle subset | `obstacles/open_images_v7` | 278 images, 2,106 boxes, 113 classes | `val` (eval only) | Annotations CC-BY-4.0; per-image Flickr license recorded | 123 MB | 0 errors, 0 warnings |
| FLEURS Bengali (bn_in) test | `speech/fleurs_bn` | 920 utterances, 3.43 h, 16 kHz mono | `test` (eval only) | CC-BY-4.0 | 1.4 GB | 0 errors, 0 warnings |
| BanglaWild | `bengali_ocr/banglawild` | 2,535 in-the-wild scene-text images | `test` (eval only) | **CC-BY-NC-4.0 (non-commercial)** | 4.8 GB | 0 errors, 0 warnings |
| Synthetic Bengali printed OCR | `bengali_ocr/synthetic_bangla_printed` | 252 images (63 phrases × 4 variants) | train 200 / val 32 / test 20 | project-generated; fonts OFL-1.1 | 2.8 MB | 0 errors, 0 warnings |

**Total data disk usage:** ~7.8 GB on `/mnt/supervision-ai`; **102 GB free** after Phase 2.

### 3.1 COCO 2017 val2017
- Source: images from Hugging Face mirror `detection-datasets/coco` (two val parquet
  files, 807,426,880 bytes of JPEGs extracted); annotations from `merve/coco`
  `annotations/instances_val2017.json` (official COCO file; verified 5,000 images,
  36,781 annotations, 80 categories, SHA-256
  `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`).
- The official image server (`images.cocodataset.org`) was ~60 KB/s from this network
  (estimated 3.5 hours for 778 MB); partial downloads were removed after the mirror
  extraction succeeded.
- 4,952 annotated images were available in the mirror; the 48 unannotated val2017 images
  are absent. 446 crowd annotations are skipped by the manifest builder; 36,335 non-crowd
  boxes are normalised to `[x, y, w, h]` in `[0, 1]`.
- Class balance (val boxes): highest `person` 10,777, `car` 1,918, `chair` 1,771,
  `book` 1,129, `bottle` 1,013, `cup` 895; lowest `toaster` 9, `hair drier` 11,
  `scissors` 36, `microwave` 55, `toothbrush` 57, `parking meter` 60. Ratio max:min ≈
  1,197:1 (evaluation set only; no imbalance warning expected).
- Duplicate check: 4,952 unique images, 0 exact SHA-256 duplicates, 0 group/split leaks.

### 3.2 Open Images V7 validation obstacle subset
- Classes kept: **Door, Stairs, Ladder, Door handle** (all classes available in Open
  Images V7; there is no `Key` class).
- Raw local metadata: `oidv7-class-descriptions-boxable.csv`,
  `validation-annotations-bbox.csv` (25 MB, Open Images `v5` path),
  `validation-images-with-rotation.csv` (15 MB, per-image license/author/URL).
- Image access: official Flickr URLs in `validation-images-with-rotation.csv` returned
  **HTTP 403/429** from this network. Images were streamed from the public Hugging Face
  mirror `vikhyatk/openimages-bbox` (validation split, 24 parquet shards, 11.58 GB,
  images resized to max 1024 px). All 24 shards were processed; shards were deleted after
  extraction (`raw/download_manifest.json` records provenance and per-shard counts).
- Result: **278 images** (all validation images containing a target class), **2,106
  object boxes**, 113 distinct classes. Target boxes: **Door 287** (204 images),
  **Stairs 45** (36 images), **Ladder 27** (21 images), **Door handle 36** (30 images).
  Other common labels in these images include Window 354, Building 99, Wheel 96, Person 78.
- Quality: 0 missing/corrupt images, all bbox coordinates valid; visual box-alignment
  spot check passed (Stairs spiral staircase and Door handle examples rendered and
  inspected). 0 exact SHA-256 duplicates.
- Limitations: validation-only (no training data); mirror images are max 1024 px; rare
  obstacle classes are few (Ladder 21 images, Stairs 36 images) — far below what is
  needed for fine-tuning.

### 3.3 FLEURS Bengali (bn_in) test split
- Source: `google/fleurs` on Hugging Face: `data/bn_in/test.tsv` (1.1 MB) and
  `data/bn_in/audio/test.tar.gz` (630 MB, extracted to `raw/test/`, 920 WAV files).
- License CC-BY-4.0; evaluation only (`split=test`).
- Audio format: 16 kHz mono **FLOAT** WAV (not PCM16); durations 4.26 s min, 12.78 s
  median, 34.56 s max; total 12,360.18 s = 3.433 h; 0 declared-sample-count mismatches.
- Text: standardised `transcription` column, NFC-normalised (raw kept by source TSV).
- Metadata quirk: all 920 rows have `gender=MALE`; no speaker ID column exists in the
  TSV. Recorded as a dataset limitation (cannot test gender-balanced ASR with this split).
- 0 exact duplicates, 0 errors/warnings.

### 3.4 BanglaWild
- Source: Kaggle `sadabshiper/banglawild-in-the-wild-bengali-scene-text-dataset`
  (public Kaggle dataset API worked without credentials; 2.4 GB zip). The GitHub
  repository `SadabShiper/BanglaWild` is documentation-only ("Code Under Construction").
- Archive: 2,535 images + `BanglaWild_master.csv`; extracted to `raw/images/` and
  `raw/BanglaWild_master.csv`; raw zip kept in `raw/kaggle/` (2.4 GB) plus cloned repo
  (docs only).
- License: **CC-BY-NC-4.0 — non-commercial evaluation only**; all records `split=test`.
- Upstream release quirks found and handled in the manifest builder (raw files untouched):
  - 175 CSV rows declare `SHIP_*.jpg` but the release contains `SHIP_*.png` →
    extension fallback; actual file name stored in `meta.actual_file_name`.
  - `Serial` column is empty for 175 rows and restarts across collection batches
    (1,633 unique values for 2,535 rows) → stable sample IDs use the file stem
    (`banglawild:DIP_00001`, `banglawild:SHIP_01075`, …).
  - 802 ground-truth strings change under NFC (Unicode NFC decomposes precomposed Bengali
    YYA/RRA etc. into base + nukta); normalised text in `text`, original in
    `meta.raw_ground_truth`.
- Composition: Context — Wall 1,417, Vehicle 344, Signboard 319, Printed Material 258,
  Packaging 197; Font Style — Handwritten 1,433, Printed 643, Artistic 459; Occlusion —
  none 2,009, Partial 503, Heavy 23; Curved Text 200.
- Duplicates: 0 exact SHA-256 duplicates despite repeated slogan texts (e.g. 9 images of
  the same slogan are different photos). 0 errors/warnings.

### 3.5 Synthetic Bengali printed OCR
- Generated locally by `ai-research/preprocessing/make_synthetic_bn_ocr.py`:
  63 hand-written Bengali seed phrases (`data/bn_seed_phrases.txt`) × 4 variants = **252
  images** (2.8 MB), seed 42, deterministic.
- Fonts: system Noto Sans Bengali / Noto Serif Bengali (regular + bold, OFL-1.1);
  Pillow built with Raqm/HarfBuzz (verified `raqm: True`, `harfbuzz: True`) so conjuncts
  render correctly. Font SHA-256 hashes and generation parameters are saved in
  `manifests/generation_meta.json`; visual spot check of rendered images passed.
- Rendering variations: font face, font size 34–52, random grey background/text colour,
  slight rotation (±1.5°, ±2.5°), optional Gaussian blur (0.6 / 1.0).
- Split: grouped by phrase (same phrase never crosses splits), deterministic hash:
  **train 200 / val 32 / test 20**; 0 errors/warnings, 0 exact duplicates.
- **Not real-world data** — starter training/plumbing data only; must not be used to
  claim real OCR accuracy.

## 4. Sources, licenses, and access notes

- **CC-BY-4.0** (COCO annotations, Open Images annotations, FLEURS): attribution required.
- **Per-image Flickr licenses** (COCO, Open Images): stored per image where available
  (`licenses` in COCO JSON; `meta.license_url` in Open Images manifest). Review before
  redistribution/commercial use.
- **CC-BY-NC-4.0** (BanglaWild): non-commercial evaluation only; never train on it or mix
  into a commercial product without permission.
- **OFL-1.1** fonts (synthetic Bengali OCR): rendered outputs are project-generated.
- Deferred datasets (not downloaded; see `configs/datasets.yaml`): Common Voice bn,
  TextOCR, DocLayNet, HierText, LibriSpeech, OpenSLR 37/53, SUBAK.KO, Shrutilipi,
  Ben-10, IndicVoices, BN-HTRd, COCO-Stuff, ADE20K, Roboflow key datasets, and all
  train splits of COCO/Open Images. Each needs approval/license check before download.
- Attribution files: `manifests/ATTRIBUTION.md` inside each dataset directory.

## 5. On-disk layout

```
/mnt/supervision-ai/datasets/
├── README.md
├── objects/              # coco_2017 (val), README
├── obstacles/            # open_images_v7 (val obstacle subset), README
├── bengali_ocr/          # banglawild, synthetic_bangla_printed, README
├── english_ocr/          # README only (no data downloaded yet)
├── speech/               # fleurs_bn (test), README
└── scene_understanding/  # README only (no data downloaded yet)
```

Each dataset follows `raw/`, `interim/`, `processed/`, `manifests/`:

```
<category>/<dataset_name>/
├── raw/          # untouched downloaded/extracted files (never edited)
├── interim/      # temporary converted files
├── processed/    # model-ready files (synthetic images live here)
└── manifests/    # manifest.jsonl, audit_report.json, build_stats.json, ATTRIBUTION.md
```

`ai-research/datasets` is a symlink to `/mnt/supervision-ai/datasets`.

## 6. Manifest format

One JSON object per line (`manifest.jsonl`), UTF-8, described in
`ai-research/preprocessing/manifest.py`:

```json
{"sample_id": "open_images_v7:val:00794645d77184eb", "dataset": "open_images_v7",
 "task": "detection", "split": "val",
 "source_group": "open_images_v7:image:00794645d77184eb",
 "path": "obstacles/open_images_v7/raw/images/00794645d77184eb.jpg",
 "license": "CC-BY-4.0 annotations; image: CC-BY-2.0",
 "labels": [{"class": "Door", "bbox": [0.603245, 0.336283, 0.20354, 0.559734]}]}
```

- Required fields: `sample_id`, `dataset`, `task` (`detection|ocr|asr|scene`), `split`
  (`train|val|test`), `source_group`, `path`, `license`.
- `source_group` is the leakage-prevention key (image ID, phrase ID, utterance/ speaker,
  document, video).
- `bbox` is normalised `[x, y, w, h]` in `[0, 1]`; values are clamped and rounded to 6
  decimals so `x + w <= 1` and `y + h <= 1` (a rounding bug found on one COCO motorcycle
  box was fixed and covered by a regression test).
- OCR/ASR records carry `text` (NFC UTF-8); ASR also `duration_s`, `meta.sample_rate`,
  `meta.channels`, `meta.subtype`, `meta.gender`. Records carry `sha256` for stored files.
- Detection records keep all boxes present in the image (COCO 80 classes; Open Images
  113 classes in the subset); evaluators can restrict metrics to target classes.

## 7. Splitting and leakage prevention

- **Grouped deterministic hash split** `assign_group_splits()`: SHA-256 of
  `seed:source_group` maps groups to train/val/test at 80/10/10; same group never crosses
  splits; results stable across reruns; input records are not mutated.
- Synthetic Bengali OCR: 63 phrase groups → 200/32/20 (train/val/test).
- COCO val, Open Images val, FLEURS test, BanglaWild test are **evaluation-only** frozen
  splits; they must not be used for training/fine-tuning.
- Exact duplicates prevented via SHA-256 (computed for every downloaded file; 0 exact
  duplicates found in any dataset). `dhash_image()` + `hamming_distance()` provide a
  64-bit perceptual hash for future near-duplicate review.
- Leakage checks in `dataset_audit.py`: error if a `source_group` appears in >1 split, or
  if identical SHA-256 appears across splits.
- Train datasets for object detection still need to be added (COCO train / Open Images
  train or custom captures) before fine-tuning; only evaluation splits exist now.

## 8. Implemented Phase 2 tooling

- `ai-research/preprocessing/manifest.py` — JSONL I/O, schema validation, grouped splits.
- `ai-research/preprocessing/hashing.py` — `sha256_file`, `dhash_image`, `hamming_distance`.
- `ai-research/preprocessing/dataset_audit.py` — audit CLI: schema, files, bbox bounds,
  OCR/ASR fields, durations, split/task/class counts, exact duplicates across/within
  splits, group leakage, class imbalance (>10:1) and missing-from-train warnings.
- `ai-research/preprocessing/build_coco_manifest.py` — COCO JSON → manifest; skips crowd
  and unlabeled images; clamps rounded bboxes.
- `ai-research/preprocessing/extract_coco_from_parquet.py` — extracts val2017 JPEGs from
  HF parquet mirror and verifies IDs/sizes against official JSON (needs pyarrow, one-off).
- `ai-research/preprocessing/build_fleurs_manifest.py` — FLEURS TSV + WAV → ASR manifest
  (uses `soundfile` for FLOAT WAVs).
- `ai-research/preprocessing/build_banglawild_manifest.py` — BanglaWild CSV + images →
  OCR manifest with PNG fallback, stable stem IDs, NFC text.
- `ai-research/preprocessing/make_synthetic_bn_ocr.py` + `data/bn_seed_phrases.txt` —
  deterministic synthetic Bengali OCR generation.
- `ai-research/preprocessing/fetch_open_images_subset.py` — streams HF Open Images
  validation shards, saves rows containing target classes (needs pyarrow, one-off;
  scratch dir must be on NVMe, not the 7.6 GB `/tmp` tmpfs).
- `ai-research/preprocessing/build_open_images_manifest.py` — matched rows + per-image
  license metadata → manifest.
- `ai-research/preprocessing/data/bn_seed_phrases.txt` — Bengali seed phrase corpus.
- Folder index READMEs: `ai-research/README.md`, `ai-research/preprocessing/README.md`,
  `backend/README.md`, `documentation/README.md`, `scripts/README.md`, `tests/README.md`.
- `tests/unit/test_preprocessing.py` — 12 preprocessing tests (synthetic temp fixtures
  only; include group split, audit errors/warnings, hashing, coco bbox edge clamp,
  fleurs parse, banglawild fallback/NFC, open-images bbox conversion).
- `configs/datasets.yaml` — dataset registry (statuses updated after downloads).

### Verification executed (2026-12-29)

| Check | Result |
|---|---|
| `uv run pytest -q` | **15 passed** (3 foundation + 12 preprocessing), 1 harmless Starlette/httpx warning |
| `uv run ruff check backend scripts tests ai-research/preprocessing` | All checks passed |
| COCO audit (`--hash-files`) | 4,952 records, 0 errors, 0 warnings |
| Open Images audit (`--hash-files`) | 278 records, 2,106 boxes, 0 errors, 0 warnings |
| FLEURS audit (`--hash-files`) | 920 records, 0 errors, 0 warnings |
| BanglaWild audit (`--hash-files`) | 2,535 records, 0 errors, 0 warnings |
| Synthetic OCR audit (`--hash-files`) | 252 records, 0 errors, 0 warnings |
| Visual spot checks | Synthetic Bengali conjuncts rendered correctly; Open Images Stairs/Door handle boxes aligned with objects |
| `configs/datasets.yaml` parse | 23 entries: 5 prepared, 16 not_downloaded, 2 not_started |
| Disk | `/mnt/supervision-ai` 7.8 GB used, **102 GB free** |

Dependencies installed in Phase 2: `soundfile==0.14.0` (+ `cffi==2.1.1`, `pycparser==3.12`)
was added to `pyproject.toml`/`uv.lock` for reading FLOAT WAV files. `pyarrow` was used
only ephemerally via `uv run --with pyarrow` for one-off parquet extraction and was not
added to project dependencies.

## 9. Preprocessing plan (next stages)

- **Detection images:** keep `raw/` untouched; apply EXIF orientation and RGB conversion
  when loading; letterbox-resize at training time (e.g. 640×640) instead of destructive
  pre-resize; store image dimensions for small-object analysis.
- **OCR images:** preserve resolution; optional deskew/contrast variants in `processed/`
  only; keep raw intact. NFC is already applied to text; keep raw text in `meta` where
  different.
- **Audio:** raw FLEURS WAVs are 16 kHz mono FLOAT; when loading convert to float32 and
  peak-normalise without clipping; compute RMS/silence; for models requiring PCM16 WAV
  (e.g. some ASR backends) write converted copies to `processed/`, never overwrite `raw/`.
- **Leakage/duplicates:** recompute SHA-256 on final model-ready files and run
  `dataset_audit.py` again before training; use dHash near-duplicate review when adding
  training data.

## 10. Annotation guidelines for custom captures

- Capture with the target Galaxy S21+ in realistic indoor/outdoor lighting and angles;
  include low light, motion blur, partial occlusion, multiple distances, and negative
  samples (no target object).
- **Stairs/door:** box the visible staircase/door region; add `step_edge` only if needed;
  include different viewpoints and surfaces (carpet, wood, metal, glass, spiral stairs).
- **Keys:** absent from public sets here — box key/keyring tightly, include clutter,
  partial occlusion, small objects; target ≥300–500 diverse images per critical class
  before fine-tuning. Keep a separate negative set without keys.
- **Bengali scene text:** capture signs, labels, books, medicine strips; transcribe
  verbatim; mark unreadable text `illegible` and exclude from accuracy scoring; include
  printed and handwritten text, curved/occluded signs.
- **Voice commands:** scripted ~50–100 Bengali, English, and Banglish commands plus
  held-out phrasings; each speaker records in quiet and noisy environments; store written
  consent; split by speaker; never record bystanders secretly.
- Quality control: second-person review of a sample (≥10–20%); document disagreements.

## 11. Risks and limitations (honest status)

- **Keys** have no public data in the downloaded sets; custom capture + annotation is
  required. **Banglish code-mixed speech** and realistic phone-mic noise are also missing.
- **No training splits** for detection/ASR were downloaded: only evaluation splits plus
  synthetic OCR. Phase 3 can benchmark pretrained models; fine-tuning requires approved
  train data or custom captures.
- Obstacle classes are small: Open Images val has only 36 Stairs, 21 Ladder, 30 Door
  handle images; this is insufficient for reliable training and even evaluation has wide
  confidence intervals for rare classes.
- BanglaWild is **non-commercial** and intentionally hard (1,433 handwritten images, 503
  partial occlusions); it is an evaluation benchmark, not training data.
- FLEURS bn_in test metadata is all `MALE`, has no speaker ID, and its audio is 3.43
  hours of long utterances (median 12.8 s) — good for read-speech evaluation, not for
  short voice-command accuracy estimates.
- Synthetic Bengali printed OCR is clean rendered text only; real signs/documents will be
  much harder (lighting, perspective, blur, clutter).
- English OCR and English speech data are only planned, not downloaded yet.
- Official Open Images image URLs were inaccessible (403/429) and COCO official images
  were too slow; mirrors were used and documented. Mirror images may be resized
  (Open Images max 1024 px).
- Near-duplicate (dHash) scan not yet run at scale; exact duplicates were checked.
- License metadata must be re-verified before shipping, especially per-image Flickr
  licenses and the non-commercial BanglaWild terms.
- Git still has no commit (no `user.name`/`user.email` configured).

## 12. Next actions

1. Proceed to **Phase 3 — Computer Vision**: benchmark pretrained detectors (e.g. YOLO
   variants / RF-DETR / D-FINE) on COCO val2017 and the Open Images obstacle subset;
   measure accuracy, latency, VRAM on the GTX 1050 Ti (4 GB, Pascal, no Tensor Cores).
2. Compare detectors specifically on **Door / Stairs / Ladder / Door handle** boxes from
   the Open Images subset; expect small-class performance to be weak.
3. Plan approved training data (COCO/Open Images train subset or custom captures) and
   consent-based custom data collection for keys, real stairs/doors, Bengali signs, and
   Banglish voice commands.
4. Re-verify licenses, then download Tier 2 data only when a concrete Phase 3/4 need is
   defined and approved.
