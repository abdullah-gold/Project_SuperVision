# Phase 7 — Visual Memory Report (save / search / delete, embeddings, uncertainty)

Date: 2026-12-30 · Status: **local user-controlled visual memory library implemented and
evaluated on an existing local COCO val2017 retrieval proxy (300 saved observations +
100 held-out image queries + 79 English text queries + 10 Bengali probe queries + 5
out-of-scope probes), with verified save/search/delete/prune/persistence behavior;
Bengali text queries are measured as a known limitation (CLIP ViT-B/32 is English-only
for text); no REST/WebSocket endpoint or phone integration yet**

> **Scope and honesty note:** every number in this report was measured on this machine
> (GTX 1050 Ti 4 GiB left free + 6-core Ryzen 5 3500X + 15 GiB RAM) with the script in
> `ai-research/evaluation/run_visual_memory_eval.py` and the package in
> `backend/visual_memory/`. The evaluation uses COCO val2017 images **already on disk
> from Phase 2** and an evaluation-only store under
> `/mnt/supervision-ai/experiments/phase7/store`; the real user store at
> `/mnt/supervision-ai/storage/visual_memory` was not touched. Relevance is defined by
> COCO class labels (text queries) and class-set overlap (image queries) — a noisy
> machine proxy, **not** human relevance judgments on a real personal gallery. CLIP
> ViT-B/32's text encoder does not understand Bengali script: native Bengali text
> queries scored mAP 0.0963 here, so Bengali text search is **not** a working feature
> yet. No cloud service was called, no dataset was downloaded, and no new Python
> package was installed in Phase 7.

## 1. Objectives and outcome

| Phase 7 requirement | Outcome |
|---|---|
| Save selected observations only (never every frame) | `VisualMemoryService.save(...)` is an explicit synchronous API; there is no background capture or frame loop in the package. Each saved observation copies the selected image into the local store, stores metadata (timestamp, confidence, description, source, tags, width/height, SHA256, extra JSON), and stores its embedding. |
| Search observations | `search_by_text` / `search_by_image` rank saved observations by normalized CLIP cosine similarity with `top_k` and metadata filters (`start_time`, `end_time`, `min_confidence`, `source`, `tags`). |
| Delete observations | `delete(id)` removes the DB row, embedding and stored image file (path-checked to stay inside the store); `delete_all()` wipes all rows/files; `prune_before(cutoff)` and `prune_older_than(days)` implement retention deletion. |
| Embeddings | Local **OpenAI CLIP ViT-B/32** (512-d, L2-normalized float32, 2048-byte blobs in SQLite), CPU by default, lazy-loaded, **no runtime download** (missing weights raise `EmbeddingModelNotFound`). |
| Timestamps + confidence | Every `Observation` and every `MemoryMatch` payload includes `timestamp` (UTC ISO-8601) and `confidence`; saved observations require a confidence in `[0, 1]`. |
| State uncertainty | Every `MemorySearchResult` includes `uncertain` (empty result or best cosine below threshold), `match_threshold`, `best_score`, per-match `low_similarity`, and an explanatory `note` saying similarity is not a calibrated probability. The uncertainty flag is a heuristic, measured honestly below. |
| User control / privacy | Only explicitly saved observations are stored; images/DB live on the local data disk under `<data_dir>/storage/visual_memory` (dirs `0700`, files `0600`); no cloud calls or telemetry. |
| Reproducible evaluation | `run_visual_memory_eval.py` (COCO val retrieval + latency + filters + deletion probe + persistence + Bengali/OOS probes), `analyze_phase7_results.py` (independent recomputation + SQLite/image verification), executed notebook, 13 new unit tests. |

## 2. Environment, dependencies and model weights

- Hardware unchanged: GTX 1050 Ti 4 GiB (`sm_61`, Pascal, driver 580.196.07), 6C CPU,
  ~15 GiB RAM; PyTorch stayed pinned at `2.14.1+cu126` (health check passed). CLIP ran
  on **CPU** (`device=cpu`, 4 threads); GPU memory used by this phase: 0 MB.
- **No new Python dependency** was needed: `clip 1.0` (OpenAI CLIP package), `sqlalchemy
  2.1.10`, `pillow`, `numpy`, `psutil` and `torch` were already in the project
  environment (`pyproject.toml` / `uv.lock` unchanged). Tests use existing `pytest`.
- **Model weights** (outside git, on the NVMe data disk):
  `/mnt/supervision-ai/models/embeddings/clip/ViT-B-32.pt` — 337.6 MiB (353,976,522
  bytes), SHA256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`
  verified against the upstream URL's embedded digest; downloaded once with `curl`
  to a `.part` file, checksum-checked, then renamed. Provenance written to
  `SOURCES.json` and `SHA256SUMS` in the same directory.
  - Upstream: `https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt`
    (OpenAI CLIP, MIT license for code and released weights).
- Load time in the final run: **3.0005 s** (lazy, once); the in-process RSS was 536.7 MB
  before load, 1396.1 MB after load and 2094.7 MB at the end of the run (end-of-process
  RSS after save/search/reopen/probe services — not a separate high-water mark; the
  process keeps Python/torch/SQLAlchemy image peak allocations until exit).
- No model was trained or fine-tuned.

## 3. Evaluation data

| Item | Count | Source / construction |
|---|---|---|
| Gallery (saved observations) | 300 images, 79 COCO classes | `random.Random(42).sample` from 4,952 existing COCO val2017 manifest rows; images at `/mnt/supervision-ai/datasets/objects/coco_2017/raw/val2017/` |
| Held-out query images | 100 images | next 100 sampled rows (disjoint from gallery) |
| Text queries (English) | 79 | every COCO class name present in the saved gallery (raw class name, no prompt template) |
| Bengali probe queries | 10 | manual Bengali translations of 10 common COCO class names (`মানুষ`, `সাইকেল`, `গাড়ি`, …), paired with their English class names |
| Out-of-scope probes | 5 | plausible unsupported queries (`a quantum computer circuit board`, `a purple elephant astronaut on mars`, `an ancient Roman coin`, `a satellite view of a glacier`, `a medieval castle in Scotland`), assumed not represented in COCO |

No datasets were downloaded. Saved observations use synthetic evaluator metadata because
COCO labels have no model confidence: `confidence = 0.55 + (index % 45) / 100`
(0.55–0.99), `timestamp = 2026-12-30T00:00:00Z + index minutes`,
`source = "coco_val2017"`, `tags = first 3 sorted COCO classes`, `extra.classes = all
COCO classes`. These are evaluation scaffolding, not claims about real detector
confidence. All evaluated store data is COCO (CC-BY-4.0 annotations; per-image Flickr
licenses vary) and lives outside git under `/mnt/supervision-ai/experiments/phase7/`.

## 4. Protocol

### 4.1 Package behavior under test

`backend/visual_memory/`:

- `store.py` — SQLAlchemy/SQLite (`visual_memory.sqlite3`, WAL mode, `synchronous=NORMAL`,
  `foreign_keys=ON`, 30 s busy timeout), one table `observations` with UTC timestamps
  stored naive, confidence, JSON tags/extra, image file name/checksum, width/height,
  embedding model and normalized float32 embedding blob. Per-operation sessions; writes
  serialized by an in-process `RLock` in the service.
- `embedder.py` — `CLIPEmbedder` (lazy, cache dir
  `<data_dir>/models/embeddings/clip`, `device` cpu/cuda/auto, default CPU; refuses to
  download; supports only `ViT-B/32`).
- `service.py` — `VisualMemoryService`:
  - `save(image_path_or_PIL, confidence=..., timestamp=None, description=None,
    source=None, tags=None, extra=None, observation_id=None)` validates inputs,
    embeds the RGB image, writes original bytes (for files) or PNG (for PIL images) into
    `images/` with exclusive create, inserts the row, rolls back the file on DB error.
  - `search(query_text=... | query_image=..., top_k=1..1000, start_time, end_time,
    min_confidence, source, tags)` filters candidates in SQL (tags in Python after SQL
    filters), embeds the query, checks embedding dimension, marks each match
    `low_similarity = score < threshold`, sorts by `-score, -timestamp, id`, and returns
    `MemorySearchResult` with `best_score`, `uncertain = best_score < threshold` (or
    empty), and the uncertainty note.
  - `delete`, `delete_all`, `prune_before`, `prune_older_than`, `get`, `count`,
    `list_observations`, `stats`; `close()` disposes the engine.
- `types.py` — `Observation`, `MemoryMatch`, `MemorySearchResult`, UTC helpers.

Defaults in `backend/core/config.py` / `.env.example`:
`SUPERVISION_VISUAL_MEMORY_EMBEDDING_MODEL=ViT-B/32`,
`SUPERVISION_VISUAL_MEMORY_EMBEDDING_DEVICE=cpu`,
`SUPERVISION_VISUAL_MEMORY_MATCH_THRESHOLD=0.20`; paths derive from `data_dir`:
`embedding_models_dir = <data_dir>/models/embeddings`,
`visual_memory_dir = <data_dir>/storage/visual_memory`.

### 4.2 Evaluation procedure

1. Sample 300 gallery + 100 query COCO val2017 rows with seed 42; refuse to run if an
   evaluation store already exists under the output directory (no overwrite).
2. Load CLIP once, time load, perform one image + one text warm-up (excluded from
   timings), then save all 300 gallery observations (timed end-to-end).
3. Pure embedding latencies: 30 gallery images (two embeds each, cosine determinism) and
   20 class-name texts (two embeds each).
4. Text retrieval: for each of the 79 gallery classes, `search_by_text(class_name,
   top_k=300)`; relevant = saved image labels contain that class; compute AP, reciprocal
   rank, hit@1/5/10 (any relevant in top k), macro recall@1/5/10 (relevant retrieved /
   total relevant), best score, uncertain rate.
5. Image retrieval: for each of the 100 held-out images, `search_by_image(path,
   top_k=10)`; relevant = query and saved image share >= 1 COCO class; compute hit@1/5,
   precision@5, MRR, mAP@10 (only queries with at least one relevant gallery image),
   mean best score, uncertain rate, and whether any relevant class was available.
6. Exact self-retrieval sanity on 20 evenly spaced saved observations: query with the
   original image and require top-1 = itself at cosine ~1.0.
7. Filters: verify `min_confidence=0.80`, time window `<= base+100 min`, tag (alphabetically
   first tag in the gallery) counts against expected; verify a filter excluding all
   candidates returns `uncertain=true`.
8. Out-of-scope probes + threshold sweep over 0.20/0.25/0.30/0.35 using best scores.
9. Bengali probe: search 10 Bengali class names and score against the paired English
   class labels; record CLIP tokenizer token counts (excluding BOS/EOS/padding).
10. Reopen persistence: close service, construct a new `VisualMemoryService(store_dir)`
    with default settings, check count and self-image top-1.
11. Deletion probe on a separate 5-image store: duplicate-ID rejection, self top-1,
    delete one (row/file/search absence), prune before day 2 (2 removed), delete-all,
    final 0 rows/0 files.
12. Write metrics, four prediction JSONL files, summary JSON/MD, and verify independently
    in `analyze_phase7_results.py`.

## 5. Results

Source artifacts: `/mnt/supervision-ai/experiments/phase7/`
(`metrics_visual_memory.json`, `phase7_summary.json/.md`, `phase7_findings.md`,
`predictions_*.jsonl`, `store/`, `logs/visual_memory_eval.log`, notebook). Config
signature `e8ef4ab8cb5a5d7dfcd53176aaa67dbe765b7b6ff63fd1f73d2900b91a537a69`.

### 5.1 Latency (CPU, 4 threads, ms)

| Operation | n | mean | median | p95 | min | max |
|---|---:|---:|---:|---:|---:|---:|
| Save observation (embed + DB + file write) | 300 | 74.884 | 73.436 | 86.246 | 66.078 | 140.553 |
| Embed image (pure, sample) | 30 | 66.532 | 65.983 | 74.390 | 60.708 | 79.797 |
| Embed text (pure, sample) | 20 | 35.780 | 35.288 | 38.046 | 34.918 | 41.764 |
| Search text (embed + score 300 saved) | 79 | 62.322 | 59.629 | 73.005 | 49.756 | 188.753 |
| Search image (embed + score 300 saved) | 100 | 87.862 | 82.961 | 98.243 | 76.650 | 338.795 |
| Bengali probe search (10 queries) | 10 | 54.561 | 54.522 | 57.282 | 51.099 | 57.835 |

Model load 3.0005 s; RSS before load 536.7 MB, after load 1396.1 MB, end of run
2094.7 MB; GPU memory 0 MB. Latency is measured around the library calls (includes
query embedding and scoring for searches; excludes script bookkeeping). Search `max`
values come from the last/first cold-path calls; p95 is reported for that reason.

### 5.2 Retrieval quality proxy

| Task | n | mAP | MRR | hit@1 | hit@5 | hit@10 | uncertain @0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text query (COCO class name) -> saved observation | 79 | 0.5077 | 0.7734 | 0.6962 | 0.8734 | 0.9114 | 0.00% |
| Image query (held-out COCO) -> saved observation | 100 | 0.8684 (mAP@10) | 0.9258 | 0.8900 | 0.9700 | — | 0.00% |

- **Text:** macro recall@1/5/10 = 0.1251 / 0.3656 / 0.5097 (low because common classes
  like `person` have many relevant images, so retrieving 1 of 50 relevant images is
  hit@1=1 but recall@1=0.02). Best cosine min/median/max =
  0.2205 / 0.2714 / 0.3358. Query text was the raw class name only.
- **Image:** all 100 held-out queries had at least one gallery image sharing a COCO
  class (100%); precision@5 = 0.814; mean best score 0.7442. Relevance is class-set
  overlap — a gallery photo of a person on a street counts as "relevant" to any other
  person photo, so this is a sanity proxy, not fine-grained instance retrieval.
- **Exact self-retrieval:** 20/20 checks returned the saved observation itself as top-1
  with cosine 1.0 (max |1 − score| = 0.0).
- **Determinism / vector integrity:** repeated image embedding self-cosine minimum 1.0;
  repeated text embedding self-cosine minimum 1.0; stored vector norms 1.0–1.0 (max
  absolute error 1.2e-07; 512-d float32 = 2048 bytes per blob).

### 5.3 Bengali text-query probe (limitation measurement)

| Query language | n | mAP | hit@1 | hit@5 | recall@1 macro | recall@5 macro | mean best score | uncertain @0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengali (native script) | 10 | 0.0963 | 0.1000 | 0.1000 | 0.0006 | 0.0024 | 0.2578 | 0.00% |
| Paired English | 10 | 0.4955 | 0.6000 | — | — | — | — | — |

CLIP's English BPE tokenizer fragments Bengali script: mean **9.7 tokens** per Bengali
query vs **1.0** for the English class name. Native Bengali text search therefore does
**not** work meaningfully with CLIP ViT-B/32. Image queries work independently of query
language (they embed pixels), and English text queries work at the proxy level above.
A local Bengali→English query translation step or a multilingual image-text embedder
(e.g. multilingual CLIP/SigLIP class) is future work, not implemented in Phase 7. This
must be resolved before claiming Bengali-first text search in the assistant.

### 5.4 Uncertainty behavior and out-of-scope probes

| Out-of-scope query | Best cosine | Top saved id | Uncertain @0.20 |
|---|---:|---|---|
| a quantum computer circuit board | 0.2648 | coco_218362 | False |
| a purple elephant astronaut on mars | 0.2283 | coco_457078 | False |
| an ancient Roman coin | 0.2068 | coco_199236 | False |
| a satellite view of a glacier | 0.2190 | coco_208208 | False |
| a medieval castle in Scotland | 0.2707 | coco_95069 | False |

| Threshold | In-domain text queries uncertain | Out-of-scope probes uncertain |
|---:|---:|---:|
| 0.20 (default) | 0.00% | 0.00% |
| 0.25 | 16.46% | 60.00% |
| 0.30 | 88.61% | 100.00% |
| 0.35 | 100.00% | 100.00% |

The required structural uncertainty behavior is present in every response (note,
`uncertain`, `low_similarity`, scores, timestamps, confidence). But the **default
threshold 0.20 is not a reliable out-of-scope detector**: all 5 out-of-scope probes
looked "confident" (best cosine 0.207–0.271). Raising to 0.25 flags 3/5 out-of-scope
probes while marking 16.46% of valid text queries uncertain; 0.30 flags all 5 but marks
88.61% of valid text queries uncertain. Recommendation: keep 0.20 as the permissive
default, or set `SUPERVISION_VISUAL_MEMORY_MATCH_THRESHOLD=0.25` for stricter warning
behavior when building the assistant; do not treat cosine similarity as calibrated
probability. Thresholds above 0.25 are too conservative for this model on this data.

### 5.5 Store, filters, persistence, deletion

| Check | Result |
|---|---|
| Store rows / image files / readable | 300 / 300 / 300 |
| DB size / image bytes | 1,306,624 B / 48,545,820 B (~1.25 MiB DB, ~46.3 MiB images) |
| Embedding blobs / dims / norm max error | 2048 B each / 512-d float32 / 1.2e-07 |
| Timestamps present / confidence range | True for all 300 / 0.55–0.99 |
| Min-confidence filter 0.80 | 125 / 125 expected (ok) |
| Time-window filter `<= base+100 min` | 101 / 101 expected (ok) |
| Tag filter `airplane` | 7 / 7 expected (ok) |
| Filter excluding all candidates | `search_by_text(...).uncertain == True`, matches empty |
| Reopen with default settings | 300 / 300 rows, self-image top-1 = True at score 1.0 |
| Deletion probe (separate 5-image store) | duplicate ID rejected; delete removed row/file/search hit (count 4); prune before day 2 removed 2 (2 rows + 2 files left); delete-all removed 2 (0 rows + 0 files); `all_passed=True` |

## 6. Known gaps and limitations

- **Bengali text search does not work yet** (native Bengali text mAP 0.0963 vs paired
  English 0.4955; CLIP tokenizer fragments Bengali into ~9.7 tokens per query). The
  assistant is Bengali-first, so a local translation step or multilingual embedder is
  required before visual memory can be searched in Bengali. Image queries and English
  text queries work at the proxy level only.
- **No real personal gallery or human relevance judgments.** The evaluation uses COCO
  val2017 photos with COCO class labels; text relevance is class membership and image
  relevance is class-set overlap. Real user photos, Bengali/English spoken queries,
  cluttered home scenes, duplicate/near-duplicate photos, faces/private documents,
  OCR/text-in-image search and long-tail concepts are unmeasured.
- **No REST/WebSocket API or phone integration.** `backend/visual_memory` is a library
  package with unit tests; there is no FastAPI route, authentication, upload queue,
  Android client flow, or end-to-end LAN latency test yet (API/WebSocket is Phase 9+).
- **Uncertainty flag is heuristic.** Default threshold 0.20 flags none of 5
  out-of-scope probes; see §5.4. The note + score + timestamp + confidence are always
  returned, but callers should not interpret similarity as probability.
- **Single embedding model, CPU only.** Only CLIP ViT-B/32 was evaluated; other
  embedders (multilingual SigLIP/CLIP, ONNX lightweight variants) and GPU latency/VRAM
  tradeoffs were not tested. CLIP is loaded lazily but remains in memory once loaded;
  end-of-run RSS was 2094.7 MB (after-load 1396.1 MB).
- **Storage/concurrency/security limits.** SQLite WAL + in-process write lock only: no
  multi-process/multi-worker writer stress test, no migration framework/versioning, no
  encryption at rest/key management, no backup/restore test, no quota/retention policy
  enforcement in a running server, no image re-encoding/privacy scrubbing (stored bytes
  are the original file bytes, including EXIF if present), and no deduplication by
  perceptual hash (only exact SHA256 recorded). Directory/file permissions are set
  0700/0600 where the filesystem allows.
- **Filesystem semantics.** Delete and prune remove rows and files, but SQLite WAL
  pages may retain deleted row bytes until checkpoint/vacuum; no secure-erase guarantee.
- **Evaluation runner scope.** One seed (42), one gallery size (300), one query size
  (100); no confidence-interval/bootstrap analysis; class-name queries only (no natural
  language or multilingual prompt templates); no `--tag` runs; no single-writer lock or
  truncated-line resume (the script refuses to overwrite an existing evaluation store).
- **Licensing.** CLIP code/weights are MIT (retain attribution/license notice);
  COCO annotations CC-BY-4.0 with per-image Flickr licenses varying — evaluation-only
  and not redistributed in git.

## 7. Files added/modified

Code (new package under `backend/visual_memory/`):
- `__init__.py` — public exports (`CLIPEmbedder`, `EmbeddingModelNotFound`,
  `VisualMemoryService`, `Observation`, `MemoryMatch`, `MemorySearchResult`,
  `ObservationExistsError`).
- `types.py` — `Observation`, `MemoryMatch`, `MemorySearchResult`, UTC helpers.
- `embedder.py` — lazy CPU-first CLIP ViT-B/32 wrapper, local-only weights, SHA256/URL
  metadata, `info()`.
- `store.py` — SQLAlchemy SQLite store (`observations` table), WAL pragmas, normalized
  float32 embedding blobs, add/get/list/candidates/delete/delete_all/delete_before/
  count/embedding_models.
- `service.py` — `VisualMemoryService` save/search/list/filter/delete/prune/stats with
  validation, uncertainty note/flags, atomic file handling, and local-only image deletion.

Config/docs:
- `backend/core/config.py` — visual-memory settings (`visual_memory_embedding_model`,
  `visual_memory_embedding_device`, `visual_memory_match_threshold`) and
  `embedding_models_dir` / `visual_memory_dir` properties.
- `.env.example` — visual-memory env vars (local-only, CPU, threshold 0.20).
- `documentation/phase_7_visual_memory.md`, `documentation/README.md`, `README.md`,
  `CLAUDE.md`, `backend/README.md`, `ai-research/README.md`, `tests/README.md`.
- `configs/datasets.yaml` — unchanged (no dataset download; COCO val2017 and the seed
  files already existed).

Tests:
- `tests/unit/test_visual_memory.py` — 13 tests: embedding normalization/binary
  roundtrip, store persistence across reopen, save metadata/validation/duplicates,
  text/image search + filters + ordering, uncertainty/empty-store behavior, search
  validation, delete/delete-all file removal, prune-before/prune-older-than, stats +
  default settings, CLIP missing-weights no-download guard, and one local-engine smoke
  test with real CLIP ViT-B/32 (saves/search/self-query/filter/delete/delete-all; skips
  if weights are absent).
- `tests/unit/test_config.py` — added derived `embedding_models_dir` /
  `visual_memory_dir` assertions.

Evaluation/notebook (new):
- `ai-research/evaluation/run_visual_memory_eval.py` — evaluation runner (CLI flags:
  `--dataset`, `--num-gallery`, `--num-query`, `--seed`, `--device`, `--threads`,
  `--threshold`, `--out-dir`, `--sample-embeds`, `--self-checks`).
- `ai-research/evaluation/analyze_phase7_results.py` — independent recreation of
  retrieval metrics from saved rankings, config-signature checks, SQLite/image
  verification, threshold-sweep recomputation, summary JSON/MD rendering.
- `ai-research/notebooks/phase7_visual_memory_eval.ipynb` — executed results notebook
  (13 cells, 6 code cells, execution counts 1–6, 0 errors).

Data disk (outside git):
- `/mnt/supervision-ai/models/embeddings/clip/` — `ViT-B-32.pt` (338 MiB), `SHA256SUMS`,
  `SOURCES.json`.
- `/mnt/supervision-ai/experiments/phase7/` — `metrics_visual_memory.json`,
  `phase7_summary.json`, `phase7_summary.md`, `phase7_findings.md`,
  `predictions_text_queries.jsonl` (79 rows), `predictions_image_queries.jsonl` (100),
  `predictions_bengali_queries.jsonl` (10), `predictions_out_of_scope.jsonl` (5),
  `store/` (300 saved observations, SQLite DB + 300 image copies, ~50 MB),
  `delete_probe_store/` (emptied after probe), `logs/visual_memory_eval.log` (ends
  `EXIT=0`). Phase 3–6 artifacts untouched; real user store untouched.

## 8. Reproduce

```bash
cd /home/noxious/Documents/SuperVisionAI

# 0) No new dependency install needed in Phase 7 (uv sync already has clip, sqlalchemy,
#    pillow, numpy, psutil, torch==2.14.1+cu126). Weights already on NVMe:
#    /mnt/supervision-ai/models/embeddings/clip/ViT-B-32.pt (SHA256 verified).

# 1) Visual-memory evaluation (writes to /mnt/supervision-ai/experiments/phase7;
#    refuses to overwrite an existing evaluation store). Long run launched detached:
setsid nohup bash -c 'cd /home/noxious/Documents/SuperVisionAI; \
  uv run python -u ai-research/evaluation/run_visual_memory_eval.py --device cpu \
  > /mnt/supervision-ai/experiments/phase7/logs/visual_memory_eval.log 2>&1; \
  echo "EXIT=$?" >> /mnt/supervision-ai/experiments/phase7/logs/visual_memory_eval.log' \
  </dev/null >/dev/null 2>&1 &

# 2) Aggregate + verify from saved rankings and SQLite store
uv run python ai-research/evaluation/analyze_phase7_results.py

# 3) Tests / lint / health
uv run pytest -q
uv run ruff check .
uv run ruff check ai-research/evaluation/run_visual_memory_eval.py \
  ai-research/evaluation/analyze_phase7_results.py
uv run python scripts/health_check.py
```

## 8.1 Verification record (2026-12-30)

- **Run completion:** `logs/visual_memory_eval.log` ends with `EXIT=0`; 300/300 gallery
  observations saved with 0 save errors; config signature
  `e8ef4ab8cb5a5d7dfcd53176aaa67dbe765b7b6ff63fd1f73d2900b91a537a69` identical across
  metrics and all 194 prediction rows.
- **Independent analyzer:** `uv run python ai-research/evaluation/analyze_phase7_results.py`
  → `verification ok=True errors=0`. Checks: 1 JSON file (0 bad), 4 JSONL files with
  194 rows (0 bad); 0 config-signature mismatches; 0 text ranking recomputation/id
  errors; 0 image ranking errors; 0 Bengali errors; 0 threshold-sweep mismatches; all
  count checks true (`text_rows_match`, `image_rows_match`, `bengali_rows_match`,
  `oos_rows_match`, `gallery_saved_match`, `save_errors_zero`).
- **Recomputed from saved predictions:** text `{queries: 79, map: 0.507694, mrr:
  0.773352, hit_at_1: 0.696203, hit_at_5: 0.873418, hit_at_10: 0.911392,
  uncertain_rate: 0.0}`; image `{queries: 100, hit_at_1: 0.89, hit_at_5: 0.97,
  precision_at_5: 0.814, mrr: 0.925833, map_at_10: 0.868384}` — identical to the
  metrics file.
- **Store/audio-style integrity:** SQLite store read-only: 300 rows, 300 image files
  matching DB image_file names, all 300 images readable by Pillow `verify()`, 0
  duplicate IDs, timestamps present for all, confidence range 0.55–0.99, embedding dims
  [512], blob bytes [2048], max norm error 1.2e-07, embedding models `['ViT-B/32']`.
- **Behavior checks:** self top-1 rate 1.0 (20 checks, min score 1.0); filters ok
  (confidence 125/125, time 101/101, tag 7/7, excluded search uncertain); persistence
  ok (300/300 after reopen, self top-1 score 1.0); deletion probe `all_passed=True`.
- **Tests:** `uv run pytest -q` → **83 passed, 1 warning in 18.55 s** on the final
  validation run (70 prior + 13 new Phase 7 tests; warning is PyTorch's `torch.jit.load`
  deprecation in CLIP loading).
- **Lint:** `uv run ruff check .` → All checks passed; explicit ruff run on
  `run_visual_memory_eval.py` and `analyze_phase7_results.py` → All checks passed.
- **Health check:** `uv run python scripts/health_check.py` → **ALL CHECKS PASSED**
  (97.7 GiB free on `/mnt/supervision-ai`, Python 3.12.16, PyTorch 2.14.1+cu126,
  CUDA available GTX 1050 Ti compute 6.1, GPU tensor test matches CPU).
- **Notebook:** `ai-research/notebooks/phase7_visual_memory_eval.ipynb` — 13 cells,
  6 code cells executed with counts 1–6 and **0 errors**; outputs include latency,
  retrieval, Bengali/OOS/threshold tables, store/filter/persistence/deletion, verification
  and findings.
- **No cloud / no dataset / no new package / no private data:** no network request was
  made by the service or evaluation (only the one-time CLIP weights download with
  checksum); no dataset downloaded; no Python dependency added; the real user store
  `/mnt/supervision-ai/storage/visual_memory` was not created or touched; COCO eval
  store is under `/mnt/supervision-ai/experiments/phase7/`. A small pre-run smoke run
  was written to `/tmp/opencode/vm_smoke` (not included in reported results).

## 9. Recommendation and next phase

- **Keep the library default:** `CLIPEmbedder` ViT-B/32 on CPU with normalized 512-d
  embeddings, SQLite store under
  `<data_dir>/storage/visual_memory`, default threshold 0.20 (use 0.25 via env for
  stricter uncertainty flagging). It is fast enough for interactive use on this CPU
  (~66 ms image embed, ~36 ms text embed, ~60–83 ms search over 300 observations) and
  leaves the GPU free for vision/ASR/English.
- **Do not advertise Bengali text search yet.** Only English text queries and image
  queries are validated at the proxy level. Before Phase 8/9 assistant wiring, add a
  local Bengali→English query translation step (e.g. via the local LLM in Phase 8) or
  switch to a multilingual image-text embedder after a measured comparison; do not
  silently feed Bengali text to CLIP and present results as confident.
- **Always surface uncertainty and provenance:** return the `note`, `uncertain`,
  `low_similarity`, score, observation timestamp, confidence, source and image path to
  the phone/UI; never present cosine similarity as probability. Treat the 0.20–0.25
  flag as a weak warning only.
- **Next phase:** **Phase 8 — Personal AI brain** (local LLM, context manager, decision
  engine, tool router) per the roadmap. Do not start Phase 8, download larger models,
  or wire cloud services without user approval. Real user-gallery evaluation, Bengali
  query translation / multilingual embedding comparison, server REST/WebSocket
  integration, Android uploads, encryption/backup and concurrency hardening remain
  future work.
