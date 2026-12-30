# Phase 3 — Computer Vision Report

Date: 2026-12-30 · Status: **evaluation, tracking, alert dedup and fine-tune pipeline complete for available data; obstacle/key production training blocked on labelled training splits**

> **Scope and honesty note:** all numbers below were measured on this machine
> (GTX 1050 Ti 4 GiB, FP32) with the scripts in `ai-research/evaluation/` and
> `ai-research/training/`. Evaluation splits (COCO val2017, Open Images val obstacle
> subset) were **never trained on**. There is no labelled training split for
> obstacles or keys yet, and no real phone video yet; those gaps are stated explicitly
> instead of being filled with estimated numbers.

## 1. Objectives and outcome

| Phase 3 requirement | Outcome |
|---|---|
| Test pretrained detectors | YOLO11n, YOLO11s, RF-DETR Nano, torchvision Faster R-CNN MobileNetV3-Large FPN evaluated on full COCO val2017 (4,952 images) |
| Evaluate class lists | COCO 80-class coverage; obstacle classes absent from COCO; keys absent from COCO and Open Images |
| Accuracy, speed, VRAM | Full COCOeval bbox mAP/AP50/AP75/APs/APm/APl, single-image latency (median/p95), peak GPU memory, parameter count, disk size |
| Obstacles (doors, stairs, ladder, door handle) | Zero-shot OWL-ViT and YOLO-World v2 on Open Images val subset (278 images); COCO-trained detectors cannot output these classes |
| Difficult lighting/angles, indoor/outdoor, small objects | Synthetic corruption robustness on 500-image COCO val sample (clean/low-light/blur/rotate/downscale) + transparent COCO object-presence indoor/outdoor proxy; real phone captures still required |
| Tracking and identity across frames | ByteTrack (Ultralytics) + in-repo Hungarian IoU and centroid trackers on 12 synthetic 16-frame camera-pan sequences (192 frames), CLEAR-MOT metrics |
| Avoid repeated alerts | `AlertGate` one-alert-per-track-ID with re-arm after absence; 82–90% alert suppression in synthetic runs |
| Fine-tune on a suitable dataset | Real fine-tune smoke run: YOLO11n on COCO128 (128 COCO train2017 images, disjoint from COCO val) to validate the pipeline; evaluated on COCO val2017. Not an obstacle/key model |
| Reproducible notebooks | `ai-research/notebooks/phase3_computer_vision_eval.ipynb` + scripts |

## 2. Hardware and software environment

- GPU: NVIDIA GTX 1050 Ti, 4 GiB, compute capability 6.1 (`sm_61`, Pascal), driver
  580.196.07, FP32 inference (no BF16/Tensor Cores).
- Python 3.12 via `uv`; torch `2.14.1+cu126`, torchvision `0.29.1+cu126`.
- Added Python dependencies: `ultralytics 8.4.265`, `transformers 5.27.1`,
  `timm 1.0.32`, `pycocotools 2.0.11`, `rfdetr 1.14.2`, and `clip 1.0`
  (`git+https://github.com/ultralytics/CLIP.git`, required by YOLO-World's text
  encoder). `supervision 0.34.3` is installed transitively. Torch remained pinned to
  `2.14.1+cu126`.
- Weights storage on NVMe:
  - `/mnt/supervision-ai/models/detection/`: `yolo11n.pt` (5.4 MB), `yolo11s.pt`
    (19 MB), `rf-detr-nano.pth` (350 MB), `yolov8s-worldv2.pt` (25 MB).
  - `/mnt/supervision-ai/models/torch_hub/hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth` (75 MB).
  - OWL-ViT base patch32 in HF cache (613 MB safetensors); YOLO-World CLIP ViT-B/32
    moved to `/mnt/supervision-ai/models/ultralytics_assets/clip/ViT-B-32.pt` (338 MB)
    and Ultralytics `weights_dir/runs_dir/datasets_dir` redirected under
    `/mnt/supervision-ai` with `sync=false`.
- License summary (verify before redistribution/commercial use; not legal advice):
  YOLO11/YOLO-World and Ultralytics tracker code **AGPL-3.0**; RF-DETR **Apache-2.0**;
  OWL-ViT **Apache-2.0**; torchvision Faster R-CNN **BSD-3-Clause**.

## 3. Evaluation data

| Dataset | Split | Size | Use |
|---|---|---|---|
| COCO 2017 val | val | 4,952 images, 36,335 GT boxes, 80 classes | full COCOeval + robustness + synthetic tracking |
| Open Images V7 val obstacle subset | val | 278 images, 395 target boxes (Door 287, Stairs 45, Ladder 27, Door handle 36) | zero-shot obstacle eval |
| COCO128 | train2017 subset | 128 images, ~929 boxes | fine-tune pipeline smoke run only; **not** obstacle/key data |

COCO128 was downloaded automatically by Ultralytics during training (7.5 MB) to
`/mnt/supervision-ai/datasets/coco128`; its images are from COCO **train2017** and do
not overlap COCO val2017 used for evaluation. COCO128's internal train/val split overlaps
itself, so its self-reported 0.533 mAP50-95 is not treated as a held-out result.

## 4. Full COCO val2017 detection results

Protocol: full COCOeval bbox (`maxDets=[1,10,100]`), predictions written per model and
scored with `pycocotools`. Latency = single-image GPU inference benchmark (100 iters;
50 for Faster R-CNN), excluding first model load. Peak VRAM is
`torch.cuda.max_memory_allocated()` during the full 4,952-image run.

| Model | License | Params (M) | mAP | AP50 | AP75 | APs | APm | APl | Median ms | FPS (median) | Peak alloc MB | Full run s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11n | AGPL-3.0 | 2.62 | 0.3837 | 0.5365 | 0.4176 | 0.1312 | 0.3450 | 0.5516 | 14.49 | 69.0 | 323.5 | 75.80 |
| YOLO11s | AGPL-3.0 | 9.46 | 0.4555 | 0.6191 | 0.4910 | 0.2126 | 0.4320 | 0.6193 | 21.46 | 46.6 | 545.9 | 129.14 |
| RF-DETR Nano | Apache-2.0 | 30.47 | **0.4766** | **0.6652** | **0.5063** | 0.1766 | **0.4410** | **0.6928** | 35.99 | 27.8 | **165.7** | 196.68 |
| Faster R-CNN MobileNetV3-Large FPN (torchvision) | BSD-3-Clause | 19.39 | 0.3282 | 0.5282 | 0.3426 | 0.0827 | 0.2915 | 0.5005 | 78.84 | 12.7 | 312.9 | 411.41 |

Additional observations:
- RF-DETR Nano is the most accurate COCO model and has the lowest allocated VRAM,
  at ~2.5× YOLO11n latency. Its reserved memory peaked at 222 MB.
- YOLO11s is a balanced midpoint: +0.0719 mAP over YOLO11n for +7 ms median latency.
- Faster R-CNN MobileNetV3 is slowest and least accurate on this GPU; reserved memory
  reached 946 MB due to allocator caching.
- Small-object AP is the weak point for every model (APs 0.083–0.213). For a 4 GiB
  Pascal card, full-resolution phone frames will need careful tiling/zooming for small
  objects such as keys.
- Prediction counts across full val: YOLO11n 656,241; YOLO11s 531,796; RF-DETR Nano
  1,485,579 (21 unmapped class IDs skipped); Faster R-CNN 868,442.
- Per-class extremes (YOLO11n): best bear 0.7363 / giraffe 0.6921 / airplane 0.6861;
  worst hair drier 0.0000 / handbag 0.0840 / spoon 0.1000 / book 0.1017.

## 5. Open-vocabulary obstacle results (zero-shot)

Protocol: Open Images val obstacle subset (278 images, 395 GT target boxes). Prompts:
OWL-ViT `"a photo of a door"`, `"a photo of a door handle"`, `"a photo of a ladder"`,
`"a photo of stairs"`; YOLO-World v2 S class list `["door", "door handle", "ladder", "stairs"]`.
Confidence threshold 0.001, top-100 per image in COCOeval. Both models are zero-shot
(no fine-tuning on this eval split).

| Model | License | Params (M) | mAP | AP50 | AP75 | APs | APm | APl | Door AP | Door handle AP | Ladder AP | Stairs AP | Median ms | Peak alloc MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OWL-ViT base patch32 | Apache-2.0 | 153.23 | **0.3507** | **0.5480** | **0.3667** | 0.2006 | 0.0613 | 0.4012 | **0.3456** | **0.2238** | **0.5014** | **0.3322** | 138.00 | 628.3 |
| YOLO-World v2 S | AGPL-3.0 | 12.76 | 0.1538 | 0.2278 | 0.1495 | 0.0000 | 0.0111 | 0.1661 | 0.1395 | 0.0531 | 0.3602 | 0.0624 | **26.30** | **360.4** |

AP50 per class: OWL-ViT Door 0.5246, Door handle 0.3421, Ladder 0.7313, Stairs 0.5941;
YOLO-World Door 0.2176, Door handle 0.0728, Ladder 0.4715, Stairs 0.1495.

Interpretation: OWL-ViT is clearly more accurate zero-shot (especially stairs/door
handles) but is ~5× slower and ~153M params / 628 MB peak. YOLO-World is fast but weak
zero-shot on these classes, especially stairs and door handles. Neither is reliable
enough to be the final obstacle detector; a labelled obstacle training set and
fine-tuning are needed. Exact zero-shot values are sensitive to prompt wording and the
0.001 low confidence cut-off used for COCOeval recall.

## 6. Robustness under difficult conditions (synthetic proxy)

Protocol: deterministic 500-image sample of COCO val2017; GT transformed with each image
(rotation ±12° alternating, black fill, axis-aligned hull clipped to frame; downscale
0.5× scales boxes and image). Corruptions: low-light (brightness ×0.35, contrast ×0.80),
Gaussian blur radius 3.0, ±12° rotation, 0.5× downscale. This is a synthetic stress test,
not real low-light/tilted phone captures.

| Model | Condition | mAP | ΔmAP vs clean | AP50 | APs | APm | APl | GT boxes |
|---|---|---|---|---|---|---|---|---|
| YOLO11n | clean | 0.4022 | — | 0.5688 | 0.1732 | 0.3830 | 0.5473 | 3,645 |
| YOLO11n | low_light | 0.3757 | −0.0265 | 0.5407 | 0.1577 | 0.3501 | 0.5168 | 3,645 |
| YOLO11n | blur | 0.2385 | −0.1637 | 0.3512 | 0.0445 | 0.1948 | 0.4012 | 3,645 |
| YOLO11n | rotate | 0.2193 | −0.1829 | 0.4957 | 0.0758 | 0.1788 | 0.2950 | 3,621 |
| YOLO11n | downscale | 0.3708 | −0.0314 | 0.5301 | 0.2311 | 0.4521 | 0.5837 | 3,645 |
| RF-DETR Nano | clean | 0.4919 | — | 0.6851 | 0.2042 | 0.4707 | 0.7106 | 3,645 |
| RF-DETR Nano | low_light | 0.4687 | −0.0232 | 0.6581 | 0.1915 | 0.4470 | 0.6890 | 3,645 |
| RF-DETR Nano | blur | 0.3923 | −0.0996 | 0.5577 | 0.0857 | 0.3465 | 0.6521 | 3,645 |
| RF-DETR Nano | rotate | 0.2730 | −0.2189 | 0.6076 | 0.1113 | 0.2304 | 0.3724 | 3,621 |
| RF-DETR Nano | downscale | 0.4829 | −0.0090 | 0.6809 | 0.3091 | 0.6119 | 0.7549 | 3,645 |

Notes:
- Low-light degrades mAP modestly (−0.023 to −0.027); blur and ±12° tilt are the
  strongest degradations. Tilt drops AP75 much more than AP50 (localization degrades).
- Downscale mAP drops little and APs *increases* because COCO's small/medium/large buckets
  are defined on the transformed image area; this condition is only a relative
  small-object/distance stress proxy, not an absolute small-object score.
- Real difficult lighting, motion blur, indoor/outdoor scenes and small keys on the
  target Galaxy S21+ camera must still be measured after Phase 11 capture support exists.

## 7. Indoor/outdoor scene proxy (COCO val)

COCO has no scene labels. Using a transparent object-presence proxy over COCO val GT:
"indoor" = image has at least one indoor-indicator class and no outdoor-indicator class;
"outdoor" = reverse; mixed images excluded. Full class lists are in
`ai-research/evaluation/analyze_phase3_results.py`. This is **not** a real scene test.

| Model | Indoor images | Indoor mAP | Indoor AP50 | Outdoor images | Outdoor mAP | Outdoor AP50 |
|---|---|---|---|---|---|---|
| YOLO11n | 1,702 | 0.3536 | 0.4885 | 1,678 | 0.3384 | 0.4808 |
| YOLO11s | 1,702 | 0.4273 | 0.5844 | 1,678 | 0.4138 | 0.5677 |
| RF-DETR Nano | 1,702 | 0.4540 | 0.6370 | 1,678 | 0.4156 | 0.5920 |
| Faster R-CNN MobileNetV3 | 1,702 | 0.2956 | 0.4686 | 1,678 | 0.2918 | 0.4693 |

All models score slightly lower on the outdoor proxy group, but the gap is small compared
with the need for real scene captures.

## 8. Tracking and alert deduplication

No real phone video exists yet. `run_tracking_eval.py` builds 12 deterministic synthetic
sequences from COCO val2017 stills: a 16-frame horizontal camera pan (crop width =
width − min(160, width/4) px, crop offset moves evenly across the pan) with legal GT
boxes recomputed per frame (boxes crossing crop borders are excluded). YOLO11n detects at
`conf=0.05` (GPU, imgsz 640); the same detections feed all trackers. Metrics are
CLEAR-MOT style with IoU ≥ 0.5, same-class matching, pooled over 192 frames / 1,482 GT
object-frames.

| Tracker | MOTA | IDF1 | ID switches | FP | FN | Matches | MOTP IoU | Raw alerts | Dedup alerts | Suppression |
|---|---|---|---|---|---|---|---|---|---|---|
| ByteTrack (Ultralytics, bytetrack.yaml thresholds) | **0.0385** | **0.5106** | **1** | 689 | 735 | 747 | 0.8135 | 1,327 | 131 | 0.9013 |
| In-repo IoU tracker (thr 0.3, max_age 30) | −0.0951 | 0.4565 | 70 | 909 | 644 | 838 | 0.8460 | 1,747 | 307 | 0.8243 |
| In-repo centroid tracker (max dist 0.15 diag, max_age 30) | −0.0729 | 0.4633 | 37 | 909 | 644 | 838 | 0.8460 | 1,747 | 192 | 0.8901 |

Findings:
- ByteTrack preserves identity far better (1 ID switch vs 37/70) and has the best IDF1,
  but its high-confidence gating reduces recall on this synthetic pan (FP 689 / FN 735),
  so absolute MOTA is low. Detection quality, not just association, dominates MOTA here.
- `AlertGate` (min score 0.25, re-arm after >12 absent frames) suppresses 82–90% of
  per-frame candidate alerts by alerting once per track ID. This satisfies the
  "avoid repeated alerts" goal at the logic level.
- Low-confidence duplicate detections in the simple IoU/centroid trackers create extra
  tracks (they lack ByteTrack's two-stage low-score association); their raw alert counts
  are higher as a result.
- Camera motion in real phone use will differ from this synthetic pan; ByteTrack is the
  recommended default, with the simple trackers kept for regression tests/fallback.

## 9. Fine-tuning experiment

Why COCO128: no obstacle/key training split exists yet (all present splits are
evaluation-only), so this is a **pipeline-validation fine-tune**, not a production model.
`ai-research/training/finetune_yolo_coco128.py` fine-tunes YOLO11n from the COCO-pretrained
checkpoint on Ultralytics COCO128 (128 images from COCO train2017, disjoint from COCO
val2017) for 10 epochs, imgsz 512, batch 8, seed 0, deterministic, on this GPU.
Ultralytics downloaded the 7.5 MB COCO128 asset into
`/mnt/supervision-ai/datasets/coco128`.

Training run: **127.02 s** (`train_time_s`), 10 epochs. Best checkpoint:
`/mnt/supervision-ai/experiments/phase3/finetune/yolo11n_coco128/weights/best.pt`
(5.3 MB). The training log's internal validation (on COCO128, whose train/val lists
overlap) reported P 0.824, R 0.599, mAP50 0.702, mAP50-95 0.533; this is **not** a
held-out metric.

Held-out evaluation on full COCO val2017 (4,952 images), both at imgsz 512 so the only
difference is the weights:

| Weights (imgsz 512) | mAP | AP50 | AP75 | APs | APm | APl | Median ms | Peak alloc MB | Predictions |
|---|---|---|---|---|---|---|---|---|---|
| COCO-pretrained YOLO11n | **0.3610** | **0.5065** | **0.3891** | **0.0963** | **0.3098** | **0.5468** | 16.90 | 227.4 | 603,366 |
| COCO128 fine-tuned YOLO11n (10 epochs) | 0.3317 | 0.4756 | 0.3573 | 0.0884 | 0.2842 | 0.5023 | 16.79 | 227.4 | 712,108 |

**Result:** fine-tuning on the tiny 128-image subset for 10 epochs *decreased* held-out
COCO val mAP by 0.0293 (and AP50 by 0.0309), with more predictions (712,108 vs 603,366),
consistent with overfitting to 128 images / forgetting of the broader 80-class
distribution. This is a real measured outcome, not a failure of the training script:
the end-to-end pipeline (training → checkpoint → held-out COCOeval) works. It also shows
the smoke fine-tune is **not deployable**; the COCO-pretrained 640 px baseline remains
better (mAP 0.3837). A production obstacle/key fine-tune requires a real, sufficiently
large labelled training set, a held-out split, and controlled hyperparameters (learning
rate, epochs, augmentation, early stopping). The same script accepts `--data
path/to/data.yaml` for a future YOLO-format obstacle/key dataset.

## 10. Known gaps and blockers

- **Keys:** Neither COCO's 80 classes nor the Open Images obstacle subset contains a
  `key`/`keys` class (`keyboard` is unrelated). No key-detection accuracy can be reported
  honestly yet. Keys are also small objects where all evaluated detectors have weak
  small-object AP. Requires a custom/approved labelled key dataset (including
  keyrings, different lighting, cluttered backgrounds, distances) and likely
  higher-resolution/tiled inference or fine-tuning.
- **Obstacles:** Open Images val subset is eval-only and tiny (278 images; 27 Ladder
  boxes, 45 Stairs boxes). A real obstacle fine-tune needs an approved training split
  (e.g., Open Images train subset for these four classes, or custom consented phone
  captures) that must be downloaded/collected with approval.
- **Real-world capture evaluation:** lighting/angle/scene results are synthetic proxies.
  Real S21+ frames/video are needed in a later phase.
- **Licensing:** Ultralytics YOLO/YOLO-World and ByteTrack code are AGPL-3.0; decide
  distribution/compliance before shipping. RF-DETR Nano (Apache-2.0), OWL-ViT
  (Apache-2.0) and torchvision (BSD-3) are permissive alternatives.
- **VRAM:** 4 GiB cannot hold large detector + VLM + ASR together; load lazily and
  unload before VLM/LLM/ASR. OWL-ViT peaked at 628 MB allocated; full-res tiled
  inference for small objects will need chunking.

## 11. Files added/modified

- `ai-research/evaluation/coco_metrics.py` — manifest → COCO index builder, pycocotools
  eval, gzip prediction writer/loader.
- `ai-research/evaluation/run_ultralytics_eval.py` — YOLO eval runner; fixed batching by
  passing a `.txt` image list (Ultralytics 8.4 treats a Python list as one giant PIL batch,
  causing OOM on 4 GiB).
- `ai-research/evaluation/run_rfdetr_eval.py` — RF-DETR eval runner.
- `ai-research/evaluation/run_torchvision_eval.py` — torchvision Faster R-CNN eval runner.
- `ai-research/evaluation/run_owlvit_obstacles.py` — OWL-ViT zero-shot obstacle runner.
- `ai-research/evaluation/run_yoloworld_obstacles.py` — YOLO-World v2 zero-shot obstacle runner.
- `ai-research/evaluation/run_robustness_eval.py` — corruption robustness runner.
- `ai-research/evaluation/run_tracking_eval.py` — synthetic camera-pan tracking + alert eval.
- `ai-research/evaluation/analyze_phase3_results.py` — aggregates all metrics, scene proxy,
  gaps; writes `phase3_summary.json` and `phase3_summary.md` on the data disk.
- `ai-research/tracking/{__init__,trackers,metrics,alert_gate}.py` — ByteTrack wrapper,
  IoU/centroid trackers, CLEAR-MOT metrics (MOTA/IDF1/IDSW), AlertGate.
- `ai-research/training/finetune_yolo_coco128.py` — YOLO fine-tune script/CLI.
- `ai-research/notebooks/phase3_computer_vision_eval.ipynb` — reproducible evaluation notebook.
- `tests/unit/test_evaluation_metrics.py`, `tests/unit/test_tracking.py` — 10 unit tests.
- `configs/datasets.yaml` — registered COCO128 smoke-train subset.
- `pyproject.toml`, `uv.lock` — Phase 3 Python dependencies.

Metrics and predictions are stored outside git on the data disk:
`/mnt/supervision-ai/experiments/phase3/` (indexes, `metrics_*` JSON, `preds_*jsonl.gz`,
`phase3_summary.json`, `phase3_summary.md`, fine-tune checkpoints under `finetune/`).

## 12. Reproduce

```bash
cd /home/noxious/Documents/SuperVisionAI
export TORCH_HOME=/mnt/supervision-ai/models/torch_hub
export HF_HOME=/mnt/supervision-ai/models/hf_cache

# COCO val2017 (run one model at a time on the 4 GiB GPU)
uv run python ai-research/evaluation/run_ultralytics_eval.py \
  --model /mnt/supervision-ai/models/detection/yolo11n.pt --model-name yolo11n --license AGPL-3.0
uv run python ai-research/evaluation/run_ultralytics_eval.py \
  --model /mnt/supervision-ai/models/detection/yolo11s.pt --model-name yolo11s --license AGPL-3.0
uv run python ai-research/evaluation/run_rfdetr_eval.py \
  --model /mnt/supervision-ai/models/detection/rf-detr-nano.pth --model-name rfdetr-nano --license Apache-2.0
uv run python ai-research/evaluation/run_torchvision_eval.py \
  --arch fasterrcnn_mobilenet_v3_large_fpn --model-name fasterrcnn_mobilenetv3_large_fpn

# Obstacle zero-shot evals
HF_HUB_OFFLINE=1 uv run python ai-research/evaluation/run_owlvit_obstacles.py
uv run python ai-research/evaluation/run_yoloworld_obstacles.py

# Robustness (500-image sample)
uv run python ai-research/evaluation/run_robustness_eval.py \
  --model-kind yolo --model /mnt/supervision-ai/models/detection/yolo11n.pt --model-name yolo11n --limit 500
uv run python ai-research/evaluation/run_robustness_eval.py \
  --model-kind rfdetr --model /mnt/supervision-ai/models/detection/rf-detr-nano.pth --model-name rfdetr-nano --limit 500

# Tracking + alert dedup
uv run python ai-research/evaluation/run_tracking_eval.py

# Fine-tune smoke run + held-out COCO val evaluation
uv run python ai-research/training/finetune_yolo_coco128.py --epochs 10 --imgsz 512 --batch 8 --name yolo11n_coco128
uv run python ai-research/evaluation/run_ultralytics_eval.py \
  --model /mnt/supervision-ai/experiments/phase3/finetune/yolo11n_coco128/weights/best.pt \
  --model-name yolo11n-coco128-ft --dataset coco --imgsz 512 --tag imgsz512 --license AGPL-3.0

# Aggregate summary + scene proxy
PYTHONPATH=ai-research uv run python ai-research/evaluation/analyze_phase3_results.py
```

Verification actually run: `uv run pytest -q` → **25 passed** (includes 10 new Phase 3
eval/tracking tests); `uv run python scripts/health_check.py` → **ALL CHECKS PASSED**;
`uv run ruff check .` and focused checks on `ai-research` → passed; notebook code cells
executed against the saved summary successfully.

## 13. Recommendation and next phase

- Default detector for general objects: **RF-DETR Nano** when accuracy/VRAM matter
  (Apache-2.0, best mAP 0.4766, lowest allocated VRAM 165.7 MB), or **YOLO11s** when
  lower latency is needed (21.46 ms, mAP 0.4555) subject to AGPL compliance. Use
  YOLO11n only where speed is critical and accuracy loss is acceptable.
- Obstacles: OWL-ViT is the better zero-shot placeholder, but Phase 3 did not produce a
  deployable obstacle/key detector. Before relying on obstacle alerts, obtain an approved
  obstacle/key training split, fine-tune, and re-run the held-out obstacle eval and
  real-capture tests.
- Next phase: **Phase 4 — OCR** (Bengali + English comparison and evaluation), using the
  Phase 2 OCR datasets, while tracking/alert code remains ready for later phone video
  integration.
