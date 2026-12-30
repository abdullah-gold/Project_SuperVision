#!/usr/bin/env python3
"""Evaluate an RF-DETR detector on a Super Vision AI manifest (COCO val2017).

Uses RF-DETR's optimized single-image inference predictor (compiled snapshot, batch 1)
and reports COCO metrics, single-image latency, and VRAM.

Example:
    uv run python ai-research/evaluation/run_rfdetr_eval.py \
        --model /mnt/supervision-ai/models/detection/rf-detr-nano.pth \
        --model-name rfdetr-nano
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import torch

AI_RESEARCH = Path(__file__).resolve().parents[1]
if str(AI_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_RESEARCH))

from evaluation.coco_metrics import (  # noqa: E402
    COCO_CLASSES,
    DEFAULT_DATA_ROOT,
    TARGET_OBSTACLE_CLASSES,
    PredictionWriter,
    build_dataset_index,
    evaluate_predictions,
    write_json,
)

COCO_MANIFEST = Path(
    "/mnt/supervision-ai/datasets/objects/coco_2017/manifests/manifest.jsonl"
)
OI_MANIFEST = Path(
    "/mnt/supervision-ai/datasets/obstacles/open_images_v7/manifests/manifest.jsonl"
)
DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase3")


def load_index(args: argparse.Namespace) -> dict[str, Any]:
    if args.dataset == "coco":
        manifest, classes = COCO_MANIFEST, None
    else:
        manifest, classes = OI_MANIFEST, TARGET_OBSTACLE_CLASSES
    cache = args.index_json or (args.out_dir / f"index_{args.dataset}.json")
    if cache.is_file() and not args.rebuild_index:
        return json.loads(cache.read_text(encoding="utf-8"))
    return build_dataset_index(
        manifest,
        data_root=args.data_root,
        classes=classes,
        dataset_name=args.dataset,
        out_path=cache,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument("--dataset", choices=("coco", "obstacles"), default="coco")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--latency-iters", type=int, default=100)
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--skip-predictions", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    from rfdetr import RFDETR
    from rfdetr.assets.coco_classes import COCO_CLASSES as RFDETR_COCO_CLASSES

    suffix = f"_{args.tag}" if args.tag else ""
    preds_path = args.out_dir / f"preds_{args.model_name}_{args.dataset}{suffix}.jsonl.gz"
    metrics_path = args.out_dir / f"metrics_{args.model_name}_{args.dataset}{suffix}.json"

    index = load_index(args)
    images = index["images"][: args.limit] if args.limit else index["images"]
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}
    # RF-DETR COCO class ids are the sparse 1..90 COCO category ids (dict id -> name).
    coco_id_to_name = {int(k): v for k, v in RFDETR_COCO_CLASSES.items()}

    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    native = RFDETR.from_checkpoint(str(args.model))
    predictor = native.inference()
    load_time_s = time.perf_counter() - load_start
    torch_model = getattr(native.model, "model", native.model)
    params_m = sum(p.numel() for p in torch_model.parameters()) / 1e6
    mem_after_load_mb = torch.cuda.memory_allocated() / 2**20
    runtime_info = getattr(predictor, "runtime_info", {}) or {}

    image_paths = [args.data_root / image["file_name"] for image in images]
    first = image_paths[0]
    predictor.predict(str(first), threshold=args.conf, include_source_image=False)
    torch.cuda.synchronize()

    # --- single-image latency benchmark ---
    rng = random.Random(0)
    sample = rng.sample(image_paths, min(args.latency_iters, len(image_paths)))
    for i in range(args.latency_warmup):
        predictor.predict(
            str(sample[i % len(sample)]), threshold=args.conf, include_source_image=False
        )
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latency_ms: list[float] = []
    for path in sample:
        start = time.perf_counter()
        predictor.predict(str(path), threshold=args.conf, include_source_image=False)
        torch.cuda.synchronize()
        latency_ms.append((time.perf_counter() - start) * 1000.0)
    peak_latency_alloc_mb = torch.cuda.max_memory_allocated() / 2**20
    peak_latency_reserved_mb = torch.cuda.max_memory_reserved() / 2**20
    latency_sorted = sorted(latency_ms)
    latency_summary = {
        "iters": len(latency_ms),
        "mean_ms": round(statistics.fmean(latency_ms), 2),
        "median_ms": round(statistics.median(latency_ms), 2),
        "p95_ms": round(latency_sorted[int(0.95 * (len(latency_sorted) - 1))], 2),
        "min_ms": round(latency_sorted[0], 2),
        "max_ms": round(latency_sorted[-1], 2),
        "fps_from_median": round(1000.0 / statistics.median(latency_ms), 2),
    }

    metrics: dict[str, Any] | None = None
    prediction_count = 0
    skipped_unknown = 0
    full_run_s = None
    full_run_peak_alloc_mb = None
    full_run_peak_reserved_mb = None
    if not args.skip_predictions:
        torch.cuda.reset_peak_memory_stats()
        run_start = time.perf_counter()
        with PredictionWriter(preds_path) as writer:
            for image, path in zip(images, image_paths, strict=True):
                detections = predictor.predict(
                    str(path), threshold=args.conf, include_source_image=False
                )
                xyxy = detections.xyxy
                scores = detections.confidence
                class_ids = detections.class_id
                if len(scores) > args.max_det:
                    xyxy = xyxy[: args.max_det]
                    scores = scores[: args.max_det]
                    class_ids = class_ids[: args.max_det]
                for box, score, class_id in zip(xyxy, scores, class_ids, strict=True):
                    name = coco_id_to_name.get(int(class_id))
                    category_id = class_to_id.get(name) if name else None
                    if category_id is None:
                        skipped_unknown += 1
                        continue
                    x1, y1, x2, y2 = (float(v) for v in box)
                    writer.write(
                        image["id"], category_id, [x1, y1, x2 - x1, y2 - y1], float(score)
                    )
            prediction_count = writer.count
        full_run_s = round(time.perf_counter() - run_start, 2)
        full_run_peak_alloc_mb = torch.cuda.max_memory_allocated() / 2**20
        full_run_peak_reserved_mb = torch.cuda.max_memory_reserved() / 2**20

        eval_index = dict(index)
        eval_index["images"] = images
        image_ids = {image["id"] for image in images}
        eval_index["annotations"] = [
            ann for ann in index["annotations"] if ann["image_id"] in image_ids
        ]
        metrics = evaluate_predictions(eval_index, preds_path)

    import rfdetr as rfdetr_pkg

    result = {
        "model": args.model_name,
        "framework": f"rfdetr {getattr(rfdetr_pkg, '__version__', 'unknown')}",
        "license": args.license,
        "weights": str(args.model),
        "weights_mb": round(args.model.stat().st_size / 1e6, 2),
        "params_millions": round(params_m, 2),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dataset": args.dataset,
        "num_images_evaluated": len(images),
        "input_shape": runtime_info.get("input_shape"),
        "conf": args.conf,
        "max_det": args.max_det,
        "half": False,
        "runtime": "RFDETR.inference() compiled snapshot, batch 1",
        "model_load_and_compile_s": round(load_time_s, 2),
        "latency_single_image": latency_summary,
        "vram_mb": {
            "after_load": round(mem_after_load_mb, 1),
            "peak_allocated_latency_bench": round(peak_latency_alloc_mb, 1),
            "peak_reserved_latency_bench": round(peak_latency_reserved_mb, 1),
            "peak_allocated_full_run": round(full_run_peak_alloc_mb, 1)
            if full_run_peak_alloc_mb is not None
            else None,
            "peak_reserved_full_run": round(full_run_peak_reserved_mb, 1)
            if full_run_peak_reserved_mb is not None
            else None,
        },
        "predictions_file": str(preds_path) if not args.skip_predictions else None,
        "num_predictions": prediction_count,
        "skipped_unknown_class_predictions": skipped_unknown,
        "full_run_predict_s": full_run_s,
        "metrics": metrics,
    }
    write_json(metrics_path, result)
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}, indent=2))
    if metrics:
        print(
            "metrics:",
            json.dumps(
                {
                    key: metrics[key]
                    for key in ("mAP", "AP50", "AP75", "APs", "APm", "APl", "per_class_ap")
                },
                indent=2,
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
