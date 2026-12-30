#!/usr/bin/env python3
"""Evaluate an Ultralytics YOLO detection model on a Super Vision AI manifest.

Writes COCO metrics, single-image latency, and VRAM measurements as JSON, plus
predictions (gzip JSONL) that `coco_eval.py` can re-score without re-running inference.

Example:
    uv run python ai-research/evaluation/run_ultralytics_eval.py \
        --model /mnt/supervision-ai/models/detection/yolo11n.pt \
        --model-name yolo11n --dataset coco --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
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
    read_jsonl,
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


def measure_latency(
    model: Any,
    image_paths: list[Path],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    warmup: int,
    iters: int,
    seed: int = 0,
) -> list[float]:
    rng = random.Random(seed)
    sample = rng.sample(image_paths, min(iters, len(image_paths)))
    kwargs = {
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "max_det": max_det,
        "half": False,
        "device": 0,
        "verbose": False,
    }
    for i in range(warmup):
        model.predict(source=str(sample[i % len(sample)]), **kwargs)
        torch.cuda.synchronize()
    times_ms: list[float] = []
    for path in sample:
        start = time.perf_counter()
        model.predict(source=str(path), **kwargs)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return times_ms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--license", default="unknown")
    parser.add_argument("--dataset", choices=("coco", "obstacles"), default="coco")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Debug: only first N images")
    parser.add_argument("--latency-iters", type=int, default=100)
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--skip-predictions", action="store_true")
    parser.add_argument("--tag", default="", help="Suffix for output file names")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    suffix = f"_{args.tag}" if args.tag else ""
    preds_path = args.out_dir / f"preds_{args.model_name}_{args.dataset}{suffix}.jsonl.gz"
    metrics_path = args.out_dir / f"metrics_{args.model_name}_{args.dataset}{suffix}.json"

    index = load_index(args)
    images = index["images"][: args.limit] if args.limit else index["images"]
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}

    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    model = YOLO(str(args.model))
    model.to("cuda")
    load_time_s = time.perf_counter() - load_start
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    mem_after_load_mb = torch.cuda.memory_allocated() / 2**20

    image_paths = [args.data_root / image["file_name"] for image in images]
    # Warm up the CUDA kernels / allocator before measuring.
    first = images[0]
    model.predict(
        source=str(args.data_root / first["file_name"]),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        half=False,
        device=0,
        verbose=False,
    )
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    latency_ms = measure_latency(
        model,
        image_paths,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        warmup=args.latency_warmup,
        iters=args.latency_iters,
    )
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
    full_run_peak_alloc_mb = None
    full_run_peak_reserved_mb = None
    full_run_s = None
    if not args.skip_predictions:
        path_to_id = {
            str((args.data_root / image["file_name"]).resolve()): image["id"]
            for image in images
        }
        torch.cuda.reset_peak_memory_stats()
        run_start = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".sources_") as tmpdir:
            # Ultralytics 8.4 classifies a Python list of image files as an in-memory
            # `LoadPilAndNumpy` source, which ignores `batch` and loads every image as
            # one giant batch (OOM on COCO). A .txt source list uses the batched
            # `LoadImagesAndVideos` loader instead.
            source_list = Path(tmpdir) / "images.txt"
            source_list.write_text(
                "\n".join(str(p) for p in image_paths) + "\n", encoding="utf-8"
            )
            with PredictionWriter(preds_path) as writer:
                results = model.predict(
                    source=str(source_list),
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    max_det=args.max_det,
                    half=False,
                    device=0,
                    batch=args.batch,
                    stream=True,
                    verbose=False,
                )
                seen = 0
                for result in results:
                    seen += 1
                    resolved = str(Path(result.path).resolve())
                    image_id = path_to_id.get(resolved)
                    if image_id is None:
                        raise KeyError(f"Result path not in index: {result.path}")
                    boxes = result.boxes
                    if boxes is None or len(boxes) == 0:
                        continue
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    classes = boxes.cls.cpu().numpy().astype(int)
                    for box, score, cls in zip(xyxy, confs, classes, strict=True):
                        category_id = class_to_id.get(model.names[int(cls)])
                        if category_id is None:
                            continue
                        x1, y1, x2, y2 = (float(v) for v in box)
                        writer.write(
                            image_id,
                            category_id,
                            [x1, y1, x2 - x1, y2 - y1],
                            float(score),
                        )
                prediction_count = writer.count
                if seen != len(images):
                    raise RuntimeError(f"Processed {seen} images, expected {len(images)}")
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
    else:
        eval_index = dict(index)
        eval_index["images"] = images
        image_ids = {image["id"] for image in images}
        eval_index["annotations"] = [
            ann for ann in index["annotations"] if ann["image_id"] in image_ids
        ]

    import ultralytics

    result = {
        "model": args.model_name,
        "framework": f"ultralytics {ultralytics.__version__}",
        "license": args.license,
        "weights": str(args.model),
        "weights_mb": round(args.model.stat().st_size / 1e6, 2),
        "params_millions": round(params_m, 2),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dataset": args.dataset,
        "num_images_evaluated": len(images),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "half": False,
        "model_load_s": round(load_time_s, 2),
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
