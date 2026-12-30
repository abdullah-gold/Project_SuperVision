#!/usr/bin/env python3
"""Zero-shot open-vocabulary obstacle evaluation with YOLO-World v2 on Open Images val.

YOLO-World (Ultralytics, AGPL-3.0) replaces the detector's class list with text
embeddings for the four obstacle classes and evaluates them on the same 278-image
Open Images val subset used for OWL-ViT. COCO metrics use top-100 detections per image
(standard COCOeval maxDets).

Example:
    uv run python ai-research/evaluation/run_yoloworld_obstacles.py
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
    DEFAULT_DATA_ROOT,
    PredictionWriter,
    evaluate_predictions,
    write_json,
)

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase3")
OBSTACLE_PROMPTS = {
    "Door": "door",
    "Door handle": "door handle",
    "Ladder": "ladder",
    "Stairs": "stairs",
}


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
    parser.add_argument(
        "--model", type=Path, default=Path("/mnt/supervision-ai/models/detection/yolov8s-worldv2.pt")
    )
    parser.add_argument("--model-name", default="yolov8s-worldv2")
    parser.add_argument("--license", default="AGPL-3.0 (Ultralytics); weights trained on Objects365/COCO")
    parser.add_argument("--dataset", default="obstacles")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--latency-iters", type=int, default=30)
    parser.add_argument("--latency-warmup", type=int, default=5)
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    from ultralytics import YOLOWorld
    import ultralytics

    suffix = f"_{args.tag}" if args.tag else ""
    preds_path = args.out_dir / f"preds_{args.model_name}_{args.dataset}{suffix}.jsonl.gz"
    metrics_path = args.out_dir / f"metrics_{args.model_name}_{args.dataset}{suffix}.json"

    index_path = args.index_json or (args.out_dir / f"index_{args.dataset}.json")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    images = index["images"][: args.limit] if args.limit else index["images"]
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}
    class_names = list(OBSTACLE_PROMPTS)
    prompts = [OBSTACLE_PROMPTS[name] for name in class_names]
    prompt_to_category = {
        prompt.lower(): class_to_id[name] for prompt, name in zip(prompts, class_names, strict=True)
    }

    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    model = YOLOWorld(str(args.model))
    model.set_classes(prompts)
    model.to("cuda")
    load_time_s = time.perf_counter() - load_start
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    mem_after_load_mb = torch.cuda.memory_allocated() / 2**20

    image_paths = [args.data_root / image["file_name"] for image in images]
    model.predict(
        source=str(image_paths[0]),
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

    path_to_id = {str(p.resolve()): image["id"] for image, p in zip(images, image_paths, strict=True)}
    torch.cuda.reset_peak_memory_stats()
    run_start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".sources_") as tmpdir:
        source_list = Path(tmpdir) / "images.txt"
        source_list.write_text("\n".join(str(p) for p in image_paths) + "\n", encoding="utf-8")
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
                image_id = path_to_id.get(str(Path(result.path).resolve()))
                if image_id is None:
                    raise KeyError(f"Result path not in index: {result.path}")
                boxes = result.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                for box, score, cls in zip(xyxy, confs, classes, strict=True):
                    name = model.names[int(cls)]
                    category_id = prompt_to_category.get(str(name).lower())
                    if category_id is None:
                        continue
                    x1, y1, x2, y2 = (float(v) for v in box)
                    writer.write(image_id, category_id, [x1, y1, x2 - x1, y2 - y1], float(score))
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

    result: dict[str, Any] = {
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
        "prompts": dict(zip(class_names, prompts, strict=True)),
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
            "peak_allocated_full_run": round(full_run_peak_alloc_mb, 1),
            "peak_reserved_full_run": round(full_run_peak_reserved_mb, 1),
        },
        "predictions_file": str(preds_path),
        "num_predictions": prediction_count,
        "full_run_predict_s": full_run_s,
        "metrics": metrics,
    }
    write_json(metrics_path, result)
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}, indent=2))
    print(
        "metrics:",
        json.dumps(
            {
                key: metrics[key]
                for key in ("mAP", "AP50", "AP75", "APs", "APm", "APl", "per_class_ap", "per_class_ap50")
            },
            indent=2,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
