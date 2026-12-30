#!/usr/bin/env python3
"""Evaluate a torchvision detection model on COCO val2017 (Super Vision AI manifest).

Weights are downloaded under `TORCH_HOME` (set it to the NVMe models directory).

Example:
    TORCH_HOME=/mnt/supervision-ai/models/torch_hub uv run python \
        ai-research/evaluation/run_torchvision_eval.py \
        --arch fasterrcnn_mobilenet_v3_large_fpn --model-name fasterrcnn_mobilenetv3_large_fpn
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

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

ARCHES = {
    "fasterrcnn_mobilenet_v3_large_fpn": "FasterRCNN_MobileNet_V3_Large_FPN_Weights",
    "fasterrcnn_resnet50_fpn_v2": "FasterRCNN_ResNet50_FPN_V2_Weights",
    "fasterrcnn_mobilenet_v3_large_320_fpn": "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights",
}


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


def load_model(arch: str) -> tuple[torch.nn.Module, list[str], str]:
    from torchvision import models

    weights_enum = getattr(models.detection, ARCHES[arch])
    weights = weights_enum.COCO_V1
    factory = getattr(models.detection, arch)
    model = factory(weights=weights)
    categories = list(weights.meta["categories"])
    model.eval()
    if hasattr(model, "roi_heads"):
        model.roi_heads.score_thresh = 0.001
        model.roi_heads.detections_per_img = 300
    return model, categories, weights.url


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=tuple(ARCHES), default="fasterrcnn_mobilenet_v3_large_fpn")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--license", default="BSD-3-Clause (torchvision); weights trained on COCO")
    parser.add_argument("--dataset", choices=("coco", "obstacles"), default="coco")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--latency-iters", type=int, default=50)
    parser.add_argument("--latency-warmup", type=int, default=5)
    parser.add_argument("--skip-predictions", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)
    model_name = args.model_name or args.arch

    suffix = f"_{args.tag}" if args.tag else ""
    preds_path = args.out_dir / f"preds_{model_name}_{args.dataset}{suffix}.jsonl.gz"
    metrics_path = args.out_dir / f"metrics_{model_name}_{args.dataset}{suffix}.json"

    index = load_index(args)
    images = index["images"][: args.limit] if args.limit else index["images"]
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}
    image_paths = [args.data_root / image["file_name"] for image in images]

    # COCO's 91-category id space: categories[label]; keep only names that match GT classes.
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    model, categories, weights_url = load_model(args.arch)
    model = model.cuda()
    load_time_s = time.perf_counter() - load_start
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    mem_after_load_mb = torch.cuda.memory_allocated() / 2**20

    def preprocess(path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            tensor = pil_to_tensor(img.convert("RGB")).float() / 255.0
        return tensor

    def predict_one(tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            return model([tensor.cuda()])[0]

    first_tensor = preprocess(image_paths[0])
    predict_one(first_tensor)
    torch.cuda.synchronize()

    rng = random.Random(0)
    sample = rng.sample(image_paths, min(args.latency_iters, len(image_paths)))
    for i in range(args.latency_warmup):
        predict_one(preprocess(sample[i % len(sample)]))
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latency_ms: list[float] = []
    for path in sample:
        start = time.perf_counter()
        tensor = preprocess(path)
        predict_one(tensor)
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
    full_run_s = None
    full_run_peak_alloc_mb = None
    full_run_peak_reserved_mb = None
    if not args.skip_predictions:
        torch.cuda.reset_peak_memory_stats()
        run_start = time.perf_counter()
        with PredictionWriter(preds_path) as writer:
            for image, path in zip(images, image_paths, strict=True):
                output = predict_one(preprocess(path))
                boxes = output["boxes"].cpu()
                scores = output["scores"].cpu()
                labels = output["labels"].cpu()
                keep = scores >= args.conf
                boxes, scores, labels = boxes[keep][: args.max_det], scores[keep][: args.max_det], labels[keep][: args.max_det]
                for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist(), strict=True):
                    name = categories[int(label)] if 0 <= int(label) < len(categories) else None
                    category_id = class_to_id.get(name) if name else None
                    if category_id is None:
                        continue
                    x1, y1, x2, y2 = box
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

    import torchvision

    result = {
        "model": model_name,
        "framework": f"torchvision {torchvision.__version__}",
        "license": args.license,
        "arch": args.arch,
        "weights_url": weights_url,
        "params_millions": round(params_m, 2),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dataset": args.dataset,
        "num_images_evaluated": len(images),
        "conf": args.conf,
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
