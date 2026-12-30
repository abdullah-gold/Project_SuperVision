#!/usr/bin/env python3
"""Zero-shot open-vocabulary obstacle evaluation with OWL-ViT on Open Images val subset.

Classes: Door, Stairs, Ladder, Door handle (not present in COCO's 80 classes, so
COCO-trained detectors cannot output them). Each class is mapped to one text prompt;
OWL-ViT produces one box per query with the highest-scoring prompt, no NMS (following
the standard OWL-ViT post-processing).

Example:
    HF_HOME=/mnt/supervision-ai/models/hf_cache uv run python \
        ai-research/evaluation/run_owlvit_obstacles.py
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

AI_RESEARCH = Path(__file__).resolve().parents[1]
if str(AI_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_RESEARCH))

from evaluation.coco_metrics import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    TARGET_OBSTACLE_CLASSES,
    PredictionWriter,
    evaluate_predictions,
    write_json,
)

OI_MANIFEST = Path(
    "/mnt/supervision-ai/datasets/obstacles/open_images_v7/manifests/manifest.jsonl"
)
DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase3")
DEFAULT_PROMPTS = {
    "Door": "a photo of a door",
    "Door handle": "a photo of a door handle",
    "Ladder": "a photo of a ladder",
    "Stairs": "a photo of stairs",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="google/owlvit-base-patch32")
    parser.add_argument("--model-name", default="owlvit-base-patch32")
    parser.add_argument("--license", default="Apache-2.0 (OWL-ViT)")
    parser.add_argument("--dataset", default="obstacles")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--latency-iters", type=int, default=30)
    parser.add_argument("--latency-warmup", type=int, default=5)
    parser.add_argument("--prompt-suffix", default="", help="Optional extra prompt e.g. 'in a photo'")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    suffix = f"_{args.tag}" if args.tag else ""
    preds_path = args.out_dir / f"preds_{args.model_name}_{args.dataset}{suffix}.jsonl.gz"
    metrics_path = args.out_dir / f"metrics_{args.model_name}_{args.dataset}{suffix}.json"

    index_path = args.index_json or (args.out_dir / f"index_{args.dataset}.json")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    images = index["images"][: args.limit] if args.limit else index["images"]
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}
    class_names = list(DEFAULT_PROMPTS)
    prompts = [DEFAULT_PROMPTS[name] for name in class_names]
    prompt_to_category = {
        prompt: class_to_id[name] for prompt, name in zip(prompts, class_names, strict=True)
    }

    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    processor = OwlViTProcessor.from_pretrained(args.model_id)
    model = OwlViTForObjectDetection.from_pretrained(args.model_id).to("cuda").eval()
    load_time_s = time.perf_counter() - load_start
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    mem_after_load_mb = torch.cuda.memory_allocated() / 2**20

    def predict_image(path: Path) -> tuple[list[list[float]], list[float], list[int], tuple[int, int]]:
        with Image.open(path) as img:
            image = img.convert("RGB")
            width, height = image.size
            inputs = processor(text=prompts, images=image, return_tensors="pt")
            inputs = {key: value.to("cuda") for key, value in inputs.items()}
            with torch.inference_mode():
                outputs = model(**inputs)
            target_sizes = torch.tensor([[height, width]])
            result = processor.post_process_grounded_object_detection(
                outputs=outputs,
                threshold=args.conf,
                target_sizes=target_sizes,
                text_labels=[prompts],
            )[0]
        boxes = result["boxes"].cpu()
        scores = result["scores"].cpu()
        labels = result["labels"].cpu()
        if args.max_det and len(scores) > args.max_det:
            top = torch.topk(scores, args.max_det).indices
            boxes, scores, labels = boxes[top], scores[top], labels[top]
        boxes_list = boxes.tolist()
        scores_list = scores.tolist()
        text_labels = result.get("text_labels")
        category_ids = []
        for i in range(len(scores_list)):
            if text_labels is not None:
                category_ids.append(prompt_to_category.get(text_labels[i], -1))
            else:
                category_ids.append(prompt_to_category.get(prompts[int(labels[i])], -1))
        return boxes_list, scores_list, category_ids, (width, height)

    image_paths = [args.data_root / image["file_name"] for image in images]
    predict_image(image_paths[0])
    torch.cuda.synchronize()

    rng = random.Random(0)
    sample = rng.sample(image_paths, min(args.latency_iters, len(image_paths)))
    for i in range(args.latency_warmup):
        predict_image(sample[i % len(sample)])
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latency_ms: list[float] = []
    for path in sample:
        start = time.perf_counter()
        predict_image(path)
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

    torch.cuda.reset_peak_memory_stats()
    run_start = time.perf_counter()
    with PredictionWriter(preds_path) as writer:
        for image, path in zip(images, image_paths, strict=True):
            boxes, scores, category_ids, _ = predict_image(path)
            for box, score, category_id in zip(boxes, scores, category_ids, strict=True):
                if category_id <= 0:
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

    import transformers

    result: dict[str, Any] = {
        "model": args.model_name,
        "model_id": args.model_id,
        "framework": f"transformers {transformers.__version__}",
        "license": args.license,
        "params_millions": round(params_m, 2),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dataset": args.dataset,
        "num_images_evaluated": len(images),
        "prompts": dict(zip(class_names, prompts, strict=True)),
        "conf": args.conf,
        "max_det": args.max_det,
        "nms": "none (OWL-ViT standard post-processing, top-k by score)",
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
