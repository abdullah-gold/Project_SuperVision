#!/usr/bin/env python3
"""Robustness evaluation of pretrained detectors on corrupted COCO val2017 images.

Tests clean, low-light, defocus blur, rotation/tilt, and 0.5x downscale (small-object /
distance proxy) conditions on a deterministic random sample of COCO val2017. Ground-truth
boxes are transformed with the image (rotation uses the axis-aligned hull of the rotated
rectangle, clipped to the frame; downscale scales boxes and image dimensions).

This is a corruption benchmark, not a real low-light/camera-tilt capture set; results are
a stress-test proxy until real phone captures are collected.

Example:
    uv run python ai-research/evaluation/run_robustness_eval.py \
        --model-kind yolo --model /mnt/supervision-ai/models/detection/yolo11n.pt \
        --model-name yolo11n --limit 500
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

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
DEFAULT_INDEX = DEFAULT_OUT_DIR / "index_coco.json"
ALL_CONDITIONS = ("clean", "low_light", "blur", "rotate", "downscale")


def _rotate_boxes(annotations: list[dict[str, Any]], width: int, height: int, angle: float) -> list[dict[str, Any]]:
    theta = math.radians(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cx, cy = width / 2.0, height / 2.0
    out: list[dict[str, Any]] = []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        corners = [
            (x, y),
            (x + w, y),
            (x + w, y + h),
            (x, y + h),
        ]
        rotated = []
        for px, py in corners:
            dx, dy = px - cx, py - cy
            # PIL rotates counter-clockwise; in image coordinates y points down.
            rx = cx + dx * cos_t + dy * sin_t
            ry = cy - dx * sin_t + dy * cos_t
            rotated.append((rx, ry))
        xs = [min(width, max(0.0, p[0])) for p in rotated]
        ys = [min(height, max(0.0, p[1])) for p in rotated]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 - x1 <= 0.5 or y2 - y1 <= 0.5:
            continue
        new_ann = dict(ann)
        new_ann["id"] = len(out) + 1
        new_ann["bbox"] = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
        new_ann["area"] = round((x2 - x1) * (y2 - y1), 2)
        out.append(new_ann)
    return out


def _scale_boxes(annotations: list[dict[str, Any]], factor: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ann in annotations:
        x, y, w, h = (float(v) * factor for v in ann["bbox"])
        if w <= 0.5 or h <= 0.5:
            continue
        new_ann = dict(ann)
        new_ann["id"] = len(out) + 1
        new_ann["bbox"] = [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]
        new_ann["area"] = round(w * h, 2)
        out.append(new_ann)
    return out


def transform_image(image: Image.Image, condition: str, angle: float) -> Image.Image:
    if condition == "clean":
        return image
    if condition == "low_light":
        # Dark exposure + reduced contrast.
        dark = ImageEnhance.Brightness(image).enhance(0.35)
        return ImageEnhance.Contrast(dark).enhance(0.80)
    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=3.0))
    if condition == "rotate":
        return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0))
    if condition == "downscale":
        new_w = max(1, int(round(image.width * 0.5)))
        new_h = max(1, int(round(image.height * 0.5)))
        return image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    raise ValueError(f"unknown condition: {condition}")


def prepare_condition(
    index: dict[str, Any],
    images: list[dict[str, Any]],
    data_root: Path,
    condition: str,
    workdir: Path,
    rng_angles: dict[int, float],
) -> tuple[dict[str, Any], list[Path]]:
    """Write transformed images and return a transformed COCO-format index + paths."""
    anns_by_image: dict[int, list[dict[str, Any]]] = {im["id"]: [] for im in images}
    wanted = {im["id"] for im in images}
    for ann in index["annotations"]:
        if ann["image_id"] in wanted:
            anns_by_image[ann["image_id"]].append(ann)

    out_images: list[dict[str, Any]] = []
    out_annotations: list[dict[str, Any]] = []
    paths: list[Path] = []
    cond_dir = workdir / condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        src = data_root / image["file_name"]
        new_image = dict(image)
        with Image.open(src) as pil:
            pil = pil.convert("RGB")
            width, height = pil.size
            angle = rng_angles.get(image["id"], 0.0)
            transformed = transform_image(pil, condition, angle)
            if condition == "clean":
                dst = src
            else:
                dst = cond_dir / f"{image['id']:06d}.jpg"
                transformed.save(dst, quality=95)
            if condition == "rotate":
                new_image["width"], new_image["height"] = transformed.size
                new_image["file_name"] = str(dst)
                transformed_anns = _rotate_boxes(
                    anns_by_image[image["id"]], width, height, angle
                )
            elif condition == "downscale":
                new_image["width"], new_image["height"] = transformed.size
                new_image["file_name"] = str(dst)
                transformed_anns = _scale_boxes(anns_by_image[image["id"]], 0.5)
            else:
                new_image["file_name"] = str(dst) if condition != "clean" else image["file_name"]
                transformed_anns = [dict(a) for a in anns_by_image[image["id"]]]
        out_images.append(new_image)
        out_annotations.extend(transformed_anns)
        paths.append(dst)
    # Re-number annotations globally.
    for new_id, ann in enumerate(out_annotations, start=1):
        ann["id"] = new_id
    transformed_index = {
        "dataset": index["dataset"],
        "images": out_images,
        "annotations": out_annotations,
        "categories": index["categories"],
    }
    return transformed_index, paths


def run_yolo(
    model_path: Path,
    paths: list[Path],
    path_to_id: dict[str, int],
    class_to_id: dict[str, int],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    batch: int,
    workdir: Path,
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    source_list = workdir / "images.txt"
    source_list.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
    predictions: list[dict[str, Any]] = []
    results = model.predict(
        source=str(source_list),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        half=False,
        device=0,
        batch=batch,
        stream=True,
        verbose=False,
    )
    for result in results:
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
            category_id = class_to_id.get(name)
            if category_id is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                }
            )
    return predictions


def run_rfdetr(
    model_path: Path,
    paths: list[Path],
    image_ids: list[int],
    class_to_id: dict[str, int],
    *,
    conf: float,
    max_det: int,
    workdir: Path,
) -> list[dict[str, Any]]:
    from rfdetr import RFDETR
    from rfdetr.assets.coco_classes import COCO_CLASSES as RFDETR_COCO_CLASSES

    coco_id_to_name = {int(k): v for k, v in RFDETR_COCO_CLASSES.items()}
    native = RFDETR.from_checkpoint(str(model_path))
    predictor = native.inference()
    predictions: list[dict[str, Any]] = []
    for image_id, path in zip(image_ids, paths, strict=True):
        detections = predictor.predict(str(path), threshold=conf, include_source_image=False)
        xyxy = detections.xyxy[:max_det]
        scores = detections.confidence[:max_det]
        class_ids = detections.class_id[:max_det]
        for box, score, class_id in zip(xyxy, scores, class_ids, strict=True):
            name = coco_id_to_name.get(int(class_id))
            category_id = class_to_id.get(name) if name else None
            if category_id is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                }
            )
    return predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-kind", choices=("yolo", "rfdetr"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--license", default="unknown")
    parser.add_argument("--index-json", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conditions", default=",".join(ALL_CONDITIONS))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for condition in conditions:
        if condition not in ALL_CONDITIONS:
            raise ValueError(f"unknown condition {condition}")
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = args.out_dir / f"metrics_robustness_{args.model_name}{suffix}.json"

    index = json.loads(args.index_json.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    images = rng.sample(index["images"], min(args.limit, len(index["images"])))
    images_by_id = {im["id"]: im for im in images}
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}
    rng_angles = {im["id"]: (12.0 if i % 2 == 0 else -12.0) for i, im in enumerate(images)}

    results: dict[str, Any] = {
        "model": args.model_name,
        "model_kind": args.model_kind,
        "weights": str(args.model),
        "license": args.license,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dataset": "coco_val2017",
        "num_images": len(images),
        "sample_seed": args.seed,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "max_det": args.max_det,
        "conditions": {},
        "notes": {
            "low_light": "PIL brightness x0.35 then contrast x0.80; GT unchanged",
            "blur": "PIL GaussianBlur radius 3.0; GT unchanged",
            "rotate": "PIL rotate +/-12 degrees alternating, expand=False, black fill; GT boxes = clipped axis-aligned hulls",
            "downscale": "0.5x LANCZOS downscale; GT boxes and image dimensions scaled 0.5x (small-object/distance proxy)",
            "indoor_outdoor": "not part of this script; see analyze_phase3_results.py",
        },
    }
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix="robust_") as tmp:
        workdir = Path(tmp)
        for condition in conditions:
            t0 = time.perf_counter()
            cond_dir = workdir / f"run_{condition}"
            cond_dir.mkdir(parents=True, exist_ok=True)
            transformed_index, paths = prepare_condition(
                index, images, args.data_root, condition, workdir, rng_angles
            )
            if args.model_kind == "yolo":
                path_to_id = {
                    str(p.resolve()): im["id"] for im, p in zip(images, paths, strict=True)
                }
                preds = run_yolo(
                    args.model,
                    paths,
                    path_to_id,
                    class_to_id,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    max_det=args.max_det,
                    batch=args.batch,
                    workdir=cond_dir,
                )
            else:
                preds = run_rfdetr(
                    args.model,
                    paths,
                    [im["id"] for im in images],
                    class_to_id,
                    conf=args.conf,
                    max_det=args.max_det,
                    workdir=cond_dir,
                )
            for pred in preds:
                pred["image_id"] = int(pred["image_id"])
            metrics = evaluate_predictions(transformed_index, preds)
            elapsed = round(time.perf_counter() - t0, 2)
            results["conditions"][condition] = {
                "num_images": len(images),
                "num_gt": len(transformed_index["annotations"]),
                "num_predictions_kept": len(preds),
                "elapsed_s": elapsed,
                "metrics": metrics,
            }
            print(
                f"[{args.model_name}] {condition}: mAP={metrics['mAP']} AP50={metrics['AP50']} "
                f"APs={metrics['APs']} preds={len(preds)} elapsed={elapsed}s",
                flush=True,
            )
    write_json(out_path, results)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
