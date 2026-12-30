#!/usr/bin/env python3
"""COCO-format dataset indexing and mAP evaluation shared by Phase 3 runners.

Ground truth comes from the Super Vision AI manifests (`manifests/manifest.jsonl`,
normalised `[x, y, w, h]` boxes) and is converted to absolute-pixel COCO boxes here.
Predictions are stored as gzip JSONL with absolute-pixel xywh boxes:

    {"image_id": 1, "category_id": 3, "bbox": [x, y, w, h], "score": 0.87}

Usage from another script:

    from evaluation.coco_metrics import build_dataset_index, evaluate_predictions
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
TARGET_OBSTACLE_CLASSES = ("Door", "Stairs", "Ladder", "Door handle")
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def read_jsonl(path: Path, *, gz: bool = False) -> Iterator[dict[str, Any]]:
    opener = gzip.open if gz else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_prediction(path: Path, prediction: dict[str, Any]) -> None:
    """Append helper not used for hot loops; use a gzip handle in runners."""
    with gzip.open(path, "at", encoding="utf-8") as handle:
        handle.write(json.dumps(prediction) + "\n")


def open_prediction_writer(path: Path) -> gzip.GzipFile:
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8")


class PredictionWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle = open_prediction_writer(path)
        self.count = 0

    def write(self, image_id: int, category_id: int, bbox: Iterable[float], score: float) -> None:
        self._handle.write(
            json.dumps(
                {
                    "image_id": int(image_id),
                    "category_id": int(category_id),
                    "bbox": [round(float(v), 2) for v in bbox],
                    "score": round(float(score), 5),
                }
            )
            + "\n"
        )
        self.count += 1

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> PredictionWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_predictions(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_dataset_index(
    manifest_path: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    classes: Iterable[str] | None = None,
    dataset_name: str | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Convert a dataset manifest to COCO-format GT with absolute-pixel boxes.

    If `classes` is given, only boxes of those classes are kept and only images with at
    least one such box are included (used for the Open Images obstacle subset).
    """
    records = list(read_jsonl(manifest_path))
    wanted = set(classes) if classes is not None else None
    names = dataset_name or (records[0]["dataset"] if records else "unknown")

    class_names: set[str] = set()
    rows: list[dict[str, Any]] = []
    for record in records:
        labels = [label for label in record.get("labels", []) if wanted is None or label["class"] in wanted]
        if not labels:
            continue
        for label in labels:
            class_names.add(label["class"])
        rows.append({"record": record, "labels": labels})

    categories = [{"id": idx, "name": name} for idx, name in enumerate(sorted(class_names), start=1)]
    class_to_id = {category["name"]: category["id"] for category in categories}

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, row in enumerate(rows, start=1):
        record = row["record"]
        width = record.get("meta", {}).get("width")
        height = record.get("meta", {}).get("height")
        if not width or not height:
            from PIL import Image

            with Image.open(data_root / record["path"]) as img:
                width, height = img.size
        width, height = int(width), int(height)
        images.append(
            {
                "id": image_id,
                "file_name": record["path"],
                "width": width,
                "height": height,
                "sample_id": record.get("sample_id"),
                "source_group": record.get("source_group"),
            }
        )
        for label in row["labels"]:
            x, y, w, h = (float(v) for v in label["bbox"])
            x1 = max(0.0, min(float(width), x * width))
            y1 = max(0.0, min(float(height), y * height))
            x2 = max(0.0, min(float(width), (x + w) * width))
            y2 = max(0.0, min(float(height), (y + h) * height))
            box_w, box_h = x2 - x1, y2 - y1
            if box_w <= 0.5 or box_h <= 0.5:
                continue
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": class_to_id[label["class"]],
                    "bbox": [round(x1, 2), round(y1, 2), round(box_w, 2), round(box_h, 2)],
                    "area": round(box_w * box_h, 2),
                    "iscrowd": 0,
                }
            )

    dataset = {
        "dataset": names,
        "manifest": str(manifest_path),
        "classes_filter": sorted(wanted) if wanted is not None else None,
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dataset, ensure_ascii=False) + "\n", encoding="utf-8")
    return dataset


def _empty_metrics(num_images: int, num_gt: int, classes: list[str]) -> dict[str, Any]:
    nan = float("nan")
    return {
        "mAP": 0.0,
        "AP50": 0.0,
        "AP75": 0.0,
        "APs": nan,
        "APm": nan,
        "APl": nan,
        "per_class_ap": {name: 0.0 for name in classes},
        "per_class_ap50": {name: 0.0 for name in classes},
        "num_images": num_images,
        "num_gt": num_gt,
        "num_predictions": 0,
    }


def evaluate_predictions(
    dataset: dict[str, Any],
    predictions: list[dict[str, Any]] | Path,
) -> dict[str, Any]:
    """Run pycocotools bbox COCOeval and return summary + per-class AP."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if isinstance(predictions, Path):
        predictions = load_predictions(predictions)
    classes = [category["name"] for category in dataset["categories"]]
    num_images = len(dataset["images"])
    num_gt = len(dataset["annotations"])
    if not predictions:
        return _empty_metrics(num_images, num_gt, classes)

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": dataset["images"],
        "annotations": dataset["annotations"],
        "categories": dataset["categories"],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
    valid_cats = set(coco_gt.getCatIds())
    valid_imgs = set(coco_gt.getImgIds())
    filtered = [
        p
        for p in predictions
        if p["category_id"] in valid_cats and p["image_id"] in valid_imgs and p["score"] > 0
    ]
    if not filtered:
        return _empty_metrics(num_images, num_gt, classes)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(filtered)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = sorted(valid_imgs)
        evaluator.params.catIds = sorted(valid_cats)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    stats = [float(v) if v == v else None for v in evaluator.stats.tolist()]
    precision = evaluator.eval["precision"]  # [T, R, K, A, M]
    id_to_name = {c["id"]: c["name"] for c in dataset["categories"]}
    per_class_ap: dict[str, float | None] = {}
    per_class_ap50: dict[str, float | None] = {}
    for k, cat_id in enumerate(evaluator.params.catIds):
        name = id_to_name[cat_id]
        values = precision[:, :, k, 0, 2]
        values = values[values > -1]
        per_class_ap[name] = round(float(values.mean()), 4) if values.size else None
        values50 = precision[0, :, k, 0, 2]
        values50 = values50[values50 > -1]
        per_class_ap50[name] = round(float(values50.mean()), 4) if values50.size else None

    return {
        "mAP": round(stats[0], 4) if stats[0] is not None else None,
        "AP50": round(stats[1], 4) if stats[1] is not None else None,
        "AP75": round(stats[2], 4) if stats[2] is not None else None,
        "APs": round(stats[3], 4) if stats[3] is not None else None,
        "APm": round(stats[4], 4) if stats[4] is not None else None,
        "APl": round(stats[5], 4) if stats[5] is not None else None,
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "num_images": num_images,
        "num_gt": num_gt,
        "num_predictions": len(filtered),
        "max_dets": evaluator.params.maxDets,
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
