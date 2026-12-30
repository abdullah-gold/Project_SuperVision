"""Unit tests for COCO indexing/metrics and Phase 3 robustness transforms."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from evaluation.coco_metrics import (
    PredictionWriter,
    build_dataset_index,
    evaluate_predictions,
    load_predictions,
)
from evaluation.run_robustness_eval import _rotate_boxes, _scale_boxes
from PIL import Image


def _tiny_dataset() -> dict:
    return {
        "dataset": "tiny",
        "images": [{"id": 1, "file_name": "a.jpg", "width": 20, "height": 10}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [2.0, 2.0, 4.0, 4.0], "area": 16.0, "iscrowd": 0}
        ],
        "categories": [{"id": 1, "name": "thing"}],
    }


def test_evaluate_predictions_perfect_box_scores_one() -> None:
    preds = [{"image_id": 1, "category_id": 1, "bbox": [2.0, 2.0, 4.0, 4.0], "score": 0.9}]
    metrics = evaluate_predictions(_tiny_dataset(), preds)
    assert metrics["mAP"] == 1.0
    assert metrics["AP50"] == 1.0
    assert metrics["per_class_ap"] == {"thing": 1.0}
    assert metrics["num_predictions"] == 1
    assert metrics["max_dets"] == [1, 10, 100]


def test_evaluate_predictions_empty_and_invalid_are_zero() -> None:
    metrics = evaluate_predictions(
        _tiny_dataset(),
        [{"image_id": 1, "category_id": 999, "bbox": [0, 0, 1, 1], "score": 0.5}],
    )
    assert metrics["mAP"] == 0.0
    assert metrics["num_predictions"] == 0


def test_prediction_writer_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "preds.jsonl.gz"
    with PredictionWriter(path) as writer:
        writer.write(1, 2, [1.234, 2.345, 3.456, 4.567], 0.987654)
    assert writer.count == 1
    rows = load_predictions(path)
    assert rows == [{"image_id": 1, "category_id": 2, "bbox": [1.23, 2.35, 3.46, 4.57], "score": 0.98765}]
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert json.loads(handle.readline())["image_id"] == 1


def test_build_dataset_index_normalises_and_filters(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 50)).save(img_path)
    manifest = tmp_path / "manifest.jsonl"
    record = {
        "dataset": "tiny",
        "path": "sample.jpg",
        "sample_id": "tiny:1",
        "source_group": "tiny:image:1",
        "split": "val",
        "labels": [
            {"class": "Door", "bbox": [0.1, 0.2, 0.5, 0.6]},
            {"class": "Other", "bbox": [0.0, 0.0, 0.2, 0.2]},
        ],
    }
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    index = build_dataset_index(
        manifest, data_root=tmp_path, classes=("Door",), dataset_name="tiny", out_path=tmp_path / "index.json"
    )
    assert [c["name"] for c in index["categories"]] == ["Door"]
    ann = index["annotations"][0]
    assert ann["image_id"] == 1
    assert ann["bbox"] == [10.0, 10.0, 50.0, 30.0]
    assert ann["category_id"] == 1
    assert (tmp_path / "index.json").is_file()


def test_robustness_rotate_and_scale_boxes() -> None:
    anns = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [40.0, 40.0, 20.0, 20.0], "area": 400.0}]
    rotated = _rotate_boxes(anns, 100, 100, 0.0)
    assert len(rotated) == 1
    assert rotated[0]["bbox"] == [40.0, 40.0, 20.0, 20.0]
    rotated45 = _rotate_boxes(anns, 100, 100, 45.0)
    assert len(rotated45) == 1
    # 45-degree rotated 20x20 square has axis-aligned hull side ~28.28 (clipped inside 100x100 frame).
    assert 27.0 <= rotated45[0]["bbox"][2] <= 29.0
    scaled = _scale_boxes(anns, 0.5)
    assert scaled[0]["bbox"] == [20.0, 20.0, 10.0, 10.0]
    assert scaled[0]["area"] == 100.0
