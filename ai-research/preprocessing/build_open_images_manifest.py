#!/usr/bin/env python3
"""Build a Super Vision AI detection manifest from fetched Open Images rows.

Reads raw matched rows produced by `fetch_open_images_subset.py`:
    <oi-dir>/raw/matched/*.jsonl
    <oi-dir>/raw/images/<image_id>.jpg
    <oi-dir>/raw/validation-images-with-rotation.csv   (per-image license metadata)
    <oi-dir>/raw/validation-annotations-bbox.csv       (official annotations, reference)

Every matched image gets split=val (evaluation only). All object annotations present in
the mirror row are kept so future evaluation can compute per-class metrics and ignore
non-target classes in a COCO-style evaluator.

Usage:
    uv run python ai-research/preprocessing/build_open_images_manifest.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.manifest import read_jsonl, write_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from manifest import read_jsonl, write_jsonl  # type: ignore[no-redef]

DATASET_NAME = "open_images_v7"
DEFAULT_OI_DIR = Path("/mnt/supervision-ai/datasets/obstacles/open_images_v7")
DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")


def _short_license(url: str) -> str:
    if not url:
        return "unknown"
    tail = "/".join(url.rstrip("/").split("/")[-2:])
    tail = tail.removeprefix("licenses/")
    if tail == "by/4.0":
        return "CC-BY-4.0"
    if tail == "by/2.0":
        return "CC-BY-2.0"
    if tail == "by-sa/2.0":
        return "CC-BY-SA-2.0"
    if tail == "by-sa/4.0":
        return "CC-BY-SA-4.0"
    if tail == "by/3.0":
        return "CC-BY-3.0"
    if "publicdomain" in tail or "zero" in tail:
        return "Public-Domain"
    return tail


def _to_xywh(obj: dict[str, Any]) -> list[float] | None:
    try:
        xmin = float(obj["xmin"])
        xmax = float(obj["xmax"])
        ymin = float(obj["ymin"])
        ymax = float(obj["ymax"])
    except (KeyError, TypeError, ValueError):
        return None
    x = round(max(0.0, min(1.0, xmin)), 6)
    y = round(max(0.0, min(1.0, ymin)), 6)
    w = round(max(0.0, min(1.0 - x, xmax - xmin)), 6)
    h = round(max(0.0, min(1.0 - y, ymax - ymin)), 6)
    if w <= 0 or h <= 0:
        return None
    return [x, y, w, h]


def build_open_images_manifest(
    *,
    oi_dir: Path,
    data_root: Path,
    out_manifest: Path,
) -> dict[str, Any]:
    raw_dir = oi_dir / "raw"
    matched_dir = raw_dir / "matched"
    images_dir = raw_dir / "images"
    if not matched_dir.is_dir():
        raise FileNotFoundError(f"Matched rows directory not found: {matched_dir}")

    image_meta: dict[str, dict[str, str]] = {}
    images_csv = raw_dir / "validation-images-with-rotation.csv"
    if images_csv.is_file():
        with images_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                image_meta[row["ImageID"]] = row

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    missing_images: list[str] = []
    duplicate_ids: list[str] = []
    target_counts: Counter[str] = Counter()

    for matched_path in sorted(matched_dir.glob("*.jsonl")):
        for row in read_jsonl(matched_path):
            image_id = str(row["image_id"])
            if image_id in seen_ids:
                duplicate_ids.append(image_id)
                continue
            seen_ids.add(image_id)
            image_path = images_dir / f"{image_id}.jpg"
            if not image_path.is_file():
                missing_images.append(str(image_path))
                continue
            labels: list[dict[str, Any]] = []
            for obj in row.get("objects") or []:
                bbox = _to_xywh(obj)
                class_name = obj.get("label")
                if bbox is None or not class_name:
                    continue
                labels.append({"class": str(class_name), "bbox": bbox})
            if not labels:
                continue
            for label in row.get("target_labels") or []:
                target_counts[str(label)] += 1
            meta_row = image_meta.get(image_id, {})
            rel_path = image_path.resolve().relative_to(data_root.resolve()).as_posix()
            image_license = _short_license(meta_row.get("License", ""))
            records.append(
                {
                    "sample_id": f"{DATASET_NAME}:val:{image_id}",
                    "dataset": DATASET_NAME,
                    "task": "detection",
                    "split": "val",
                    "source_group": f"{DATASET_NAME}:image:{image_id}",
                    "path": rel_path,
                    "license": f"CC-BY-4.0 annotations; image: {image_license}",
                    "labels": labels,
                    "meta": {
                        "image_id": image_id,
                        "width": row.get("width"),
                        "height": row.get("height"),
                        "target_labels": row.get("target_labels"),
                        "mirror_shard": row.get("mirror_shard"),
                        "license_url": meta_row.get("License"),
                        "original_landing_url": meta_row.get("OriginalLandingURL"),
                        "author": meta_row.get("Author"),
                    },
                }
            )

    if duplicate_ids:
        raise ValueError(f"Duplicate image ids across matched shards: {duplicate_ids[:5]}")
    if missing_images:
        raise FileNotFoundError(f"{len(missing_images)} images missing, e.g. {missing_images[:3]}")
    if not records:
        raise ValueError("No Open Images records built")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_manifest, records)
    all_classes: Counter[str] = Counter()
    for record in records:
        for label in record["labels"]:
            all_classes[label["class"]] += 1
    return {
        "manifest": str(out_manifest),
        "records": len(records),
        "split": "val",
        "labels_total": sum(all_classes.values()),
        "target_images_by_class": dict(sorted(target_counts.items())),
        "top_classes": dict(all_classes.most_common(12)),
        "distinct_classes": len(all_classes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oi-dir", type=Path, default=DEFAULT_OI_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args(argv)

    manifests_dir = args.oi_dir / "manifests"
    stats = build_open_images_manifest(
        oi_dir=args.oi_dir,
        data_root=args.data_root,
        out_manifest=manifests_dir / "manifest.jsonl",
    )
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
