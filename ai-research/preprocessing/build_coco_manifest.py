#!/usr/bin/env python3
"""Build a Super Vision AI detection manifest from COCO val2017 annotations.

Expected layout (after extraction):
    <coco-dir>/raw/val2017/*.jpg
    <coco-dir>/raw/annotations/instances_val2017.json

Manifest paths are written relative to ``--data-root`` (default /mnt/supervision-ai/datasets).
Images without any annotated object are skipped for detection evaluation because the
current manifest schema requires non-empty labels; the count is reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.manifest import write_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from manifest import write_jsonl  # type: ignore[no-redef]


def build_coco_manifest(
    *,
    coco_dir: Path,
    data_root: Path,
    out_manifest: Path,
    annotations_file: Path | None = None,
    images_dir: Path | None = None,
    split: str = "val",
) -> dict:
    raw_dir = coco_dir / "raw"
    ann_path = annotations_file or (raw_dir / "annotations" / "instances_val2017.json")
    img_dir = images_dir or (raw_dir / "val2017")
    if not ann_path.is_file():
        raise FileNotFoundError(f"COCO annotations not found: {ann_path}")
    if not img_dir.is_dir():
        raise FileNotFoundError(f"COCO images directory not found: {img_dir}")

    with ann_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    categories = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}
    images = {img["id"]: img for img in coco.get("images", [])}
    labels_by_image: dict[int, list[dict]] = {image_id: [] for image_id in images}

    for ann in coco.get("annotations", []):
        image_id = ann.get("image_id")
        if image_id not in images or ann.get("iscrowd"):
            continue
        image = images[image_id]
        width = float(image.get("width") or 0)
        height = float(image.get("height") or 0)
        bbox = ann.get("bbox")
        if width <= 0 or height <= 0 or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x, y, w, h = (float(v) for v in bbox)
        x = round(max(0.0, min(1.0, x / width)), 6)
        y = round(max(0.0, min(1.0, y / height)), 6)
        # Clamp after rounding so x + w and y + h never exceed 1.0 (even by float epsilon).
        w = round(max(0.0, min(1.0 - x, w / width)), 6)
        h = round(max(0.0, min(1.0 - y, h / height)), 6)
        if w <= 0 or h <= 0:
            continue
        class_name = categories.get(ann.get("category_id"))
        if not class_name:
            continue
        labels_by_image[image_id].append(
            {"class": class_name, "bbox": [x, y, w, h]}
        )

    records: list[dict] = []
    skipped_no_label = 0
    missing_files: list[str] = []
    for image_id in sorted(images):
        image = images[image_id]
        labels = labels_by_image.get(image_id, [])
        if not labels:
            skipped_no_label += 1
            continue
        file_name = image["file_name"]
        image_path = img_dir / file_name
        if not image_path.is_file():
            missing_files.append(str(image_path))
            continue
        rel_path = image_path.resolve().relative_to(data_root.resolve()).as_posix()
        records.append(
            {
                "sample_id": f"coco_2017:{split}:{image_id}",
                "dataset": "coco_2017",
                "task": "detection",
                "split": "val",
                "source_group": f"coco_2017:image:{image_id}",
                "path": rel_path,
                "license": "CC-BY-4.0 (annotations; per-image licenses vary)",
                "labels": labels,
                "meta": {
                    "image_id": image_id,
                    "width": image.get("width"),
                    "height": image.get("height"),
                },
            }
        )

    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} COCO images missing, e.g. {missing_files[:3]}"
        )

    write_jsonl(out_manifest, records)
    return {
        "manifest": str(out_manifest),
        "records": len(records),
        "skipped_images_without_labels": skipped_no_label,
        "annotations": sum(len(r["labels"]) for r in records),
        "categories": len(categories),
        "missing_files": len(missing_files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-dir", type=Path,
                        default=Path("/mnt/supervision-ai/datasets/objects/coco_2017"))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/supervision-ai/datasets"))
    args = parser.parse_args(argv)

    coco_dir = args.coco_dir
    out_manifest = coco_dir / "manifests" / "manifest.jsonl"
    stats = build_coco_manifest(coco_dir=coco_dir, data_root=args.data_root,
                                out_manifest=out_manifest)
    coco_dir.joinpath("manifests").mkdir(parents=True, exist_ok=True)
    (coco_dir / "manifests" / "build_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
