#!/usr/bin/env python3
"""Extract COCO val2017 JPEG images from the Hugging Face parquet mirror.

The official COCO download server was too slow from this network, so images were
downloaded from the public mirror `detection-datasets/coco` (same val2017 images).
Canonical annotations are kept separately from the original COCO JSON
(`instances_val2017.json`).

Parquet schema (one row per annotated image):
    image_id: int64
    image: struct<bytes: binary, path: string>
    width, height: int64
    objects: struct<bbox_id, category, bbox, area>

This script writes `<coco-dir>/raw/val2017/<official file_name>.jpg` using the
file names from the official COCO annotation JSON, and verifies dimensions.

Requires pyarrow (one-off):
    uv run --with pyarrow python ai-research/preprocessing/extract_coco_from_parquet.py
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

from PIL import Image

DATASET_NAME = "coco_2017"


def extract_coco_images(
    *,
    parquet_dir: Path,
    annotations_path: Path,
    out_images_dir: Path,
) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - dependency guidance
        raise SystemExit(
            "pyarrow is required for this one-off extraction: "
            "uv run --with pyarrow python ai-research/preprocessing/extract_coco_from_parquet.py"
        ) from exc

    with annotations_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)
    official_images = {int(img["id"]): img for img in coco.get("images", [])}
    parquet_files = sorted(parquet_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {parquet_dir}")

    out_images_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[int, str] = {}
    size_mismatches: list[str] = []
    duplicate_ids: list[int] = []
    unknown_ids: list[int] = []

    for parquet_path in parquet_files:
        table = pq.read_table(parquet_path, columns=["image_id", "image", "width", "height"])
        for row in table.to_pylist():
            image_id = int(row["image_id"])
            if image_id in extracted:
                duplicate_ids.append(image_id)
                continue
            official = official_images.get(image_id)
            if official is None:
                unknown_ids.append(image_id)
                continue
            data = row["image"]["bytes"] if row["image"] else None
            if not data:
                raise ValueError(f"Empty image bytes for image_id={image_id}")
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                fmt = image.format
            if fmt != "JPEG":
                raise ValueError(f"Unexpected format {fmt} for image_id={image_id}")
            if (width, height) != (official["width"], official["height"]):
                size_mismatches.append(
                    f"{image_id}: parquet {(width, height)} vs official "
                    f"{(official['width'], official['height'])}"
                )
            file_name = official["file_name"]
            target = out_images_dir / file_name
            target.write_bytes(data)
            extracted[image_id] = file_name

    expected_ids = set(official_images)
    missing_ids = sorted(expected_ids - set(extracted))
    # Images without any annotations are expected to be absent from the mirror;
    # verify that every missing image is indeed an unannotated image.
    annotated_ids = {int(a["image_id"]) for a in coco.get("annotations", [])}
    missing_without_annotations = sorted(set(missing_ids) & annotated_ids)

    if duplicate_ids:
        raise ValueError(f"Duplicate image ids in parquet: {duplicate_ids[:5]}")
    if unknown_ids:
        raise ValueError(f"Parquet image ids not in official JSON: {unknown_ids[:5]}")
    if size_mismatches:
        raise ValueError(f"Image size mismatches: {size_mismatches[:3]}")
    if missing_without_annotations:
        raise FileNotFoundError(
            f"{len(missing_without_annotations)} annotated images missing from parquet, "
            f"e.g. {missing_without_annotations[:5]}"
        )

    image_files = sorted(out_images_dir.glob("*.jpg"))
    return {
        "parquet_files": len(parquet_files),
        "official_images": len(official_images),
        "annotated_images": len(annotated_ids),
        "extracted_images": len(extracted),
        "unannotated_images_not_in_mirror": len(missing_ids),
        "extracted_bytes": sum(p.stat().st_size for p in image_files),
        "output_images_dir": str(out_images_dir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path("/mnt/supervision-ai/datasets/objects/coco_2017/raw/hf_parquet"),
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "/mnt/supervision-ai/datasets/objects/coco_2017/raw/annotations/instances_val2017.json"
        ),
    )
    parser.add_argument(
        "--out-images-dir",
        type=Path,
        default=Path("/mnt/supervision-ai/datasets/objects/coco_2017/raw/val2017"),
    )
    args = parser.parse_args(argv)
    stats = extract_coco_images(
        parquet_dir=args.parquet_dir,
        annotations_path=args.annotations,
        out_images_dir=args.out_images_dir,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
