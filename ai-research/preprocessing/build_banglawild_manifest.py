#!/usr/bin/env python3
"""Build a Super Vision AI OCR manifest from the BanglaWild benchmark.

Expected layout:
    <banglawild-dir>/raw/BanglaWild_master.csv
    <banglawild-dir>/raw/images/*.jpg

BanglaWild is a 2,535-image in-the-wild Bengali scene-text benchmark released under
CC-BY-NC-4.0 (non-commercial). It is used as an evaluation-only test split. All
records get split=test; no training may use this data.

Usage:
    uv run python ai-research/preprocessing/build_banglawild_manifest.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.hashing import sha256_file
    from preprocessing.manifest import write_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from hashing import sha256_file  # type: ignore[no-redef]
    from manifest import write_jsonl  # type: ignore[no-redef]

DATASET_NAME = "banglawild"
DEFAULT_DIR = Path("/mnt/supervision-ai/datasets/bengali_ocr/banglawild")
DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
LICENSE = "CC-BY-NC-4.0 (non-commercial evaluation only)"


def build_banglawild_manifest(
    *,
    banglawild_dir: Path,
    data_root: Path,
    out_manifest: Path,
    compute_sha256: bool = True,
) -> dict:
    raw_dir = banglawild_dir / "raw"
    csv_path = raw_dir / "BanglaWild_master.csv"
    images_dir = raw_dir / "images"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Master CSV not found: {csv_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("BanglaWild_master.csv is empty")

    records: list[dict] = []
    missing: list[str] = []
    bad_images: list[str] = []
    duplicate_filenames: list[str] = []
    extension_fallbacks: list[str] = []
    seen_files: set[str] = set()

    for row in rows:
        serial_raw = (row.get("Serial") or "").strip()
        file_name = (row.get("file_name") or "").strip()
        ground_truth = (row.get("ground_truth") or "").strip()
        if not file_name or not ground_truth:
            raise ValueError(f"Row with Serial={serial_raw!r} missing file_name or ground_truth")
        if file_name in seen_files:
            duplicate_filenames.append(file_name)
            continue
        seen_files.add(file_name)
        image_path = images_dir / file_name
        if not image_path.is_file():
            # Upstream release quirk: 175 CSV rows declare .jpg but the archive
            # contains .png files with the same stem. Keep raw files untouched.
            fallback = None
            for ext in (".png", ".jpeg", ".jpg"):
                candidate = images_dir / (Path(file_name).stem + ext)
                if candidate.is_file():
                    fallback = candidate
                    break
            if fallback is None:
                missing.append(str(image_path))
                continue
            extension_fallbacks.append(f"{file_name} -> {fallback.name}")
            image_path = fallback
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                fmt = image.format
        except Exception as exc:  # noqa: BLE001 - report unreadable images clearly
            bad_images.append(f"{file_name}: {type(exc).__name__}: {exc}")
            continue

        # The upstream CSV Serial column resets across collection batches and is
        # empty for 175 rows, so the unique file stem is used as the stable ID.
        stem = Path(file_name).stem
        rel_path = image_path.resolve().relative_to(data_root.resolve()).as_posix()
        record = {
            "sample_id": f"{DATASET_NAME}:{stem}",
            "dataset": DATASET_NAME,
            "task": "ocr",
            "split": "test",
            "source_group": f"{DATASET_NAME}:image:{stem}",
            "path": rel_path,
            "license": LICENSE,
            "text": unicodedata.normalize("NFC", ground_truth),
            "meta": {
                "serial": serial_raw,
                "file_name": file_name,
                "actual_file_name": image_path.name,
                "width": width,
                "height": height,
                "image_format": fmt,
                "context": row.get("Context"),
                "content": row.get("Content"),
                "curved_text": row.get("Curved Text"),
                "occlusion": row.get("Occlusion"),
                "font_style": row.get("Font Style"),
                "background_complexity": row.get("Background Complexity"),
                "raw_ground_truth": ground_truth,
            },
        }
        if compute_sha256:
            record["sha256"] = sha256_file(image_path)
        records.append(record)

    if duplicate_filenames:
        raise ValueError(f"Duplicate file_name rows in CSV: {duplicate_filenames[:5]}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
    if bad_images:
        raise ValueError(f"{len(bad_images)} unreadable images, e.g. {bad_images[:3]}")
    if not records:
        raise ValueError("No BanglaWild records built")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_manifest, records)
    return {
        "manifest": str(out_manifest),
        "records": len(records),
        "split": "test",
        "license": LICENSE,
        "nfc_changed": sum(
            1 for r in records if r["meta"]["raw_ground_truth"] != r["text"]
        ),
        "extension_mismatches_resolved": len(extension_fallbacks),
        "extension_fallback_examples": extension_fallbacks[:3],
        "contexts": dict(Counter(r["meta"]["context"] for r in records)),
        "font_styles": dict(Counter(r["meta"]["font_style"] for r in records)),
        "occlusion": dict(Counter(r["meta"]["occlusion"] for r in records)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banglawild-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args(argv)

    manifests_dir = args.banglawild_dir / "manifests"
    stats = build_banglawild_manifest(
        banglawild_dir=args.banglawild_dir,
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
