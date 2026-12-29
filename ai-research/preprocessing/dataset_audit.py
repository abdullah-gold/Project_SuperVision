#!/usr/bin/env python3
"""Audit a dataset manifest for schema, balance, duplicates, and split leakage.

Usage:
    uv run python ai-research/preprocessing/dataset_audit.py \
        --manifest /mnt/supervision-ai/datasets/objects/manifest.jsonl \
        --data-root /mnt/supervision-ai/datasets \
        --hash-files

Exit code 0: no errors (warnings may exist). Exit code 1: errors found.
The report is JSON; use --report to also write it to a file.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.hashing import sha256_file
    from preprocessing.manifest import REQUIRED_FIELDS, VALID_SPLITS, VALID_TASKS, read_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from hashing import sha256_file  # type: ignore[no-redef]
    from manifest import REQUIRED_FIELDS, VALID_SPLITS, VALID_TASKS, read_jsonl  # type: ignore[no-redef]

ISO_TOLERANCE = 1e-6
IMBALANCE_WARN_RATIO = 10.0


def _resolve(path_str: str, base_dir: Path | None) -> Path:
    path = Path(path_str)
    if not path.is_absolute() and base_dir is not None:
        return base_dir / path
    return path


def _validate_bbox(bbox: Any) -> str | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return "bbox must be a list of 4 numbers [x, y, w, h]"
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return "bbox values must be numeric"
    if min(x, y, w, h) < 0:
        return "bbox values must be non-negative"
    if x + w > 1.0 + ISO_TOLERANCE or y + h > 1.0 + ISO_TOLERANCE:
        return "bbox exceeds normalised [0, 1] bounds"
    return None


def audit_records(
    records: list[dict[str, Any]],
    *,
    base_dir: Path | None = None,
    check_files: bool = True,
    compute_hashes: bool = False,
) -> dict[str, Any]:
    """Run all audit checks and return a JSON-serialisable report."""
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    def add_error(code: str, sample_id: str, message: str) -> None:
        errors.append({"code": code, "sample_id": sample_id, "message": message})

    def add_warning(code: str, sample_id: str, message: str) -> None:
        warnings.append({"code": code, "sample_id": sample_id, "message": message})

    split_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    group_splits: dict[str, set[str]] = defaultdict(set)
    seen_ids: set[str] = set()
    hash_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    contents: Counter[str] = Counter()  # per task: detection/ocr/asr/scene

    for index, record in enumerate(records):
        sample_id = str(record.get("sample_id", f"<index:{index}>"))
        contents[str(record.get("task"))] += 1

        for field in REQUIRED_FIELDS:
            value = record.get(field)
            if value is None or (isinstance(value, str) and not value.strip()):
                add_error("missing_field", sample_id, f"missing required field: {field}")

        duplicate_id = sample_id in seen_ids
        if duplicate_id:
            add_error("duplicate_sample_id", sample_id, "sample_id appears more than once")
        seen_ids.add(sample_id)

        task = str(record.get("task"))
        split = str(record.get("split"))
        if task not in VALID_TASKS:
            add_error("invalid_task", sample_id, f"invalid task: {task!r}")
        if split not in VALID_SPLITS:
            add_error("invalid_split", sample_id, f"invalid split: {split!r}")
        else:
            split_counts[split] += 1
        if task in VALID_TASKS:
            task_counts[task] += 1
        if record.get("dataset"):
            dataset_counts[str(record["dataset"])] += 1

        group = record.get("source_group")
        if group is not None and split in VALID_SPLITS:
            group_splits[str(group)].add(split)

        # File existence + hashing
        path_str = record.get("path")
        if path_str:
            resolved = _resolve(str(path_str), base_dir)
            if check_files and not resolved.is_file():
                add_error("missing_file", sample_id, f"file not found: {resolved}")
            elif compute_hashes and resolved.is_file():
                digest = sha256_file(resolved)
            else:
                digest = record.get("sha256")
            if digest:
                hash_map[str(digest)].append((sample_id, split))

        # Task-specific validation
        text = record.get("text")
        if task == "ocr" and (not isinstance(text, str) or not text.strip()):
            add_error("missing_text", sample_id, "OCR record must have non-empty text")
        if task == "asr":
            if not isinstance(text, str) or not text.strip():
                add_error("missing_text", sample_id, "ASR record must have non-empty text")
            duration = record.get("duration_s")
            if duration is not None:
                try:
                    if float(duration) <= 0:
                        add_error("invalid_duration", sample_id, "duration_s must be > 0")
                except (TypeError, ValueError):
                    add_error("invalid_duration", sample_id, "duration_s must be numeric")
        if task == "detection":
            labels = record.get("labels")
            if not isinstance(labels, list) or not labels:
                add_error("missing_labels", sample_id, "detection record must have labels")
            else:
                for label in labels:
                    if not isinstance(label, dict):
                        add_error("invalid_label", sample_id, "label must be an object")
                        continue
                    class_name = label.get("class")
                    if not isinstance(class_name, str) or not class_name.strip():
                        add_error("invalid_label", sample_id, "label class must be non-empty")
                        continue
                    if split in VALID_SPLITS:
                        class_counts[str(class_name)][split] += 1
                    bbox_error = _validate_bbox(label.get("bbox"))
                    if bbox_error:
                        add_error("invalid_bbox", sample_id, f"{class_name}: {bbox_error}")

    # Split leakage checks
    for digest, occurrences in hash_map.items():
        splits = {split for _, split in occurrences}
        ids = ", ".join(sample_id for sample_id, _ in occurrences)
        if len(splits) > 1:
            add_error(
                "cross_split_exact_duplicate",
                occurrences[0][0],
                f"identical content (sha256 {digest[:12]}...) in splits {sorted(splits)}: {ids}",
            )
        elif len(occurrences) > 1:
            add_warning(
                "within_split_exact_duplicate",
                occurrences[0][0],
                f"identical content (sha256 {digest[:12]}...) repeated in split "
                f"{next(iter(splits))}: {ids}",
            )

    for group, splits in group_splits.items():
        if len(splits) > 1:
            add_error(
                "group_split_leakage",
                group,
                f"source_group {group!r} appears in multiple splits: {sorted(splits)}",
            )

    # Class balance
    imbalance_ratio: float | None = None
    train_present = {cls: counts["train"] for cls, counts in class_counts.items() if counts["train"] > 0}
    if train_present:
        imbalance_ratio = max(train_present.values()) / min(train_present.values())
        if imbalance_ratio > IMBALANCE_WARN_RATIO:
            add_warning(
                "class_imbalance",
                "-",
                f"train class imbalance ratio {imbalance_ratio:.1f}:1 exceeds "
                f"{IMBALANCE_WARN_RATIO:.0f}:1",
            )
    has_train_split = split_counts.get("train", 0) > 0
    for cls, counts in sorted(class_counts.items()):
        total = sum(counts.values())
        if total > 0 and has_train_split and counts["train"] == 0:
            add_warning(
                "class_missing_from_train",
                "-",
                f"class {cls!r} has no train examples (val={counts['val']}, test={counts['test']})",
            )

    return {
        "summary": {
            "total_records": len(records),
            "records_by_split": dict(split_counts),
            "records_by_task": dict(task_counts),
            "records_by_dataset": dict(dataset_counts),
            "detection_train_imbalance_ratio": imbalance_ratio,
            "error_count": len(errors),
            "warning_count": len(warnings),
        },
        "class_counts": {cls: dict(counts) for cls, counts in sorted(class_counts.items())},
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Base directory for relative sample paths")
    parser.add_argument("--no-file-check", action="store_true",
                        help="Skip checking that sample files exist")
    parser.add_argument("--hash-files", action="store_true",
                        help="Compute SHA-256 of sample files for duplicate/leak checks")
    parser.add_argument("--report", type=Path, default=None,
                        help="Write the JSON report to this path")
    args = parser.parse_args(argv)

    try:
        records = read_jsonl(args.manifest)
    except Exception as exc:  # noqa: BLE001 - CLI should report any read error
        print(f"ERROR reading manifest: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    report = audit_records(
        records,
        base_dir=args.data_root,
        check_files=not args.no_file_check,
        compute_hashes=args.hash_files,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
