"""Dataset manifest helpers and leakage-safe split assignment.

Every dataset sample is represented by one JSON object (JSONL). Required fields:

    sample_id     unique identifier within the manifest
    dataset       source dataset name (e.g. open_images_v7)
    task          one of: detection, ocr, asr, scene
    split         one of: train, val, test
    source_group  grouping key that must never cross splits
                  (e.g. speaker_id, document_id, video_id, writer_id)
    path          path to the sample file (relative to the data root or absolute)
    license       short license identifier (e.g. CC-BY-4.0)

Task-specific fields:
    detection:  labels = [{"class": "Door", "bbox": [x, y, w, h]}, ...]
                bbox values are normalised to [0, 1] in xywh format.
    ocr:        text = ground-truth transcription
    asr:        text = ground-truth transcription, duration_s = seconds
    scene:      optional labels / description
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REQUIRED_FIELDS: tuple[str, ...] = (
    "sample_id",
    "dataset",
    "task",
    "split",
    "source_group",
    "path",
    "license",
)
VALID_TASKS: frozenset[str] = frozenset({"detection", "ocr", "asr", "scene"})
VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})


class ManifestError(ValueError):
    """Raised when a manifest record does not satisfy the schema."""


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL manifest file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ManifestError(f"{path}:{line_no}: record must be a JSON object")
            records.append(item)
    return records


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> None:
    """Write records as JSONL (UTF-8, one object per line)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def validate_record(record: Mapping[str, Any]) -> list[str]:
    """Return a list of schema problems for one record (empty list means valid)."""
    problems: list[str] = []
    for field in REQUIRED_FIELDS:
        value = record.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(f"missing required field: {field}")
    if record.get("task") not in VALID_TASKS:
        problems.append(f"invalid task: {record.get('task')!r}")
    if record.get("split") not in VALID_SPLITS:
        problems.append(f"invalid split: {record.get('split')!r}")
    return problems


def validate_manifest(records: Iterable[Mapping[str, Any]]) -> None:
    """Validate all records and unique sample IDs, raising ManifestError on failure."""
    seen: set[str] = set()
    for index, record in enumerate(records):
        problems = validate_record(record)
        if problems:
            raise ManifestError(f"record {index}: " + "; ".join(problems))
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            raise ManifestError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)


def assign_group_splits(
    records: Iterable[Mapping[str, Any]],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> list[dict[str, Any]]:
    """Assign deterministic train/val/test splits grouped by ``source_group``.

    All records sharing a ``source_group`` (same speaker, document, video, writer, ...)
    always receive the same split, which prevents leakage. Assignment uses a hash of
    ``seed`` and ``source_group`` so results are stable when records are added/removed.
    Returns new dictionaries; input records are not mutated.
    """
    train_ratio, val_ratio, test_ratio = ratios
    total = train_ratio + val_ratio + test_ratio
    if any(r < 0 for r in ratios) or abs(total - 1.0) > 1e-6:
        raise ValueError("ratios must be non-negative and sum to 1.0")

    train_cut = train_ratio
    val_cut = train_ratio + val_ratio

    result: list[dict[str, Any]] = []
    for record in records:
        if "source_group" not in record or not str(record["source_group"]).strip():
            raise ManifestError("source_group is required for grouped splitting")
        group = str(record["source_group"])
        digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        score = int.from_bytes(digest[:8], "big") / 2**64
        if score < train_cut:
            split = "train"
        elif score < val_cut:
            split = "val"
        else:
            split = "test"
        updated = dict(record)
        updated["split"] = split
        result.append(updated)
    return result
