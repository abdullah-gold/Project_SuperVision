#!/usr/bin/env python3
"""Fetch Open Images validation images for selected obstacle classes via an HF mirror.

Open Images official image URLs (Flickr) returned HTTP 403/429 from this network, so
images are pulled from the public Hugging Face mirror `vikhyatk/openimages-bbox`
(val split, 24 parquet shards, ~11.6 GB streamed and discarded). Only rows containing
one of the target classes are kept.

Outputs:
    <out_dir>/raw/images/<image_id>.jpg       matched JPEG images (from parquet bytes)
    <out_dir>/raw/matched/<shard>.jsonl       raw matched rows (one JSON per image)
    <out_dir>/raw/download_manifest.json      provenance of shards processed

Requires pyarrow (one-off):
    uv run --with pyarrow python ai-research/preprocessing/fetch_open_images_subset.py
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

MIRROR_DATASET = "vikhyatk/openimages-bbox"
DATASETS_SERVER_PARQUET = (
    "https://datasets-server.huggingface.co/parquet?dataset=" + MIRROR_DATASET
)
DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/datasets/obstacles/open_images_v7")
DEFAULT_TARGETS = ("Door", "Stairs", "Ladder", "Door handle")


def _fetch_json(url: str, timeout: float = 60) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "SuperVisionAI/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _download(url: str, dest: Path, *, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "SuperVisionAI/0.1"}
            )
            with urllib.request.urlopen(request, timeout=180) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            tmp.replace(dest)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def _process_shard(
    shard_path: Path,
    *,
    shard_name: str,
    images_dir: Path,
    matched_dir: Path,
    targets: set[str],
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    table = pq.read_table(shard_path)
    rows = table.to_pylist()
    matched = 0
    target_counts: dict[str, int] = {}
    output_lines: list[dict[str, Any]] = []

    for row in rows:
        objects = row.get("objects") or []
        labels = {obj["label"] for obj in objects}
        hit = sorted(labels & targets)
        if not hit:
            continue
        image = row.get("image") or {}
        data = image.get("bytes")
        path_name = image.get("path") or ""
        if not data or not path_name:
            continue
        image_id = Path(path_name).stem
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            fmt = img.format
        if fmt != "JPEG":
            raise ValueError(f"Unexpected image format {fmt} for {image_id}")
        image_path = images_dir / f"{image_id}.jpg"
        if not image_path.exists():
            image_path.write_bytes(data)
        matched += 1
        for label in hit:
            target_counts[label] = target_counts.get(label, 0) + 1
        output_lines.append(
            {
                "image_id": image_id,
                "file_name": f"{image_id}.jpg",
                "width": width,
                "height": height,
                "target_labels": hit,
                "objects": objects,
                "mirror_shard": shard_name,
            }
        )

    matched_dir.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = matched_dir / f"{shard_name}.jsonl.part"
    with tmp_jsonl.open("w", encoding="utf-8") as handle:
        for item in output_lines:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(matched_dir / f"{shard_name}.jsonl")
    return {
        "shard": shard_name,
        "rows": len(rows),
        "matched_images": matched,
        "target_counts": target_counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("/mnt/supervision-ai/tmp/oi_shards"),
        help="Scratch dir for parquet shards (use the NVMe disk, not the small /tmp tmpfs)",
    )
    parser.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--existing",
        type=Path,
        default=None,
        help="Optional directory with already-downloaded <index:04d>.parquet shards",
    )
    args = parser.parse_args(argv)

    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "pyarrow required: uv run --with pyarrow python "
            "ai-research/preprocessing/fetch_open_images_subset.py"
        ) from exc

    targets = set(args.targets)
    raw_dir = args.out_dir / "raw"
    images_dir = raw_dir / "images"
    matched_dir = raw_dir / "matched"
    images_dir.mkdir(parents=True, exist_ok=True)
    matched_dir.mkdir(parents=True, exist_ok=True)

    listing = _fetch_json(DATASETS_SERVER_PARQUET)
    files = [f for f in listing.get("parquet_files", []) if f.get("split") == "validation"]
    files.sort(key=lambda f: f["filename"])
    if not files:
        raise SystemExit("No validation parquet files returned by datasets-server")

    pending: list[tuple[int, dict[str, Any]]] = []
    for index, item in enumerate(files):
        shard_name = f"{index:04d}"
        if (matched_dir / f"{shard_name}.jsonl").is_file():
            continue
        pending.append((index, item))
    print(f"Validation shards: {len(files)}; pending: {len(pending)}", flush=True)

    def download_one(index: int, item: dict[str, Any]) -> tuple[int, Path, dict[str, Any]]:
        dest = args.temp_dir / f"{index:04d}.parquet"
        if dest.is_file() and dest.stat().st_size == item["size"]:
            return index, dest, item
        if args.existing is not None:
            existing = args.existing / f"{index:04d}.parquet"
            if existing.is_file() and existing.stat().st_size == item["size"]:
                return index, existing, item
        _download(item["url"], dest)
        return index, dest, item

    stats_by_shard: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    total_matched = 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, i, item) for i, item in pending]
        for future in as_completed(futures):
            try:
                index, shard_path, item = future.result()
                shard_name = f"{index:04d}"
                stats = _process_shard(
                    shard_path,
                    shard_name=shard_name,
                    images_dir=images_dir,
                    matched_dir=matched_dir,
                    targets=targets,
                )
            except Exception as exc:  # noqa: BLE001 - keep other shards/progress
                failures.append({"error": f"{type(exc).__name__}: {exc}"})
                print(f"FAILED shard task: {type(exc).__name__}: {exc}", flush=True)
                continue
            stats_by_shard[shard_name] = stats
            total_matched += stats["matched_images"]
            if args.existing is None or shard_path.parent != args.existing:
                shard_path.unlink(missing_ok=True)
            print(
                f"[{index + 1}/{len(files)}] {shard_name}: rows={stats['rows']} "
                f"matched={stats['matched_images']} targets={stats['target_counts']} "
                f"elapsed={time.time() - start:.0f}s",
                flush=True,
            )

    # Summarise every matched shard on disk so provenance is complete even when the
    # download runs in multiple resumed sessions.
    shards_on_disk: dict[str, dict[str, Any]] = {}
    for matched_path in sorted(matched_dir.glob("*.jsonl")):
        matched_count = 0
        target_counts: dict[str, int] = {}
        with matched_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                matched_count += 1
                for label in row.get("target_labels") or []:
                    target_counts[label] = target_counts.get(label, 0) + 1
        shards_on_disk[matched_path.stem] = {
            "matched_images": matched_count,
            "target_counts": dict(sorted(target_counts.items())),
        }
    total_on_disk = sum(item["matched_images"] for item in shards_on_disk.values())

    provenance_path = raw_dir / "download_manifest.json"
    provenance = {
        "mirror_dataset": MIRROR_DATASET,
        "mirror_note": (
            "Images streamed from Hugging Face mirror vikhyatk/openimages-bbox "
            "(Open Images validation bbox annotations). Official Flickr URLs were "
            "unreachable (HTTP 403/429) from this network on 2026-12-29."
        ),
        "annotation_source": (
            "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv "
            "and 2018_04/validation/validation-images-with-rotation.csv (kept in raw/)"
        ),
        "targets": sorted(targets),
        "shards_total": len(files),
        "shards_processed": len(shards_on_disk),
        "shards_processed_this_run": len(stats_by_shard),
        "matched_images_total": total_on_disk,
        "matched_images_this_run": total_matched,
        "shards": shards_on_disk,
    }
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Done. matched this run={total_matched}, total matched on disk={total_on_disk}, "
        f"shards processed={len(shards_on_disk)}/{len(files)}, failures={len(failures)}, "
        f"elapsed={time.time() - start:.0f}s",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
