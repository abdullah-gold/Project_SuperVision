#!/usr/bin/env python3
"""Build a Super Vision AI ASR manifest from a FLEURS language split.

Expected layout:
    <fleurs-dir>/raw/test.tsv
    <fleurs-dir>/raw/test/*.wav          (extracted from test.tar.gz)

FLEURS TSV has no header row; columns are:
    0 id, 1 filename, 2 raw_transcription, 3 transcription,
    4 transcription_tokenized, 5 num_samples, 6 gender

The standardised ``transcription`` column is used and NFC-normalised.
The manifest is evaluation-only (split=test).

Usage:
    uv run python ai-research/preprocessing/build_fleurs_manifest.py
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.hashing import sha256_file
    from preprocessing.manifest import write_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from hashing import sha256_file  # type: ignore[no-redef]
    from manifest import write_jsonl  # type: ignore[no-redef]

DATASET_NAME = "fleurs_bn"
DEFAULT_FLEURS_DIR = Path("/mnt/supervision-ai/datasets/speech/fleurs_bn")
DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
EXPECTED_SAMPLE_RATE = 16000


def build_fleurs_manifest(
    *,
    fleurs_dir: Path,
    data_root: Path,
    out_manifest: Path,
    split: str = "test",
    language: str = "bn_in",
    dataset_name: str = DATASET_NAME,
    compute_sha256: bool = True,
) -> dict:
    tsv_path = fleurs_dir / "raw" / f"{split}.tsv"
    audio_dir = fleurs_dir / "raw" / split
    if not tsv_path.is_file():
        raise FileNotFoundError(f"FLEURS TSV not found: {tsv_path}")
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"FLEURS audio directory not found: {audio_dir}")

    records: list[dict] = []
    missing: list[str] = []
    bad_wav: list[str] = []
    durations: list[float] = []

    for line_no, line in enumerate(
        tsv_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 7:
            raise ValueError(f"{tsv_path}:{line_no}: expected >=7 TSV columns, got {len(fields)}")
        sample_id, filename, _raw_text, text, _tokenized, num_samples_str, gender = fields[:7]
        wav_path = audio_dir / filename
        if not wav_path.is_file():
            missing.append(str(wav_path))
            continue
        info = sf.info(str(wav_path))
        channels = info.channels
        sample_rate = info.samplerate
        frames = info.frames
        duration_s = frames / sample_rate if sample_rate else 0.0
        if channels != 1 or sample_rate != EXPECTED_SAMPLE_RATE or frames <= 0:
            bad_wav.append(
                f"{filename}: channels={channels} subtype={info.subtype} "
                f"rate={sample_rate} frames={frames}"
            )
            continue
        durations.append(duration_s)
        try:
            declared_samples = int(num_samples_str)
        except ValueError:
            declared_samples = None
        rel_path = wav_path.resolve().relative_to(data_root.resolve()).as_posix()
        record = {
            "sample_id": f"{dataset_name}:{language}:{split}:{Path(filename).stem}",
            "dataset": dataset_name,
            "task": "asr",
            "split": split,
            "source_group": f"{dataset_name}:{language}:{split}:{Path(filename).stem}",
            "path": rel_path,
            "license": "CC-BY-4.0",
            "text": unicodedata.normalize("NFC", text.strip()),
            "duration_s": round(duration_s, 4),
            "meta": {
                "fleurs_id": sample_id,
                "filename": filename,
                "language": language,
                "gender": gender,
                "sample_rate": sample_rate,
                "channels": channels,
                "subtype": info.subtype,
                "num_frames": frames,
                "declared_num_samples": declared_samples,
                "num_samples_matches_duration": (
                    declared_samples == frames if declared_samples is not None else None
                ),
            },
        }
        if compute_sha256:
            record["sha256"] = sha256_file(wav_path)
        records.append(record)

    if missing:
        raise FileNotFoundError(f"{len(missing)} FLEURS audio files missing, e.g. {missing[:3]}")
    if bad_wav:
        raise ValueError(f"{len(bad_wav)} WAV files unexpected format, e.g. {bad_wav[:3]}")
    if not records:
        raise ValueError("No FLEURS records built")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_manifest, records)
    durations.sort()
    stats = {
        "manifest": str(out_manifest),
        "records": len(records),
        "split": split,
        "language": language,
        "total_duration_s": round(sum(durations), 2),
        "total_duration_h": round(sum(durations) / 3600, 3),
        "min_duration_s": round(durations[0], 3),
        "median_duration_s": round(durations[len(durations) // 2], 3),
        "max_duration_s": round(durations[-1], 3),
        "declared_sample_mismatches": sum(
            1
            for r in records
            if r["meta"]["num_samples_matches_duration"] is False
        ),
        "genders": {
            g: sum(1 for r in records if r["meta"]["gender"] == g)
            for g in sorted({r["meta"]["gender"] for r in records})
        },
    }
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleurs-dir", type=Path, default=DEFAULT_FLEURS_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", default="test")
    parser.add_argument("--language", default="bn_in")
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    args = parser.parse_args(argv)

    stats = build_fleurs_manifest(
        fleurs_dir=args.fleurs_dir,
        data_root=args.data_root,
        out_manifest=args.fleurs_dir / "manifests" / "manifest.jsonl",
        split=args.split,
        language=args.language,
        dataset_name=args.dataset_name,
    )
    manifests_dir = args.fleurs_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
