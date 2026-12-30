#!/usr/bin/env python3
"""Extract the tiny real-English LibriSpeech dummy set to 16 kHz WAV + ASR manifest.

Source: ``hf-internal-testing/librispeech_asr_dummy`` (clean/validation, 73 utterances,
9.2 MB parquet). Audio is a subset of LibriSpeech dev-clean (LibriSpeech is CC-BY-4.0;
the dummy dataset card has no explicit license field, so treat it as a research smoke
test only, not a benchmark). Only ~9 MB is downloaded; no large dataset is fetched.

Requires pyarrow (run ephemeral):
    uv run --with pyarrow python ai-research/preprocessing/extract_librispeech_dummy.py

Output (under data root):
    speech/librispeech_dummy/raw/validation.parquet
    speech/librispeech_dummy/audio/<id>.wav      (16 kHz mono 16-bit PCM)
    speech/librispeech_dummy/manifests/manifest.jsonl
    speech/librispeech_dummy/README.md
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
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

DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
PARQUET_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/"
    "resolve/main/clean/validation-00000-of-00001.parquet"
)
DATASET_NAME = "librispeech_dummy"
TARGET_SR = 16000


def _download(url: str, dest: Path) -> None:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1 << 16):
                handle.write(chunk)


def extract(*, data_root: Path, parquet_path: Path | None = None) -> dict[str, Any]:
    import pyarrow.parquet as pq

    dataset_dir = data_root / "speech" / DATASET_NAME
    raw_dir = dataset_dir / "raw"
    audio_dir = dataset_dir / "audio"
    manifest_dir = dataset_dir / "manifests"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    parquet = parquet_path or (raw_dir / "validation.parquet")
    if parquet_path is None:
        _download(PARQUET_URL, parquet)
    table = pq.read_table(parquet)
    rows = table.to_pylist()
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        audio_obj = row["audio"]
        audio_bytes = audio_obj["bytes"] if isinstance(audio_obj, dict) else audio_obj
        if not audio_bytes:
            continue
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0]
        if int(sr) != TARGET_SR:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(int(sr), TARGET_SR)
            mono = resample_poly(mono, TARGET_SR // g, int(sr) // g).astype(np.float32)
        libri_id = str(row.get("id") or f"utt-{idx:03d}")
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in libri_id)
        wav_path = audio_dir / f"{safe_id}.wav"
        sf.write(str(wav_path), np.asarray(mono, dtype=np.float32), TARGET_SR, subtype="PCM_16")
        text = unicodedata.normalize("NFC", str(row.get("text", "")).strip())
        duration = round(len(mono) / float(TARGET_SR), 3)
        records.append(
            {
                "dataset": DATASET_NAME,
                "sample_id": f"{DATASET_NAME}:validation:{safe_id}",
                "task": "asr",
                "split": "test",
                "source_group": f"{DATASET_NAME}:speaker:{row.get('speaker_id')}",
                "path": wav_path.relative_to(data_root).as_posix(),
                "text": text,
                "duration_s": duration,
                "sha256": sha256_file(wav_path),
                "language": "en",
                "license": "LibriSpeech-derived dummy validation split (research smoke only)",
                "meta": {
                    "source_split": "clean/validation",
                    "original_id": libri_id,
                    "speaker_id": row.get("speaker_id"),
                    "chapter_id": row.get("chapter_id"),
                    "sample_rate": TARGET_SR,
                    "channels": 1,
                    "subtype": "PCM_16",
                    "real_speech": True,
                    "smoke_test_only": True,
                },
            }
        )
    records.sort(key=lambda r: str(r["sample_id"]))
    manifest_path = manifest_dir / "manifest.jsonl"
    write_jsonl(manifest_path, records)
    total_s = round(sum(float(r["duration_s"]) for r in records), 2)
    speakers = sorted({str(r["meta"]["speaker_id"]) for r in records})
    (dataset_dir / "README.md").write_text(
        "# librispeech_dummy (real English smoke test)\n\n"
        f"- Source: `hf-internal-testing/librispeech_asr_dummy` clean/validation parquet\n"
        f"- Utterances: {len(records)} (mapped to split=test), {total_s} s, "
        f"{len(speakers)} speakers\n"
        "- LibriSpeech is CC-BY-4.0; the dummy dataset card has no explicit license field,\n"
        "  so this set is used as a tiny real-English sanity check only (not a benchmark).\n"
        "- Parquet SHA-256: " + sha256_file(parquet) + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": DATASET_NAME,
        "manifest": str(manifest_path),
        "num_utterances": len(records),
        "total_duration_s": total_s,
        "speakers": speakers,
        "parquet_sha256": sha256_file(parquet),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--parquet", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = extract(data_root=args.data_root, parquet_path=args.parquet)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
