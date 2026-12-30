#!/usr/bin/env python3
"""Phase 5 ASR evaluation: local engines on Bengali / English / mixed speech.

Datasets (all evaluation-only; never trained on):
  - fleurs_bn               920 real read-speech Bengali utterances (3.43 h, CC-BY-4.0)
  - fleurs_en               647 real read-speech English utterances (1.77 h, CC-BY-4.0)
  - librispeech_dummy       73 real English utterances (LibriSpeech dummy, smoke only)
  - synthetic_en_tts        59 Piper TTS English utterances (synthetic pipeline check)
  - synthetic_mixed_tts     40 Shobdo Voice TTS Bengali-English utterances (pipeline check)

Engines:
  - bangla_zipformer   SayedShaun/bangla-zipformer-onnx INT8 transducer (CPU, sherpa-onnx)
  - shobdo_v3_mobile   muhib-karim/shobdo-v3-asr-mobile CT2 INT8 (CPU or CUDA, faster-whisper)
  - whisper_small      Systran/faster-whisper-small CT2 (CPU or CUDA, baseline)
  - shobdo_ear         Shobdo Ear v1.3 ONNX INT8 streaming CTC (CPU, beam search, no LM)

Robustness conditions (applied deterministically from the original 16 kHz audio):
  clean, noise_20db, noise_10db, noise_5db, noise_0db, telephony, low_volume

Outputs go to /mnt/supervision-ai/experiments/phase5/ (predictions JSONL + metrics JSON).
Predictions are appended with resume support, so long runs can be chunked.

Examples (``--engine`` and ``--dataset`` are repeatable flags, one value each):
    # full Bengali benchmark, default CUDA for CTranslate2 engines if available
    uv run python ai-research/evaluation/run_asr_eval.py \\
        --engine bangla_zipformer --engine shobdo_ear --engine shobdo_v3_mobile --engine whisper_small \\
        --dataset fleurs_bn

    # tiny English / mixed pipeline checks
    uv run python ai-research/evaluation/run_asr_eval.py \\
        --dataset librispeech_dummy --dataset synthetic_en_tts --dataset synthetic_mixed_tts

    # noise / telephony robustness proxy on a fixed 100-utterance FLEURS subset
    uv run python ai-research/evaluation/run_asr_eval.py \\
        --engine bangla_zipformer --engine shobdo_ear --engine shobdo_v3_mobile --engine whisper_small \\
        --dataset fleurs_bn --sample 100 --seed 42 --tag rob100 \\
        --conditions clean,noise_20db,noise_10db,noise_5db,noise_0db,telephony,low_volume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.asr.audio import CORRUPTIONS, TARGET_SR, corrupt_audio, load_audio
from backend.asr.engines import ENGINES, create_engine
from backend.asr.text import evaluate_asr_pairs

DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase5")

NORMALIZATION = (
    "NFC; nukta canonicalisation (ড় ঢ় য়); zero-width chars removed; Unicode "
    "punctuation/symbols deleted; casefold; whitespace collapsed. WER on words, CER on code points."
)

DATASETS: dict[str, dict[str, Any]] = {
    "fleurs_bn": {
        "manifest": "speech/fleurs_bn/manifests/manifest.jsonl",
        "split": "test",
        "language": "bn",
        "license": "CC-BY-4.0",
        "real_world": True,
        "synthetic": False,
        "notes": "FLEURS bn_in test split: 920 read-speech utterances (3.43 h), 16 kHz mono; "
        "not noisy/telephone audio and not spontaneous speech; TSV gender column is all MALE (quirk).",
    },
    "fleurs_en": {
        "manifest": "speech/fleurs_en/manifests/manifest.jsonl",
        "split": "test",
        "language": "en",
        "license": "CC-BY-4.0",
        "real_world": True,
        "synthetic": False,
        "notes": "FLEURS en_us test split: 647 read-speech utterances (1.77 h), 16 kHz mono; "
        "FEMALE 412 / MALE 235; no speaker ID; not noisy/telephone audio.",
    },
    "librispeech_dummy": {
        "manifest": "speech/librispeech_dummy/manifests/manifest.jsonl",
        "split": "test",
        "language": "en",
        "license": "LibriSpeech-derived dummy validation (research smoke only)",
        "real_world": True,
        "synthetic": False,
        "notes": "Tiny real English smoke set (73 utterances, 1 speaker, LibriSpeech dev-clean "
        "subset); NOT an English benchmark.",
    },
    "synthetic_en_tts": {
        "manifest": "speech/synthetic_en_tts/manifests/manifest.jsonl",
        "split": "test",
        "language": "en",
        "license": "synthetic (Piper TTS en_US-lessac-medium)",
        "real_world": False,
        "synthetic": True,
        "notes": "Tiny synthetic English TTS pipeline check (59 phrases); NOT natural speech.",
    },
    "synthetic_mixed_tts": {
        "manifest": "speech/synthetic_mixed_tts/manifests/manifest.jsonl",
        "split": "test",
        "language": "bn+en",
        "license": "synthetic (Shobdo Voice v2 Pro TTS)",
        "real_world": False,
        "synthetic": True,
        "notes": "Tiny synthetic Bengali-English mixed TTS pipeline check (40 phrases, 2 voices); "
        "NOT natural speech. TTS number/symbol reading may differ from the written phrase.",
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_records(
    records: list[dict[str, Any]],
    *,
    split: str | None,
    sample: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    selected = [
        r
        for r in records
        if r.get("task") == "asr" and (split is None or split == "all" or r.get("split") == split)
    ]
    selected.sort(key=lambda r: str(r["sample_id"]))
    if sample is None or sample >= len(selected):
        return selected
    rng = random.Random(seed)
    return sorted(rng.sample(selected, sample), key=lambda r: str(r["sample_id"]))


def language_for(dataset: str, spec: dict[str, Any]) -> str:
    """Language hint passed to engines.

    Bengali-only engines ignore it. Whisper-family engines use ``bn`` for Bengali and
    mixed sets (target language of Super Vision AI) and ``en`` for English-only sets.
    """
    lang = str(spec["language"])
    if lang in ("bn", "bn+en"):
        return "bn"
    return lang


def config_signature(
    engine_name: str,
    dataset: str,
    condition: str,
    cfg: dict[str, Any],
    selection: list[str],
) -> str:
    payload = json.dumps(
        {
            "engine": engine_name,
            "dataset": dataset,
            "condition": condition,
            **cfg,
            "selection": selection,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def resolve_device(args: argparse.Namespace) -> tuple[str, str]:
    if args.device == "auto":
        try:
            import torch
        except ImportError:
            cuda = False
        else:
            cuda = bool(torch.cuda.is_available())
        return ("cuda" if cuda else "cpu", args.compute_type)
    return args.device, args.compute_type


def make_engine(engine_name: str, args: argparse.Namespace, device: str, compute_type: str) -> Any:
    if engine_name == "bangla_zipformer":
        return create_engine(
            "bangla_zipformer",
            num_threads=args.threads,
            decoding_method=args.zipformer_decoding,
            max_active_paths=args.zipformer_beam,
            max_audio_s=args.max_audio_s,
        )
    if engine_name == "shobdo_ear":
        return create_engine("shobdo_ear", threads=args.threads, beam_size=args.ear_beam)
    if engine_name in ("shobdo_v3_mobile", "whisper_small"):
        return create_engine(
            engine_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=args.threads,
            beam_size=args.whisper_beam,
            language=None,
        )
    raise ValueError(engine_name)


def engine_uses_gpu(engine_name: str, device: str) -> bool:
    return engine_name in ("shobdo_v3_mobile", "whisper_small") and device == "cuda"


def latency_stats(latencies: list[float], durations: list[float]) -> dict[str, Any]:
    if not latencies:
        return {"num_samples": 0}
    ordered = sorted(latencies)
    n = len(ordered)
    p95 = ordered[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    rtfs = [lat / 1000.0 / dur for lat, dur in zip(latencies, durations, strict=True) if dur > 0]
    rtfs_sorted = sorted(rtfs)
    total_audio_s = sum(durations)
    total_lat_s = sum(ordered) / 1000.0
    return {
        "num_samples": n,
        "median_ms": round(ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2, 3),
        "mean_ms": round(sum(ordered) / n, 3),
        "p95_ms": round(p95, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "rtf_median": round(rtfs_sorted[len(rtfs_sorted) // 2] if len(rtfs_sorted) % 2 else (rtfs_sorted[len(rtfs_sorted) // 2 - 1] + rtfs_sorted[len(rtfs_sorted) // 2]) / 2, 4) if rtfs_sorted else None,
        "rtf_mean": round(sum(rtfs) / len(rtfs), 4) if rtfs else None,
        "total_audio_s": round(total_audio_s, 2),
        "total_latency_s": round(total_lat_s, 2),
        "audio_seconds_per_wall_second": round(total_audio_s / total_lat_s, 3) if total_lat_s > 0 else None,
    }


def gpu_process_memory_mb(pid: int) -> float | None:
    """Best-effort per-process GPU memory (MiB) via nvidia-smi (CTranslate2 bypasses torch)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    total = 0.0
    found = False
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
            try:
                total += float(parts[1])
                found = True
            except ValueError:
                continue
    return round(total, 1) if found else 0.0


def gpu_device_memory_mb() -> dict[str, float] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) >= 2:
            return {"used_mb": round(float(parts[0]), 1), "total_mb": round(float(parts[1]), 1)}
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def duration_bucket(seconds: float) -> str:
    if seconds < 8.0:
        return "<8s"
    if seconds < 12.0:
        return "8-12s"
    if seconds < 18.0:
        return "12-18s"
    return ">=18s"


def compute_breakdowns(
    records: list[dict[str, Any]],
    predictions: dict[str, str],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for record in records:
        sid = str(record["sample_id"])
        bucket = duration_bucket(float(record.get("duration_s", 0.0) or 0.0))
        groups[bucket].append((str(record["text"]), predictions.get(sid, "")))
    order = ["<8s", "8-12s", "12-18s", ">=18s"]
    return {
        "duration_bucket": {
            key: evaluate_asr_pairs(groups[key]) for key in order if key in groups
        }
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", action="append", choices=ENGINES, help="engine(s); repeatable")
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS), help="dataset(s); repeatable")
    parser.add_argument("--condition", action="append", choices=list(CORRUPTIONS), help="corruption(s); repeatable")
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma-separated corruption list (alternative to repeated --condition)",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample", type=int, default=None, help="deterministic random sample size per dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="alias for --sample")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--compute-type", default="int8", help="CTranslate2 compute type for whisper engines")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (all engines)")
    parser.add_argument("--whisper-beam", type=int, default=5)
    parser.add_argument("--zipformer-decoding", default="modified_beam_search")
    parser.add_argument("--zipformer-beam", type=int, default=4)
    parser.add_argument("--max-audio-s", type=float, default=18.0, help="chunk limit for long audio (zipformer)")
    parser.add_argument("--ear-beam", type=int, default=8)
    parser.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up call")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--tag", default="", help="optional suffix for output files")
    args = parser.parse_args(argv)

    engines = args.engine or list(ENGINES)
    datasets = args.dataset or list(DATASETS)
    if args.conditions:
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
        unknown = [c for c in conditions if c not in CORRUPTIONS]
        if unknown:
            raise SystemExit(f"Unknown conditions: {unknown}; expected subset of {list(CORRUPTIONS)}")
    else:
        conditions = args.condition or ["clean"]
    # Preserve user order but drop duplicates.
    conditions = list(dict.fromkeys(conditions))
    sample = args.sample if args.sample is not None else args.limit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    device, compute_type = resolve_device(args)
    process = psutil.Process()

    for engine_name in engines:
        engine_cfg = {
            "device": device if engine_name in ("shobdo_v3_mobile", "whisper_small") else "cpu",
            "compute_type": compute_type if engine_name in ("shobdo_v3_mobile", "whisper_small") else None,
            "threads": args.threads,
            "whisper_beam": args.whisper_beam if engine_name in ("shobdo_v3_mobile", "whisper_small") else None,
            "zipformer_decoding": args.zipformer_decoding if engine_name == "bangla_zipformer" else None,
            "zipformer_beam": args.zipformer_beam if engine_name == "bangla_zipformer" else None,
            "max_audio_s": args.max_audio_s if engine_name == "bangla_zipformer" else None,
            "ear_beam": args.ear_beam if engine_name == "shobdo_ear" else None,
        }
        t_load = time.perf_counter()
        engine = make_engine(engine_name, args, device, compute_type)
        engine.load()
        load_wall_s = round(time.perf_counter() - t_load, 3)
        use_gpu = engine_uses_gpu(engine_name, device)
        if not args.no_warmup:
            warm_audio = (0.05 * np.sin(2 * np.pi * 440.0 * np.arange(8000) / TARGET_SR)).astype(np.float32)
            try:
                engine.transcribe(warm_audio, TARGET_SR, language="bn")
            except Exception as exc:  # noqa: BLE001 - warm-up is best effort, record and continue
                print(f"[{engine_name}] warm-up failed (ignored): {type(exc).__name__}: {exc}", flush=True)
        gpu_peak_mb: float | None = gpu_process_memory_mb(process.pid) if use_gpu else None

        for dataset in datasets:
            spec = DATASETS[dataset]
            records_all = read_jsonl(args.data_root / spec["manifest"])
            records = select_records(records_all, split=spec["split"], sample=sample, seed=args.seed)
            if not records:
                print(f"[{engine_name}/{dataset}] no records selected; skipping", flush=True)
                continue
            language = language_for(dataset, spec)
            selection = [str(r["sample_id"]) for r in records]

            for condition in conditions:
                cfg = {
                    **engine_cfg,
                    "language": language,
                    "sample": sample,
                    "seed": args.seed,
                    "condition": condition,
                }
                cfg_sig = config_signature(engine_name, dataset, condition, cfg, selection)
                preds_path = args.out_dir / f"preds_asr_{engine_name}_{dataset}_{condition}{suffix}.jsonl"
                metrics_path = args.out_dir / f"metrics_asr_{engine_name}_{dataset}_{condition}{suffix}.json"

                existing: dict[str, dict[str, Any]] = {}
                if preds_path.is_file() and not args.no_resume:
                    for row in read_jsonl(preds_path):
                        if row.get("config_signature") == cfg_sig:
                            existing[str(row["sample_id"])] = row
                    mode = "resumed" if existing else "overwrite"
                else:
                    mode = "overwrite"
                    if preds_path.is_file():
                        preds_path.unlink()

                t_wall = time.perf_counter()
                peak_rss_mb = process.memory_info().rss / (1024 * 1024)
                rows: dict[str, dict[str, Any]] = {}
                with preds_path.open("a", encoding="utf-8") as handle:
                    for idx, record in enumerate(records, start=1):
                        sid = str(record["sample_id"])
                        if sid in existing:
                            rows[sid] = existing[sid]
                            continue
                        audio, sr = load_audio(args.data_root / record["path"], target_sr=TARGET_SR)
                        if condition != "clean":
                            audio = corrupt_audio(
                                audio, condition, sample_rate=sr, seed=args.seed, key=sid
                            )
                        result = engine.transcribe(audio, sr, language=language)
                        meta = {
                            k: v
                            for k, v in result.meta.items()
                            if k not in ("segments",)
                        }
                        row = {
                            "sample_id": sid,
                            "dataset": dataset,
                            "engine": engine_name,
                            "condition": condition,
                            "language": language,
                            "reference": record["text"],
                            "prediction": result.text,
                            "latency_ms": result.latency_ms,
                            "audio_duration_s": result.audio_duration_s,
                            "rtf": round(result.latency_ms / 1000.0 / max(result.audio_duration_s, 1e-9), 5),
                            "confidence": result.confidence,
                            "meta": meta,
                            "config_signature": cfg_sig,
                        }
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        rows[sid] = row
                        peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / (1024 * 1024))
                        if use_gpu and (idx % 10 == 0 or idx == len(records)):
                            mem = gpu_process_memory_mb(process.pid)
                            if mem is not None:
                                gpu_peak_mb = max(gpu_peak_mb or 0.0, mem)
                        if idx % 25 == 0 or idx == len(records):
                            elapsed = time.perf_counter() - t_wall
                            print(
                                f"[{engine_name}/{dataset}/{condition}] {idx}/{len(records)} "
                                f"({mode}; {elapsed:.1f}s wall; device={engine_cfg['device']})",
                                flush=True,
                            )

                preds = {sid: str(row.get("prediction", "")) for sid, row in rows.items()}
                pairs = [(str(r["text"]), preds.get(str(r["sample_id"]), "")) for r in records]
                metrics = evaluate_asr_pairs(pairs)
                latencies = [float(row["latency_ms"]) for row in rows.values() if "latency_ms" in row]
                durations = [float(row.get("audio_duration_s", 0.0)) for row in rows.values()]
                confidences = [
                    float(row["confidence"]) for row in rows.values() if row.get("confidence") is not None
                ]
                breakdowns = compute_breakdowns(records, preds)
                try:
                    engine_info = engine.info()
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    engine_info = {"engine": engine_name}
                gpu_memory = None
                if use_gpu:
                    gpu_memory = {
                        "process_peak_mb": gpu_peak_mb,
                        "device_after": gpu_device_memory_mb(),
                        "measurement": "nvidia-smi --query-compute-apps (CTranslate2 uses CUDA directly, "
                        "so torch.cuda.max_memory_* reports 0)",
                    }
                out = {
                    "phase": "phase5_asr",
                    "engine": engine_name,
                    "engine_info": engine_info,
                    "dataset": dataset,
                    "dataset_license": spec["license"],
                    "dataset_real_world": spec["real_world"],
                    "dataset_synthetic": spec["synthetic"],
                    "condition": condition,
                    "split": spec["split"],
                    "language": language,
                    "manifest": str(args.data_root / spec["manifest"]),
                    "sampling": {
                        "available_for_split": len(
                            [
                                r
                                for r in records_all
                                if r.get("task") == "asr"
                                and (spec["split"] == "all" or r.get("split") == spec["split"])
                            ]
                        ),
                        "selected": len(records),
                        "requested_sample": sample,
                        "seed": args.seed,
                        "selection": selection,
                    },
                    "config": {
                        **cfg,
                        "config_signature": cfg_sig,
                        "model_load_wall_s": load_wall_s,
                        "engine_device": engine_cfg["device"],
                        "engine_compute_type": engine_cfg["compute_type"],
                    },
                    "normalization": NORMALIZATION,
                    "metrics": metrics,
                    "breakdowns": breakdowns,
                    "latency": latency_stats(latencies, durations),
                    "confidence_mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
                    "gpu_memory": gpu_memory,
                    "cpu_peak_rss_mb": round(peak_rss_mb, 1),
                    "predictions_file": str(preds_path),
                    "wall_time_s": round(time.perf_counter() - t_wall, 2),
                    "resumed_predictions": len(existing),
                    "tag": args.tag,
                    "notes": {
                        **spec,
                        "engine": {
                            "bangla_zipformer": "SayedShaun/bangla-zipformer-onnx INT8 (CPU, sherpa-onnx); "
                            "modified_beam_search beam 4; audio > max_audio_s split at low-energy points",
                            "shobdo_v3_mobile": "Shobdo-ASR-v3-Mobile CT2 INT8 (faster-whisper); beam 5, "
                            "temperature 0, no VAD, no previous-text conditioning; target language bn (or en for English sets)",
                            "whisper_small": "Systran/faster-whisper-small CT2 (baseline); beam 5, temperature 0, "
                            "no VAD, no previous-text conditioning; language forced per dataset",
                            "shobdo_ear": "Shobdo Ear v1.3 ONNX INT8 streaming CTC (CPU); beam 8, no LM rescoring",
                        }.get(engine_name, ""),
                    },
                }
                metrics_path.write_text(
                    json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"[{engine_name}/{dataset}/{condition}] n={len(records)} "
                    f"WER={metrics['micro_wer']} CER={metrics['micro_cer']} "
                    f"exact={metrics['exact_match_rate']} empty={metrics['empty_prediction_rate']} "
                    f"median={out['latency']['median_ms']}ms -> {metrics_path.name}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
