#!/usr/bin/env python3
"""Phase 4 OCR evaluation: local engines on Bengali/English/mixed OCR datasets.

Datasets (all evaluation-only; no training on test/val splits):
  - banglawild                 2,535 real in-the-wild Bengali scene-text images (CC-BY-NC-4.0)
  - synthetic_bangla_printed   20 test images (synthetic, tiny; pipeline check)
  - synthetic_english_printed  16 test images (synthetic, tiny; pipeline check)
  - synthetic_banglish_mixed   12 test images (synthetic, tiny; pipeline check)

Engines:
  - tesseract  Tesseract 5.5 (system binary, ben+eng or eng, psm 6 scene / 7 single-line)
  - easyocr    EasyOCR 1.7.2 (PyTorch; bn+en or en) on GPU if available
  - shobdo     Shobdo Read v2.2 ONNX INT8 (Apache-2.0, CPU-only, Bangla+Banglish)

Outputs go to /mnt/supervision-ai/experiments/phase4/ (predictions JSONL + metrics JSON).
Predictions are appended with resume support, so long BanglaWild runs can be chunked.

Examples:
    uv run python ai-research/evaluation/run_ocr_eval.py --engine tesseract --dataset synthetic_bangla_printed synthetic_english_printed synthetic_banglish_mixed
    uv run python ai-research/evaluation/run_ocr_eval.py --engine shobdo --dataset banglawild --sample 400 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ocr.engines import ENGINES, create_engine
from backend.ocr.text import evaluate_ocr_pairs

DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase4")

DATASETS: dict[str, dict[str, Any]] = {
    "banglawild": {
        "manifest": "bengali_ocr/banglawild/manifests/manifest.jsonl",
        "split": "test",
        "mode": "scene",
        "language": "bn+en",
        "license": "CC-BY-NC-4.0 (non-commercial evaluation only)",
        "real_world": True,
        "stratify_key": "font_style",
        "breakdown_keys": [
            "font_style",
            "context",
            "occlusion",
            "curved_text",
            "background_complexity",
        ],
    },
    "synthetic_bangla_printed": {
        "manifest": "bengali_ocr/synthetic_bangla_printed/manifests/manifest.jsonl",
        "split": "test",
        "mode": "line",
        "language": "bn+en",
        "license": "synthetic (locally generated)",
        "real_world": False,
        "stratify_key": None,
        "breakdown_keys": ["font", "font_size", "blur_radius"],
    },
    "synthetic_english_printed": {
        "manifest": "english_ocr/synthetic_english_printed/manifests/manifest.jsonl",
        "split": "test",
        "mode": "line",
        "language": "en",
        "license": "synthetic (locally generated)",
        "real_world": False,
        "stratify_key": None,
        "breakdown_keys": ["font", "font_size"],
    },
    "synthetic_banglish_mixed": {
        "manifest": "bengali_ocr/synthetic_banglish_mixed/manifests/manifest.jsonl",
        "split": "test",
        "mode": "line",
        "language": "bn+en",
        "license": "synthetic (locally generated)",
        "real_world": False,
        "stratify_key": None,
        "breakdown_keys": ["bengali_font", "latin_font"],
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
    stratify_key: str | None,
) -> list[dict[str, Any]]:
    selected = [
        r
        for r in records
        if r.get("task") == "ocr" and (split is None or split == "all" or r.get("split") == split)
    ]
    selected.sort(key=lambda r: str(r["sample_id"]))
    if sample is None or sample >= len(selected):
        return selected
    if not stratify_key:
        rng = random.Random(seed)
        return sorted(rng.sample(selected, sample), key=lambda r: str(r["sample_id"]))
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in selected:
        key = str(record.get("meta", {}).get(stratify_key, "unknown") or "unknown")
        groups[key].append(record)
    total = len(selected)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for key in sorted(groups):
        exact = sample * len(groups[key]) / float(total)
        quota = math.floor(exact)
        quotas[key] = quota
        allocated += quota
        remainders.append((exact - quota, key))
    remainders.sort(reverse=True)
    leftover = sample - allocated
    for _, key in remainders[:leftover]:
        quotas[key] += 1
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for key in sorted(groups):
        out.extend(rng.sample(groups[key], min(quotas[key], len(groups[key]))))
    return sorted(out, key=lambda record: str(record["sample_id"]))


def config_signature(engine_name: str, dataset: str, cfg: dict[str, Any]) -> str:
    payload = json.dumps({"engine": engine_name, "dataset": dataset, **cfg}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def language_for(engine_name: str, dataset_lang: str) -> str:
    wanted = dataset_lang.split("+")[0]
    if engine_name == "tesseract":
        return "ben+eng" if wanted == "bn" else "eng"
    if engine_name == "easyocr":
        return "bn+en" if wanted == "bn" else "en"
    # shobdo universal model
    return "bn+en"


def make_engine(engine_name: str, dataset: str, cfg: dict[str, Any], language: str) -> Any:
    mode = DATASETS[dataset]["mode"]
    if engine_name == "tesseract":
        return create_engine(
            "tesseract",
            language=language,
            psm=7 if mode == "line" else 6,
            max_side=cfg["max_side"],
        )
    if engine_name == "easyocr":
        return create_engine(
            "easyocr",
            language=language,
            gpu=cfg["gpu"],
            max_side=cfg["max_side"],
            canvas_size=cfg["canvas_size"],
        )
    if engine_name == "shobdo":
        return create_engine(
            "shobdo",
            language=language,
            max_side=cfg["max_side"],
            min_line_confidence=cfg["min_line_confidence"],
            threads=cfg["threads"],
        )
    raise ValueError(engine_name)


def get_cached_engine(
    engine_name: str,
    dataset: str,
    cfg: dict[str, Any],
    language: str,
    cache: dict[tuple[str, str], Any],
) -> Any:
    # Tesseract's PSM depends on dataset mode (scene vs single-line); the other
    # engines depend only on language, so reuse one loaded reader per language.
    key = (dataset if engine_name == "tesseract" else "", language)
    if key not in cache:
        engine = make_engine(engine_name, dataset, cfg, language)
        engine.load()
        cache[key] = engine
    return cache[key]


def latency_stats(latencies: list[float]) -> dict[str, Any]:
    if not latencies:
        return {"num_samples": 0}
    ordered = sorted(latencies)
    n = len(ordered)
    p95 = ordered[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    return {
        "num_samples": n,
        "median_ms": round(ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2, 3),
        "mean_ms": round(sum(ordered) / n, 3),
        "p95_ms": round(p95, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "throughput_images_per_s": round(1000.0 * n / sum(ordered), 3) if sum(ordered) else 0.0,
    }


def compute_breakdowns(
    records: list[dict[str, Any]],
    predictions: dict[str, str],
    keys: list[str],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for record in records:
            value = record.get("meta", {}).get(key, "")
            value = str(value) if value not in (None, "") else "(empty)"
            groups[value].append((str(record["text"]), predictions.get(str(record["sample_id"]), "")))
        out[key] = {
            group: evaluate_ocr_pairs(pairs)
            for group, pairs in sorted(groups.items())
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", action="append", choices=ENGINES, help="engine(s); repeatable")
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS), help="dataset(s); repeatable")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample", type=int, default=None, help="deterministic sample size (BanglaWild)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="alias for --sample")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--canvas-size", type=int, default=1600, help="EasyOCR detector canvas_size")
    parser.add_argument("--min-line-confidence", type=float, default=0.6, help="Shobdo line filter")
    parser.add_argument("--threads", type=int, default=4, help="Shobdo ONNX CPU threads")
    parser.add_argument("--no-gpu", action="store_true", help="run EasyOCR on CPU")
    parser.add_argument("--no-resume", action="store_true", help="ignore existing prediction rows")
    parser.add_argument("--tag", default="", help="optional suffix for output files")
    args = parser.parse_args(argv)

    engines = args.engine or list(ENGINES)
    datasets = args.dataset or list(DATASETS)
    sample = args.sample if args.sample is not None else args.limit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    for engine_name in engines:
        cfg = {
            "max_side": args.max_side,
            "canvas_size": args.canvas_size,
            "min_line_confidence": args.min_line_confidence,
            "threads": args.threads,
            "gpu": not args.no_gpu,
        }
        language_cache: dict[tuple[str, str], Any] = {}

        # Preload all engines needed by the selected datasets before timing/GPU peak reset.
        for dataset in datasets:
            lang = language_for(engine_name, DATASETS[dataset]["language"])
            get_cached_engine(engine_name, dataset, cfg, lang, language_cache)

        if engine_name == "easyocr" and not args.no_gpu:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        for dataset in datasets:
            spec = DATASETS[dataset]
            records_all = read_jsonl(args.data_root / spec["manifest"])
            records = select_records(
                records_all,
                split=spec["split"],
                sample=sample if dataset == "banglawild" else None,
                seed=args.seed,
                stratify_key=spec["stratify_key"],
            )
            if not records:
                print(f"[{engine_name}/{dataset}] no records selected; skipping", flush=True)
                continue
            language = language_for(engine_name, spec["language"])
            engine = get_cached_engine(engine_name, dataset, cfg, language, language_cache)
            cfg_sig = config_signature(engine_name, dataset, {**cfg, "language": language})
            preds_path = args.out_dir / f"preds_ocr_{engine_name}_{dataset}{suffix}.jsonl"
            metrics_path = args.out_dir / f"metrics_ocr_{engine_name}_{dataset}{suffix}.json"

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
            process = psutil.Process()
            peak_rss_mb = process.memory_info().rss / (1024 * 1024)
            new_or_loaded: dict[str, dict[str, Any]] = {}
            with preds_path.open("a", encoding="utf-8") as handle:
                for idx, record in enumerate(records, start=1):
                    sid = str(record["sample_id"])
                    if sid in existing:
                        new_or_loaded[sid] = existing[sid]
                        continue
                    result = engine.recognize(args.data_root / record["path"], language=language)
                    row = {
                        "sample_id": sid,
                        "dataset": dataset,
                        "engine": engine_name,
                        "language": language,
                        "reference": record["text"],
                        "prediction": result.text,
                        "confidence": result.confidence,
                        "latency_ms": result.latency_ms,
                        "lines": [line.to_dict() for line in result.lines],
                        "config_signature": cfg_sig,
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    new_or_loaded[sid] = row
                    peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / (1024 * 1024))
                    if idx % 25 == 0 or idx == len(records):
                        elapsed = time.perf_counter() - t_wall
                        print(
                            f"[{engine_name}/{dataset}] {idx}/{len(records)} "
                            f"({mode}; {elapsed:.1f}s wall)",
                            flush=True,
                        )

            preds = {sid: str(row.get("prediction", "")) for sid, row in new_or_loaded.items()}
            pairs = [(str(r["text"]), preds.get(str(r["sample_id"]), "")) for r in records]
            metrics = evaluate_ocr_pairs(pairs)
            latencies = [float(row["latency_ms"]) for row in new_or_loaded.values() if "latency_ms" in row]
            confidences = [
                float(row["confidence"])
                for row in new_or_loaded.values()
                if row.get("confidence") is not None
            ]
            breakdowns = compute_breakdowns(records, preds, spec["breakdown_keys"])
            try:
                engine_info = engine.info()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                engine_info = {"engine": engine_name}
            gpu_peak = None
            if engine_name == "easyocr" and not args.no_gpu:
                import torch

                if torch.cuda.is_available():
                    gpu_peak = {
                        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
                    }
            out = {
                "phase": "phase4_ocr",
                "engine": engine_name,
                "engine_info": engine_info,
                "dataset": dataset,
                "dataset_license": spec["license"],
                "dataset_real_world": spec["real_world"],
                "split": spec["split"],
                "mode": spec["mode"],
                "language": language,
                "manifest": str(args.data_root / spec["manifest"]),
                "sampling": {
                    "available_for_split": len(
                        [
                            r
                            for r in records_all
                            if r.get("task") == "ocr"
                            and (spec["split"] == "all" or r.get("split") == spec["split"])
                        ]
                    ),
                    "selected": len(records),
                    "requested_sample": sample if dataset == "banglawild" else None,
                    "seed": args.seed,
                    "stratify_key": spec["stratify_key"],
                    "selection": sorted(preds),
                },
                "config": {**cfg, "language": language, "config_signature": cfg_sig},
                "normalization": "Unicode NFC + nukta canonicalization + casefold + whitespace collapse; punctuation kept",
                "metrics": metrics,
                "breakdowns": breakdowns,
                "latency": latency_stats(latencies),
                "confidence_mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
                "gpu_memory": gpu_peak,
                "cpu_peak_rss_mb": round(peak_rss_mb, 1),
                "predictions_file": str(preds_path),
                "wall_time_s": round(time.perf_counter() - t_wall, 2),
                "resumed_predictions": len(existing),
                "notes": {
                    "tesseract": "Tesseract 5.5 system binary; psm=6 scene, psm=7 single-line; max_side=1280",
                    "easyocr": "EasyOCR 1.7.2, greedy decoder, canvas_size=1600, max_side=1280, GPU if available",
                    "shobdo": "Shobdo Read v2.2 ONNX INT8 CPU; min_line_confidence filter; 4 threads",
                    "small_synthetic_splits": "synthetic test splits are tiny (12-20 images); use only as pipeline checks, not real-world claims",
                }.get(engine_name, ""),
            }
            metrics_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                f"[{engine_name}/{dataset}] n={len(records)} CER={metrics['micro_cer']} "
                f"WER={metrics['micro_wer']} exact={metrics['exact_match_rate']} "
                f"median={out['latency']['median_ms']}ms -> {metrics_path.name}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
