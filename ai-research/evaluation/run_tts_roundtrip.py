#!/usr/bin/env python3
"""Phase 6 ASR round-trip intelligibility proxy for synthesized TTS audio.

Reads the WAVs and prediction rows written by ``run_tts_eval.py`` and transcribes each
clip with a local Phase 5 ASR engine, then compares the ASR transcription to the prompt:

  - bn  prompts -> bangla_zipformer (best local Bengali engine from Phase 5)
  - en  prompts -> whisper_small (only usable local English engine from Phase 5)
  - mix prompts -> bangla_zipformer (confounded: Phase 5 showed local ASR cannot
                   transcribe code-mixed English inserts; interpret with care)

This is a pipeline/intelligibility proxy only. It is NOT a naturalness or MOS score,
does not judge prosody/voice quality, and inherits every ASR limitation documented in
Phase 5 (number/abbreviation formatting, code-mixing, English/Bengali script mixing).

Outputs go to /mnt/supervision-ai/experiments/phase6/ (resumable JSONL predictions):
    preds_roundtrip_<tts_engine>_<dataset>.jsonl
    metrics_roundtrip_<tts_engine>_<dataset>.json

Example:
    uv run python ai-research/evaluation/run_tts_roundtrip.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.asr import TARGET_SR, evaluate_asr_pairs, load_audio
from backend.asr.engines import create_engine as create_asr_engine
from backend.tts import ENGINES as TTS_ENGINES

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase6")

# Primary local ASR engine per prompt set (chosen from Phase 5 measured results).
ASR_FOR_DATASET = {
    "bn": "bangla_zipformer",
    "en": "whisper_small",
    "mix": "bangla_zipformer",
}
LANGUAGE_HINT = {"bn": "bn", "en": "en", "mix": "bn"}
DATASET_LANGUAGE = {"bn": "bn", "en": "en", "mix": "bn+en"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latency_summary(latencies: list[float]) -> dict[str, Any]:
    if not latencies:
        return {"num_samples": 0}
    ordered = sorted(latencies)
    n = len(ordered)
    p95 = ordered[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    return {
        "num_samples": n,
        "median_ms": round(
            ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2, 3
        ),
        "mean_ms": round(sum(ordered) / n, 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(ordered[-1], 3),
    }


def config_signature(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_asr_engine(name: str, *, device: str, compute_type: str, threads: int) -> Any:
    if name == "bangla_zipformer":
        return create_asr_engine(
            "bangla_zipformer",
            num_threads=threads,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            max_audio_s=18.0,
        )
    if name == "whisper_small":
        return create_asr_engine(
            "whisper_small",
            device=device,
            compute_type=compute_type,
            cpu_threads=threads,
            beam_size=5,
            language=None,
        )
    raise ValueError(f"Unsupported round-trip ASR engine: {name!r}")


def asr_config(name: str, device: str, compute_type: str, threads: int) -> dict[str, Any]:
    if name == "bangla_zipformer":
        return {
            "device": "cpu",
            "threads": threads,
            "decoding_method": "modified_beam_search",
            "max_active_paths": 4,
            "max_audio_s": 18.0,
        }
    return {
        "device": device,
        "compute_type": compute_type,
        "cpu_threads": threads,
        "beam_size": 5,
        "temperature": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tts-engine", action="append", choices=TTS_ENGINES, help="TTS engine(s); repeatable")
    parser.add_argument("--dataset", action="append", choices=sorted(ASR_FOR_DATASET), help="prompt set(s)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    tts_engines = args.tts_engine or list(TTS_ENGINES)
    datasets = args.dataset or ["bn", "en", "mix"]
    device = resolve_device(args.device)
    suffix = f"_{args.tag}" if args.tag else ""
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, Any] = {}

    def get_asr(name: str) -> Any:
        if name not in loaded:
            engine = make_asr_engine(name, device=device, compute_type=args.compute_type, threads=args.threads)
            t0 = time.perf_counter()
            engine.load()
            device_label = "onnx-cpu" if name == "bangla_zipformer" else device
            compute_label = "onnx" if name == "bangla_zipformer" else args.compute_type
            print(
                f"[asr:{name}] loaded in {time.perf_counter() - t0:.3f}s "
                f"(device={device_label}, compute={compute_label})",
                flush=True,
            )
            loaded[name] = engine
        return loaded[name]

    for tts_engine in tts_engines:
        for ds in datasets:
            tts_metrics_path = args.out_dir / f"metrics_tts_{tts_engine}_{ds}{suffix}.json"
            tts_preds_path = args.out_dir / f"preds_tts_{tts_engine}_{ds}{suffix}.jsonl"
            if not tts_metrics_path.is_file() or not tts_preds_path.is_file():
                print(
                    f"[{tts_engine}/{ds}] TTS outputs missing; run run_tts_eval.py first; skipping",
                    flush=True,
                )
                continue
            tts_metrics = json.loads(tts_metrics_path.read_text(encoding="utf-8"))
            tts_rows = read_jsonl(tts_preds_path)
            ok_rows = [row for row in tts_rows if row.get("status") == "ok"]
            if not ok_rows:
                print(f"[{tts_engine}/{ds}] no successful TTS clips; skipping round-trip", flush=True)
                continue

            asr_name = ASR_FOR_DATASET[ds]
            asr = get_asr(asr_name)
            asr_cfg = asr_config(asr_name, device, args.compute_type, args.threads)
            selection = [str(row["sample_id"]) for row in ok_rows]
            cfg = {
                "tts_engine": tts_engine,
                "dataset": ds,
                "tts_config_signature": tts_metrics.get("config", {}).get("config_signature"),
                "asr_engine": asr_name,
                "asr_config": asr_cfg,
                "language_hint": LANGUAGE_HINT[ds],
                "selection": selection,
            }
            cfg_sig = config_signature(cfg)
            preds_path = args.out_dir / f"preds_roundtrip_{tts_engine}_{ds}{suffix}.jsonl"
            metrics_path = args.out_dir / f"metrics_roundtrip_{tts_engine}_{ds}{suffix}.json"

            existing: dict[str, dict[str, Any]] = {}
            if preds_path.is_file() and not args.no_resume:
                for row in read_jsonl(preds_path):
                    if row.get("config_signature") == cfg_sig:
                        existing[str(row["sample_id"])] = row
                mode = "resumed" if existing else "overwrite"
            else:
                mode = "overwrite"
            if mode == "overwrite" and preds_path.is_file():
                preds_path.unlink()

            t_wall = time.perf_counter()
            collected: dict[str, dict[str, Any]] = {}
            with preds_path.open("a", encoding="utf-8") as handle:
                for idx, tts_row in enumerate(ok_rows, start=1):
                    sid = str(tts_row["sample_id"])
                    if sid in existing:
                        collected[sid] = existing[sid]
                        continue
                    audio_path = args.out_dir / str(tts_row["audio_file"])
                    audio, sr = load_audio(audio_path, target_sr=TARGET_SR)
                    try:
                        result = asr.transcribe(audio, sr, language=LANGUAGE_HINT[ds])
                        row: dict[str, Any] = {
                            "sample_id": sid,
                            "dataset": ds,
                            "tts_engine": tts_engine,
                            "tts_voice": tts_row.get("voice"),
                            "asr_engine": asr_name,
                            "reference": tts_row["reference"],
                            "prediction": result.text,
                            "status": "ok",
                            "latency_ms": round(float(result.latency_ms), 3),
                            "audio_duration_s": round(float(result.audio_duration_s), 4),
                            "rtf": round(float(result.latency_ms) / 1000.0 / max(float(result.audio_duration_s), 1e-9), 5),
                            "confidence": result.confidence,
                            "audio_file": tts_row["audio_file"],
                            "config_signature": cfg_sig,
                        }
                    except Exception as exc:  # noqa: BLE001 - record per-clip ASR failure
                        row = {
                            "sample_id": sid,
                            "dataset": ds,
                            "tts_engine": tts_engine,
                            "tts_voice": tts_row.get("voice"),
                            "asr_engine": asr_name,
                            "reference": tts_row["reference"],
                            "prediction": "",
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                            "audio_file": tts_row["audio_file"],
                            "config_signature": cfg_sig,
                        }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    collected[sid] = row
                    if idx % 25 == 0 or idx == len(ok_rows):
                        print(
                            f"[rt:{tts_engine}/{ds}/{asr_name}] {idx}/{len(ok_rows)} "
                            f"({mode}; {time.perf_counter() - t_wall:.1f}s wall)",
                            flush=True,
                        )

            ordered = [collected[str(row["sample_id"])] for row in ok_rows]
            pairs = [(str(row["reference"]), str(row["prediction"])) for row in ordered]
            asr_metrics = evaluate_asr_pairs(pairs)
            latencies = [float(row["latency_ms"]) for row in ordered if row.get("status") == "ok"]
            asr_errors = sum(1 for row in ordered if row.get("status") != "ok")
            try:
                asr_info = asr.info()
            except Exception:  # noqa: BLE001
                asr_info = {"engine": asr_name}
            out = {
                "phase": "phase6_tts_roundtrip",
                "tts_engine": tts_engine,
                "dataset": ds,
                "dataset_language": DATASET_LANGUAGE[ds],
                "asr_engine": asr_name,
                "asr_engine_info": asr_info,
                "asr_config": {**asr_cfg, "language_hint": LANGUAGE_HINT[ds], "device_resolved": device},
                "config_signature": cfg_sig,
                "tts_config_signature": tts_metrics.get("config", {}).get("config_signature"),
                "counts": {
                    "num_tts_phrases": int(tts_metrics["metrics"]["num_phrases"]),
                    "num_tts_success": len(ok_rows),
                    "num_tts_errors": int(tts_metrics["metrics"]["num_errors"]),
                    "num_evaluated": len(ordered),
                    "num_asr_errors": asr_errors,
                },
                "metrics": asr_metrics,
                "asr_latency": latency_summary(latencies),
                "predictions_file": str(preds_path),
                "wall_time_s": round(time.perf_counter() - t_wall, 2),
                "resumed_predictions": len(existing),
                "tag": args.tag,
                "notes": (
                    "ASR round-trip intelligibility proxy only: NOT a naturalness/MOS rating. "
                    "The transcription is produced by a local Phase 5 ASR engine from synthesized "
                    "audio; WER/CER include ASR errors and text-formatting mismatches (e.g. digits, "
                    "abbreviations, English/Bengali script mixing). The mixed set is especially "
                    "confounded because Phase 5 showed local ASR cannot transcribe code-mixed English "
                    "inserts in Bengali speech."
                ),
            }
            metrics_path.write_text(
                json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[rt:{tts_engine}/{ds}] n={len(ordered)} "
                f"WER={asr_metrics['micro_wer']} CER={asr_metrics['micro_cer']} "
                f"exact={asr_metrics['exact_match_rate']} empty={asr_metrics['empty_prediction_rate']} "
                f"median={out['asr_latency'].get('median_ms')}ms -> {metrics_path.name}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
