#!/usr/bin/env python3
"""Phase 6 TTS evaluation: local engines on Bengali / English / mixed seed phrases.

Prompt sets (existing Phase 1/2 seed phrase lists, synthetic prompts only):
  - bn    63 Bengali phrases  (ai-research/preprocessing/data/bn_seed_phrases.txt)
  - en    59 English phrases  (ai-research/preprocessing/data/en_seed_phrases.txt)
  - mix   40 Bengali-English mixed phrases (ai-research/preprocessing/data/mix_seed_phrases.txt)

Engines (all local, CPU-first so the 4 GiB GPU stays free):
  - shobdo_voice   muhib-karim/shobdo Voice v2 Pro INT8 ONNX (24 kHz, Bangla + English G2P)
  - piper_bn       rhasspy/piper-voices bn_BD-google-medium ONNX (22.05 kHz, 16 speakers)
  - piper_en       rhasspy/piper-voices en_US-lessac-medium ONNX (22.05 kHz)
  - mms_tts_bn     facebook/mms-tts-ben VITS via Transformers (16 kHz, CC-BY-NC-4.0)
  - mms_tts_eng    facebook/mms-tts-eng VITS via Transformers (16 kHz, CC-BY-NC-4.0)

What is measured per engine x prompt set:
  * synthesis latency (ms), wall latency, real-time factor, audio duration
  * objective audio signal stats (peak, RMS, clipping fraction, silence fraction, DC offset)
  * API/script errors (e.g. single-script MMS models rejecting the other script)
  * saved 16-bit PCM WAVs (for listening and ASR round-trip intelligibility proxy)
  * streaming chunk latency (time to first chunk, per-chunk synthesis) and barge-in:
    pre-cancelled stream, cancel after first chunk, and cancel during in-flight
    synthesis (engine wrapper signals when synthesis starts, then cancellation is
    requested from the main thread).

This is NOT a naturalness/MOS evaluation: no native-listener rating is collected here.
ASR round-trip WER/CER is computed separately by ``run_tts_roundtrip.py``.

Outputs go to /mnt/supervision-ai/experiments/phase6/ with resume support.

Example (one engine per process keeps peak RSS attributable to that engine):
    uv run python ai-research/evaluation/run_tts_eval.py --engine shobdo_voice
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.tts import ENGINES, TTSService, audio_stats, create_engine

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase6")
DEFAULT_PHRASE_DIR = PROJECT_ROOT / "ai-research/preprocessing/data"

DATASETS: dict[str, dict[str, Any]] = {
    "bn": {
        "file": "bn_seed_phrases.txt",
        "language": "bn",
        "description": "63 Bengali seed phrases covering navigation/signage/assistant basics",
    },
    "en": {
        "file": "en_seed_phrases.txt",
        "language": "en",
        "description": "59 English seed phrases covering signage/UI/assistant basics",
    },
    "mix": {
        "file": "mix_seed_phrases.txt",
        "language": "bn+en",
        "description": "40 Bengali-English code-mixed seed phrases (incl. numerals/English terms)",
    },
}

PROBE_STREAM_TEXT = (
    "আপনার সামনে একটি সিঁড়ি আছে। Wi-Fi পাসওয়ার্ড 12345 জানতে হবে। দরজাটি বন্ধ আছে।"
)
PROBE_LONG_TEXT = (
    "আপনার সামনে একটি লম্বা সিঁড়ি আছে এবং সেটি দিয়ে সাবধানে ধীরে ধীরে উপরে উঠতে হবে, "
    "তারপর ডান দিকে যে দরজাটি আছে সেটি খুলে ভিতরে যেতে হবে।"
)
TEXT_NORMALIZATION = (
    "Prompt lines used verbatim after NFC whitespace collapse (backend/tts/text.py). "
    "Streaming splits at sentence punctuation (। ॥ ? ! . ;) then commas with max_chars. "
    "Audio peak-normalised to <=0.95 before 16-bit PCM WAV export."
)


def read_phrases(path: Path) -> list[str]:
    phrases: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        phrases.append(stripped)
    return phrases


def load_prompt_sets(phrase_dir: Path, datasets: list[str]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    manifest: dict[str, list[dict[str, Any]]] = {}
    summary_sets: dict[str, Any] = {}
    for ds in datasets:
        spec = DATASETS[ds]
        source_path = phrase_dir / spec["file"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Seed phrase file missing: {source_path}")
        texts = read_phrases(source_path)
        rows = [
            {
                "sample_id": f"{ds}_{i:03d}",
                "dataset": ds,
                "language": spec["language"],
                "text": text,
                "source_file": str(source_path.relative_to(PROJECT_ROOT)),
            }
            for i, text in enumerate(texts, start=1)
        ]
        manifest[ds] = rows
        summary_sets[ds] = {
            "count": len(rows),
            "language": spec["language"],
            "description": spec["description"],
            "source_file": str(source_path),
            "selection": [row["sample_id"] for row in rows],
        }
    return manifest, summary_sets


def config_signature(engine_name: str, dataset: str, cfg: dict[str, Any], selection: list[str]) -> str:
    payload = json.dumps(
        {
            "engine": engine_name,
            "dataset": dataset,
            "config": cfg,
            "selection": selection,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def engine_config(engine_name: str, args: argparse.Namespace) -> dict[str, Any]:
    common: dict[str, Any] = {"threads": args.threads, "speed": 1.0, "device": "cpu"}
    if engine_name == "shobdo_voice":
        return {**common, "default_voice": "bd_female", "pin_commit": "db650b3f"}
    if engine_name == "piper_bn":
        return {**common, "voice_model": "bn_BD-google-medium", "speaker_id": 0}
    if engine_name == "piper_en":
        return {**common, "voice_model": "en_US-lessac-medium"}
    if engine_name in ("mms_tts_bn", "mms_tts_eng"):
        return {**common, "seed": 0, "speed_control": "fixed model config"}
    raise ValueError(f"Unknown TTS engine: {engine_name}")


def make_engine(engine_name: str, args: argparse.Namespace) -> Any:
    cfg = engine_config(engine_name, args)
    if engine_name == "shobdo_voice":
        return create_engine("shobdo_voice", threads=args.threads, default_voice=cfg["default_voice"])
    if engine_name == "piper_bn":
        return create_engine("piper_bn", speaker_id=cfg["speaker_id"])
    if engine_name == "piper_en":
        return create_engine("piper_en")
    if engine_name == "mms_tts_bn":
        return create_engine("mms_tts_bn", seed=cfg["seed"], device="cpu")
    if engine_name == "mms_tts_eng":
        return create_engine("mms_tts_eng", seed=cfg["seed"], device="cpu")
    raise ValueError(f"Unknown TTS engine: {engine_name}")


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
        "median_ms": round(
            ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2, 3
        ),
        "mean_ms": round(sum(ordered) / n, 3),
        "p95_ms": round(p95, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
        "rtf_median": round(
            rtfs_sorted[len(rtfs_sorted) // 2]
            if len(rtfs_sorted) % 2
            else (rtfs_sorted[len(rtfs_sorted) // 2 - 1] + rtfs_sorted[len(rtfs_sorted) // 2]) / 2,
            4,
        )
        if rtfs_sorted
        else None,
        "rtf_mean": round(sum(rtfs) / len(rtfs), 4) if rtfs else None,
        "total_audio_s": round(total_audio_s, 2),
        "total_latency_s": round(total_lat_s, 2),
        "audio_seconds_per_wall_second": round(total_audio_s / total_lat_s, 3)
        if total_lat_s > 0
        else None,
    }


def summarize_audio(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in rows if row.get("status") == "ok"]
    if not ok:
        return {"count": 0}
    stats = [row["audio_stats"] for row in ok]
    durations = [float(row["audio_duration_s"]) for row in ok]
    peaks = [float(s["peak"]) for s in stats]
    rms = [float(s["rms"]) for s in stats]
    clipping = [float(s["clipping_fraction"]) for s in stats]
    silence = [float(s["silence_fraction"]) for s in stats]
    ordered = sorted(durations)
    n = len(ordered)
    return {
        "count": n,
        "sample_rates": sorted({int(row["sample_rate"]) for row in ok}),
        "duration_s_median": round(
            ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2, 3
        ),
        "duration_s_mean": round(sum(durations) / n, 3),
        "duration_s_min": round(min(durations), 3),
        "duration_s_max": round(max(durations), 3),
        "total_audio_s": round(sum(durations), 2),
        "peak_max": round(max(peaks), 4),
        "peak_mean": round(sum(peaks) / n, 4),
        "rms_mean": round(sum(rms) / n, 4),
        "rms_min": round(min(rms), 5),
        "clipping_fraction_max": round(max(clipping), 6),
        "clipping_clips": sum(1 for c in clipping if c > 0),
        "silence_fraction_mean": round(sum(silence) / n, 4),
        "silence_fraction_max": round(max(silence), 4),
        "near_silent_clips": sum(1 for r in rms if r < 1e-3),
    }


class _SignallingEngine:
    """Transparent engine proxy that signals right before a synthesis call starts."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self.name = getattr(engine, "name", "engine")
        self.started = threading.Event()

    def synthesize(self, text: str, **kwargs: Any) -> Any:
        self.started.set()
        return self._engine.synthesize(text, **kwargs)


def _stream_state(stream: Any) -> dict[str, Any]:
    return {"stats": stream.stats.to_dict()}


def run_probes(engine: Any, args: argparse.Namespace, process: psutil.Process) -> dict[str, Any]:
    """Streaming timing and interruption probes (best effort, errors recorded)."""
    service = TTSService(engine, max_chunk_chars=args.probe_chunk_chars, default_language="bn")
    probes: dict[str, Any] = {
        "phase": "phase6_tts_probes",
        "engine": engine.name,
        "engine_info": engine.info(),
        "texts": {
            "streaming": PROBE_STREAM_TEXT,
            "in_flight_cancel": PROBE_LONG_TEXT,
        },
        "probe_chunk_chars": args.probe_chunk_chars,
        "streaming": {},
        "interruption": {},
        "cpu_peak_rss_mb": None,
    }
    peak_rss = process.memory_info().rss / (1024 * 1024)

    # 1) Non-cancelled streaming of a 3-sentence mixed passage.
    try:
        stream = service.stream(PROBE_STREAM_TEXT, language="bn")
        t0 = time.perf_counter()
        chunks: list[dict[str, Any]] = []
        for chunk in stream:
            record = chunk.to_dict()
            record["synthesis_ms"] = round(chunk.synthesis_ms, 3)
            chunks.append(record)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        probes["streaming"] = {
            "status": "ok",
            "chunks": chunks,
            "stats": stream.stats.to_dict(),
            "wall_ms": wall_ms,
        }
    except Exception as exc:  # noqa: BLE001 - record engine/script limitation
        probes["streaming"] = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        }

    # 2a) Cancel before the first chunk is requested (user interrupts immediately).
    try:
        stream = service.stream(PROBE_STREAM_TEXT, language="bn")
        stream.cancel()
        t0 = time.perf_counter()
        chunks = []
        _ = list(stream)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        probes["interruption"]["precancel"] = {
            "status": "ok",
            "chunks_yielded": len(chunks),
            "wall_ms": wall_ms,
            **_stream_state(stream),
        }
    except Exception as exc:  # noqa: BLE001
        probes["interruption"]["precancel"] = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        }

    # 2b) Barge-in after the first chunk has been played to the user.
    try:
        stream = service.stream(PROBE_STREAM_TEXT, language="bn")
        t0 = time.perf_counter()
        chunks = []
        first_chunk_ms: float | None = None
        for i, chunk in enumerate(stream):
            chunks.append(chunk.to_dict())
            if i == 0:
                first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                stream.cancel()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        probes["interruption"]["after_first_chunk"] = {
            "status": "ok",
            "chunks_yielded": len(chunks),
            "first_chunk_ms": first_chunk_ms,
            "wall_ms": wall_ms,
            **_stream_state(stream),
        }
    except Exception as exc:  # noqa: BLE001
        probes["interruption"]["after_first_chunk"] = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        }

    # 2c) Cancel while one synthesis call is in flight (single long sentence chunk).
    proxy = _SignallingEngine(engine)
    long_service = TTSService(proxy, max_chunk_chars=400, default_language="bn")
    try:
        stream = long_service.stream(PROBE_LONG_TEXT, language="bn")
        chunks = []
        errors: list[BaseException] = []

        def consume() -> None:
            try:
                chunks.extend(stream)
            except Exception as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        worker = threading.Thread(target=consume, daemon=True)
        worker.start()
        started = proxy.started.wait(timeout=10.0)
        if not started:
            stream.cancel()
            worker.join(timeout=10.0)
            probes["interruption"]["in_flight_cancel"] = {
                "status": "error",
                "error_type": "NoSynthesisStarted",
                "error": "synthesis did not start within 10 s",
                "worker_alive": worker.is_alive(),
            }
        else:
            cancel_t0 = time.perf_counter()
            stream.cancel()
            worker.join(timeout=15.0)
            wall_cancel_ms = round((time.perf_counter() - cancel_t0) * 1000.0, 3)
            record = {
                "status": "ok" if not errors else "error",
                "chunks_yielded": len(chunks),
                "wall_cancel_ms": wall_cancel_ms,
                "worker_alive": worker.is_alive(),
                **_stream_state(stream),
            }
            stats = stream.stats
            record["hit_in_flight"] = bool(stats.discarded_after_cancel > 0)
            if errors:
                record["error_type"] = type(errors[0]).__name__
                record["error"] = str(errors[0])[:300]
            probes["interruption"]["in_flight_cancel"] = record
    except Exception as exc:  # noqa: BLE001
        probes["interruption"]["in_flight_cancel"] = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:300],
        }

    peak_rss = max(peak_rss, process.memory_info().rss / (1024 * 1024))
    probes["cpu_peak_rss_mb"] = round(peak_rss, 1)
    probes["config"] = {
        "engine": engine.name,
        "probe_chunk_chars": args.probe_chunk_chars,
        "probe_long_max_chars": 400,
        "threads": args.threads,
        "speed": 1.0,
    }
    return probes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", action="append", choices=ENGINES, help="engine(s); repeatable")
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS), help="dataset(s); repeatable")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--phrase-dir", type=Path, default=DEFAULT_PHRASE_DIR)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (all engines)")
    parser.add_argument("--probe-chunk-chars", type=int, default=40)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    engines = args.engine or list(ENGINES)
    datasets = args.dataset or list(DATASETS)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "audio").mkdir(exist_ok=True)
    process = psutil.Process()
    suffix = f"_{args.tag}" if args.tag else ""

    manifest, prompt_sets = load_prompt_sets(args.phrase_dir, datasets)
    manifest_path = args.out_dir / f"manifest_tts_eval{suffix}.json"
    manifest_payload = {
        "phase": "phase6_tts",
        "note": "Synthetic seed-phrase prompts only; not human speech and not a benchmark.",
        "text_normalization": TEXT_NORMALIZATION,
        "sets": prompt_sets,
        "rows": [row for ds in datasets for row in manifest[ds]],
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for engine_name in engines:
        cfg = engine_config(engine_name, args)
        t_load = time.perf_counter()
        engine = make_engine(engine_name, args)
        engine.load()
        load_wall_s = round(time.perf_counter() - t_load, 3)
        if not args.no_warmup:
            warm_text = "Hello" if engine_name in ("piper_en", "mms_tts_eng") else "হ্যালো"
            try:
                engine.synthesize(warm_text, language="en" if engine_name in ("piper_en", "mms_tts_eng") else "bn")
            except Exception as exc:  # noqa: BLE001 - warm-up is best effort
                print(f"[{engine_name}] warm-up failed (ignored): {type(exc).__name__}: {exc}", flush=True)
        engine_peak_rss = process.memory_info().rss / (1024 * 1024)

        for ds in datasets:
            spec = DATASETS[ds]
            rows = manifest[ds]
            selection = [row["sample_id"] for row in rows]
            ds_cfg = {
                **cfg,
                "language": spec["language"],
                "text_normalization": TEXT_NORMALIZATION,
                "prompt_manifest": manifest_path.name,
            }
            cfg_sig = config_signature(engine_name, ds, ds_cfg, selection)
            preds_path = args.out_dir / f"preds_tts_{engine_name}_{ds}{suffix}.jsonl"
            metrics_path = args.out_dir / f"metrics_tts_{engine_name}_{ds}{suffix}.json"
            audio_dir = args.out_dir / "audio" / engine_name / ds
            audio_dir.mkdir(parents=True, exist_ok=True)

            existing: dict[str, dict[str, Any]] = {}
            if preds_path.is_file() and not args.no_resume:
                for line in preds_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("config_signature") != cfg_sig:
                        continue
                    audio_rel = row.get("audio_file")
                    if row.get("status") == "ok" and audio_rel and not (args.out_dir / audio_rel).is_file():
                        continue
                    existing[str(row["sample_id"])] = row
                mode = "resumed" if existing else "overwrite"
            else:
                mode = "overwrite"
            if mode == "overwrite":
                if preds_path.is_file():
                    preds_path.unlink()
                for old in audio_dir.glob("*.wav"):
                    old.unlink()

            t_wall = time.perf_counter()
            ds_peak_rss = process.memory_info().rss / (1024 * 1024)
            collected: dict[str, dict[str, Any]] = {}
            with preds_path.open("a", encoding="utf-8") as handle:
                for idx, item in enumerate(rows, start=1):
                    sid = str(item["sample_id"])
                    if sid in existing:
                        collected[sid] = existing[sid]
                        continue
                    t0 = time.perf_counter()
                    try:
                        result = engine.synthesize(
                            item["text"], language=item["language"], speed=1.0
                        )
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        audio_rel = f"audio/{engine_name}/{ds}/{sid}.wav"
                        audio_path = args.out_dir / audio_rel
                        sf.write(
                            audio_path,
                            np.asarray(result.audio, dtype=np.float32),
                            int(result.sample_rate),
                            subtype="PCM_16",
                        )
                        stats = audio_stats(result.audio, result.sample_rate)
                        row: dict[str, Any] = {
                            "sample_id": sid,
                            "dataset": ds,
                            "language": item["language"],
                            "reference": item["text"],
                            "engine": engine_name,
                            "voice": result.voice,
                            "status": "ok",
                            "sample_rate": int(result.sample_rate),
                            "samples": len(result.audio),
                            "audio_duration_s": round(result.audio_duration_s, 4),
                            "latency_ms": round(float(result.latency_ms), 3),
                            "wall_ms": round(wall_ms, 3),
                            "rtf": round(float(result.latency_ms) / 1000.0 / max(result.audio_duration_s, 1e-9), 5),
                            "audio_file": audio_rel,
                            "audio_file_bytes": audio_path.stat().st_size,
                            "audio_stats": stats,
                            "meta": result.meta,
                            "config_signature": cfg_sig,
                        }
                    except Exception as exc:  # noqa: BLE001 - record unsupported script/text
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "sample_id": sid,
                            "dataset": ds,
                            "language": item["language"],
                            "reference": item["text"],
                            "engine": engine_name,
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                            "wall_ms": round(wall_ms, 3),
                            "config_signature": cfg_sig,
                        }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    collected[sid] = row
                    ds_peak_rss = max(ds_peak_rss, process.memory_info().rss / (1024 * 1024))
                    if idx % 25 == 0 or idx == len(rows):
                        elapsed = time.perf_counter() - t_wall
                        print(
                            f"[{engine_name}/{ds}] {idx}/{len(rows)} ({mode}; {elapsed:.1f}s wall)",
                            flush=True,
                        )

            ordered_rows = [collected[row["sample_id"]] for row in rows]
            ok_rows = [row for row in ordered_rows if row["status"] == "ok"]
            error_rows = [row for row in ordered_rows if row["status"] != "ok"]
            error_types: dict[str, int] = {}
            for row in error_rows:
                key = str(row.get("error_type", "Error"))
                error_types[key] = error_types.get(key, 0) + 1
            latency = latency_stats(
                [float(row["latency_ms"]) for row in ok_rows],
                [float(row["audio_duration_s"]) for row in ok_rows],
            )
            audio_summary = summarize_audio(ordered_rows)
            try:
                engine_info = engine.info()
            except Exception:  # noqa: BLE001
                engine_info = {"engine": engine_name}
            out = {
                "phase": "phase6_tts",
                "engine": engine_name,
                "engine_info": engine_info,
                "dataset": ds,
                "dataset_description": spec["description"],
                "language": spec["language"],
                "prompt_manifest": str(manifest_path),
                "sampling": {
                    "available": len(rows),
                    "selected": len(rows),
                    "selection": selection,
                },
                "config": {
                    **ds_cfg,
                    "config_signature": cfg_sig,
                    "model_load_wall_s": load_wall_s,
                    "device": "cpu",
                },
                "text_normalization": TEXT_NORMALIZATION,
                "metrics": {
                    "num_phrases": len(rows),
                    "num_success": len(ok_rows),
                    "num_errors": len(error_rows),
                    "error_rate": round(len(error_rows) / len(rows), 4) if rows else None,
                    "error_types": error_types,
                    "error_examples": [
                        {
                            "sample_id": row["sample_id"],
                            "text": row["reference"],
                            "error_type": row.get("error_type"),
                            "error": row.get("error"),
                        }
                        for row in error_rows[:5]
                    ],
                },
                "latency": latency,
                "audio": audio_summary,
                "cpu_peak_rss_mb": round(ds_peak_rss, 1),
                "gpu_memory": None,
                "gpu_note": "All Phase 6 TTS engines run on CPU; GPU stayed free (no CUDA context created).",
                "predictions_file": str(preds_path),
                "audio_dir": str(audio_dir),
                "wall_time_s": round(time.perf_counter() - t_wall, 2),
                "resumed_predictions": len(existing),
                "tag": args.tag,
                "notes": {
                    "evaluation_type": "synthetic seed-phrase prompts; objective signal/latency metrics only; "
                    "no MOS or native-listener naturalness rating",
                    "engine": {
                        "shobdo_voice": "muhib-karim/shobdo Voice v2 Pro INT8 ONNX (24 kHz, Apache-2.0); "
                        "Bangla-native G2P for Bengali + English; default voice bd_female",
                        "piper_bn": "rhasspy/piper-voices bn_BD-google-medium ONNX (22.05 kHz, 16 speakers, "
                        "Piper 1.9.3 / piper-tts); speaker_id 0; espeak-ng phonemisation",
                        "piper_en": "rhasspy/piper-voices en_US-lessac-medium ONNX (22.05 kHz, 1 speaker); "
                        "espeak-ng phonemisation",
                        "mms_tts_bn": "facebook/mms-tts-ben VITS via Transformers 5.27.1 (16 kHz, CC-BY-NC-4.0); "
                        "single Bengali-script model; English input errors; fixed torch seed 0 per call",
                        "mms_tts_eng": "facebook/mms-tts-eng VITS via Transformers 5.27.1 (16 kHz, CC-BY-NC-4.0); "
                        "single English-script model; Bengali input errors; fixed torch seed 0 per call",
                    }[engine_name],
                },
            }
            metrics_path.write_text(
                json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[{engine_name}/{ds}] n={len(rows)} ok={len(ok_rows)} err={len(error_rows)} "
                f"median_lat={latency.get('median_ms')}ms rtf={latency.get('rtf_median')} "
                f"dur={audio_summary.get('duration_s_mean')}s -> {metrics_path.name}",
                flush=True,
            )

        if not args.skip_probes:
            probes = run_probes(engine, args, process)
            probes_path = args.out_dir / f"metrics_tts_{engine_name}_probes{suffix}.json"
            probes_path.write_text(
                json.dumps(probes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            first = probes.get("streaming", {}).get("stats", {}).get("first_chunk_ms")
            print(
                f"[{engine_name}/probes] streaming={probes['streaming'].get('status')} "
                f"first_chunk={first}ms -> {probes_path.name}",
                flush=True,
            )

        print(
            f"[{engine_name}] done; engine peak RSS >= {round(engine_peak_rss, 1)} MB",
            flush=True,
        )
        del engine
        gc.collect()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
