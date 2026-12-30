#!/usr/bin/env python3
"""Aggregate Phase 6 TTS metrics into phase6_summary.json / phase6_summary.md.

Reads from /mnt/supervision-ai/experiments/phase6:
  - metrics_tts_<engine>_<dataset>.json      (synthesis latency, audio stats, errors)
  - metrics_tts_<engine>_probes.json         (streaming + interruption probes)
  - metrics_roundtrip_<engine>_<dataset>.json (ASR round-trip intelligibility proxy)
  - preds_roundtrip_<engine>_<dataset>.jsonl  (for per-utterance WER + examples)
  - preds_tts_<engine>_<dataset>.jsonl + audio files (completeness checks)

Usage:
    uv run python ai-research/evaluation/analyze_phase6_results.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.asr import evaluate_asr_pairs

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase6")
ENGINES = ("shobdo_voice", "piper_bn", "piper_en", "mms_tts_bn", "mms_tts_eng")
DATASETS = ("bn", "en", "mix")
ENGINE_LABELS = {
    "shobdo_voice": "Shobdo Voice v2 Pro INT8",
    "piper_bn": "Piper bn_BD-google-medium",
    "piper_en": "Piper en_US-lessac-medium",
    "mms_tts_bn": "MMS-TTS Bengali (VITS)",
    "mms_tts_eng": "MMS-TTS English (VITS)",
}
DATASET_LABELS = {
    "bn": "Bengali (63 phrases)",
    "en": "English (59 phrases)",
    "mix": "Mixed bn+en (40 phrases)",
}


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.{digits}f}%"


def num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def model_size_mb(info: dict[str, Any]) -> str:
    for key in ("model_size_mb", "model_file_mb"):
        if info.get(key) is not None:
            return f"{float(info[key]):.1f} MB"
    return "—"


def compact_tts(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "engine": m["engine"],
        "dataset": m["dataset"],
        "language": m.get("language"),
        "engine_info": m.get("engine_info", {}),
        "config": m.get("config", {}),
        "metrics": m.get("metrics", {}),
        "latency": m.get("latency", {}),
        "audio": m.get("audio", {}),
        "cpu_peak_rss_mb": m.get("cpu_peak_rss_mb"),
        "gpu_memory": m.get("gpu_memory"),
        "gpu_note": m.get("gpu_note"),
        "predictions_file": m.get("predictions_file"),
        "audio_dir": m.get("audio_dir"),
        "wall_time_s": m.get("wall_time_s"),
        "resumed_predictions": m.get("resumed_predictions"),
    }


def compact_roundtrip(m: dict[str, Any], preds_path: Path) -> dict[str, Any]:
    rows = read_jsonl(preds_path)
    per_wer: list[float] = []
    examples: list[dict[str, Any]] = []
    for row in rows:
        ref = str(row.get("reference", ""))
        pred = str(row.get("prediction", ""))
        one = evaluate_asr_pairs([(ref, pred)])
        wer = float(one["micro_wer"] or 0.0)
        per_wer.append(wer)
        if one["exact_match_rate"] != 1.0:
            examples.append(
                {
                    "sample_id": row.get("sample_id"),
                    "reference": ref,
                    "prediction": pred,
                    "wer": round(wer, 4),
                    "status": row.get("status"),
                }
            )
    per_wer.sort()
    n = len(per_wer)
    if n:
        def quantile(q: float) -> float:
            idx = min(n - 1, max(0, math.ceil(q * n) - 1))
            return round(per_wer[idx], 4)

        percentiles = {
            "median": quantile(0.5),
            "p75": quantile(0.75),
            "p90": quantile(0.90),
            "p95": quantile(0.95),
            "max": round(per_wer[-1], 4),
        }
    else:
        percentiles = {}
    examples.sort(key=lambda e: (-float(e["wer"]), str(e["sample_id"])))
    return {
        "tts_engine": m["tts_engine"],
        "dataset": m["dataset"],
        "asr_engine": m["asr_engine"],
        "asr_engine_info": m.get("asr_engine_info", {}),
        "asr_config": m.get("asr_config", {}),
        "tts_config_signature": m.get("tts_config_signature"),
        "counts": m.get("counts", {}),
        "metrics": m.get("metrics", {}),
        "asr_latency": m.get("asr_latency", {}),
        "per_utt_wer": percentiles,
        "worst_examples": examples[:5],
        "predictions_file": str(preds_path),
        "wall_time_s": m.get("wall_time_s"),
    }


def compact_probes(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "engine": m["engine"],
        "engine_info": m.get("engine_info", {}),
        "texts": m.get("texts", {}),
        "probe_chunk_chars": m.get("probe_chunk_chars"),
        "streaming": m.get("streaming", {}),
        "interruption": m.get("interruption", {}),
        "cpu_peak_rss_mb": m.get("cpu_peak_rss_mb"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    summary: dict[str, Any] = {
        "phase": "phase6_tts",
        "scope": (
            "Objective local measurements on synthetic Bengali/English/mixed seed phrases: "
            "latency/RTF, CPU RSS, basic signal stats, script error rates, streaming/barge-in "
            "timing, and ASR round-trip intelligibility proxy. No MOS or native-listener "
            "naturalness evaluation; no cloud TTS call; no real phone playback/audio-route test."
        ),
        "engines": list(ENGINES),
        "datasets": {ds: DATASET_LABELS[ds] for ds in DATASETS},
        "tts": {},
        "roundtrip": {},
        "probes": {},
        "best": {},
        "verification": {},
        "missing": [],
        "not_evaluated": [],
    }

    for engine in ENGINES:
        for ds in DATASETS:
            tts_path = args.out_dir / f"metrics_tts_{engine}_{ds}.json"
            rt_path = args.out_dir / f"metrics_roundtrip_{engine}_{ds}.json"
            rt_preds = args.out_dir / f"preds_roundtrip_{engine}_{ds}.jsonl"
            tts = load_json(tts_path)
            rt = load_json(rt_path)
            if tts and tts.get("phase") == "phase6_tts":
                summary["tts"].setdefault(engine, {})[ds] = compact_tts(tts)
            else:
                summary["missing"].append(f"tts:{engine}/{ds}")
            if rt and rt.get("phase") == "phase6_tts_roundtrip":
                summary["roundtrip"].setdefault(engine, {})[ds] = compact_roundtrip(rt, rt_preds)
            elif tts and tts.get("phase") == "phase6_tts" and not tts.get("metrics", {}).get("num_success"):
                # No successful audio clip -> round-trip is intentionally not applicable.
                summary["not_evaluated"].append(
                    f"roundtrip:{engine}/{ds} (0 successful TTS clips)"
                )
            else:
                summary["missing"].append(f"roundtrip:{engine}/{ds}")
        probes = load_json(args.out_dir / f"metrics_tts_{engine}_probes.json")
        if probes and probes.get("phase") == "phase6_tts_probes":
            summary["probes"][engine] = compact_probes(probes)
        else:
            summary["missing"].append(f"probes:{engine}")

    # Best-engine selections require full prompt coverage on that dataset (error_rate == 0).
    def full_coverage_tts(ds: str) -> dict[str, dict[str, Any]]:
        return {
            engine: entry
            for engine, by_ds in summary["tts"].items()
            if (entry := by_ds.get(ds)) and entry["metrics"].get("num_errors", 1) == 0
        }

    def full_coverage_rt(ds: str) -> dict[str, dict[str, Any]]:
        return {
            engine: entry
            for engine, by_ds in summary["roundtrip"].items()
            if (entry := by_ds.get(ds))
            and entry["metrics"].get("num_samples", 0) > 0
            and summary["tts"].get(engine, {}).get(ds, {}).get("metrics", {}).get("num_errors", 1) == 0
        }

    for ds in DATASETS:
        tts_entries = full_coverage_tts(ds)
        rt_entries = full_coverage_rt(ds)
        if tts_entries:
            summary["best"][f"{ds}_lowest_median_rtf_engine"] = min(
                tts_entries, key=lambda e: float(tts_entries[e]["latency"].get("rtf_median", 1e9))
            )
            summary["best"][f"{ds}_lowest_median_latency_engine"] = min(
                tts_entries, key=lambda e: float(tts_entries[e]["latency"].get("median_ms", 1e9))
            )
            summary["best"][f"{ds}_smallest_peak_rss_engine"] = min(
                tts_entries, key=lambda e: float(tts_entries[e].get("cpu_peak_rss_mb") or 1e9)
            )
        if rt_entries:
            summary["best"][f"{ds}_best_roundtrip_wer_engine"] = min(
                rt_entries, key=lambda e: float(rt_entries[e]["metrics"].get("micro_wer", 1e9))
            )
    streaming_ok = {
        engine: entry["streaming"]
        for engine, entry in summary["probes"].items()
        if entry["streaming"].get("status") == "ok"
    }
    if streaming_ok:
        summary["best"]["lowest_first_chunk_engine"] = min(
            streaming_ok,
            key=lambda e: float(streaming_ok[e].get("stats", {}).get("first_chunk_ms", 1e9)),
        )

    # Verification: files, rows, audio and JSON integrity.
    expected_tts_rows = expected_roundtrip_rows = 0
    tts_ok_rows = tts_error_rows = 0
    rt_rows_total = rt_asr_error_rows = 0
    missing_audio: list[str] = []
    bad_json: list[str] = []
    json_checked = 0
    tts_sig_mismatches = 0
    rt_sig_mismatches = 0
    rt_tts_sig_mismatches = 0
    prompt_manifest_rows = 0
    wav_files = list((args.out_dir / "audio").rglob("*.wav"))
    for path in sorted(args.out_dir.glob("*.json")):
        json_checked += 1
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            bad_json.append(path.name)
    manifest_path = args.out_dir / "manifest_tts_eval.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        prompt_manifest_rows = len(manifest.get("rows", [])) if manifest else 0
    for engine in ENGINES:
        for ds in DATASETS:
            tts_metrics = load_json(args.out_dir / f"metrics_tts_{engine}_{ds}.json") or {}
            tts_sig = (tts_metrics.get("config") or {}).get("config_signature")
            tts_preds = args.out_dir / f"preds_tts_{engine}_{ds}.jsonl"
            rows = read_jsonl(tts_preds)
            expected_tts_rows += len(rows)
            for row in rows:
                if row.get("config_signature") != tts_sig:
                    tts_sig_mismatches += 1
                if row.get("status") == "ok":
                    tts_ok_rows += 1
                    audio_rel = row.get("audio_file")
                    if not audio_rel or not (args.out_dir / audio_rel).is_file():
                        missing_audio.append(f"{engine}/{ds}/{row.get('sample_id')}")
                else:
                    tts_error_rows += 1
            rt_metrics = load_json(args.out_dir / f"metrics_roundtrip_{engine}_{ds}.json")
            rt_rows = read_jsonl(args.out_dir / f"preds_roundtrip_{engine}_{ds}.jsonl")
            rt_rows_total += len(rt_rows)
            rt_asr_error_rows += sum(1 for row in rt_rows if row.get("status") != "ok")
            expected_roundtrip_rows += sum(1 for row in rows if row.get("status") == "ok")
            if rt_metrics:
                rt_sig = rt_metrics.get("config_signature")
                if rt_metrics.get("tts_config_signature") != tts_sig:
                    rt_tts_sig_mismatches += 1
                rt_sig_mismatches += sum(1 for row in rt_rows if row.get("config_signature") != rt_sig)
    summary["verification"] = {
        "tts_metric_files": sum(1 for p in args.out_dir.glob("metrics_tts_*_*.json") if not p.stem.endswith("_probes")),
        "probe_files": len(list(args.out_dir.glob("metrics_tts_*_probes.json"))),
        "roundtrip_metric_files": len(list(args.out_dir.glob("metrics_roundtrip_*.json"))),
        "tts_prediction_rows": expected_tts_rows,
        "tts_ok_rows": tts_ok_rows,
        "tts_error_rows": tts_error_rows,
        "wav_files_on_disk": len(wav_files),
        "missing_audio_rows": len(missing_audio),
        "roundtrip_prediction_rows": rt_rows_total,
        "roundtrip_expected_rows": expected_roundtrip_rows,
        "roundtrip_asr_error_rows": rt_asr_error_rows,
        "json_files_checked": json_checked,
        "bad_json_files": bad_json,
        "prompt_manifest_rows": prompt_manifest_rows,
        "tts_preds_config_signature_mismatches": tts_sig_mismatches,
        "roundtrip_preds_config_signature_mismatches": rt_sig_mismatches,
        "roundtrip_tts_signature_mismatches": rt_tts_sig_mismatches,
        "missing": summary["missing"],
        "not_evaluated": summary["not_evaluated"],
    }

    (args.out_dir / "phase6_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md: list[str] = [
        "# Phase 6 TTS evaluation summary (generated)",
        "",
        "Generated by `ai-research/evaluation/analyze_phase6_results.py` from",
        "`/mnt/supervision-ai/experiments/phase6/metrics_*.json`.",
        "",
        "**Scope:** all numbers are measured locally on this PC (6-core CPU, 15 GB RAM,",
        "GTX 1050 Ti kept free). Engine CPU-first; GPU process memory is 0 / not created.",
        "Prompts are synthetic seed phrases, not human speech; latency = engine synthesis",
        "call time (excludes Python/host overhead, see wall_ms in predictions).",
        "**No naturalness/MOS evaluation was performed** and no cloud TTS was called.",
        "",
        "## 1. Synthesis coverage and script errors",
        "",
    ]
    rows_md: list[list[str]] = []
    for engine in ENGINES:
        for ds in DATASETS:
            entry = summary["tts"].get(engine, {}).get(ds)
            if not entry:
                rows_md.append([ENGINE_LABELS[engine], ds, "MISSING", "—", "—"])
                continue
            m = entry["metrics"]
            err_types = ", ".join(f"{k}×{v}" for k, v in sorted(m.get("error_types", {}).items())) or "—"
            rows_md.append(
                [
                    ENGINE_LABELS[engine],
                    ds,
                    f"{m['num_success']}/{m['num_phrases']}",
                    pct(m.get("error_rate")),
                    err_types,
                ]
            )
    md.extend(table(["Engine", "Set", "OK/Total", "Error rate", "Error types"], rows_md))

    md.extend(
        [
            "",
            "## 2. Synthesis latency, throughput and resources",
            "",
        ]
    )
    rows_md = []
    for engine in ENGINES:
        for ds in DATASETS:
            entry = summary["tts"].get(engine, {}).get(ds)
            if not entry or not entry["latency"].get("num_samples"):
                rows_md.append([ENGINE_LABELS[engine], ds] + ["—"] * 8)
                continue
            lat = entry["latency"]
            info = entry["engine_info"]
            load_s = entry["config"].get("model_load_wall_s")
            rows_md.append(
                [
                    ENGINE_LABELS[engine],
                    ds,
                    model_size_mb(info),
                    num(load_s, 2),
                    ms(lat.get("median_ms")),
                    ms(lat.get("p95_ms")),
                    num(lat.get("rtf_median"), 3),
                    num(lat.get("rtf_mean"), 3),
                    num(lat.get("audio_seconds_per_wall_second"), 1),
                    f"{float(entry.get('cpu_peak_rss_mb') or 0):.0f}",
                ]
            )
    md.extend(
        table(
            [
                "Engine",
                "Set",
                "Model",
                "Load s",
                "Median ms",
                "p95 ms",
                "Median RTF",
                "Mean RTF",
                "Audio s / wall s",
                "Peak RSS MB",
            ],
            rows_md,
        )
    )
    md.extend(
        [
            "",
            "RTF = synthesis latency / synthesized audio duration (lower is faster; <1 is faster",
            "than real time). Peak RSS is per-engine process high-water mark (one engine per process).",
            "",
            "## 3. Objective audio signal stats (not perceptual quality)",
            "",
        ]
    )
    rows_md = []
    for engine in ENGINES:
        for ds in DATASETS:
            entry = summary["tts"].get(engine, {}).get(ds)
            audio = (entry or {}).get("audio") or {}
            if not audio.get("count"):
                rows_md.append([ENGINE_LABELS[engine], ds, "0", "—", "—", "—", "—", "—", "—", "—"])
                continue
            rows_md.append(
                [
                    ENGINE_LABELS[engine],
                    ds,
                    str(audio["count"]),
                    ",".join(str(sr) for sr in audio["sample_rates"]),
                    num(audio.get("duration_s_mean"), 2),
                    f"{num(audio.get('duration_s_min'), 2)}–{num(audio.get('duration_s_max'), 2)}",
                    num(audio.get("peak_max"), 3),
                    num(audio.get("rms_mean"), 4),
                    num(audio.get("clipping_fraction_max"), 4),
                    num(audio.get("silence_fraction_mean"), 3),
                ]
            )
    md.extend(
        table(
            [
                "Engine",
                "Set",
                "Clips",
                "SR",
                "Dur mean s",
                "Dur min–max s",
                "Peak max",
                "RMS mean",
                "Clip frac max",
                "Silence mean",
            ],
            rows_md,
        )
    )
    md.extend(
        [
            "",
            "Objective stats only: they can detect clipping/silence/sample-rate anomalies but say",
            "nothing about pronunciation correctness, naturalness or speaker similarity.",
            "",
            "## 4. ASR round-trip intelligibility proxy (NOT naturalness/MOS)",
            "",
            "Round-trip = synthesize prompt -> transcribe with local Phase 5 ASR -> WER/CER vs prompt.",
            "bn/mix use `bangla_zipformer`; en uses `whisper_small` (GPU INT8). TTS error clips are",
            "excluded from WER/CER (they are counted in §1). The mixed set is confounded: Phase 5",
            "showed local ASR cannot transcribe code-mixed English inserts in Bengali speech; treat",
            "mixed round-trip numbers as a pipeline sanity check, not as a TTS clarity verdict.",
            "",
        ]
    )
    rows_md = []
    for engine in ENGINES:
        for ds in DATASETS:
            entry = summary["roundtrip"].get(engine, {}).get(ds)
            if not entry:
                rows_md.append([ENGINE_LABELS[engine], ds, "MISSING"] + ["—"] * 10)
                continue
            m = entry["metrics"]
            counts = entry["counts"]
            pu = entry.get("per_utt_wer") or {}
            rows_md.append(
                [
                    ENGINE_LABELS[engine],
                    ds,
                    entry["asr_engine"],
                    str(counts.get("num_evaluated", 0)),
                    str(counts.get("num_tts_errors", 0)),
                    pct(m.get("micro_wer")),
                    pct(m.get("macro_wer")),
                    pct(m.get("micro_cer")),
                    pct(m.get("macro_cer")),
                    pct(m.get("exact_match_rate")),
                    pct(m.get("empty_prediction_rate")),
                    f"{pct(pu.get('median'))} / {pct(pu.get('p90'))} / {pct(pu.get('max'))}",
                ]
            )
    md.extend(
        table(
            [
                "TTS engine",
                "Set",
                "ASR engine",
                "Eval n",
                "TTS err",
                "micro WER",
                "macro WER",
                "micro CER",
                "macro CER",
                "exact",
                "empty",
                "per-utt WER med/p90/max",
            ],
            rows_md,
        )
    )
    md.extend(["", "### Worst round-trip examples (up to 2 per engine/set; illustrative, not cherry-picked for success)", ""])
    for ds in DATASETS:
        rows_md = []
        for engine in ENGINES:
            entry = summary["roundtrip"].get(engine, {}).get(ds)
            if not entry:
                continue
            for ex in entry.get("worst_examples", [])[:2]:
                rows_md.append(
                    [
                        ENGINE_LABELS[engine],
                        str(ex["sample_id"]),
                        str(ex["reference"]).replace("|", "\\|"),
                        str(ex["prediction"]).replace("|", "\\|"),
                        pct(ex["wer"]),
                    ]
                )
        if rows_md:
            md.extend([f"**Set `{ds}`**", ""])
            md.extend(table(["TTS engine", "ID", "Prompt", "ASR transcription", "WER"], rows_md))
            md.append("")

    md.extend(
        [
            "## 5. Streaming and interruption (barge-in) probes",
            "",
            "Probe text: 3-sentence mixed passage split with `max_chunk_chars=40`; in-flight",
            "cancel uses a single long sentence chunk (`max_chunk_chars=400`) and requests",
            "cancellation right after synthesis starts. A single neural synthesis call cannot be",
            "preempted, so in-flight cancel latency is bounded by one chunk's synthesis time;",
            "in-flight cancellation discards the in-progress chunk (no audio yielded).",
            "",
        ]
    )
    rows_md = []
    for engine in ENGINES:
        p = summary["probes"].get(engine)
        if not p:
            rows_md.append([ENGINE_LABELS[engine], "MISSING"] + ["—"] * 6)
            continue
        st = p["streaming"]
        stats = st.get("stats", {})
        rows_md.append(
            [
                ENGINE_LABELS[engine],
                str(st.get("status", "—")),
                str(len(st.get("chunks", []))) if st.get("status") == "ok" else "—",
                ms(stats.get("first_chunk_ms")) if st.get("status") == "ok" else "—",
                ms(stats.get("total_ms")) if st.get("status") == "ok" else "—",
                num(stats.get("audio_duration_s"), 2) if st.get("status") == "ok" else "—",
                ms(st.get("wall_ms")) if st.get("status") == "ok" else "—",
                (st.get("error") or "—")[:60],
            ]
        )
    md.extend(
        table(
            [
                "Engine",
                "Status",
                "Chunks",
                "First chunk ms",
                "Stream total ms",
                "Audio s",
                "Wall ms",
                "Error (if any)",
            ],
            rows_md,
        )
    )
    md.append("")
    rows_md = []
    for engine in ENGINES:
        p = summary["probes"].get(engine)
        if not p:
            rows_md.append([ENGINE_LABELS[engine], "MISSING"] + ["—"] * 8)
            continue
        intr = p["interruption"]
        pre = intr.get("precancel", {})
        aft = intr.get("after_first_chunk", {})
        infl = intr.get("in_flight_cancel", {})
        rows_md.append(
            [
                ENGINE_LABELS[engine],
                f"{pre.get('status', '—')}/{pre.get('stats', {}).get('chunks', '—')}",
                num(pre.get("stats", {}).get("cancel_latency_ms"), 2),
                f"{aft.get('status', '—')}/{aft.get('chunks_yielded', '—')}",
                ms(aft.get("first_chunk_ms")),
                num(aft.get("stats", {}).get("cancel_latency_ms"), 3),
                str(infl.get("status", "—")),
                str(infl.get("hit_in_flight", "—")),
                ms(infl.get("stats", {}).get("cancel_latency_ms")),
                ms(infl.get("wall_cancel_ms")),
            ]
        )
    md.extend(
        table(
            [
                "Engine",
                "Pre-cancel status/chunks",
                "Pre-cancel latency ms",
                "After-1st status/chunks",
                "After-1st first chunk ms",
                "After-1st cancel latency ms",
                "In-flight status",
                "Hit in-flight",
                "In-flight cancel latency ms",
                "In-flight wall cancel ms",
            ],
            rows_md,
        )
    )
    md.extend(
        [
            "",
            "`cancel_latency_ms` is measured by `InterruptibleStream` from `cancel()` to iterator",
            "completion; `wall_cancel_ms` adds the caller's thread join overhead. After-first-chunk",
            "cancel latency is near-zero because the next loop check stops before another synthesis",
            "call. In-flight cancel latency reflects the non-preemptible duration of one chunk call.",
            "",
            "## 6. Verification",
            "",
        ]
    )
    v = summary["verification"]
    md.extend(
        [
            f"- TTS metric files: {v['tts_metric_files']} (expected 15), probe files: {v['probe_files']} (expected 5), round-trip metric files: {v['roundtrip_metric_files']} (15 expected minus not-applicable)",
            f"- TTS prediction rows: {v['tts_prediction_rows']} ({v['tts_ok_rows']} ok, {v['tts_error_rows']} script/text errors)",
            f"- WAV files on disk: {v['wav_files_on_disk']}; ok rows missing audio: {v['missing_audio_rows']}",
            f"- Round-trip prediction rows: {v['roundtrip_prediction_rows']} (expected {v['roundtrip_expected_rows']}); ASR error rows: {v['roundtrip_asr_error_rows']}",
            f"- JSON files checked: {v['json_files_checked']}; bad JSON: {len(v['bad_json_files'])}",
            f"- Prompt manifest rows: {v['prompt_manifest_rows']}; TTS prediction signature mismatches: {v['tts_preds_config_signature_mismatches']}; round-trip signature mismatches: {v['roundtrip_preds_config_signature_mismatches']}; round-trip TTS-signature mismatches: {v['roundtrip_tts_signature_mismatches']}",
            f"- Missing metric entries: {', '.join(v['missing']) if v['missing'] else 'none'}",
            f"- Not applicable (0 successful TTS clips): {', '.join(v['not_evaluated']) if v['not_evaluated'] else 'none'}",
            "",
            "## 7. Best selections (full-coverage engines only; see caveats above)",
            "",
        ]
    )
    for key, value in summary["best"].items():
        md.append(f"- `{key}`: {value}")
    md.extend(
        [
            "",
            "Note: `mix_best_roundtrip_wer_engine` is confounded by local ASR code-mixing limits",
            "(all mixed round-trip WERs are ~78–127%); do not treat it as a naturalness ranking.",
        ]
    )
    md.append("")

    (args.out_dir / "phase6_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.out_dir / 'phase6_summary.json'}")
    print(f"wrote {args.out_dir / 'phase6_summary.md'}")
    print(f"missing={summary['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
