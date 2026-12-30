#!/usr/bin/env python3
"""Aggregate Phase 5 ASR metrics into phase5_summary.json / phase5_summary.md.

Reads every metrics_asr_<engine>_<dataset>_<condition>[_tag].json produced by
run_asr_eval.py from /mnt/supervision-ai/experiments/phase5 and emits comparison
tables for real Bengali, real/synthetic English, synthetic mixed and robustness runs.

Usage:
    uv run python ai-research/evaluation/analyze_phase5_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase5")
ENGINES = ("bangla_zipformer", "shobdo_v3_mobile", "whisper_small", "shobdo_ear")
REAL_DATASETS = ("fleurs_bn", "fleurs_en", "librispeech_dummy")
SYNTHETIC_DATASETS = ("synthetic_en_tts", "synthetic_mixed_tts")
ALL_DATASETS = REAL_DATASETS + SYNTHETIC_DATASETS
ROBUSTNESS_CONDITIONS = (
    "clean",
    "noise_20db",
    "noise_10db",
    "noise_5db",
    "noise_0db",
    "telephony",
    "low_volume",
)
ENGINE_LABELS = {
    "bangla_zipformer": "Bangla Zipformer INT8",
    "shobdo_v3_mobile": "Shobdo-ASR-v3-Mobile INT8",
    "whisper_small": "Whisper-small INT8 (baseline)",
    "shobdo_ear": "Shobdo Ear v1.3 INT8",
}


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def file_tag(stem: str, engine: str, dataset: str, condition: str) -> str:
    prefix = f"metrics_asr_{engine}_{dataset}_{condition}"
    if not stem.startswith(prefix):
        return ""
    return stem[len(prefix) :].removeprefix("_")


def compact(m: dict[str, Any], tag: str) -> dict[str, Any]:
    metrics = m["metrics"]
    latency = m.get("latency", {})
    return {
        "engine": m["engine"],
        "dataset": m["dataset"],
        "condition": m.get("condition", "clean"),
        "tag": tag,
        "engine_info": m.get("engine_info", {}),
        "dataset_license": m.get("dataset_license"),
        "dataset_real_world": m.get("dataset_real_world"),
        "dataset_synthetic": m.get("dataset_synthetic"),
        "language": m.get("language"),
        "config": m.get("config", {}),
        "requested_sample": m.get("sampling", {}).get("requested_sample"),
        "selection_seed": m.get("sampling", {}).get("seed"),
        "metrics": {
            "num_samples": int(metrics["num_samples"]),
            "micro_wer": metrics["micro_wer"],
            "macro_wer": metrics["macro_wer"],
            "micro_cer": metrics["micro_cer"],
            "macro_cer": metrics["macro_cer"],
            "exact_match_rate": metrics["exact_match_rate"],
            "empty_prediction_rate": metrics["empty_prediction_rate"],
            "total_reference_words": metrics["total_reference_words"],
            "total_reference_chars": metrics["total_reference_chars"],
            "substitutions": metrics["substitutions"],
            "insertions": metrics["insertions"],
            "deletions": metrics["deletions"],
        },
        "breakdowns": m.get("breakdowns", {}),
        "latency": latency,
        "confidence_mean": m.get("confidence_mean"),
        "gpu_memory": m.get("gpu_memory"),
        "cpu_peak_rss_mb": m.get("cpu_peak_rss_mb"),
        "model_load_wall_s": m.get("config", {}).get("model_load_wall_s"),
        "predictions_file": m.get("predictions_file"),
    }


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.2f}%"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"


def fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def model_size_mb(entry: dict[str, Any]) -> str:
    info = entry.get("engine_info", {})
    for key in ("model_size_mb", "model_file_mb"):
        if info.get(key) is not None:
            return f"{info[key]:.0f} MB"
    return "—"


def gpu_peak(entry: dict[str, Any]) -> str:
    gpu = entry.get("gpu_memory")
    if not gpu:
        return "—"
    peak = gpu.get("process_peak_mb")
    return f"{peak:.0f} MB" if peak is not None else "—"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    runs: list[dict[str, Any]] = []
    for path in sorted(args.out_dir.glob("metrics_asr_*.json")):
        m = load_json(path)
        if not m or m.get("phase") != "phase5_asr":
            continue
        tag = file_tag(path.stem, m["engine"], m["dataset"], m.get("condition", "clean"))
        runs.append(compact(m, tag))

    summary: dict[str, Any] = {
        "phase": "phase5_asr",
        "normalization": (
            "Unicode NFC; Bengali nukta canonicalisation; zero-width chars removed; "
            "Unicode punctuation/symbols deleted; casefold; whitespace collapse. "
            "WER = token Levenshtein / reference words; CER = code-point Levenshtein / "
            "reference code points (not grapheme clusters)."
        ),
        "real_world": {},
        "synthetic": {},
        "robustness": {},
        "robustness_deltas": {},
        "breakdowns_fleurs_bn": {},
        "breakdowns_fleurs_en": {},
        "best": {},
        "missing": [],
        "all_runs": len(runs),
    }

    clean_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    robustness_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        engine, dataset, condition = run["engine"], run["dataset"], run["condition"]
        requested = run["requested_sample"]
        if condition == "clean" and requested is None and run["tag"] == "":
            clean_by_key[(engine, dataset)] = run
        elif dataset == "fleurs_bn" and requested == 100 and run["tag"] in ("", "rob", "rob100"):
            robustness_by_key[(engine, condition)] = run

    for dataset in ALL_DATASETS:
        for engine in ENGINES:
            run = clean_by_key.get((engine, dataset))
            if run is None:
                summary["missing"].append(f"{engine}/{dataset}")
                continue
            bucket = "real_world" if dataset in REAL_DATASETS else "synthetic"
            summary[bucket].setdefault(dataset, {})[engine] = run
            if dataset in ("fleurs_bn", "fleurs_en"):
                summary[f"breakdowns_{dataset}"][engine] = run.get("breakdowns", {})

    for engine in ENGINES:
        conditions_present = [
            c for c in ROBUSTNESS_CONDITIONS if (engine, c) in robustness_by_key
        ]
        if not conditions_present:
            continue
        summary["robustness"][engine] = {
            c: robustness_by_key[(engine, c)] for c in conditions_present
        }
        clean = robustness_by_key.get((engine, "clean"))
        if clean:
            deltas: dict[str, dict[str, float]] = {}
            for condition in conditions_present:
                if condition == "clean":
                    continue
                cur = robustness_by_key[(engine, condition)]["metrics"]
                deltas[condition] = {
                    "wer_delta_pp": round(
                        100.0 * (float(cur["micro_wer"]) - float(clean["metrics"]["micro_wer"])), 2
                    ),
                    "cer_delta_pp": round(
                        100.0 * (float(cur["micro_cer"]) - float(clean["metrics"]["micro_cer"])), 2
                    ),
                }
            summary["robustness_deltas"][engine] = deltas

    def best_engine(dataset: str) -> str | None:
        entries = summary["real_world"].get(dataset) or summary["synthetic"].get(dataset) or {}
        if not entries:
            return None
        return min(entries, key=lambda e: float(entries[e]["metrics"]["micro_wer"]))

    def best_latency_engine(dataset: str) -> str | None:
        entries = summary["real_world"].get(dataset) or {}
        if not entries:
            return None
        return min(entries, key=lambda e: float(entries[e]["latency"].get("median_ms", 1e9)))

    summary["best"] = {
        "fleurs_bn_best_wer_engine": best_engine("fleurs_bn"),
        "fleurs_bn_best_latency_engine": best_latency_engine("fleurs_bn"),
        "fleurs_en_best_wer_engine": best_engine("fleurs_en"),
        "fleurs_en_best_latency_engine": best_latency_engine("fleurs_en"),
        "librispeech_dummy_best_wer_engine": best_engine("librispeech_dummy"),
        "synthetic_en_tts_best_wer_engine": best_engine("synthetic_en_tts"),
        "synthetic_mixed_tts_best_wer_engine": best_engine("synthetic_mixed_tts"),
    }

    (args.out_dir / "phase5_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md: list[str] = [
        "# Phase 5 ASR evaluation summary (generated)",
        "",
        "Generated by `ai-research/evaluation/analyze_phase5_results.py` from",
        "`/mnt/supervision-ai/experiments/phase5/metrics_asr_*.json`.",
        "",
        "Text normalisation: " + summary["normalization"],
        "",
        "All numbers below are measured locally on this PC (GTX 1050 Ti 4 GB, 6-core CPU,",
        "15 GB RAM). Model-card numbers are not included. Latency = engine call time only",
        "(excludes WAV loading and corruption generation); RTF = latency / audio duration.",
        "",
    ]

    def real_fleurs_table(
        section: str, dataset: str, title: str, note: str, lang_label: str
    ) -> None:
        md.extend([f"## {section}. {title}", "", note, ""])
        rows: list[list[str]] = []
        for engine in ENGINES:
            entry = summary["real_world"].get(dataset, {}).get(engine)
            if not entry:
                continue
            m = entry["metrics"]
            lat = entry["latency"]
            info = entry["engine_info"]
            rows.append(
                [
                    ENGINE_LABELS.get(engine, engine),
                    str(info.get("device", entry["config"].get("engine_device", "—")).upper()),
                    entry["config"].get("engine_compute_type") or "—",
                    model_size_mb(entry),
                    fmt_pct(m["micro_wer"]),
                    fmt_pct(m["macro_wer"]),
                    fmt_pct(m["micro_cer"]),
                    fmt_pct(m["macro_cer"]),
                    fmt_pct(m["exact_match_rate"]),
                    fmt_pct(m["empty_prediction_rate"]),
                    fmt_ms(lat.get("median_ms")),
                    fmt_ms(lat.get("p95_ms")),
                    fmt_num(lat.get("rtf_median")),
                    fmt_num(lat.get("total_latency_s"), 1),
                    f"{entry['cpu_peak_rss_mb']:.0f}",
                    gpu_peak(entry),
                ]
            )
        md.extend(
            table(
                [
                    "Engine",
                    "Device",
                    "Compute",
                    "Size",
                    "micro WER",
                    "macro WER",
                    "micro CER",
                    "macro CER",
                    "exact",
                    "empty pred",
                    "median ms",
                    "p95 ms",
                    "median RTF",
                    "total proc s",
                    "peak RSS MB",
                    "GPU proc peak",
                ],
                rows,
            )
        )
        md.extend(
            [
                "",
                "WER/CER can exceed 100% when a model emits many insertions (e.g. Whisper-small",
                "language-forced baseline on Bengali). Exact match is strict normalised string",
                "equality before any spelling repair (no post-correction applied in Phase 5).",
                "",
            ]
        )
        best_wer = summary["best"].get(f"{dataset}_best_wer_engine")
        best_lat = summary["best"].get(f"{dataset}_best_latency_engine")
        if best_wer:
            md.append(
                f"- Best measured {lang_label} WER: **{ENGINE_LABELS.get(best_wer, best_wer)}** "
                f"({fmt_pct(summary['real_world'][dataset][best_wer]['metrics']['micro_wer'])} micro WER)."
            )
        if best_lat:
            md.append(
                f"- Lowest median latency on {lang_label}: **{ENGINE_LABELS.get(best_lat, best_lat)}** "
                f"({fmt_ms(summary['real_world'][dataset][best_lat]['latency']['median_ms'])} ms)."
            )
        md.append("")

        md.extend([f"### Duration-bucket breakdown on {dataset} (micro WER / CER / exact)", ""])
        buckets = ["<8s", "8-12s", "12-18s", ">=18s"]
        rows = []
        for engine in ENGINES:
            groups = summary[f"breakdowns_{dataset}"].get(engine, {}).get("duration_bucket", {})
            row = [ENGINE_LABELS.get(engine, engine)]
            for bucket in buckets:
                g = groups.get(bucket)
                if not g:
                    row.append("—")
                else:
                    row.append(
                        f"n={g['num_samples']}; WER {fmt_pct(g['micro_wer'])}; "
                        f"CER {fmt_pct(g['micro_cer'])}; exact {fmt_pct(g['exact_match_rate'])}"
                    )
            rows.append(row)
        md.extend(table(["Engine", *buckets], rows))
        md.append("")

    real_fleurs_table(
        "1",
        "fleurs_bn",
        "Real Bengali read speech — FLEURS bn_in test (n=920, 3.43 h, CC-BY-4.0)",
        "Evaluation-only split. Read speech, not telephone/noisy/spontaneous audio; FLEURS\n"
        "TSV gender column is all MALE (metadata quirk) and no speaker ID is available.\n"
        "`bangla_zipformer` splits audio longer than 18 s at low-energy points; whisper-family\n"
        "engines decode the full clip in one call (30 s window padding).",
        "Bengali",
    )
    real_fleurs_table(
        "2",
        "fleurs_en",
        "Real English read speech — FLEURS en_us test (n=647, 1.77 h, CC-BY-4.0)",
        "Evaluation-only split, downloaded 2026-12-30 with explicit user approval. Read speech,\n"
        "not telephone/noisy/spontaneous audio; 16 kHz mono, FEMALE 412 / MALE 235, no speaker\n"
        "ID in the TSV. Whisper-family engines use `language=en`; Bengali-specialised engines\n"
        "ignore the language hint and mostly emit Bengali-script transliterations/garbage.",
        "English",
    )

    def dataset_table(
        dataset: str,
        title: str,
        note: str,
    ) -> None:
        md.extend([f"## {title}", "", note, ""])
        rows = []
        entries = summary["real_world"].get(dataset) or summary["synthetic"].get(dataset) or {}
        for engine in ENGINES:
            entry = entries.get(engine)
            if not entry:
                continue
            m = entry["metrics"]
            lat = entry["latency"]
            rows.append(
                [
                    ENGINE_LABELS.get(engine, engine),
                    str(entry["config"].get("engine_device", "—")).upper(),
                    fmt_pct(m["micro_wer"]),
                    fmt_pct(m["micro_cer"]),
                    fmt_pct(m["exact_match_rate"]),
                    fmt_pct(m["empty_prediction_rate"]),
                    fmt_ms(lat.get("median_ms")),
                    fmt_num(lat.get("rtf_median")),
                    f"{float(entry.get('confidence_mean') or 0.0):.3f}"
                    if entry.get("confidence_mean") is not None
                    else "—",
                ]
            )
        md.extend(
            table(
                [
                    "Engine",
                    "Device",
                    "micro WER",
                    "micro CER",
                    "exact",
                    "empty pred",
                    "median ms",
                    "median RTF",
                    "mean conf",
                ],
                rows,
            )
        )
        md.append("")

    dataset_table(
        "librispeech_dummy",
        "3. Real English smoke test — LibriSpeech dummy validation (n=73, 1 speaker, 8.0 min)",
        "Tiny single-speaker real-English sanity check only; FLEURS en_us (§2) is now the "
        "real-English read-speech benchmark. Whisper-small is the English-capable baseline; the "
        "Bengali-specialised engines are not expected to transcribe English well.",
    )
    dataset_table(
        "synthetic_en_tts",
        "4. Synthetic English TTS pipeline check — Piper en_US-lessac-medium (n=59)",
        "Synthetic single-voice TTS phrases; pipeline validation only, NOT real-world accuracy.",
    )
    dataset_table(
        "synthetic_mixed_tts",
        "5. Synthetic Bengali-English mixed TTS pipeline check — Shobdo Voice v2 Pro (n=40, 2 voices)",
        "Synthetic code-mixed phrases (Bangla script + English words/numbers) spoken by a "
        "Bangla-native TTS; pipeline validation only. TTS number/currency reading can differ from "
        "the written reference (e.g. ১২৩৪৫ or 9:30), which inflates WER for every engine.",
    )

    md.extend(
        [
            "## 6. Robustness proxy — FLEURS bn deterministic 100-utterance subset (seed 42)",
            "",
            "Corruptions are applied to the same 16 kHz audio: white Gaussian noise at target SNR",
            "relative to speech power, 300–3400 Hz 4th-order Butterworth telephony band-pass, and",
            "0.15x low-volume attenuation. This is a synthetic noise/bandwidth proxy, not real",
            "phone-microphone or codec evaluation.",
            "",
        ]
    )
    if summary["robustness"]:
        rows = []
        for engine in ENGINES:
            by_cond = summary["robustness"].get(engine)
            if not by_cond:
                continue
            row = [ENGINE_LABELS.get(engine, engine)]
            for condition in ROBUSTNESS_CONDITIONS:
                entry = by_cond.get(condition)
                if not entry:
                    row.append("—")
                else:
                    row.append(fmt_pct(entry["metrics"]["micro_wer"]))
            rows.append(row)
        md.extend(table(["Engine (micro WER)", *ROBUSTNESS_CONDITIONS], rows))
        md.append("")
        rows = []
        for engine in ENGINES:
            by_cond = summary["robustness"].get(engine)
            if not by_cond:
                continue
            row = [ENGINE_LABELS.get(engine, engine)]
            for condition in ROBUSTNESS_CONDITIONS:
                entry = by_cond.get(condition)
                row.append(fmt_pct(entry["metrics"]["micro_cer"]) if entry else "—")
            rows.append(row)
        md.extend(table(["Engine (micro CER)", *ROBUSTNESS_CONDITIONS], rows))
        md.append("")
        rows = []
        for engine in ENGINES:
            deltas = summary["robustness_deltas"].get(engine)
            if not deltas:
                continue
            rows.append(
                [
                    ENGINE_LABELS.get(engine, engine),
                    *[
                        (
                            f"{deltas[c]['wer_delta_pp']:+.2f} pp / {deltas[c]['cer_delta_pp']:+.2f} pp"
                            if c in deltas
                            else "—"
                        )
                        for c in ROBUSTNESS_CONDITIONS
                        if c != "clean"
                    ],
                ]
            )
        md.extend(
            table(
                [
                    "Engine (delta WER / delta CER vs clean)",
                    *[c for c in ROBUSTNESS_CONDITIONS if c != "clean"],
                ],
                rows,
            )
        )
        md.append("")
    else:
        md.extend(["No robustness runs found in this directory.", ""])

    if summary["missing"]:
        md.extend(["## Missing clean metric files", "", ", ".join(summary["missing"]), ""])
    md.extend(
        [
            "## Resource notes",
            "",
            "- CTranslate2 (whisper-small family) uses CUDA directly, so GPU memory is measured",
            "  with `nvidia-smi --query-compute-apps` per process; torch's allocator counters",
            "  report 0 for these engines. GPU peak values include CTranslate2 workspace.",
            "- RSS is the peak process RSS observed by the runner (includes loaded Python/CUDA",
            "  runtime and model weights; one engine per process run).",
            "- Model load time is wall time for `engine.load()` and is excluded from per-utterance",
            "  latency and RTF.",
            "- `shobdo_ear` results are beam-8 CTC without n-gram LM rescoring; upstream reports",
            "  small FLEURS CER changes from LM rescoring (their numbers, not measured here).",
            "- `whisper_small` and `shobdo_v3_mobile` use beam 5, temperature 0, no VAD, no",
            "  previous-text conditioning, language forced per dataset.",
            "",
        ]
    )

    (args.out_dir / "phase5_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'phase5_summary.json'}")
    print(f"Wrote {args.out_dir / 'phase5_summary.md'}")
    if summary["missing"]:
        print("Missing:", ", ".join(summary["missing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
