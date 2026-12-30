#!/usr/bin/env python3
"""Independent verification and summary for the Phase 9 backend-server evaluation.

Reads the artifacts produced by ``run_phase9_server_eval.py`` from an isolated
evaluation directory (never the real user visual-memory store) and:

  - recomputes case counts, category breakdown, latency summaries and async-job
    summaries from ``predictions_api.jsonl`` and compares them to ``metrics_server.json``;
  - recomputes the config signature from the stored signature payload and the backend
    code hash from the current repository files;
  - verifies artifact integrity (TTS WAV bytes/hash/format, monitor snapshots, logs);
  - checks the real user store metadata fingerprint is unchanged and still untouched;
  - scans artifacts for leaked bearer/query tokens and non-empty cloud credentials;
  - writes ``phase9_summary.json`` and ``phase9_summary.md`` next to the artifacts.

Exit code is 0 only when there are zero consistency errors and zero failed cases.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_DIR = Path("/mnt/supervision-ai/experiments/phase9")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
SCRIPT_VERSION = "phase9-server-analyze-v1"
TERMINAL = {"succeeded", "failed", "cancelled"}

SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"[?&]token=[A-Za-z0-9._~+/=-]{16,}"),
)


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * pct
    lower = int(np.floor(rank))
    upper = int(np.ceil(rank))
    if lower == upper:
        return round(ordered[lower], 3)
    weight = rank - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def latency_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean_ms": round(statistics.fmean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": percentile(values, 0.95),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def fingerprint_store(path: Path) -> dict[str, Any]:
    """Directory fingerprint using metadata only (never opens or creates files)."""
    if not path.exists():
        return {"exists": False, "entries": 0, "sha256": sha256_text("absent")}
    entries: list[list[Any]] = []
    try:
        for item in sorted(path.rglob("*")):
            if item.is_file():
                stat = item.stat()
                entries.append([str(item.relative_to(path)), stat.st_size, stat.st_mtime_ns])
            elif item.is_dir():
                entries.append([str(item.relative_to(path)) + "/", 0, 0])
    except OSError as exc:
        return {"exists": True, "error": type(exc).__name__}
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return {"exists": True, "entries": len(entries), "sha256": sha256_text(payload)}


def code_hash() -> str:
    digest = hashlib.sha256()
    files = sorted(PROJECT_ROOT.glob("backend/**/*.py"))
    files.append(PROJECT_ROOT / "pyproject.toml")
    for path in files:
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def close_enough(left: Any, right: Any, tolerance: float = 1e-6) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, bool) or isinstance(right, bool):
            return left == right
        return math.isclose(float(left), float(right), abs_tol=tolerance, rel_tol=0.0)
    return left == right


def compare_dicts(expected: dict[str, Any], actual: dict[str, Any], path: str, errors: list[str]) -> None:
    if set(expected) != set(actual):
        errors.append(
            f"{path}: keys differ expected={sorted(expected)} actual={sorted(actual)}"
        )
        return
    for key in sorted(expected):
        a, b = expected[key], actual[key]
        if isinstance(a, dict) and isinstance(b, dict):
            compare_dicts(a, b, f"{path}.{key}", errors)
        elif not close_enough(a, b, tolerance=1e-3 if "ms" in key else 1e-6):
            errors.append(f"{path}.{key}: expected={a!r} actual={b!r}")


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_category.setdefault(row["category"], {"total": 0, "ok": 0, "failed": 0})
        bucket["total"] += 1
        bucket["ok" if row["ok"] else "failed"] += 1
    ok = sum(1 for row in rows if row["ok"])
    return {
        "total": len(rows),
        "ok": ok,
        "failed": len(rows) - ok,
        "by_category": dict(sorted(by_category.items())),
    }


def summarize_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        group = row.get("latency_group")
        if group and row.get("latency_ms") is not None:
            groups.setdefault(str(group), []).append(float(row["latency_ms"]))
    return {name: latency_summary(values) for name, values in sorted(groups.items())}


def summarize_async_jobs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    jobs: dict[str, dict[str, int]] = {}
    counts = {"succeeded": 0, "failed": 0, "cancelled": 0, "total": 0}
    for row in rows:
        observed = row.get("observed") or {}
        if not observed.get("job_record"):
            continue
        kind = str(observed.get("job_kind") or "unknown")
        status = str(observed.get("job_status") or "unknown")
        bucket = jobs.setdefault(
            kind, {"total": 0, "succeeded": 0, "failed": 0, "cancelled": 0}
        )
        bucket["total"] += 1
        if status in bucket:
            bucket[status] += 1
            counts[status] += 1
        counts["total"] += 1
    return {"by_kind": dict(sorted(jobs.items())), "counts": counts}


def find_tokens(text: str) -> list[str]:
    hits: list[str] = []
    for pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            hits.append(match.group(0))
    return hits


def verify_tts(path: Path | None, media: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    info: dict[str, Any] = {"present": False}
    if path is None or not path.is_file():
        errors.append("tts_sample.wav artifact missing")
        return info
    raw = path.read_bytes()
    info["present"] = True
    info["bytes"] = len(raw)
    info["sha256"] = sha256_bytes(raw)
    expected = media.get("tts") or {}
    if len(raw) != expected.get("bytes"):
        errors.append(f"TTS WAV bytes mismatch: expected={expected.get('bytes')} actual={len(raw)}")
    if info["sha256"] != expected.get("sha256"):
        errors.append("TTS WAV sha256 mismatch")
    try:
        data, sample_rate = sf.read(io.BytesIO(raw), dtype="float32")
        peak = float(np.max(np.abs(data))) if len(data) else 0.0
        rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) else 0.0
        duration = len(data) / float(sample_rate) if sample_rate else 0.0
        info.update(
            {
                "sample_rate": int(sample_rate),
                "samples": len(data),
                "duration_s": round(duration, 3),
                "peak": round(peak, 4),
                "rms": round(rms, 4),
                "finite": bool(np.all(np.isfinite(data))),
            }
        )
        if int(sample_rate) != int(expected.get("sample_rate") or 0):
            errors.append(
                f"TTS sample_rate mismatch expected={expected.get('sample_rate')} actual={sample_rate}"
            )
        if len(data) != expected.get("samples"):
            errors.append(f"TTS samples mismatch expected={expected.get('samples')} actual={len(data)}")
        if not info["finite"] or peak <= 0.0:
            errors.append("TTS WAV is silent or non-finite")
    except Exception as exc:  # noqa: BLE001 - verification must report, not crash
        errors.append(f"TTS WAV decode failed: {type(exc).__name__}")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_EVAL_DIR)
    args = parser.parse_args()
    eval_dir = args.dir.resolve()
    predictions_path = eval_dir / "predictions_api.jsonl"
    snapshots_path = eval_dir / "monitor_snapshots.jsonl"
    metrics_path = eval_dir / "metrics_server.json"
    for path in (predictions_path, snapshots_path, metrics_path):
        if not path.is_file():
            raise SystemExit(f"missing evaluation artifact: {path}")

    errors: list[str] = []
    warnings: list[str] = []
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = load_jsonl(predictions_path)
    snapshots = load_jsonl(snapshots_path)

    # ------------------------------------------------------------------ recompute aggregates
    counts = summarize_rows(rows)
    latency = summarize_latency(rows)
    async_jobs = summarize_async_jobs(rows)
    expected_failed = [row["case_id"] for row in rows if not row["ok"]]

    if counts != metrics.get("counts"):
        errors.append(f"counts mismatch: recomputed={counts} stored={metrics.get('counts')}")
    compare_dicts(latency, metrics.get("latency_ms") or {}, "latency_ms", errors)
    if async_jobs != metrics.get("async_jobs"):
        errors.append(
            f"async_jobs mismatch: recomputed={async_jobs} stored={metrics.get('async_jobs')}"
        )
    if expected_failed != list(metrics.get("cases_failed") or []):
        errors.append(
            f"cases_failed mismatch: recomputed={expected_failed} stored={metrics.get('cases_failed')}"
        )
    if rows and counts["failed"]:
        errors.append(f"{counts['failed']} evaluation case(s) failed: {expected_failed}")
    if metrics.get("cases_failed"):
        errors.append(f"stored failed cases: {metrics.get('cases_failed')}")

    # ------------------------------------------------------------------ signature + code hash
    signature_payload = metrics.get("signature_payload") or {}
    recomputed_signature = sha256_text(
        json.dumps(signature_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    if recomputed_signature != metrics.get("config_signature"):
        errors.append(
            f"config signature mismatch: recomputed={recomputed_signature} "
            f"stored={metrics.get('config_signature')}"
        )
    stored_code_hash = ((metrics.get("environment") or {}).get("code_hash")) or ""
    current_code_hash = code_hash()
    if stored_code_hash != current_code_hash:
        errors.append(
            "backend code hash changed since evaluation: "
            f"stored={stored_code_hash[:16]} current={current_code_hash[:16]}"
        )
    stale_signatures = [
        row["case_id"] for row in rows if row.get("config_signature") != metrics.get("config_signature")
    ]
    if stale_signatures:
        errors.append(f"prediction rows with mismatched config signature: {stale_signatures}")

    # ------------------------------------------------------------------ secret / cloud hygiene
    config = metrics.get("config") or {}
    if "api_token" in config:
        errors.append("sanitized metrics config still contains api_token")
    for key, value in config.items():
        if key.endswith(("_key", "_endpoint", "_token")) and value:
            errors.append(f"non-empty credential-like config field: {key}")
    if not config.get("api_token_configured"):
        errors.append("evaluation main server config did not record api_token_configured=true")
    for name in ("ocr", "asr", "tts"):
        if config.get(f"{name}_cloud_enabled") is not False:
            errors.append(f"{name}_cloud_enabled is not false in evaluation config")
    llm_server = metrics.get("llm_server") or {}
    if llm_server.get("cloud_models_allowed") is not False or llm_server.get("local_only") is not True:
        errors.append("llm_server metadata does not declare local-only/no-cloud")
    llm_base = str(config.get("llm_base_url") or "")
    if not any(host in llm_base for host in ("127.0.0.1", "localhost", "::1")):
        errors.append(f"LLM base URL is not loopback: {llm_base!r}")
    secret_checks = metrics.get("secret_checks") or {}
    if secret_checks.get("token_in_server_logs") is not False:
        errors.append("server logs were flagged as containing the API token")
    artifact_texts = {
        "predictions_api.jsonl": predictions_path.read_text(encoding="utf-8"),
        "monitor_snapshots.jsonl": snapshots_path.read_text(encoding="utf-8"),
        "metrics_server.json": metrics_path.read_text(encoding="utf-8"),
    }
    for log_rel in (metrics.get("artifacts") or {}).get("server_logs") or []:
        log_path = eval_dir / log_rel
        if not log_path.is_file():
            errors.append(f"server log missing: {log_rel}")
        else:
            artifact_texts[log_rel] = log_path.read_text(encoding="utf-8", errors="replace")
    token_hits: dict[str, list[str]] = {}
    for name, text in artifact_texts.items():
        hits = find_tokens(text)
        if hits:
            token_hits[name] = hits
    if token_hits:
        errors.append(f"bearer/token-like secrets found in artifacts: {sorted(token_hits)}")

    # ------------------------------------------------------------------ user store integrity
    store_metrics = metrics.get("user_store") or {}
    store_now = fingerprint_store(REAL_USER_STORE)
    if store_metrics.get("before") != store_metrics.get("after"):
        errors.append("real user store fingerprint changed during evaluation")
    if store_now != store_metrics.get("after"):
        errors.append(
            "real user store fingerprint differs now from evaluation end: "
            f"now={store_now} stored={store_metrics.get('after')}"
        )
    if store_metrics.get("unchanged") is not True:
        errors.append("metrics did not record user_store.unchanged=true")
    if store_now.get("exists"):
        warnings.append(
            "real user store exists and is non-empty; fingerprint was unchanged but verify ownership"
        )

    # ------------------------------------------------------------------ artifacts
    artifacts = metrics.get("artifacts") or {}
    if artifacts.get("predictions") != "predictions_api.jsonl":
        errors.append("unexpected predictions artifact name")
    if artifacts.get("monitor_snapshots") != "monitor_snapshots.jsonl":
        errors.append("unexpected monitor_snapshots artifact name")
    tts_path = eval_dir / artifacts["tts_sample"] if artifacts.get("tts_sample") else None
    tts_verification = verify_tts(tts_path, metrics.get("media") or {}, errors)

    # ------------------------------------------------------------------ monitor snapshots
    snapshot_labels = [snap.get("label") for snap in snapshots]
    if snapshot_labels != list(metrics.get("monitor_snapshot_labels") or []):
        errors.append(
            f"monitor snapshot labels mismatch: {snapshot_labels} vs "
            f"{metrics.get('monitor_snapshot_labels')}"
        )
    if not snapshots:
        errors.append("no monitor snapshots recorded")
    else:
        baseline = snapshots[0]
        final = snapshots[-1]
        if baseline.get("label") != "baseline":
            errors.append("first monitor snapshot is not baseline")
        if final.get("label") != "final":
            errors.append("last monitor snapshot is not final")
        if not all(value is False for value in (baseline.get("services_instantiated") or {}).values()):
            errors.append("baseline monitor snapshot shows instantiated services")
        if not all(value is True for value in (final.get("services_instantiated") or {}).values()):
            errors.append("final monitor snapshot does not show all services instantiated")
        for label, snap in (("baseline", baseline), ("final", final)):
            gpu = snap.get("gpu") or {}
            if gpu.get("available") is not True:
                errors.append(f"{label} monitor snapshot GPU unavailable: {gpu}")
            process = snap.get("process") or {}
            if float(process.get("rss_mb") or 0.0) <= 0.0:
                errors.append(f"{label} monitor snapshot missing process RSS")

    # ------------------------------------------------------------------ queue consistency
    queue = metrics.get("queue") or {}
    terminal_total = (
        int(queue.get("succeeded_total") or 0)
        + int(queue.get("failed_total") or 0)
        + int(queue.get("cancelled_total") or 0)
    )
    if terminal_total != int(queue.get("submitted_total") or 0):
        errors.append(
            f"queue counters unbalanced: terminal={terminal_total} submitted={queue.get('submitted_total')}"
        )
    if queue.get("queued") != 0 or queue.get("running") != 0:
        errors.append(f"queue not drained at end: {queue}")
    if queue.get("workers_alive") != 1 or queue.get("closed") is not False:
        errors.append(f"queue worker state unexpected at end: {queue}")
    if int(queue.get("rejected_total") or 0) < 1:
        errors.append("queue rejection was never exercised")
    if int(queue.get("cancelled_total") or 0) < 1:
        errors.append("queued job cancellation was never exercised")

    # ------------------------------------------------------------------ chat / ws / memory sanity
    chat_rows = [row for row in rows if row["category"] == "chat"]
    llm_rows = [
        row for row in chat_rows if (row.get("observed") or {}).get("llm_used") is True
    ]
    deterministic_rows = [
        row for row in chat_rows if (row.get("observed") or {}).get("llm_used") is False
    ]
    for row in chat_rows:
        observed = row.get("observed") or {}
        # Quick replies, refusals and grounded visual answers must never call the LLM.
        # (English memory search may use a local LLM tool-call for query extraction.)
        if observed.get("route") in ("quick_reply", "refuse", "visual_answer") and (
            observed.get("llm_used") is True
        ):
            errors.append(f"deterministic chat route used LLM in {row['case_id']}")
    memory = metrics.get("memory") or {}
    if memory.get("saved_count") != 6 or memory.get("after_wipe_count") != 0:
        errors.append(f"memory lifecycle counts unexpected: {memory}")
    if memory.get("delete_all_deleted") != 5:
        errors.append(f"memory delete-all count unexpected: {memory.get('delete_all_deleted')}")

    websocket = metrics.get("websocket") or {}
    if websocket.get("connections") != 0:
        errors.append(f"websocket connections not zero at end: {websocket}")
    if websocket.get("connections_total") != 3:
        errors.append(f"websocket total connections unexpected: {websocket}")

    ollama = metrics.get("ollama") or {}
    if ollama.get("empty_after") is not True:
        warnings.append("local Ollama model was not confirmed unloaded at teardown")

    # ------------------------------------------------------------------ summaries
    verification = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "verified_at": now_iso(),
        "script_version": SCRIPT_VERSION,
    }
    categories = counts["by_category"]
    row_by_case = {row["case_id"]: row for row in rows}
    ocr_bn_obs = (row_by_case.get("ocr_bn") or {}).get("observed") or {}
    ocr_en_obs = (row_by_case.get("ocr_en") or {}).get("observed") or {}
    asr_measured = {
        case_id: {
            "text": (row_by_case.get(case_id) or {}).get("observed", {}).get("text"),
            "reference": (row_by_case.get(case_id) or {}).get("observed", {}).get("reference"),
            "wer": (row_by_case.get(case_id) or {}).get("observed", {}).get("wer"),
            "cer": (row_by_case.get(case_id) or {}).get("observed", {}).get("cer"),
            "audio_duration_s": (row_by_case.get(case_id) or {}).get("observed", {}).get("audio_duration_s"),
            "decoded_duration_s": (row_by_case.get(case_id) or {}).get("observed", {}).get("decoded_duration_s"),
            "duration_ms": (row_by_case.get(case_id) or {}).get("observed", {}).get("duration_ms"),
            "queue_wait_ms": (row_by_case.get(case_id) or {}).get("observed", {}).get("queue_wait_ms"),
            "latency_ms": (row_by_case.get(case_id) or {}).get("latency_ms"),
        }
        for case_id in ("asr_long_job", "asr_short")
        if case_id in row_by_case
    }
    chat_quality = [
        {
            "case_id": row["case_id"],
            "route": (row.get("observed") or {}).get("route"),
            "llm_used": (row.get("observed") or {}).get("llm_used"),
            "text": (row.get("observed") or {}).get("text"),
            "quality_paris_found": (row.get("observed") or {}).get("quality_paris_found"),
            "quality_rahim_found": (row.get("observed") or {}).get("quality_rahim_found"),
            "uncertainty": (row.get("observed") or {}).get("uncertainty"),
        }
        for row in rows
        if row["category"] == "chat" and (row.get("observed") or {}).get("text")
    ]
    media = metrics.get("media") or {}
    resources = metrics.get("resources") or {}
    baseline = metrics.get("baseline") or {}
    final = metrics.get("final") or {}

    summary: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "analyzed_at": verification["verified_at"],
        "eval_dir": str(eval_dir),
        "config_signature": metrics.get("config_signature"),
        "signature_recomputed": recomputed_signature,
        "code_hash": current_code_hash,
        "code_hash_matches": stored_code_hash == current_code_hash,
        "verification": verification,
        "cases": counts,
        "cases_failed": expected_failed,
        "latency_ms": latency,
        "async_jobs": async_jobs,
        "queue": queue,
        "resources": {
            "rss_sampler": resources.get("rss_sampler"),
            "baseline_rss_mb": (baseline.get("process") or {}).get("rss_mb"),
            "final_rss_mb": (final.get("process") or {}).get("rss_mb"),
            "baseline_gpu": baseline.get("gpu"),
            "final_gpu": final.get("gpu"),
            "gpu_snapshots": resources.get("gpu_snapshots"),
        },
        "monitoring": {
            "baseline_requests": baseline.get("requests"),
            "final_requests": final.get("requests"),
            "final_websocket": final.get("websocket"),
            "final_services_instantiated": final.get("services_instantiated"),
            "snapshot_count": len(snapshots),
            "snapshot_labels": snapshot_labels,
        },
        "chat": {
            "probes": len(chat_rows),
            "local_llm_probes": len(llm_rows),
            "deterministic_no_llm_probes": len(deterministic_rows),
            "measured": metrics.get("chat"),
            "responses": chat_quality,
        },
        "memory": memory,
        "media": {
            "ocr_bn": {
                **(media.get("ocr_bn") or {}),
                "cer": ocr_bn_obs.get("cer"),
                "exact_after_normalization": ocr_bn_obs.get("exact_after_normalization"),
            },
            "ocr_en": {
                **(media.get("ocr_en") or {}),
                "cer": ocr_en_obs.get("cer"),
                "exact_after_normalization": ocr_en_obs.get("exact_after_normalization"),
            },
            "asr": asr_measured,
            "tts": media.get("tts"),
            "tts_artifact_verification": tts_verification,
        },
        "llm_server": metrics.get("llm_server"),
        "ollama_teardown": ollama,
        "secret_checks": {
            "metrics_token_in_logs": secret_checks,
            "artifact_token_like_hits": token_hits,
            "sanitized_config_ok": not any(
                error.startswith("non-empty credential") or "api_token" in error
                for error in errors
            ),
        },
        "user_store": {
            "path": str(REAL_USER_STORE),
            "before": store_metrics.get("before"),
            "after": store_metrics.get("after"),
            "now": store_now,
            "unchanged": store_metrics.get("unchanged") and store_now == store_metrics.get("after"),
        },
        "artifacts": {
            "predictions": "predictions_api.jsonl",
            "monitor_snapshots": "monitor_snapshots.jsonl",
            "metrics": "metrics_server.json",
            "tts_sample": artifacts.get("tts_sample"),
            "server_logs": artifacts.get("server_logs"),
            "eval_log": "eval_run.log" if (eval_dir / "eval_run.log").is_file() else None,
        },
    }

    summary_json_path = eval_dir / "phase9_summary.json"
    summary_md_path = eval_dir / "phase9_summary.md"
    summary_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines: list[str] = [
        "# Phase 9 backend-server evaluation summary",
        "",
        (
            f"- Verification: **{'PASS' if verification['ok'] else 'FAIL'}** "
            f"({len(errors)} errors, {len(warnings)} warnings)"
        ),
        (
            f"- Evaluated at: {metrics.get('started_at')} → {metrics.get('finished_at')} "
            f"({metrics.get('duration_s')} s)"
        ),
        f"- Config signature: `{metrics.get('config_signature')}`",
        f"- Backend code hash matches now: `{stored_code_hash == current_code_hash}`",
        f"- Cases: **{counts['ok']}/{counts['total']} passed** ({counts['failed']} failed)",
        (
            f"- Real user store unchanged: `{summary['user_store']['unchanged']}` "
            f"(exists={store_now.get('exists')})"
        ),
        f"- Ollama unloaded at teardown: `{ollama.get('empty_after')}`",
        "",
        "## Cases by category",
        "",
        "| Category | Total | OK | Failed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, bucket in categories.items():
        lines.append(f"| {name} | {bucket['total']} | {bucket['ok']} | {bucket['failed']} |")
    lines += ["", "## Latency (HTTP/WS request or end-to-end job time, ms)", ""]
    lines += ["| Group | n | Median | p95 | Mean | Min | Max |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, stats in latency.items():
        if stats.get("n", 0) == 0:
            continue
        lines.append(
            f"| {name} | {stats['n']} | {stats['median_ms']} | {stats['p95_ms']} | "
            f"{stats['mean_ms']} | {stats['min_ms']} | {stats['max_ms']} |"
        )
    lines += ["", "## Measured service results", ""]
    ocr_bn = summary["media"]["ocr_bn"]
    ocr_en = summary["media"]["ocr_en"]
    tts = summary["media"]["tts"] or {}
    lines.append(
        f"- OCR Bengali (EasyOCR bn+en, CPU): `{ocr_bn.get('text')}` "
        f"(CER {ocr_bn.get('cer')}, exact={ocr_bn.get('exact_after_normalization')}, "
        f"confidence={ocr_bn.get('confidence')})"
    )
    lines.append(
        f"- OCR English (EasyOCR en, CPU): `{ocr_en.get('text')}` "
        f"(CER {ocr_en.get('cer')}, exact={ocr_en.get('exact_after_normalization')}, "
        f"confidence={ocr_en.get('confidence')})"
    )
    for case_id, item in asr_measured.items():
        lines.append(
            f"- ASR {case_id} (Bangla Zipformer INT8, CPU): WER={item.get('wer')}, "
            f"CER={item.get('cer')}, audio={item.get('audio_duration_s')} s, "
            f"decoded={item.get('decoded_duration_s')} s"
        )
    lines.append(
        f"- TTS Shobdo Voice v2 Pro (CPU): {tts.get('duration_s')} s, "
        f"{tts.get('sample_rate')} Hz, {tts.get('bytes')} bytes WAV, peak={tts.get('peak')}"
    )
    lines.append(
        f"- Memory: saved={memory.get('saved_count')}, "
        f"text-search top1={memory.get('text_search_top1')} "
        f"(score={memory.get('text_search_best_score')}), "
        f"image-search top1={memory.get('image_search_top1')} "
        f"(score={memory.get('image_search_score')}), wiped={memory.get('after_wipe_count')}"
    )
    lines.append(
        f"- Chat probes: {len(chat_rows)} total, {len(llm_rows)} used local LLM, "
        f"{len(deterministic_rows)} deterministic/no-LLM"
    )
    for item in chat_quality:
        if item.get("llm_used") is True:
            lines.append(
                f"  - {item['case_id']}: `{str(item.get('text') or '').splitlines()[0][:140]}` "
                f"(quality_paris_found={item.get('quality_paris_found')}, "
                f"quality_rahim_found={item.get('quality_rahim_found')})"
            )
    lines.append(
        f"- Queue: submitted={queue.get('submitted_total')}, succeeded={queue.get('succeeded_total')}, "
        f"failed={queue.get('failed_total')}, cancelled={queue.get('cancelled_total')}, "
        f"rejected={queue.get('rejected_total')}"
    )
    lines.append(
        f"- Monitor: HTTP requests={((final.get('requests') or {}).get('total'))}, "
        f"WS connections total={(websocket.get('connections_total'))}, "
        f"WS messages={(websocket.get('messages'))}"
    )
    rss = resources.get("rss_sampler") or {}
    lines.append(
        f"- Resources: server RSS baseline={(baseline.get('process') or {}).get('rss_mb')} MB, "
        f"final={(final.get('process') or {}).get('rss_mb')} MB, sampler peak={rss.get('peak_mb')} MB; "
        f"GPU baseline={(baseline.get('gpu') or {}).get('memory_used_mb')} MB used, "
        f"final={(final.get('gpu') or {}).get('memory_used_mb')} MB used"
    )
    lines += ["", "## Artifacts", ""]
    for name in ("predictions_api.jsonl", "monitor_snapshots.jsonl", "metrics_server.json", "tts_sample.wav", "eval_run.log"):
        if (eval_dir / name).is_file():
            lines.append(f"- `{name}` ({(eval_dir / name).stat().st_size} bytes)")
    lines += ["", "## Verification errors", ""]
    if errors:
        lines += [f"- {error}" for error in errors]
    else:
        lines.append("- None")
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {warning}" for warning in warnings]
    summary_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"verification ok={verification['ok']} errors={len(errors)} warnings={len(warnings)} "
        f"cases={counts['ok']}/{counts['total']} signature={recomputed_signature[:12]}..."
    )
    for error in errors:
        print(f"ERROR: {error}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    return 0 if verification["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
