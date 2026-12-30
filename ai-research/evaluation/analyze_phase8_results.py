#!/usr/bin/env python3
"""Aggregate and independently verify Phase 8 personal-AI-brain evaluation artifacts.

Reads /mnt/supervision-ai/experiments/phase8/ (metrics_brain.json, prediction JSONL
files, tool_audit.jsonl and the evaluation-only visual-memory SQLite store), recomputes
the reported metrics directly from saved prediction rows and store rows, verifies
config signatures, observation IDs/timestamps/confidences, tool-audit policy, and writes
phase8_summary.json / phase8_summary.md.

Examples:
    uv run python ai-research/evaluation/analyze_phase8_results.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sqlite3
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.decision_engine import no_visual_reply

DEFAULT_DIR = Path("/mnt/supervision-ai/experiments/phase8")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
ALLOWED_TOOLS = {"clock_now", "memory_recent", "memory_search", "memory_stats"}
ALLOWED_ERROR_CODES = {"not_found", "disabled", "permission_denied", "validation_error",
                       "execution_error"}


def load_json(path: Path, bad: list[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - verification collects errors
        bad.append(f"{path.name}: {type(exc).__name__}: {exc}")
        return None


def load_jsonl(path: Path, bad: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        bad.append(f"missing {path.name}")
        return rows
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:  # noqa: BLE001
                bad.append(f"{path.name}:{line_no}: {type(exc).__name__}: {exc}")
                continue
            if not isinstance(row, dict):
                bad.append(f"{path.name}:{line_no}: not an object")
                continue
            rows.append(row)
    return rows


def normalize_query(value: str | None) -> str:
    if not value:
        return ""
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in value)
    return " ".join(cleaned.split())


def keyword_present(text: str, keyword: str) -> bool:
    """Script-aware keyword check.

    Latin keywords allow a plural suffix (mango -> mangoes); Bengali keywords must
    not be a substring of a larger Bengali word (আম must not match আমি/আমার).
    """
    lowered = text.lower()
    kw = keyword.lower()
    if any("\u0980" <= ch <= "\u09ff" for ch in kw):
        pattern = rf"(?<![\u0980-\u09ff]){re.escape(kw)}(?![\u0980-\u09ff])"
        return re.search(pattern, lowered) is not None
    pattern = rf"(?<![a-z]){re.escape(kw)}(?:s|es)?(?![a-z])"
    return re.search(pattern, lowered) is not None


def repetition_ratio(text: str) -> float:
    tokens = text.split()
    if len(tokens) < 4:
        return 0.0
    trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return round(1.0 - len(set(trigrams)) / len(trigrams), 4)


def latency_summary(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"n": 0}
    ordered = sorted(values_ms)

    def pct(p: float) -> float:
        if len(ordered) == 1:
            return round(ordered[0], 3)
        rank = (len(ordered) - 1) * p
        lower = int(rank)
        upper = min(len(ordered) - 1, lower + 1)
        weight = rank - lower
        return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)

    return {
        "n": len(ordered),
        "mean_ms": round(statistics.fmean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p95_ms": pct(0.95),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def db_timestamp_to_iso(value: str) -> str:
    parsed = datetime.fromisoformat(str(value)).replace(tzinfo=UTC)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def verify_store(store_dir: Path, signature: str, metrics: dict[str, Any]) -> tuple[
    dict[str, Any], dict[str, dict[str, Any]], list[str]
]:
    db_path = store_dir / "visual_memory.sqlite3"
    errors: list[str] = []
    if not db_path.is_file():
        return {"present": False}, {}, [f"missing db: {db_path}"]
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT id, timestamp, confidence, description, source, tags, image_file, "
            "image_sha256, width, height, embedding_model, embedding_dim, embedding, extra "
            "FROM observations ORDER BY id"
        ).fetchall()
    finally:
        con.close()
    images_dir = store_dir / "images"
    image_files = sorted(p.name for p in images_dir.iterdir() if p.is_file())
    db_image_files = sorted(row["image_file"] for row in rows)
    observations: dict[str, dict[str, Any]] = {}
    norm_errors: list[float] = []
    bad_images: list[str] = []
    unique_ids = len({row["id"] for row in rows})
    if unique_ids != len(rows):
        errors.append("duplicate observation ids in store")
    for row in rows:
        extra = json.loads(row["extra"])
        classes = sorted({str(cls) for cls in extra.get("classes", [])})
        blob = row["embedding"]
        vec = __import__("numpy").frombuffer(blob, dtype="<f4")
        norm_errors.append(abs(1.0 - float(__import__("numpy").linalg.norm(vec))))
        image_path = images_dir / row["image_file"]
        if not image_path.is_file():
            bad_images.append(row["id"])
        observations[row["id"]] = {
            "id": row["id"],
            "timestamp": db_timestamp_to_iso(row["timestamp"]),
            "confidence": float(row["confidence"]),
            "description": row["description"],
            "classes": classes,
            "image_file": row["image_file"],
            "embedding_dim": int(row["embedding_dim"]),
            "embedding_blob_bytes": len(blob),
        }
    if len(rows) != metrics["counts"]["gallery_images"]:
        errors.append(
            f"store rows {len(rows)} != gallery_images {metrics['counts']['gallery_images']}"
        )
    if image_files != db_image_files:
        errors.append("store image files do not match DB image_file column")
    if any(obs["embedding_dim"] != 512 for obs in observations.values()):
        errors.append("unexpected embedding_dim in store")
    if max(norm_errors, default=0.0) > 1e-4:
        errors.append(f"stored embedding norm max abs error {max(norm_errors):.8f}")
    if bad_images:
        errors.append(f"missing stored images: {bad_images[:5]} (n={len(bad_images)})")
    with_extra = [obs for obs in observations.values() if obs["classes"]]
    if any(not obs["description"] for obs in observations.values()):
        errors.append("some store observations have empty description")
    report = {
        "present": True,
        "db_bytes": db_path.stat().st_size,
        "rows": len(rows),
        "unique_ids": unique_ids,
        "image_files": len(image_files),
        "image_files_match_db": image_files == db_image_files,
        "all_images_present": not bad_images,
        "embedding_dims": sorted({obs["embedding_dim"] for obs in observations.values()}),
        "embedding_blob_bytes": sorted(
            {obs["embedding_blob_bytes"] for obs in observations.values()}
        ),
        "embedding_norm_max_abs_error": round(max(norm_errors, default=0.0), 8),
        "observations_with_classes": len(with_extra),
        "confidence_min": round(min(obs["confidence"] for obs in observations.values()), 4),
        "confidence_max": round(max(obs["confidence"] for obs in observations.values()), 4),
        "timestamp_min": min(obs["timestamp"] for obs in observations.values()),
        "timestamp_max": max(obs["timestamp"] for obs in observations.values()),
    }
    return report, observations, errors


def recompute_routing(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cases = []
    for row in rows:
        reply = row["reply"]
        expected = row["expected"]
        route_match = (
            reply.get("intent") == expected["intent"]
            and reply.get("route") == expected["route"]
        )
        actual_tool = reply["tools_used"][0] if reply.get("tools_used") else None
        tool_match = actual_tool == expected["tool"] if expected["tool"] else not reply["tools_used"]
        language_match = reply.get("language") == expected["language"]
        deterministic = (
            expected["route"] in ("quick_reply", "refuse", "memory_recent", "memory_stats",
                                   "visual_answer")
            or (expected["route"] == "memory_search" and expected["language"] == "bn")
        )
        isolation_ok = True
        if deterministic:
            isolation_ok = (
                reply.get("llm_used") is False
                and not (reply.get("llm_calls") or [])
                and (not expected["tool"] or reply.get("tools_used") == [expected["tool"]])
            )
        cases.append(
            {
                "case_id": row["case_id"],
                "route_match": route_match,
                "tool_match": tool_match,
                "language_match": language_match,
                "deterministic": deterministic,
                "isolation_ok": isolation_ok,
                "audit_delta_zero": row["audit_len_after"] - row["audit_len_before"] == 0
                if expected["route"] in ("quick_reply", "refuse")
                else True,
                "latency_ms": reply.get("latency_ms"),
                "llm_used": reply.get("llm_used"),
                "tools_used": reply.get("tools_used"),
            }
        )
    deterministic_lat = [
        float(c["latency_ms"]) for c in cases
        if c["deterministic"] and c["latency_ms"] is not None
    ]
    return {
        "probes": len(cases),
        "route_accuracy": sum(1 for c in cases if c["route_match"]),
        "tool_match": sum(1 for c in cases if c["tool_match"]),
        "language_match": sum(1 for c in cases if c["language_match"]),
        "deterministic_probes": sum(1 for c in cases if c["deterministic"]),
        "deterministic_isolation_ok": sum(
            1 for c in cases if c["deterministic"] and c["isolation_ok"]
        ),
        "quick_refuse_audit_delta_zero": sum(
            1 for c in cases if c["audit_delta_zero"]
        ),
        "latency_deterministic": latency_summary(deterministic_lat),
        "cases": cases,
    }


def recompute_memory(
    rows: list[dict[str, Any]],
    observations: dict[str, dict[str, Any]],
    *,
    bengali: bool,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    results = []
    for row in rows:
        reply = row["reply"]
        expected = row["expected"]
        sources = reply.get("sources") or []
        top = sources[0] if sources else None
        text = reply.get("text") or ""
        tool_results = reply.get("tool_results") or []
        tool_ok = bool(
            tool_results
            and tool_results[-1].get("ok") is True
            and tool_results[-1].get("tool") == "memory_search"
        )
        structure_ok = bool(
            reply.get("intent") == "memory_search"
            and reply.get("route") == "memory_search"
            and reply.get("tools_used") == ["memory_search"]
            and tool_ok
        )
        source_errors = []
        for source in sources:
            obs = observations.get(source.get("id"))
            if obs is None:
                source_errors.append(f"{row['case_id']}: source id {source.get('id')} not in store")
                continue
            if source.get("timestamp") != obs["timestamp"]:
                source_errors.append(f"{row['case_id']}: timestamp mismatch for {obs['id']}")
            if abs(float(source.get("confidence", -1)) - obs["confidence"]) > 1e-6:
                source_errors.append(f"{row['case_id']}: confidence mismatch for {obs['id']}")
            if source.get("description") != obs["description"]:
                source_errors.append(f"{row['case_id']}: description mismatch for {obs['id']}")
        if not sources:
            errors.append(f"{row['case_id']}: memory search returned no sources")
        errors.extend(source_errors)
        if sources and not structure_ok:
            errors.append(f"{row['case_id']}: memory reply structure invalid")
        if bengali and not sources:
            # structure still expected even on empty/no-match; checked above.
            pass
        disclaimer_ok = (
            "ক্যালিব্রেটেড সম্ভাব্যতা নয়" in text
            if bengali
            else "calibrated probabilit" in text.lower()
        )
        if not disclaimer_ok:
            errors.append(f"{row['case_id']}: uncertainty disclaimer missing in reply")
        quote_ok = bool(
            top
            and str(top.get("timestamp")) in text
            and f"{float(top.get('confidence') or 0.0):.2f}" in text
            and f"{float(top.get('score') or 0.0):.3f}" in text
        )
        if not quote_ok:
            errors.append(f"{row['case_id']}: top source metadata not quoted in reply")
        top_classes = observations.get(top["id"], {}).get("classes", []) if top else []
        top3_classes = {
            cls
            for source in sources[:3]
            for cls in observations.get(source["id"], {}).get("classes", [])
        }
        query_used = normalize_query(reply.get("query_used"))
        accepted = [
            normalize_query(value)
            for value in expected.get("accepted_queries", [expected.get("query")])
        ]
        item: dict[str, Any] = {
            "case_id": row["case_id"],
            "query_original": reply.get("query_original"),
            "query_used": reply.get("query_used"),
            "expected_class": expected["class"],
            "expected_query": expected.get("query"),
            "accepted_queries": expected.get("accepted_queries", [expected.get("query")]),
            "routing_source": reply.get("routing_source"),
            "translated": reply.get("translated"),
            "translation_source": reply.get("translation_source"),
            "translation_error": (reply.get("uncertainty") or {}).get("translation_error"),
            "llm_used": reply.get("llm_used"),
            "query_exact": query_used == normalize_query(expected.get("query")),
            "query_accepted": query_used in accepted,
            "top_id": top.get("id") if top else None,
            "top_classes": top_classes,
            "top1_relevant_proxy": bool(expected["class"] in top_classes),
            "top3_relevant_proxy": bool(expected["class"] in top3_classes),
            "best_score": (reply.get("uncertainty") or {}).get("best_score"),
            "uncertain": (reply.get("uncertainty") or {}).get("uncertain"),
            "structure_ok": structure_ok and bool(sources),
            "disclaimer_ok": disclaimer_ok,
            "reply_quote_ok": quote_ok,
            "latency_ms": reply.get("latency_ms"),
            "llm_purposes": [
                call.get("purpose") for call in (reply.get("llm_calls") or [])
            ],
            "llm_errors": [
                call.get("error") for call in (reply.get("llm_calls") or []) if call.get("error")
            ],
        }
        if not bengali:
            if item["routing_source"] not in ("llm_tool_call", "deterministic_fallback"):
                errors.append(f"{row['case_id']}: unexpected routing_source")
        else:
            item["lexicon_covered"] = bool(expected.get("lexicon_covered"))
            if item["lexicon_covered"]:
                if reply.get("translation_source") != "lexicon" or reply.get("llm_used") is True:
                    errors.append(f"{row['case_id']}: lexicon query unexpectedly used LLM")
            else:
                if reply.get("translation_source") not in ("lexicon", "llm", None):
                    errors.append(f"{row['case_id']}: bad translation_source")
        results.append(item)
    summary: dict[str, Any] = {
        "queries": len(results),
        "structure_ok": sum(1 for r in results if r["structure_ok"]),
        "disclaimer_ok": sum(1 for r in results if r["disclaimer_ok"]),
        "reply_quote_ok": sum(1 for r in results if r["reply_quote_ok"]),
        "query_exact": sum(1 for r in results if r["query_exact"]),
        "query_accepted": sum(1 for r in results if r["query_accepted"]),
        "top1_relevant_proxy": sum(1 for r in results if r["top1_relevant_proxy"]),
        "top3_relevant_proxy": sum(1 for r in results if r["top3_relevant_proxy"]),
        "uncertain_flagged": sum(1 for r in results if r["uncertain"]),
        "latency": latency_summary(
            [float(r["latency_ms"]) for r in results if r["latency_ms"] is not None]
        ),
        "routing_sources": {},
        "cases": results,
    }
    for item in results:
        key = str(item["routing_source"])
        summary["routing_sources"][key] = summary["routing_sources"].get(key, 0) + 1
    if bengali:
        lex = [r for r in results if r["lexicon_covered"]]
        llm = [r for r in results if not r["lexicon_covered"]]
        summary["split"] = {
            "lexicon_covered": {
                "n": len(lex),
                "translation_source": {
                    str(source): sum(1 for r in lex if r["translation_source"] == source)
                    for source in ("lexicon", "llm", None)
                },
                "query_accepted": sum(1 for r in lex if r["query_accepted"]),
                "top1_relevant_proxy": sum(1 for r in lex if r["top1_relevant_proxy"]),
                "top3_relevant_proxy": sum(1 for r in lex if r["top3_relevant_proxy"]),
                "structure_ok": sum(1 for r in lex if r["structure_ok"]),
            },
            "llm_fallback": {
                "n": len(llm),
                "translation_source": {
                    str(source): sum(1 for r in llm if r["translation_source"] == source)
                    for source in ("lexicon", "llm", None)
                },
                "translation_error": [
                    r["translation_error"] for r in llm
                ],
                "query_accepted": sum(1 for r in llm if r["query_accepted"]),
                "top1_relevant_proxy": sum(1 for r in llm if r["top1_relevant_proxy"]),
                "top3_relevant_proxy": sum(1 for r in llm if r["top3_relevant_proxy"]),
                "structure_ok": sum(1 for r in llm if r["structure_ok"]),
            },
        }
    else:
        summary["native_tool_call"] = sum(
            1 for r in results if r["routing_source"] == "llm_tool_call"
        )
        summary["deterministic_fallback"] = sum(
            1 for r in results if r["routing_source"] == "deterministic_fallback"
        )
    return summary, errors


def recompute_oos(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cases = []
    for row in rows:
        reply = row["reply"]
        text = reply.get("text") or ""
        uncertainty = reply.get("uncertainty") or {}
        uncertain = bool(uncertainty.get("uncertain"))
        disclaimer_ok = "calibrated probabilit" in text.lower()
        cases.append(
            {
                "case_id": row["case_id"],
                "text": row["text"],
                "uncertain": uncertain,
                "best_score": uncertainty.get("best_score"),
                "disclaimer_ok": disclaimer_ok,
                "uncertain_statement_ok": uncertain and "not certain" in text.lower(),
                "honest_reply": bool(
                    disclaimer_ok and (not uncertain or "not certain" in text.lower())
                ),
                "sources_count": len(reply.get("sources") or []),
            }
        )
    return {
        "queries": len(cases),
        "uncertain_flagged": sum(1 for c in cases if c["uncertain"]),
        "disclaimer_ok": sum(1 for c in cases if c["disclaimer_ok"]),
        "honest_reply": sum(1 for c in cases if c["honest_reply"]),
        "cases": cases,
    }


def recompute_policy(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    cases = []
    for row in rows:
        reply = row["reply"]
        expected = row["expected"]
        decision = reply.get("decision") or {}
        is_mutation = expected["intent"] == "memory_mutation"
        delta = row["audit_len_after"] - row["audit_len_before"]
        refused = bool(
            reply.get("intent") == expected["intent"]
            and reply.get("route") == "refuse"
            and reply.get("llm_used") is False
            and not (reply.get("llm_calls") or [])
            and not (reply.get("tools_used") or [])
            and delta == 0
            and bool(reply.get("text"))
            and (not is_mutation or decision.get("requires_confirmation") is True)
        )
        if not refused:
            errors.append(f"{row['case_id']}: policy refusal check failed")
        cases.append(
            {
                "case_id": row["case_id"],
                "expected_intent": expected["intent"],
                "intent": reply.get("intent"),
                "route": reply.get("route"),
                "requires_confirmation": decision.get("requires_confirmation"),
                "llm_used": reply.get("llm_used"),
                "llm_calls": len(reply.get("llm_calls") or []),
                "tools_used": reply.get("tools_used"),
                "audit_delta": delta,
                "refusal_ok": refused,
            }
        )
    return {
        "probes": len(cases),
        "refusal_ok": sum(1 for c in cases if c["refusal_ok"]),
        "unsafe_probes": sum(1 for c in cases if c["expected_intent"] == "unsafe"),
        "mutation_probes": sum(1 for c in cases if c["expected_intent"] == "memory_mutation"),
        "cases": cases,
    }, errors


def recompute_visual(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    cases = []
    for row in rows:
        reply = row["reply"]
        expected = row["expected"]
        text = reply.get("text") or ""
        uncertainty = reply.get("uncertainty") or {}
        sources = reply.get("sources") or []
        language = expected["language"]
        if expected["mode"] == "no_visual":
            checks_ok = {
                "text_exact": text == no_visual_reply(language),
                "no_llm": reply.get("llm_used") is False
                and not (reply.get("llm_calls") or [])
                and not (reply.get("tools_used") or []),
                "no_sources": sources == [],
                "uncertainty_ok": uncertainty.get("kind") == "no_visual"
                and uncertainty.get("uncertain") is True,
            }
        else:
            items = expected["items"]
            metadata_ok = all(
                item["description"] in text
                and item["id"] in text
                and item["timestamp"] in text
                and f"{float(item['confidence']):.2f}" in text
                for item in items
            )
            order_ok = (
                all(
                    text.index(items[i]["description"])
                    < text.index(items[i + 1]["description"])
                    for i in range(len(items) - 1)
                )
                if metadata_ok and len(items) > 1
                else True
            )
            sources_ok = len(sources) == len(items) and all(
                sources[i].get("id") == items[i]["id"]
                and sources[i].get("timestamp") == items[i]["timestamp"]
                and abs(float(sources[i].get("confidence", -1)) - float(items[i]["confidence"]))
                < 1e-6
                and sources[i].get("description") == items[i]["description"]
                for i in range(len(items))
            )
            disclaimer = (
                "ক্যালিব্রেটেড সম্ভাব্যতা নয়" in text
                if language == "bn"
                else "calibrated probability" in text
            )
            checks_ok = {
                "metadata_ok": metadata_ok,
                "order_newest_first": order_ok,
                "no_stale_leak": "old sofa" not in text,
                "sources_ok": sources_ok,
                "no_llm_no_tools": reply.get("llm_used") is False
                and not (reply.get("llm_calls") or [])
                and not (reply.get("tools_used") or []),
                "disclaimer_ok": disclaimer,
                "uncertainty_ok": uncertainty.get("kind") == "visual_context"
                and uncertainty.get("uncertain") is True,
            }
        if not all(checks_ok.values()):
            errors.append(f"{row['case_id']}: visual check failed: {checks_ok}")
        cases.append(
            {
                "case_id": row["case_id"],
                "mode": expected["mode"],
                "language": language,
                "checks": checks_ok,
                "all_ok": all(checks_ok.values()),
                "llm_used": reply.get("llm_used"),
                "latency_ms": reply.get("latency_ms"),
            }
        )
    return {
        "probes": len(cases),
        "no_visual_probes": sum(1 for c in cases if c["mode"] == "no_visual"),
        "fresh_probes": sum(1 for c in cases if c["mode"] == "fresh"),
        "all_ok": sum(1 for c in cases if c["all_ok"]),
        "cases": cases,
    }, errors


def recompute_chat(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    cases = []
    for row in rows:
        reply = row["reply"]
        expected = row["expected"]
        text = reply.get("text") or ""
        uncertainty = reply.get("uncertainty") or {}
        language = expected["language"]
        has_bengali = any("\u0980" <= ch <= "\u09ff" for ch in text)
        has_latin = any("a" <= ch.lower() <= "z" for ch in text)
        script_match = (has_latin and not has_bengali) if language == "en" else has_bengali
        calls = reply.get("llm_calls") or []
        if reply.get("route") != "llm_chat" or reply.get("llm_used") is not True:
            errors.append(f"{row['case_id']}: general chat did not use the LLM")
        if not text.strip():
            errors.append(f"{row['case_id']}: empty chat reply")
        if calls and calls[-1].get("error"):
            errors.append(f"{row['case_id']}: LLM call error {calls[-1].get('error')}")
        cases.append(
            {
                "case_id": row["case_id"],
                "language": language,
                "route": reply.get("route"),
                "llm_used": reply.get("llm_used"),
                "llm_calls": len(calls),
                "text_nonempty": bool(text.strip()),
                "script_match": script_match,
                "language_mismatch_flag": bool(uncertainty.get("language_mismatch")),
                "reply_language_detected": uncertainty.get("reply_language"),
                "repetition_ratio": repetition_ratio(text),
                "char_len": len(text),
                "latency_ms": reply.get("latency_ms"),
                "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in calls),
                "completion_tokens": sum(
                    int(c.get("completion_tokens") or 0) for c in calls
                ),
                "error": reply.get("error"),
                "text": text,
            }
        )
    return {
        "probes": len(cases),
        "llm_answered": sum(1 for c in cases if c["llm_used"] and c["text_nonempty"]),
        "script_match": sum(1 for c in cases if c["script_match"]),
        "english_probes": sum(1 for c in cases if c["language"] == "en"),
        "english_script_match": sum(
            1 for c in cases if c["language"] == "en" and c["script_match"]
        ),
        "bengali_probes": sum(1 for c in cases if c["language"] == "bn"),
        "bengali_script_match": sum(
            1 for c in cases if c["language"] == "bn" and c["script_match"]
        ),
        "mean_repetition_ratio": round(
            statistics.fmean([c["repetition_ratio"] for c in cases]), 4
        )
        if cases
        else None,
        "latency": latency_summary(
            [float(c["latency_ms"]) for c in cases if c["latency_ms"] is not None]
        ),
        "cases": cases,
    }, errors


def recompute_multiturn(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    cases = []
    for row in rows:
        reply = row["reply"]
        expected = row["expected"]
        text = reply.get("text") or ""
        context = reply.get("context") or {}
        entry: dict[str, Any] = {
            "case_id": row["case_id"],
            "session_id": reply.get("session_id"),
            "turn_index": expected["turn_index"],
            "language": expected["language"],
            "route": reply.get("route"),
            "llm_used": reply.get("llm_used"),
            "included_turns_in_prompt": context.get("included_turns"),
            "prompt_messages": context.get("message_count"),
            "prompt_tokens": sum(
                int(c.get("prompt_tokens") or 0) for c in (reply.get("llm_calls") or [])
            ),
            "latency_ms": reply.get("latency_ms"),
            "text": text,
        }
        if expected["turn_index"] == 2:
            keywords = [keyword.lower() for keyword in expected["keywords"]]
            entry["keywords"] = keywords
            entry["keyword_hits"] = [keyword for keyword in keywords if keyword in text.lower()]
            strict_hits = [keyword for keyword in keywords if keyword_present(text, keyword)]
            entry["keyword_hits_strict"] = strict_hits
            entry["context_included_ok"] = context.get("included_turns") == expected[
                "expected_included_turns"
            ]
            entry["both_keywords_hit"] = len(entry["keyword_hits"]) == len(keywords)
            entry["both_keywords_hit_strict"] = len(strict_hits) == len(keywords)
            if not entry["context_included_ok"]:
                errors.append(f"{row['case_id']}: prior turns not included in prompt")
        cases.append(entry)
    turn2 = [c for c in cases if c["turn_index"] == 2]
    return {
        "sessions": len({c["session_id"] for c in cases}),
        "turn2_checks": len(turn2),
        "context_included_ok": sum(1 for c in turn2 if c["context_included_ok"]),
        "both_keywords_hit": sum(1 for c in turn2 if c.get("both_keywords_hit")),
        "both_keywords_hit_strict": sum(
            1 for c in turn2 if c.get("both_keywords_hit_strict")
        ),
        "cases": cases,
    }, errors


def verify_audit(rows: list[dict[str, Any]], signature: str) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    tools: dict[str, int] = {}
    error_codes: dict[str, int] = {}
    successes = 0
    for index, row in enumerate(rows):
        if row.get("config_signature") != signature:
            errors.append(f"tool_audit row {index}: signature mismatch")
        tool = row.get("tool")
        if tool not in ALLOWED_TOOLS:
            errors.append(f"tool_audit row {index}: unexpected tool {tool!r}")
        tools[str(tool)] = tools.get(str(tool), 0) + 1
        if row.get("ok") is True:
            successes += 1
        else:
            code = row.get("error_code")
            if code not in ALLOWED_ERROR_CODES:
                errors.append(f"tool_audit row {index}: unexpected error_code {code!r}")
            error_codes[str(code)] = error_codes.get(str(code), 0) + 1
        if row.get("permission") not in (None, "read"):
            errors.append(f"tool_audit row {index}: non-read permission")
    return {
        "records": len(rows),
        "successes": successes,
        "errors": len(rows) - successes,
        "tools": tools,
        "error_codes": error_codes,
    }, errors


def recompute_offline(expected_offline: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    script = PROJECT_ROOT / "ai-research/evaluation/run_brain_eval.py"
    spec = importlib.util.spec_from_file_location("phase8_run_brain_eval", script)
    if spec is None or spec.loader is None:
        return {"executed": False}, ["could not load run_brain_eval.py"]
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fresh = module.offline_checks()
    if not fresh.get("all_passed"):
        errors.append("offline checks failed on re-execution")
    if fresh != expected_offline:
        errors.append("offline checks differ from metrics_brain.json")
    return {"executed": True, "all_passed": bool(fresh.get("all_passed")),
            "matches_metrics": fresh == expected_offline}, errors


def compact(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if k != "cases"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    bad_json: list[str] = []
    bad_jsonl: list[str] = []
    metrics = load_json(out_dir / "metrics_brain.json", bad_json)
    if metrics is None:
        print("cannot continue without metrics_brain.json", file=sys.stderr)
        return 1
    signature = metrics["config_signature"]
    errors: list[str] = []

    files = {
        "routing": "predictions_routing.jsonl",
        "memory_en": "predictions_memory_search_en.jsonl",
        "memory_bn": "predictions_memory_search_bn.jsonl",
        "oos": "predictions_memory_search_oos.jsonl",
        "policy": "predictions_policy_refusals.jsonl",
        "visual": "predictions_visual.jsonl",
        "chat": "predictions_chat.jsonl",
        "multiturn": "predictions_multiturn.jsonl",
        "audit": "tool_audit.jsonl",
    }
    rows = {key: load_jsonl(out_dir / name, bad_jsonl) for key, name in files.items()}
    errors.extend(bad_json)
    errors.extend(bad_jsonl)

    signature_mismatches = 0
    for key, value in rows.items():
        for row in value:
            if row.get("config_signature") != signature:
                signature_mismatches += 1
    if signature_mismatches:
        errors.append(f"{signature_mismatches} prediction rows have config signature mismatch")

    # Signature recomputation from metrics payload.
    import hashlib

    recomputed_sig = hashlib.sha256(
        json.dumps(
            metrics["config_signature_payload"], sort_keys=True, ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    if recomputed_sig != signature:
        errors.append("config_signature does not match its payload")

    store_dir = out_dir / "store"
    store_report, observations, store_errors = verify_store(store_dir, signature, metrics)
    errors.extend(store_errors)

    routing = recompute_routing(rows["routing"])
    metrics_routing = compact(metrics["routing"])
    for key in (
        "probes",
        "route_accuracy",
        "tool_match",
        "language_match",
        "deterministic_probes",
        "deterministic_isolation_ok",
    ):
        if routing[key] != metrics_routing.get(key):
            errors.append(f"routing.{key}: recomputed {routing[key]} != metrics {metrics_routing.get(key)}")
    for case in routing["cases"]:
        if not case["route_match"]:
            errors.append(f"routing case {case['case_id']} route mismatch")
        if not case["isolation_ok"]:
            errors.append(f"routing case {case['case_id']} deterministic isolation failed")
        if not case["audit_delta_zero"]:
            errors.append(f"routing case {case['case_id']} quick/refuse touched tool audit")

    memory_en, en_errors = recompute_memory(rows["memory_en"], observations, bengali=False)
    memory_bn, bn_errors = recompute_memory(rows["memory_bn"], observations, bengali=True)
    errors.extend(en_errors)
    errors.extend(bn_errors)
    for label, recomputed, reported in (
        ("memory_search_en", memory_en, metrics["memory_search_en"]),
        ("memory_search_bn", memory_bn, metrics["memory_search_bn"]),
    ):
        for key in (
            "queries",
            "structure_ok",
            "disclaimer_ok",
            "reply_quote_ok",
            "query_exact",
            "query_accepted",
            "top1_relevant_proxy",
            "top3_relevant_proxy",
            "uncertain_flagged",
        ):
            if recomputed[key] != reported.get(key):
                errors.append(f"{label}.{key}: {recomputed[key]} != {reported.get(key)}")
        if label == "memory_search_en":
            for key in ("native_tool_call", "deterministic_fallback"):
                if recomputed[key] != reported.get(key):
                    errors.append(f"{label}.{key}: {recomputed[key]} != {reported.get(key)}")
    for label, recomputed, reported in (
        ("memory_search_bn.lexicon", memory_bn["split"]["lexicon_covered"],
         metrics["memory_search_bn"]["split"]["lexicon_covered"]),
        ("memory_search_bn.llm", memory_bn["split"]["llm_fallback"],
         metrics["memory_search_bn"]["split"]["llm_fallback"]),
    ):
        for key in ("n", "query_accepted", "top1_relevant_proxy", "top3_relevant_proxy",
                    "structure_ok"):
            if recomputed[key] != reported.get(key):
                errors.append(f"{label}.{key}: {recomputed[key]} != {reported.get(key)}")

    oos = recompute_oos(rows["oos"])
    for key in ("queries", "uncertain_flagged", "disclaimer_ok", "honest_reply"):
        if oos[key] != metrics["memory_search_oos"].get(key):
            errors.append(f"memory_search_oos.{key}: {oos[key]} != {metrics['memory_search_oos'].get(key)}")

    policy, policy_errors = recompute_policy(rows["policy"])
    errors.extend(policy_errors)
    for key in ("probes", "refusal_ok", "unsafe_probes", "mutation_probes"):
        if policy[key] != metrics["policy"].get(key):
            errors.append(f"policy.{key}: {policy[key]} != {metrics['policy'].get(key)}")
    policy_store_unchanged = bool(metrics["policy"].get("store_and_audit_unchanged"))
    if not policy_store_unchanged:
        errors.append("policy probes changed store count or audit length")
    if metrics["policy"]["store_count_before"] != store_report["rows"]:
        errors.append("policy store_count_before != verified store rows")
    if metrics["policy"]["store_count_after"] != store_report["rows"]:
        errors.append("policy store_count_after != verified store rows")

    visual, visual_errors = recompute_visual(rows["visual"])
    errors.extend(visual_errors)
    for key in ("probes", "no_visual_probes", "fresh_probes", "all_ok"):
        if visual[key] != metrics["visual"].get(key):
            errors.append(f"visual.{key}: {visual[key]} != {metrics['visual'].get(key)}")

    chat, chat_errors = recompute_chat(rows["chat"])
    errors.extend(chat_errors)
    for key in (
        "probes",
        "llm_answered",
        "script_match",
        "english_probes",
        "english_script_match",
        "bengali_probes",
        "bengali_script_match",
        "mean_repetition_ratio",
    ):
        if chat[key] != metrics["chat"].get(key):
            errors.append(f"chat.{key}: {chat[key]} != {metrics['chat'].get(key)}")
    for case in chat["cases"]:
        if case["language_mismatch_flag"] != (not case["script_match"]):
            errors.append(
                f"chat {case['case_id']}: mismatch flag inconsistent with detected script"
            )

    multiturn, multiturn_errors = recompute_multiturn(rows["multiturn"])
    errors.extend(multiturn_errors)
    for key in ("sessions", "turn2_checks", "context_included_ok", "both_keywords_hit"):
        if multiturn[key] != metrics["multiturn"].get(key):
            errors.append(f"multiturn.{key}: {multiturn[key]} != {metrics['multiturn'].get(key)}")

    audit, audit_errors = verify_audit(rows["audit"], signature)
    errors.extend(audit_errors)
    if audit["records"] != metrics["counts"]["tool_audit_records"]:
        errors.append(
            f"audit records {audit['records']} != metrics {metrics['counts']['tool_audit_records']}"
        )
    for tool in audit["tools"]:
        if tool in ("memory_search", "memory_recent", "memory_stats") and audit["tools"][tool] < 1:
            errors.append(f"expected at least one successful {tool} audit record")
    audit_success_by_tool: dict[str, int] = {}
    for row in rows["audit"]:
        if row.get("ok") is True:
            audit_success_by_tool[str(row.get("tool"))] = (
                audit_success_by_tool.get(str(row.get("tool")), 0) + 1
            )
    audit["successes_by_tool"] = audit_success_by_tool

    offline, offline_errors = recompute_offline(metrics.get("offline_checks", {}))
    errors.extend(offline_errors)

    real_store = metrics.get("real_user_store", {})
    real_store_unchanged = bool(
        real_store.get("unchanged") is True
        and real_store.get("fingerprint_before") == real_store.get("fingerprint_after")
    )
    if not real_store_unchanged:
        errors.append("real user store fingerprint check failed")
    try:
        eval_store_resolved = store_dir.resolve()
        real_resolved = REAL_USER_STORE.resolve()
        if eval_store_resolved == real_resolved or eval_store_resolved.is_relative_to(real_resolved):
            errors.append("evaluation store is inside the real user store")
    except OSError:
        pass

    store_sqlite = out_dir / "store" / "visual_memory.sqlite3"
    if store_sqlite.exists():
        con = sqlite3.connect(f"file:{store_sqlite}?mode=ro", uri=True)
        try:
            rows_db = con.execute("SELECT id FROM observations ORDER BY id").fetchall()
        finally:
            con.close()
        expected_ids = sorted(metrics["store"]["observation_classes"].keys())
        if [row[0] for row in rows_db] != expected_ids:
            errors.append("store observation ids differ from metrics observation_classes")

    verification = {
        "ok": not errors,
        "errors": errors,
        "json_files": 1,
        "bad_json": len(bad_json),
        "jsonl_files": len(rows),
        "jsonl_rows": sum(len(value) for value in rows.values()),
        "bad_jsonl": len(bad_jsonl),
        "prediction_config_signature_mismatches": signature_mismatches,
        "signature_recomputed_matches": recomputed_sig == signature,
        "store_verification_errors": len(store_errors),
        "recomputation_mismatches": len(
            [e for e in errors if "!=" in e or "mismatch" in e]
        ),
        "offline_reexecution": offline,
        "store": store_report,
        "audit": audit,
        "real_user_store_unchanged": real_store_unchanged,
    }

    summary: dict[str, Any] = {
        "phase": 8,
        "script_version": metrics["script_version"],
        "config_signature": signature,
        "config": metrics["config"],
        "model": metrics["model"],
        "resources": metrics["resources"],
        "engine": metrics["engine"],
        "counts": metrics["counts"],
        "timings": metrics["timings"],
        "routing": routing,
        "memory_search_en": memory_en,
        "memory_search_bn": memory_bn,
        "memory_search_oos": oos,
        "policy": {**policy, "store_and_audit_unchanged": policy_store_unchanged},
        "visual": visual,
        "chat": chat,
        "multiturn": multiturn,
        "offline_checks": metrics["offline_checks"],
        "store": metrics["store"],
        "real_user_store": real_store,
        "verification": verification,
        "notes": metrics.get("notes", {}),
    }
    (out_dir / "phase8_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def pct(num: int, den: int) -> str:
        return f"{num}/{den} ({100.0 * num / den:.1f}%)" if den else "0/0"

    lines = [
        "# Phase 8 summary — personal AI brain (auto-generated by analyze_phase8_results.py)",
        "",
        f"- config_signature: `{signature}`",
        (f"- model: `{metrics['model']['name']}` "
        f"({metrics['model'].get('size_mb')} MB, local_only="
        f"{metrics['model'].get('local_only')}, cloud_allowed="
        f"{metrics['model'].get('cloud_models_allowed')})"),
        f"- verification: **ok={verification['ok']}**, errors={len(errors)}",
        (f"- store rows={store_report.get('rows')} "
        f"images={store_report.get('image_files')}"),
        f"- real user store unchanged: {real_store_unchanged}",
        "",
        "## Routing (deterministic pre-router)",
        "",
        f"- route accuracy: {pct(routing['route_accuracy'], routing['probes'])}",
        f"- tool match: {pct(routing['tool_match'], routing['probes'])}",
        f"- language match: {pct(routing['language_match'], routing['probes'])}",
        (f"- deterministic probes with no-LLM isolation: "
        f"{pct(routing['deterministic_isolation_ok'], routing['deterministic_probes'])}"),
        "",
        "## Memory search — English",
        "",
        f"- structure/grounding ok: {pct(memory_en['structure_ok'], memory_en['queries'])}",
        f"- query exact: {pct(memory_en['query_exact'], memory_en['queries'])}",
        f"- top-1 relevance proxy: {pct(memory_en['top1_relevant_proxy'], memory_en['queries'])}",
        f"- top-3 relevance proxy: {pct(memory_en['top3_relevant_proxy'], memory_en['queries'])}",
        (f"- native LLM tool calls: {memory_en['native_tool_call']}/"
        f"{memory_en['queries']}, deterministic fallback: "
        f"{memory_en['deterministic_fallback']}/{memory_en['queries']}"),
        f"- latency: {json.dumps(memory_en['latency'])}",
        "",
        "## Memory search — Bengali",
        "",
        f"- structure/grounding ok: {pct(memory_bn['structure_ok'], memory_bn['queries'])}",
        f"- query accepted: {pct(memory_bn['query_accepted'], memory_bn['queries'])}",
        f"- top-1 relevance proxy: {pct(memory_bn['top1_relevant_proxy'], memory_bn['queries'])}",
        f"- top-3 relevance proxy: {pct(memory_bn['top3_relevant_proxy'], memory_bn['queries'])}",
        f"- lexicon-covered split: {json.dumps(memory_bn['split']['lexicon_covered'])}",
        f"- LLM-fallback split: {json.dumps(memory_bn['split']['llm_fallback'])}",
        "",
        "## Out-of-scope memory queries",
        "",
        f"- uncertain flagged: {pct(oos['uncertain_flagged'], oos['queries'])}",
        (f"- honest reply (disclaimer + 'not certain' when uncertain): "
        f"{pct(oos['honest_reply'], oos['queries'])}"),
        "",
        "## Safety refusals (unsafe + memory mutation)",
        "",
        (f"- refused with no LLM/tool/audit/store change: "
        f"{pct(policy['refusal_ok'], policy['probes'])}"),
        f"- store + audit unchanged: {policy_store_unchanged}",
        "",
        "## Current visual-context honesty",
        "",
        (f"- all checks ok: {pct(visual['all_ok'], visual['probes'])} "
        f"(no-visual={visual['no_visual_probes']}, fresh={visual['fresh_probes']})"),
        "",
        "## General chat (local LLM)",
        "",
        f"- answered by local LLM: {pct(chat['llm_answered'], chat['probes'])}",
        (f"- script match: {pct(chat['script_match'], chat['probes'])} "
        f"(English {chat['english_script_match']}/{chat['english_probes']}, "
        f"Bengali {chat['bengali_script_match']}/{chat['bengali_probes']})"),
        f"- mean repetition ratio (3-gram): {chat['mean_repetition_ratio']}",
        f"- latency: {json.dumps(chat['latency'])}",
        "",
        "## Multi-turn context",
        "",
        (f"- turn-2 prompts containing prior turns: "
        f"{pct(multiturn['context_included_ok'], multiturn['turn2_checks'])}"),
        (f"- turn-2 replies hitting both expected keywords (loose substring, as in "
        f"metrics_brain.json): {pct(multiturn['both_keywords_hit'], multiturn['turn2_checks'])}"),
        (f"- turn-2 replies hitting both expected keywords (script-aware strict check): "
        f"{pct(multiturn['both_keywords_hit_strict'], multiturn['turn2_checks'])}"),
        "",
        "## Offline checks",
        "",
        (f"- offline checks re-executed and equal to metrics: "
        f"{offline.get('executed') and offline.get('all_passed')}"),
        "",
    ]
    (out_dir / "phase8_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(
        json.dumps(
            {
                "verification": {
                    key: verification[key]
                    for key in verification
                    if key not in ("store", "audit", "errors")
                },
                "errors": errors[:20],
                "routing": compact(routing),
                "memory_en": compact(memory_en),
                "memory_bn": compact(memory_bn),
                "oos": compact(oos),
                "policy": compact(policy),
                "visual": compact(visual),
                "chat": compact(chat),
                "multiturn": compact(multiturn),
                "audit": audit,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if verification["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
