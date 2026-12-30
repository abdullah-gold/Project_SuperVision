#!/usr/bin/env python3
"""Aggregate and verify Phase 7 visual-memory evaluation artifacts.

Reads /mnt/supervision-ai/experiments/phase7/ (metrics, prediction JSONL files and the
evaluation SQLite store), independently recomputes retrieval metrics from the saved
rankings, verifies every ranked id exists in the store, checks embedding blobs and
image files, and writes phase7_summary.json / phase7_summary.md.

Examples:
    uv run python ai-research/evaluation/analyze_phase7_results.py
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DIR = Path("/mnt/supervision-ai/experiments/phase7")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def average_precision(relevances: list[bool]) -> float:
    hits = 0
    total = 0.0
    for rank, relevant in enumerate(relevances, 1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def first_rank(relevances: list[bool]) -> int | None:
    for rank, relevant in enumerate(relevances, 1):
        if relevant:
            return rank
    return None


def verify_store(store_dir: Path, metrics: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    db_path = store_dir / "visual_memory.sqlite3"
    errors: list[str] = []
    if not db_path.is_file():
        return {"present": False}, [f"missing db: {db_path}"]
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT id, timestamp, created_at, confidence, description, source, tags, "
            "image_file, image_sha256, width, height, embedding_model, embedding_dim, "
            "embedding, extra FROM observations ORDER BY id"
        ).fetchall()
    finally:
        connection.close()

    images_dir = store_dir / "images"
    image_files = sorted(path.name for path in images_dir.iterdir() if path.is_file())
    db_ids = [row["id"] for row in rows]
    db_image_files = sorted(row["image_file"] for row in rows)
    dims = sorted({int(row["embedding_dim"]) for row in rows})
    norm_errors: list[float] = []
    blob_sizes: set[int] = set()
    bad_images: list[str] = []
    for row in rows:
        blob = row["embedding"]
        blob_sizes.add(len(blob))
        vec = np.frombuffer(blob, dtype="<f4")
        norm = float(np.linalg.norm(vec))
        norm_errors.append(abs(1.0 - norm))
        image_path = images_dir / row["image_file"]
        if not image_path.is_file():
            bad_images.append(row["id"])
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception:  # noqa: BLE001 - verification only
            bad_images.append(row["id"])
    if len(rows) != metrics["counts"]["gallery_saved"]:
        errors.append(f"store rows {len(rows)} != gallery_saved {metrics['counts']['gallery_saved']}")
    if image_files != db_image_files:
        errors.append("store image files do not match observation image_file column")
    if dims != [512] or blob_sizes != {2048}:
        errors.append(f"unexpected embedding dims/blobs: dims={dims} blobs={blob_sizes}")
    if bad_images:
        errors.append(f"missing/corrupt stored images: {bad_images[:5]} (n={len(bad_images)})")
    if max(norm_errors, default=0.0) > 1e-4:
        errors.append(f"stored embedding norm error max={max(norm_errors):.6f}")
    timestamps = [str(row["timestamp"]) for row in rows]
    confidences = [float(row["confidence"]) for row in rows]
    report = {
        "present": True,
        "db_bytes": db_path.stat().st_size,
        "rows": len(rows),
        "image_files": len(image_files),
        "image_bytes": sum(path.stat().st_size for path in images_dir.iterdir() if path.is_file()),
        "embedding_dims": dims,
        "embedding_blob_bytes": sorted(blob_sizes),
        "embedding_norm_max_abs_error": round(max(norm_errors, default=0.0), 8),
        "unique_ids": len(set(db_ids)),
        "ids": db_ids,
        "image_files_match_db": image_files == db_image_files,
        "all_images_readable": not bad_images,
        "timestamps_present": all(bool(value) for value in timestamps),
        "confidence_min": round(min(confidences), 4) if confidences else None,
        "confidence_max": round(max(confidences), 4) if confidences else None,
        "embedding_models": sorted({str(row["embedding_model"]) for row in rows}),
    }
    return report, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    metrics_path = out_dir / "metrics_visual_memory.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    signature = metrics["config_signature"]
    verification: dict[str, Any] = {}
    errors: list[str] = []

    text_rows = load_jsonl(out_dir / "predictions_text_queries.jsonl")
    image_rows = load_jsonl(out_dir / "predictions_image_queries.jsonl")
    bn_rows = load_jsonl(out_dir / "predictions_bengali_queries.jsonl")
    oos_rows = load_jsonl(out_dir / "predictions_out_of_scope.jsonl")

    # Signature checks on every prediction row.
    signature_bad = 0
    for rows in (text_rows, image_rows, bn_rows, oos_rows):
        signature_bad += sum(1 for row in rows if row.get("config_signature") != signature)
    verification["prediction_config_signature_mismatches"] = signature_bad
    if signature_bad:
        errors.append(f"{signature_bad} prediction rows have a mismatched config_signature")

    verification["store_info"], store_errors = verify_store(out_dir / "store", metrics)
    verification["store_errors"] = store_errors
    errors.extend(store_errors)
    known_ids = set(verification["store_info"].get("ids", []))

    # Count checks.
    counts = metrics["counts"]
    count_checks = {
        "text_rows_match": len(text_rows) == counts["text_queries"],
        "image_rows_match": len(image_rows) == counts["image_queries"],
        "bengali_rows_match": len(bn_rows) == counts["bengali_queries"],
        "oos_rows_match": len(oos_rows) == counts["out_of_scope_queries"],
        "gallery_saved_match": verification["store_info"].get("rows") == counts["gallery_saved"],
        "save_errors_zero": counts["gallery_errors"] == 0,
    }
    for name, ok in count_checks.items():
        if not ok:
            errors.append(f"count check failed: {name}")
    verification["count_checks"] = count_checks

    # Recompute text retrieval metrics from saved rankings.
    text_recomputed = {
        "queries": len(text_rows),
        "map": round(statistics.fmean(r["ap"] for r in text_rows), 6),
        "mrr": round(statistics.fmean(r["mrr"] for r in text_rows), 6),
        "hit_at_1": round(statistics.fmean(float(r["hit_at_1"]) for r in text_rows), 6),
        "hit_at_5": round(statistics.fmean(float(r["hit_at_5"]) for r in text_rows), 6),
        "hit_at_10": round(statistics.fmean(float(r["hit_at_10"]) for r in text_rows), 6),
        "uncertain_rate": round(statistics.fmean(float(r["uncertain"]) for r in text_rows), 6),
    }
    recompute_errors = 0
    for row in text_rows:
        relevances = [bool(item["relevant"]) for item in row["ranked"]]
        if abs(average_precision(relevances) - row["ap"]) > 1e-5:
            recompute_errors += 1
        ranked_ids = [item["id"] for item in row["ranked"]]
        if len(set(ranked_ids)) != len(ranked_ids):
            recompute_errors += 1
        if any(obs_id not in known_ids for obs_id in ranked_ids):
            recompute_errors += 1
        # Full ranking over the store should contain every saved observation.
        if len(ranked_ids) != len(known_ids) or len(relevances) != len(known_ids):
            recompute_errors += 1
    for field, value in text_recomputed.items():
        metric_field = {
            "queries": "queries",
            "map": "map",
            "mrr": "mrr",
            "hit_at_1": "hit_at_1",
            "hit_at_5": "hit_at_5",
            "hit_at_10": "hit_at_10",
            "uncertain_rate": "uncertain_rate",
        }[field]
        if abs(float(metrics["text_retrieval"][metric_field]) - float(value)) > 1e-6:
            errors.append(f"text metric mismatch for {field}: {metrics['text_retrieval'][metric_field]} vs {value}")
    if recompute_errors:
        errors.append(f"text prediction recomputation/id errors: {recompute_errors}")
    verification["text_ranking_errors"] = recompute_errors
    verification["text_recomputed"] = text_recomputed

    # Recompute image retrieval metrics from saved rankings.
    image_recomputed = {
        "queries": len(image_rows),
        "hit_at_1": round(statistics.fmean(float(r["hit_at_1"]) for r in image_rows), 6),
        "hit_at_5": round(statistics.fmean(float(r["hit_at_5"]) for r in image_rows), 6),
        "precision_at_5": round(statistics.fmean(r["precision_at_5"] for r in image_rows), 6),
        "mrr": round(statistics.fmean(r["mrr"] for r in image_rows), 6),
    }
    ap_values = [r["ap_at_10"] for r in image_rows if r["ap_at_10"] is not None]
    image_recomputed["map_at_10"] = round(statistics.fmean(ap_values), 6) if ap_values else None
    image_rank_errors = 0
    for row in image_rows:
        top_ids = [item["id"] for item in row["top10"]]
        if any(obs_id not in known_ids for obs_id in top_ids):
            image_rank_errors += 1
        relevances = [bool(item["relevant"]) for item in row["top10"]]
        recomputed_precision = sum(1 for rel in relevances[:5] if rel) / 5.0
        if abs(recomputed_precision - row["precision_at_5"]) > 1e-6:
            image_rank_errors += 1
        if row["ap_at_10"] is not None and (
            abs(average_precision(relevances[:10]) - row["ap_at_10"]) > 1e-5
        ):
            image_rank_errors += 1
        if bool(relevances and relevances[0]) != bool(row["hit_at_1"]):
            image_rank_errors += 1
        if any(relevances[:5]) != bool(row["hit_at_5"]):
            image_rank_errors += 1
    for field, value in image_recomputed.items():
        if isinstance(value, float) and abs(float(metrics["image_retrieval"][field]) - value) > 1e-6:
            errors.append(f"image metric mismatch for {field}")
        if isinstance(value, int) and metrics["image_retrieval"][field] != value:
            errors.append(f"image metric mismatch for {field}")
    if image_rank_errors:
        errors.append(f"image prediction recomputation/id errors: {image_rank_errors}")
    verification["image_ranking_errors"] = image_rank_errors
    verification["image_recomputed"] = image_recomputed

    # Bengali probe recomputation + pairing checks.
    bn_errors = 0
    bn_ap_values = []
    for row in bn_rows:
        bn_ap_values.append(row["ap"])
        if not row.get("total_relevant", 0) > 0:
            bn_errors += 1
        if not row.get("bengali_query") or not row.get("english_query"):
            bn_errors += 1
        if row["bengali_tokens"] <= 0 or row["english_tokens"] <= 0:
            bn_errors += 1
    if bn_rows and abs(statistics.fmean(bn_ap_values) - metrics["bengali_probe"]["map"]) > 1e-6:
        errors.append("bengali probe mAP mismatch")
    if bn_errors:
        errors.append(f"bengali prediction errors: {bn_errors}")
    verification["bengali_errors"] = bn_errors

    # Threshold sweep recomputation from predictions.
    sweep_errors = 0
    sweep_recomputed = []
    for entry in metrics["out_of_scope"]["threshold_sweep"]:
        threshold = float(entry["threshold"])
        in_domain = sum(1 for r in text_rows if r["best_score"] < threshold) / len(text_rows)
        oos = sum(1 for r in oos_rows if r["best_score"] < threshold) / len(oos_rows)
        sweep_recomputed.append(
            {
                "threshold": threshold,
                "in_domain_text_uncertain_rate": round(in_domain, 6),
                "out_of_scope_uncertain_rate": round(oos, 6),
            }
        )
        if abs(in_domain - entry["in_domain_text_uncertain_rate"]) > 1e-6:
            sweep_errors += 1
        if abs(oos - entry["out_of_scope_uncertain_rate"]) > 1e-6:
            sweep_errors += 1
    if sweep_errors:
        errors.append(f"threshold sweep mismatches: {sweep_errors}")
    verification["threshold_sweep_errors"] = sweep_errors
    verification["threshold_sweep_recomputed"] = sweep_recomputed
    if [row["query"] for row in oos_rows] != [p["query"] for p in metrics["out_of_scope"]["probes"]]:
        errors.append("out-of-scope probe order/content mismatch")

    # Behavioral checks from the metrics file.
    behavior = {
        "self_top1_rate": metrics["self_retrieval"]["self_top1_rate"],
        "self_top1_ok": metrics["self_retrieval"]["self_top1_rate"] == 1.0,
        "filters_ok": all(
            bool(metrics["filters"][key])
            for key in (
                "min_confidence_ok",
                "time_window_ok",
                "tag_ok",
                "search_filtered_uncertain_when_excluded",
            )
        ),
        "persistence_ok": bool(
            metrics["persistence"]["count_ok"] and metrics["persistence"]["reopen_self_top1"]
        ),
        "deletion_all_passed": bool(metrics["deletion"]["all_passed"]),
        "save_errors": counts["gallery_errors"],
        "determinism_image_min_cos": metrics["determinism"]["image_self_cosine_min"],
        "determinism_text_min_cos": metrics["determinism"]["text_self_cosine_min"],
        "deletion": metrics["deletion"],
        "filters": metrics["filters"],
        "persistence": metrics["persistence"],
    }
    for key in ("self_top1_ok", "filters_ok", "persistence_ok", "deletion_all_passed"):
        if not behavior[key]:
            errors.append(f"behavior check failed: {key}")
    verification["behavior"] = behavior

    # JSON / JSONL structural checks.
    json_files = sorted(out_dir.glob("*.json"))
    jsonl_files = sorted(out_dir.glob("*.jsonl"))
    bad_json = 0
    for path in json_files:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - verification only
            bad_json += 1
    bad_jsonl = 0
    jsonl_rows = 0
    for path in jsonl_files:
        try:
            rows = load_jsonl(path)
            jsonl_rows += len(rows)
        except Exception:  # noqa: BLE001 - verification only
            bad_jsonl += 1
    verification["json_files"] = len(json_files)
    verification["bad_json"] = bad_json
    verification["jsonl_files"] = len(jsonl_files)
    verification["jsonl_rows"] = jsonl_rows
    verification["bad_jsonl"] = bad_jsonl
    if bad_json or bad_jsonl:
        errors.append(f"bad JSON/JSONL files: json={bad_json} jsonl={bad_jsonl}")
    if jsonl_rows != len(text_rows) + len(image_rows) + len(bn_rows) + len(oos_rows):
        errors.append("JSONL row total mismatch")

    verification["errors"] = errors
    verification["ok"] = not errors

    summary = {
        "phase": 7,
        "out_dir": str(out_dir),
        "config_signature": signature,
        "config": metrics["config"],
        "engine": metrics["engine"],
        "rss_mb": metrics["rss_mb"],
        "gpu": metrics["gpu"],
        "counts": counts,
        "timings": metrics["timings"],
        "determinism": metrics["determinism"],
        "text_retrieval": metrics["text_retrieval"],
        "image_retrieval": metrics["image_retrieval"],
        "self_retrieval": metrics["self_retrieval"],
        "bengali_probe": metrics["bengali_probe"],
        "out_of_scope": metrics["out_of_scope"],
        "filters": metrics["filters"],
        "persistence": metrics["persistence"],
        "deletion": metrics["deletion"],
        "store": metrics["store"],
        "verification": {k: v for k, v in verification.items() if k != "store_info"},
        "store_verification": {
            k: v for k, v in verification["store_info"].items() if k != "ids"
        },
        "not_applicable_or_missing": [
            "No natural user photo gallery or Bengali/English speech queries were available; evaluation uses COCO val2017 images and English class-name text queries.",
            "No human-rated relevance judgments; text relevance is COCO class membership and image relevance is class-set overlap (noisy proxy).",
            "CLIP ViT-B/32 is an English-text encoder; Bengali text queries are measured as a limitation probe, not a supported feature.",
            "No REST/WebSocket API endpoint or phone integration; this phase evaluates the local library + SQLite store.",
            "No live multi-user/concurrent writer stress test, no encryption-at-rest/key management, no backup/restore test.",
        ],
    }
    (out_dir / "phase7_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "phase7_summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"wrote {out_dir / 'phase7_summary.json'} and phase7_summary.md")
    print(f"verification ok={verification['ok']} errors={len(errors)}")
    for error in errors:
        print(f"  ERROR: {error}")
    return 0 if verification["ok"] else 1


def render_markdown(summary: dict[str, Any]) -> str:
    text = summary["text_retrieval"]
    image = summary["image_retrieval"]
    bn = summary["bengali_probe"]
    timings = summary["timings"]
    counts = summary["counts"]
    verification = summary["verification"]
    store = summary["store_verification"]
    engine = summary["engine"]
    lines = [
        "# Phase 7 Visual Memory Evaluation Summary",
        "",
        f"- Config signature: `{summary['config_signature']}`",
        f"- Script version: `{summary['config']['script_version']}`",
        f"- Dataset: `{summary['config']['dataset']}` (existing local COCO val2017; no download)",
        f"- Gallery saved: {counts['gallery_saved']} observations ({counts['unique_classes_in_gallery']} COCO classes); query images: {counts['query_images']}; text queries: {counts['text_queries']}; Bengali probes: {counts['bengali_queries']}; out-of-scope probes: {counts['out_of_scope_queries']}",
        f"- Embedder: CLIP `{engine['model']}` ({engine['embedding_dim']}-d, device `{engine['device']}`, {engine['weights_size_mb']} MB weights, load {engine['load_s']} s)",
        f"- RSS: before load {summary['rss_mb']['before_load']} MB, after load {summary['rss_mb']['after_load']} MB, end {summary['rss_mb']['end']} MB; GPU: {summary['gpu']}",
        f"- Matched threshold: {summary['config']['match_threshold']}",
        "",
        "## Timing (ms)",
        "",
        "| Operation | n | mean | median | p95 | min | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def timing_row(label: str, item: dict[str, Any]) -> str:
        if not item or not item.get("n"):
            return f"| {label} | 0 | — | — | — | — | — |"
        return (
            f"| {label} | {item['n']} | {item['mean_ms']} | {item['median_ms']} | "
            f"{item['p95_ms']} | {item['min_ms']} | {item['max_ms']} |"
        )

    lines.extend(
        [
            timing_row("save observation (embed+write)", timings["save_observation"]),
            timing_row("embed image (sample)", timings["embed_image_cpu_sample"]),
            timing_row("embed text (sample)", timings["embed_text_cpu_sample"]),
            timing_row("search text", timings["search_text"]),
            timing_row("search image", timings["search_image"]),
            "",
            "## Retrieval proxy",
            "",
            "| Task | n | mAP | MRR | hit@1 | hit@5 | hit@10 | uncertain (default) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| Text query (COCO class name) -> saved observation | {text['queries']} | {text['map']} | {text['mrr']} | {text['hit_at_1']} | {text['hit_at_5']} | {text['hit_at_10']} | {text['uncertain_rate']} |",
            f"| Image query (held-out COCO) -> saved observation | {image['queries']} | {image['map_at_10']} | {image['mrr']} | {image['hit_at_1']} | {image['hit_at_5']} | — | {image['uncertain_rate']} |",
            "",
            (
                "- Text relevance = image's COCO labels contain the queried class; MRR/hit over full ranking; "
                f"macro recall@1/5/10 = {text['recall_at_1_macro']}/{text['recall_at_5_macro']}/{text['recall_at_10_macro']}; "
                f"best score min/median/max = {text['best_score_min']}/{text['best_score_median']}/{text['best_score_max']}."
            ),
            (
                "- Image relevance = query and saved image share at least one COCO class (noisy scene/co-occurrence proxy); "
                f"class available in gallery for {image['class_available_queries']}/{image['queries']} queries; "
                f"precision@5 = {image['precision_at_5']}; mean best score = {image['mean_best_score']}."
            ),
            (
                f"- Exact self-retrieval: {summary['self_retrieval']['checks']} checks, top-1 rate = "
                f"{summary['self_retrieval']['self_top1_rate']}, min score = {summary['self_retrieval']['min_top1_score']}, "
                f"max |1-score| = {summary['self_retrieval']['max_abs_score_error_from_one']}."
            ),
            (
                f"- Determinism: image self-cosine min = {summary['determinism']['image_self_cosine_min']}, "
                f"text self-cosine min = {summary['determinism']['text_self_cosine_min']}, "
                f"stored vector norm range = {summary['determinism']['stored_vector_norm_min']}–{summary['determinism']['stored_vector_norm_max']}."
            ),
            "",
            "## Bengali text-query probe (limitation measurement, not a supported feature)",
            "",
        ]
    )
    if bn.get("queries"):
        lines.extend(
            [
                "| Query language | n | mAP | hit@1 | hit@5 | recall@1 macro | recall@5 macro | mean best score | uncertain |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| Bengali (native script) | {bn['queries']} | {bn['map']} | {bn['hit_at_1']} | {bn['hit_at_5']} | {bn['recall_at_1_macro']} | {bn['recall_at_5_macro']} | {bn['mean_best_score']} | {bn['uncertain_rate']} |",
                f"| Paired English | {bn['queries']} | {bn['paired_english_map']} | {bn['paired_english_hit_at_1']} | — | — | — | — | — |",
                "",
                (
                    f"Token counts per query: Bengali mean {bn['mean_bengali_tokens']} vs English mean {bn['mean_english_tokens']} "
                    "(CLIP's English BPE tokenizer fragments Bengali script)."
                ),
            ]
        )
    else:
        lines.append("- No Bengali probe classes were present in the gallery.")
    lines.extend(
        [
            "",
            "## Out-of-scope probes and threshold sweep",
            "",
            "| Query | Best score | Top saved id | Uncertain at default |",
            "|---|---:|---|---|",
        ]
    )
    for probe in summary["out_of_scope"]["probes"]:
        lines.append(
            f"| {probe['query']} | {probe['best_score']} | {probe['top_ids'][0] if probe['top_ids'] else '—'} | {probe['uncertain_at_default']} |"
        )
    lines.extend(
        [
            "",
            "| Threshold | In-domain text queries uncertain | Out-of-scope probes uncertain |",
            "|---:|---:|---:|",
        ]
    )
    for entry in summary["out_of_scope"]["threshold_sweep"]:
        lines.append(
            f"| {entry['threshold']} | {entry['in_domain_text_uncertain_rate']} | {entry['out_of_scope_uncertain_rate']} |"
        )
    lines.extend(
        [
            "",
            "## Store, filters, persistence, deletion",
            "",
            f"- Store: {store['rows']} rows, {store['image_files']} image files, DB {store['db_bytes']} bytes, images {store['image_bytes']} bytes, embedding blobs {store['embedding_blob_bytes']} bytes (dims {store['embedding_dims']}), max norm error {store['embedding_norm_max_abs_error']}.",
            f"- Filters: min-confidence {summary['filters']['min_confidence']} -> {summary['filters']['min_confidence_count']}/{summary['filters']['min_confidence_expected']} (ok={summary['filters']['min_confidence_ok']}); time window -> {summary['filters']['time_window_count']}/{summary['filters']['time_window_expected']} (ok={summary['filters']['time_window_ok']}); tag `{summary['filters']['tag']}` -> {summary['filters']['tag_count']}/{summary['filters']['tag_expected']} (ok={summary['filters']['tag_ok']}); excluded-filter search uncertain = {summary['filters']['search_filtered_uncertain_when_excluded']}.",
            f"- Persistence: reopen count {summary['persistence']['reopened_store_count']}/{summary['persistence']['expected_count']} (ok={summary['persistence']['count_ok']}), reopen self top-1 {summary['persistence']['reopen_self_top1']} score {summary['persistence']['reopen_self_score']}.",
            f"- Deletion probe all_passed={summary['deletion']['all_passed']}: saved {summary['deletion']['saved']}, duplicate raised {summary['deletion']['duplicate_id_raised']}, deleted {summary['deletion']['deleted']}, file removed {summary['deletion']['delete_file_removed']}, absent from search {summary['deletion']['deleted_absent_from_search']}, pruned {summary['deletion']['pruned_before_cutoff']}, remaining {summary['deletion']['remaining_after_prune']} (files {summary['deletion']['remaining_files_after_prune']}), delete_all {summary['deletion']['delete_all_removed']}, final {summary['deletion']['final_count']} rows/{summary['deletion']['final_files']} files.",
            "",
            "## Verification",
            "",
            f"- Overall: **{'PASS' if verification['ok'] else 'FAIL'}**; errors: {len(verification['errors'])}",
            f"- JSON files checked: {verification['json_files']} (bad {verification['bad_json']}); JSONL files: {verification['jsonl_files']} with {verification['jsonl_rows']} rows (bad {verification['bad_jsonl']})",
            f"- Signature mismatches: {verification['prediction_config_signature_mismatches']}; text ranking errors: {verification['text_ranking_errors']}; image ranking errors: {verification['image_ranking_errors']}; Bengali errors: {verification['bengali_errors']}; threshold sweep errors: {verification['threshold_sweep_errors']}",
            f"- Store verification: rows {store['rows']}, image files {store['image_files']}, image files match DB {store['image_files_match_db']}, all images readable {store['all_images_readable']}, timestamps present {store['timestamps_present']}, confidence range {store['confidence_min']}–{store['confidence_max']}, embedding models {store['embedding_models']}",
            f"- Count checks: {json.dumps(verification['count_checks'], ensure_ascii=False)}",
            f"- Recomputed text: {json.dumps(verification['text_recomputed'], ensure_ascii=False)}",
            f"- Recomputed image: {json.dumps(verification['image_recomputed'], ensure_ascii=False)}",
        ]
    )
    for error in verification["errors"]:
        lines.append(f"- ERROR: {error}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
