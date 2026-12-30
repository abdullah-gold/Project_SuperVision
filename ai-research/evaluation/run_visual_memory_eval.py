#!/usr/bin/env python3
"""Phase 7 visual-memory evaluation using existing local COCO val2017 images.

No dataset download and no cloud calls: the script samples images from the COCO
val2017 subset already on disk (Phase 2), saves them as user-selected observations in
an evaluation-only store under /mnt/supervision-ai/experiments/phase7/store, and
measures:

  - save / embed latency, store size, persistence across reopen
  - text -> saved-observation retrieval (COCO class names vs class labels)
  - image -> saved-observation retrieval (held-out COCO val images; class-overlap proxy)
  - exact self-retrieval sanity (saved image returns itself at cosine ~1.0)
  - metadata filters (time, confidence, source, tags) and deletion/pruning behavior
  - uncertainty behavior at the default threshold (0.20) and a threshold sweep
  - a Bengali text-query probe (CLIP ViT-B/32's English text encoder is expected to be
    weak on Bengali; this measures it rather than assuming it works)

The evaluation store is separate from the real user store
(/mnt/supervision-ai/storage/visual_memory), which this script never touches.

Examples:
    uv run python ai-research/evaluation/run_visual_memory_eval.py --device cpu
    uv run python ai-research/evaluation/run_visual_memory_eval.py --num-gallery 300 --num-query 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.visual_memory import CLIPEmbedder, VisualMemoryService
from backend.visual_memory.embedder import CLIP_MODELS
from backend.visual_memory.store import ObservationExistsError

DATASETS_ROOT = Path("/mnt/supervision-ai/datasets")
COCO_MANIFEST = DATASETS_ROOT / "objects/coco_2017/manifests/manifest.jsonl"
OUT_DEFAULT = Path("/mnt/supervision-ai/experiments/phase7")
EMBED_CACHE = Path("/mnt/supervision-ai/models/embeddings")
BASE_TIME = datetime(2026, 12, 30, 0, 0, 0, tzinfo=UTC)
SCRIPT_VERSION = "phase7-visual-memory-eval-v1"

# Bengali/English class-name query probes (manual translations; only classes present
# in the saved gallery are scored).
BENGALI_QUERIES: list[tuple[str, str]] = [
    ("person", "মানুষ"),
    ("bicycle", "সাইকেল"),
    ("car", "গাড়ি"),
    ("motorcycle", "মোটরসাইকেল"),
    ("bus", "বাস"),
    ("chair", "চেয়ার"),
    ("bottle", "বোতল"),
    ("cat", "বিড়াল"),
    ("dog", "কুকুর"),
    ("book", "বই"),
]

OUT_OF_SCOPE_QUERIES = [
    "a quantum computer circuit board",
    "a purple elephant astronaut on mars",
    "an ancient Roman coin",
    "a satellite view of a glacier",
    "a medieval castle in Scotland",
]

THRESHOLD_SWEEP = [0.20, 0.25, 0.30, 0.35]


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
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


def latency_summary(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"n": 0}
    return {
        "n": len(values_ms),
        "mean_ms": round(statistics.fmean(values_ms), 3),
        "median_ms": round(statistics.median(values_ms), 3),
        "p95_ms": percentile(values_ms, 0.95),
        "min_ms": round(min(values_ms), 3),
        "max_ms": round(max(values_ms), 3),
    }


def average_precision(relevances: list[bool]) -> float:
    hits = 0
    total = 0.0
    for rank, relevant in enumerate(relevances, 1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def recall_at(relevances: list[bool], k: int, total_relevant: int) -> float:
    if total_relevant <= 0:
        return 0.0
    return sum(1 for rel in relevances[:k] if rel) / total_relevant


def first_relevant_rank(relevances: list[bool]) -> int | None:
    for rank, relevant in enumerate(relevances, 1):
        if relevant:
            return rank
    return None


def load_coco_rows() -> list[dict[str, Any]]:
    rows = []
    with COCO_MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") == "val":
                rows.append(row)
    return rows


def image_path_for(row: dict[str, Any]) -> Path:
    path = DATASETS_ROOT / row["path"]
    if not path.is_file():
        raise FileNotFoundError(f"COCO image missing: {path}")
    return path


def class_set(row: dict[str, Any]) -> list[str]:
    return sorted({str(label["class"]) for label in row.get("labels", [])})


def save_error_ids(exc: Exception) -> str:
    return type(exc).__name__


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="coco_val2017")
    parser.add_argument("--num-gallery", type=int, default=300)
    parser.add_argument("--num-query", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--sample-embeds", type=int, default=30)
    parser.add_argument("--self-checks", type=int, default=20)
    args = parser.parse_args()

    if args.dataset != "coco_val2017":
        raise SystemExit("Only --dataset coco_val2017 is implemented")
    if args.num_gallery < 20 or args.num_query < 10:
        raise SystemExit("Need at least 20 gallery and 10 query images")
    if not COCO_MANIFEST.is_file():
        raise SystemExit(f"COCO manifest not found: {COCO_MANIFEST}")

    out_dir: Path = args.out_dir
    store_dir = out_dir / "store"
    probe_dir = out_dir / "delete_probe_store"
    if (store_dir / "visual_memory.sqlite3").exists() or (
        probe_dir / "visual_memory.sqlite3"
    ).exists():
        raise SystemExit(
            f"Refusing to overwrite existing evaluation store(s) under {out_dir}; "
            "choose a fresh --out-dir."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(int(args.threads))
    process = psutil.Process()
    rows = load_coco_rows()
    if len(rows) < args.num_gallery + args.num_query:
        raise SystemExit("Not enough COCO val rows for requested sample")
    rng = random.Random(args.seed)
    selected = rng.sample(range(len(rows)), args.num_gallery + args.num_query)
    gallery_rows = [rows[i] for i in selected[: args.num_gallery]]
    query_rows = [rows[i] for i in selected[args.num_gallery :]]

    model_meta = CLIP_MODELS["ViT-B/32"]
    config: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "dataset": args.dataset,
        "manifest": str(COCO_MANIFEST),
        "num_gallery": args.num_gallery,
        "num_query": args.num_query,
        "seed": args.seed,
        "embedding_model": "ViT-B/32",
        "embedding_weights_sha256": model_meta["sha256"],
        "embedding_device": args.device,
        "threads": args.threads,
        "match_threshold": args.threshold,
        "base_time": BASE_TIME.isoformat().replace("+00:00", "Z"),
        "bengali_queries": BENGALI_QUERIES,
        "out_of_scope_queries": OUT_OF_SCOPE_QUERIES,
        "threshold_sweep": THRESHOLD_SWEEP,
        "confidence_policy": "synthetic 0.55 + (index % 45) / 100 (COCO labels have no model confidence)",
        "timestamp_policy": "base_time + index minutes",
        "selection": "random.Random(seed).sample(range(len(val_rows)), gallery+query)",
    }
    signature = hashlib.sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    print(f"[phase7] rows={len(rows)} gallery={len(gallery_rows)} query={len(query_rows)}", flush=True)
    print(f"[phase7] config_signature={signature}", flush=True)

    embedder = CLIPEmbedder(
        model_name="ViT-B/32",
        device=args.device,
        cache_dir=EMBED_CACHE / "clip",
    )
    rss_before_load = process.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()
    embedder.load()
    load_s = round(time.perf_counter() - t0, 4)
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_after_load = process.memory_info().rss / (1024 * 1024)
    embedder_info = embedder.info()
    print(
        f"[phase7] model loaded in {load_s}s device={embedder.device} "
        f"rss={rss_after_load:.1f} MB",
        flush=True,
    )

    # Warm-up calls are excluded from measured latencies.
    warmup_image = Image.new("RGB", (64, 64), (120, 100, 80))
    _ = embedder.embed_image(warmup_image)
    _ = embedder.embed_text("warmup")

    # ------------------------------------------------------------ save observations
    service = VisualMemoryService(
        store_dir,
        embedder=embedder,
        match_threshold=args.threshold,
    )
    gallery_meta: dict[str, dict[str, Any]] = {}
    save_ms: list[float] = []
    save_errors: list[dict[str, str]] = []
    for index, row in enumerate(gallery_rows):
        classes = class_set(row)
        image_id = str(row.get("meta", {}).get("image_id") or row["sample_id"])
        obs_id = f"coco_{image_id}"
        confidence = round(0.55 + (index % 45) / 100.0, 2)
        timestamp = BASE_TIME + timedelta(minutes=index)
        tags = classes[:3]
        path = image_path_for(row)
        started = time.perf_counter()
        try:
            service.save(
                path,
                confidence=confidence,
                timestamp=timestamp,
                description=", ".join(classes),
                source="coco_val2017",
                tags=tags,
                extra={"classes": classes, "image_id": image_id, "sample_id": row["sample_id"]},
                observation_id=obs_id,
            )
        except Exception as exc:  # noqa: BLE001 - record and continue
            save_errors.append({"observation_id": obs_id, "error": save_error_ids(exc)})
            continue
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        save_ms.append(elapsed_ms)
        gallery_meta[obs_id] = {
            "classes": set(classes),
            "tags": tuple(tags),
            "confidence": confidence,
            "timestamp": timestamp,
            "source": "coco_val2017",
            "path": path,
            "image_id": image_id,
        }
        if (index + 1) % 50 == 0:
            print(f"[phase7] saved {index + 1}/{len(gallery_rows)} ({elapsed_ms:.1f} ms)", flush=True)

    if save_errors:
        raise RuntimeError(f"Failed to save {len(save_errors)} observations: {save_errors[:3]}")
    gallery_ids = list(gallery_meta)
    print(f"[phase7] saved {len(gallery_ids)} observations", flush=True)

    # Pure image-embedding latency on a deterministic sample of saved gallery images.
    sample_step = max(1, len(gallery_rows) // args.sample_embeds)
    sampled_rows = gallery_rows[::sample_step][: args.sample_embeds]
    image_embed_ms: list[float] = []
    determinism_cos: list[float] = []
    for row in sampled_rows:
        with Image.open(image_path_for(row)) as opened:
            rgb = opened.convert("RGB")
        started = time.perf_counter()
        vector_a = embedder.embed_image(rgb)
        image_embed_ms.append((time.perf_counter() - started) * 1000.0)
        vector_b = embedder.embed_image(rgb)
        determinism_cos.append(float(vector_a @ vector_b))
    print(
        f"[phase7] image embed median={statistics.median(image_embed_ms):.1f} ms "
        f"determinism_min_cos={min(determinism_cos):.6f}",
        flush=True,
    )

    # Normalisation of stored vectors through the store API.
    candidate_norms = [
        float(np.linalg.norm(vector)) for _obs, vector in service.store.candidates()[:25]
    ]

    # ------------------------------------------------------------ text retrieval
    class_names = sorted({cls for meta in gallery_meta.values() for cls in meta["classes"]})
    text_rows: list[dict[str, Any]] = []
    text_search_ms: list[float] = []
    for query in class_names:
        started = time.perf_counter()
        result = service.search_by_text(query, top_k=len(gallery_ids))
        text_search_ms.append((time.perf_counter() - started) * 1000.0)
        ranked = []
        relevances = []
        for match in result.matches:
            obs_id = match.observation.id
            relevant = query in gallery_meta[obs_id]["classes"]
            relevances.append(relevant)
            ranked.append(
                {
                    "id": obs_id,
                    "score": round(float(match.score), 6),
                    "relevant": relevant,
                    "low_similarity": match.low_similarity,
                }
            )
        total_relevant = sum(1 for meta in gallery_meta.values() if query in meta["classes"])
        rank = first_relevant_rank(relevances)
        text_rows.append(
            {
                "query": query,
                "total_relevant": total_relevant,
                "best_score": round(float(result.best_score), 6) if result.best_score is not None else None,
                "uncertain": result.uncertain,
                "mrr": round(1.0 / rank, 6) if rank else 0.0,
                "first_relevant_rank": rank,
                "ap": round(average_precision(relevances), 6),
                "recall_at_1": round(recall_at(relevances, 1, total_relevant), 6),
                "recall_at_5": round(recall_at(relevances, 5, total_relevant), 6),
                "recall_at_10": round(recall_at(relevances, 10, total_relevant), 6),
                "hit_at_1": bool(relevances[:1] and relevances[0]),
                "hit_at_5": any(relevances[:5]),
                "hit_at_10": any(relevances[:10]),
                "ranked": ranked,
            }
        )
    text_metrics = {
        "queries": len(text_rows),
        "map": round(statistics.fmean(r["ap"] for r in text_rows), 6),
        "mrr": round(statistics.fmean(r["mrr"] for r in text_rows), 6),
        "hit_at_1": round(statistics.fmean(float(r["hit_at_1"]) for r in text_rows), 6),
        "hit_at_5": round(statistics.fmean(float(r["hit_at_5"]) for r in text_rows), 6),
        "hit_at_10": round(statistics.fmean(float(r["hit_at_10"]) for r in text_rows), 6),
        "recall_at_1_macro": round(statistics.fmean(r["recall_at_1"] for r in text_rows), 6),
        "recall_at_5_macro": round(statistics.fmean(r["recall_at_5"] for r in text_rows), 6),
        "recall_at_10_macro": round(statistics.fmean(r["recall_at_10"] for r in text_rows), 6),
        "uncertain_rate": round(statistics.fmean(float(r["uncertain"]) for r in text_rows), 6),
        "best_score_min": round(min(r["best_score"] for r in text_rows), 6),
        "best_score_median": round(statistics.median(r["best_score"] for r in text_rows), 6),
        "best_score_max": round(max(r["best_score"] for r in text_rows), 6),
        "search_latency": latency_summary(text_search_ms),
    }
    print(
        f"[phase7] text queries n={len(text_rows)} mAP={text_metrics['map']:.4f} "
        f"hit@1={text_metrics['hit_at_1']:.4f} hit@5={text_metrics['hit_at_5']:.4f}",
        flush=True,
    )

    # Pure text-embedding latency sample.
    text_embed_ms: list[float] = []
    text_determinism: list[float] = []
    for query in class_names[:20]:
        started = time.perf_counter()
        vector_a = embedder.embed_text(query)
        text_embed_ms.append((time.perf_counter() - started) * 1000.0)
        vector_b = embedder.embed_text(query)
        text_determinism.append(float(vector_a @ vector_b))

    # ------------------------------------------------------------ image retrieval
    image_rows: list[dict[str, Any]] = []
    image_search_ms: list[float] = []
    for row in query_rows:
        query_classes = set(class_set(row))
        query_id = f"query_{row.get('meta', {}).get('image_id', row['sample_id'])}"
        path = image_path_for(row)
        started = time.perf_counter()
        result = service.search_by_image(path, top_k=10)
        image_search_ms.append((time.perf_counter() - started) * 1000.0)
        ranked = []
        relevances = []
        for match in result.matches:
            obs_id = match.observation.id
            shared = sorted(query_classes & gallery_meta[obs_id]["classes"])
            relevant = bool(shared)
            relevances.append(relevant)
            ranked.append(
                {
                    "id": obs_id,
                    "score": round(float(match.score), 6),
                    "relevant": relevant,
                    "shared_classes": shared,
                    "low_similarity": match.low_similarity,
                }
            )
        available = any(
            query_classes & meta["classes"] for meta in gallery_meta.values()
        )
        total_relevant = sum(
            1 for meta in gallery_meta.values() if query_classes & meta["classes"]
        )
        rank = first_relevant_rank(relevances)
        image_rows.append(
            {
                "query_id": query_id,
                "query_classes": sorted(query_classes),
                "class_available_in_gallery": available,
                "total_relevant": total_relevant,
                "best_score": round(float(result.best_score), 6) if result.best_score is not None else None,
                "uncertain": result.uncertain,
                "hit_at_1": bool(relevances[:1] and relevances[0]),
                "hit_at_5": any(relevances[:5]),
                "precision_at_5": round(sum(1 for r in relevances[:5] if r) / 5.0, 6),
                "mrr": round(1.0 / rank, 6) if rank else 0.0,
                "ap_at_10": round(average_precision(relevances[:10]), 6) if total_relevant else None,
                "top10": ranked,
            }
        )
    available_rows = [r for r in image_rows if r["class_available_in_gallery"]]
    ap_values = [r["ap_at_10"] for r in image_rows if r["ap_at_10"] is not None]
    image_metrics = {
        "queries": len(image_rows),
        "class_available_queries": len(available_rows),
        "class_available_rate": round(len(available_rows) / len(image_rows), 6),
        "hit_at_1": round(statistics.fmean(float(r["hit_at_1"]) for r in image_rows), 6),
        "hit_at_5": round(statistics.fmean(float(r["hit_at_5"]) for r in image_rows), 6),
        "hit_at_1_class_available": (
            round(statistics.fmean(float(r["hit_at_1"]) for r in available_rows), 6)
            if available_rows
            else None
        ),
        "hit_at_5_class_available": (
            round(statistics.fmean(float(r["hit_at_5"]) for r in available_rows), 6)
            if available_rows
            else None
        ),
        "precision_at_5": round(statistics.fmean(r["precision_at_5"] for r in image_rows), 6),
        "map_at_10": round(statistics.fmean(ap_values), 6) if ap_values else None,
        "mrr": round(statistics.fmean(r["mrr"] for r in image_rows), 6),
        "mean_best_score": round(
            statistics.fmean(r["best_score"] for r in image_rows if r["best_score"] is not None), 6
        ),
        "uncertain_rate": round(statistics.fmean(float(r["uncertain"]) for r in image_rows), 6),
        "search_latency": latency_summary(image_search_ms),
    }
    print(
        f"[phase7] image queries n={len(image_rows)} hit@1={image_metrics['hit_at_1']:.4f} "
        f"hit@5={image_metrics['hit_at_5']:.4f} mAP@10={image_metrics['map_at_10']}",
        flush=True,
    )

    # ------------------------------------------------------------ self-retrieval sanity
    self_checks: list[dict[str, Any]] = []
    self_step = max(1, len(gallery_ids) // args.self_checks)
    for obs_id in gallery_ids[::self_step][: args.self_checks]:
        meta = gallery_meta[obs_id]
        result = service.search_by_image(meta["path"], top_k=2)
        top = result.matches[0]
        self_checks.append(
            {
                "observation_id": obs_id,
                "top1_id": top.observation.id,
                "top1_score": round(float(top.score), 6),
                "self_top1": top.observation.id == obs_id,
            }
        )
    self_metrics = {
        "checks": len(self_checks),
        "self_top1_rate": round(
            statistics.fmean(float(c["self_top1"]) for c in self_checks), 6
        ),
        "min_top1_score": round(min(c["top1_score"] for c in self_checks), 6),
        "max_abs_score_error_from_one": round(
            max(abs(1.0 - c["top1_score"]) for c in self_checks), 8
        ),
    }
    print(f"[phase7] self-retrieval {self_metrics}", flush=True)

    # ------------------------------------------------------------ filters
    min_conf = 0.80
    filter_results = service.list_observations(min_confidence=min_conf)
    expected_filtered = sum(1 for m in gallery_meta.values() if m["confidence"] >= min_conf)
    cutoff = BASE_TIME + timedelta(minutes=100)
    window = service.list_observations(start_time=BASE_TIME, end_time=cutoff)
    expected_window = sum(1 for m in gallery_meta.values() if m["timestamp"] <= cutoff)
    tag_name = min({tag for m in gallery_meta.values() for tag in m["tags"]})
    tagged = service.list_observations(tags=[tag_name])
    expected_tagged = sum(1 for m in gallery_meta.values() if tag_name in m["tags"])
    filter_metrics = {
        "min_confidence": min_conf,
        "min_confidence_count": len(filter_results),
        "min_confidence_expected": expected_filtered,
        "min_confidence_ok": len(filter_results) == expected_filtered,
        "time_window_count": len(window),
        "time_window_expected": expected_window,
        "time_window_ok": len(window) == expected_window,
        "tag": tag_name,
        "tag_count": len(tagged),
        "tag_expected": expected_tagged,
        "tag_ok": len(tagged) == expected_tagged,
        "search_filtered_uncertain_when_excluded": (
            service.search_by_text("person", source="no-such-source").uncertain
        ),
    }
    print(f"[phase7] filters ok={filter_metrics['min_confidence_ok'] and filter_metrics['tag_ok']}", flush=True)

    # ------------------------------------------------------------ out-of-scope + threshold sweep
    out_rows: list[dict[str, Any]] = []
    for query in OUT_OF_SCOPE_QUERIES:
        result = service.search_by_text(query, top_k=3)
        out_rows.append(
            {
                "query": query,
                "best_score": round(float(result.best_score), 6) if result.best_score is not None else None,
                "top_ids": [m.observation.id for m in result.matches],
                "uncertain_at_default": result.uncertain,
            }
        )
        print(f"[phase7] oos {query!r} best={out_rows[-1]['best_score']}", flush=True)
    threshold_rows = []
    for threshold in THRESHOLD_SWEEP:
        in_domain_uncertain = sum(1 for r in text_rows if r["best_score"] < threshold) / len(text_rows)
        oos_uncertain = sum(1 for r in out_rows if r["best_score"] < threshold) / len(out_rows)
        threshold_rows.append(
            {
                "threshold": threshold,
                "in_domain_text_uncertain_rate": round(in_domain_uncertain, 6),
                "out_of_scope_uncertain_rate": round(oos_uncertain, 6),
            }
        )

    # ------------------------------------------------------------ Bengali text-query probe
    import clip as clip_pkg

    def token_count(text: str) -> int:
        tokens = clip_pkg.tokenize([text], truncate=True)[0].tolist()
        return sum(1 for token in tokens if token not in (0, 49406, 49407))

    text_by_query = {row["query"]: row for row in text_rows}
    bn_rows: list[dict[str, Any]] = []
    for english, bengali in BENGALI_QUERIES:
        if english not in text_by_query:
            continue
        started = time.perf_counter()
        result = service.search_by_text(bengali, top_k=len(gallery_ids))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        relevances = [
            english in gallery_meta[match.observation.id]["classes"] for match in result.matches
        ]
        total_relevant = sum(1 for m in gallery_meta.values() if english in m["classes"])
        rank = first_relevant_rank(relevances)
        bn_rows.append(
            {
                "english_query": english,
                "bengali_query": bengali,
                "total_relevant": total_relevant,
                "best_score": round(float(result.best_score), 6) if result.best_score is not None else None,
                "uncertain": result.uncertain,
                "hit_at_1": bool(relevances[:1] and relevances[0]),
                "hit_at_5": any(relevances[:5]),
                "mrr": round(1.0 / rank, 6) if rank else 0.0,
                "ap": round(average_precision(relevances), 6),
                "recall_at_1": round(recall_at(relevances, 1, total_relevant), 6),
                "recall_at_5": round(recall_at(relevances, 5, total_relevant), 6),
                "search_ms": round(elapsed_ms, 3),
                "bengali_tokens": token_count(bengali),
                "english_tokens": token_count(english),
                "english_hit_at_1": text_by_query[english]["hit_at_1"],
                "english_ap": text_by_query[english]["ap"],
            }
        )
    if bn_rows:
        bengali_metrics = {
            "queries": len(bn_rows),
            "map": round(statistics.fmean(r["ap"] for r in bn_rows), 6),
            "mrr": round(statistics.fmean(r["mrr"] for r in bn_rows), 6),
            "hit_at_1": round(statistics.fmean(float(r["hit_at_1"]) for r in bn_rows), 6),
            "hit_at_5": round(statistics.fmean(float(r["hit_at_5"]) for r in bn_rows), 6),
            "recall_at_1_macro": round(statistics.fmean(r["recall_at_1"] for r in bn_rows), 6),
            "recall_at_5_macro": round(statistics.fmean(r["recall_at_5"] for r in bn_rows), 6),
            "mean_best_score": round(statistics.fmean(r["best_score"] for r in bn_rows), 6),
            "uncertain_rate": round(statistics.fmean(float(r["uncertain"]) for r in bn_rows), 6),
            "mean_bengali_tokens": round(statistics.fmean(r["bengali_tokens"] for r in bn_rows), 3),
            "mean_english_tokens": round(statistics.fmean(r["english_tokens"] for r in bn_rows), 3),
            "paired_english_map": round(statistics.fmean(r["english_ap"] for r in bn_rows), 6),
            "paired_english_hit_at_1": round(
                statistics.fmean(float(r["english_hit_at_1"]) for r in bn_rows), 6
            ),
            "search_latency": latency_summary([r["search_ms"] for r in bn_rows]),
        }
    else:
        bengali_metrics = {"queries": 0, "note": "none of the probe classes present in gallery"}
    print(f"[phase7] bengali probe {bengali_metrics}", flush=True)

    # ------------------------------------------------------------ persistence + reopen
    stats = service.stats()
    service.close()
    reopened = VisualMemoryService(store_dir)
    reopen_count = reopened.count()
    reopen_probe_id = gallery_ids[0]
    reopen_result = reopened.search_by_image(gallery_meta[reopen_probe_id]["path"], top_k=1)
    persistence_metrics = {
        "reopened_store_count": reopen_count,
        "expected_count": len(gallery_ids),
        "count_ok": reopen_count == len(gallery_ids),
        "reopen_self_top1": reopen_result.matches[0].observation.id == reopen_probe_id,
        "reopen_self_score": round(float(reopen_result.matches[0].score), 6),
        "reopen_uses_default_settings": {
            "threshold": reopened.match_threshold,
            "embedder_model": reopened._embedder_model_id(),
            "embedder_device": reopened.embedder.device,
        },
    }
    reopened.close()
    print(f"[phase7] persistence {persistence_metrics}", flush=True)

    # ------------------------------------------------------------ deletion / prune probe
    probe_service = VisualMemoryService(probe_dir, embedder=embedder, match_threshold=args.threshold)
    probe_obs = []
    for index, row in enumerate(gallery_rows[:5]):
        probe_obs.append(
            probe_service.save(
                image_path_for(row),
                confidence=0.8,
                timestamp=BASE_TIME + timedelta(days=index),
                source="delete-probe",
                observation_id=f"probe_{index}",
            )
        )
    duplicate_raised = False
    try:
        probe_service.save(
            image_path_for(gallery_rows[0]),
            confidence=0.8,
            source="delete-probe",
            observation_id="probe_0",
        )
    except ObservationExistsError:
        duplicate_raised = True
    probe_search_before = probe_service.search_by_image(image_path_for(gallery_rows[1]), top_k=1)
    delete_target = probe_obs[2]
    delete_path = Path(delete_target.image_path)
    deleted = probe_service.delete(delete_target.id)
    after_delete_count = probe_service.count()
    after_delete_exists = probe_service.get(delete_target.id) is not None
    delete_file_removed = not delete_path.exists()
    delete_search = probe_service.search_by_image(image_path_for(gallery_rows[1]), top_k=5)
    deleted_absent_from_search = all(m.observation.id != delete_target.id for m in delete_search.matches)
    pruned = probe_service.prune_before(BASE_TIME + timedelta(days=2))
    remaining_after_prune = probe_service.count()
    remaining_files = len([p for p in probe_service.store.images_dir.iterdir() if p.is_file()])
    wiped = probe_service.delete_all()
    final_count = probe_service.count()
    final_files = len([p for p in probe_service.store.images_dir.iterdir() if p.is_file()])
    probe_service.close()
    deletion_metrics = {
        "saved": len(probe_obs),
        "duplicate_id_raised": duplicate_raised,
        "search_before_top1_self": (
            probe_search_before.matches[0].observation.id == probe_obs[1].id
        ),
        "deleted": deleted,
        "after_delete_count": after_delete_count,
        "after_delete_missing": not after_delete_exists,
        "delete_file_removed": delete_file_removed,
        "deleted_absent_from_search": deleted_absent_from_search,
        "pruned_before_cutoff": pruned,
        "remaining_after_prune": remaining_after_prune,
        "remaining_files_after_prune": remaining_files,
        "delete_all_removed": wiped,
        "final_count": final_count,
        "final_files": final_files,
    }
    deletion_metrics["all_passed"] = bool(
        duplicate_raised
        and deletion_metrics["search_before_top1_self"]
        and deleted
        and after_delete_count == 4
        and not after_delete_exists
        and delete_file_removed
        and deleted_absent_from_search
        and pruned == 2
        and remaining_after_prune == 2
        and remaining_files == 2
        and wiped == 2
        and final_count == 0
        and final_files == 0
    )
    print(f"[phase7] deletion {deletion_metrics}", flush=True)

    # ------------------------------------------------------------ resources / summary
    rss_peak = process.memory_info().rss / (1024 * 1024)
    gpu_metrics = None
    if args.device == "cuda" and torch.cuda.is_available():
        gpu_metrics = {
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
            "device_name": torch.cuda.get_device_name(0),
        }

    metrics: dict[str, Any] = {
        "phase": 7,
        "script_version": SCRIPT_VERSION,
        "config_signature": signature,
        "config": config,
        "engine": {
            **embedder_info,
            "load_s": load_s,
            "model": "ViT-B/32",
        },
        "rss_mb": {
            "before_load": round(rss_before_load, 1),
            "after_load": round(rss_after_load, 1),
            "end": round(rss_peak, 1),
        },
        "gpu": gpu_metrics,
        "counts": {
            "gallery_saved": len(gallery_ids),
            "gallery_errors": len(save_errors),
            "unique_classes_in_gallery": len(class_names),
            "query_images": len(query_rows),
            "text_queries": len(text_rows),
            "image_queries": len(image_rows),
            "bengali_queries": len(bn_rows),
            "out_of_scope_queries": len(out_rows),
        },
        "timings": {
            "save_observation": latency_summary(save_ms),
            "embed_image_cpu_sample": latency_summary(image_embed_ms),
            "embed_text_cpu_sample": latency_summary(text_embed_ms),
            "search_text": text_metrics["search_latency"],
            "search_image": image_metrics["search_latency"],
        },
        "determinism": {
            "image_self_cosine_min": round(min(determinism_cos), 6),
            "text_self_cosine_min": round(min(text_determinism), 6),
            "stored_vector_norm_min": round(min(candidate_norms), 6),
            "stored_vector_norm_max": round(max(candidate_norms), 6),
        },
        "text_retrieval": text_metrics,
        "image_retrieval": image_metrics,
        "self_retrieval": self_metrics,
        "filters": filter_metrics,
        "bengali_probe": bengali_metrics,
        "out_of_scope": {"probes": out_rows, "threshold_sweep": threshold_rows},
        "persistence": persistence_metrics,
        "deletion": deletion_metrics,
        "store": {
            "dir": stats["store_dir"],
            "count": stats["count"],
            "image_files": stats["image_files"],
            "image_bytes": stats["image_bytes"],
            "db_bytes": stats["db_bytes"],
            "embedding_models_in_store": stats["embedding_models_in_store"],
            "uncertainty_note": stats["uncertainty_note"],
        },
        "search_note": (
            "Matches are ranked by CLIP embedding cosine similarity, which is not a "
            "calibrated probability. Every result includes its observation timestamp "
            "and stored confidence. uncertain=true when there are no matches or the "
            "best similarity is below the configured threshold; low_similarity marks "
            "individual weak matches."
        ),
    }

    (out_dir / "predictions_text_queries.jsonl").write_text(
        "".join(
            json.dumps({"config_signature": signature, **row}, ensure_ascii=False) + "\n"
            for row in text_rows
        ),
        encoding="utf-8",
    )
    (out_dir / "predictions_image_queries.jsonl").write_text(
        "".join(
            json.dumps({"config_signature": signature, **row}, ensure_ascii=False) + "\n"
            for row in image_rows
        ),
        encoding="utf-8",
    )
    (out_dir / "predictions_bengali_queries.jsonl").write_text(
        "".join(
            json.dumps({"config_signature": signature, **row}, ensure_ascii=False) + "\n"
            for row in bn_rows
        ),
        encoding="utf-8",
    )
    (out_dir / "predictions_out_of_scope.jsonl").write_text(
        "".join(
            json.dumps({"config_signature": signature, **row}, ensure_ascii=False) + "\n"
            for row in out_rows
        ),
        encoding="utf-8",
    )
    (out_dir / "metrics_visual_memory.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[phase7] wrote metrics to {out_dir / 'metrics_visual_memory.json'}", flush=True)
    print(json.dumps({"text": text_metrics, "image": image_metrics}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
