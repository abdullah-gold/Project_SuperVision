#!/usr/bin/env python3
"""Aggregate Phase 3 metrics and compute indoor/outdoor scene-proxy breakdowns.

COCO has no scene labels, so "indoor" and "outdoor" here are transparent object-based
proxies over COCO val2017: images whose GT contains only indoor-indicator objects vs
images whose GT contains only outdoor/street-indicator objects. This is not a substitute
for a real indoor/outdoor capture test.

Writes:
  - metrics_scene_proxy_<model>.json (per model)
  - phase3_summary.json (all known Phase 3 metrics)
  - phase3_summary.md (human-readable table dump)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.coco_metrics import evaluate_predictions, load_predictions, write_json

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase3")
COCO_MODELS = (
    "yolo11n",
    "yolo11s",
    "rfdetr-nano",
    "fasterrcnn_mobilenetv3_large_fpn",
)
OBSTACLE_MODELS = ("owlvit-base-patch32", "yolov8s-worldv2")
ROBUSTNESS_MODELS = ("yolo11n", "rfdetr-nano")

INDOOR_INDICATORS = {
    "chair", "couch", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "teddy bear", "hair drier", "toothbrush", "potted plant",
}
OUTDOOR_INDICATORS = {
    "car", "bus", "truck", "motorcycle", "bicycle", "traffic light", "stop sign",
    "parking meter", "fire hydrant", "bench", "train", "airplane", "boat", "bird",
    "kite", "surfboard", "skateboard", "snowboard", "skis",
}


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def subset_index(index: dict[str, Any], image_ids: set[int]) -> dict[str, Any]:
    return {
        "dataset": index["dataset"],
        "images": [im for im in index["images"] if im["id"] in image_ids],
        "annotations": [a for a in index["annotations"] if a["image_id"] in image_ids],
        "categories": index["categories"],
    }


def scene_proxy_eval(out_dir: Path, index: dict[str, Any], model_name: str, metrics: dict[str, Any]) -> dict[str, Any] | None:
    cache_path = out_dir / f"metrics_scene_proxy_{model_name}.json"
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    preds_file = metrics.get("predictions_file")
    if not preds_file or not Path(preds_file).is_file():
        return None
    id_to_name = {c["id"]: c["name"] for c in index["categories"]}
    classes_by_image: dict[int, set[str]] = {}
    for ann in index["annotations"]:
        classes_by_image.setdefault(ann["image_id"], set()).add(id_to_name[ann["category_id"]])
    indoor_ids = {
        im_id for im_id, names in classes_by_image.items()
        if names & INDOOR_INDICATORS and not names & OUTDOOR_INDICATORS
    }
    outdoor_ids = {
        im_id for im_id, names in classes_by_image.items()
        if names & OUTDOOR_INDICATORS and not names & INDOOR_INDICATORS
    }
    preds = load_predictions(Path(preds_file))
    result = {
        "model": model_name,
        "predictions_file": str(preds_file),
        "proxy_definition": {
            "indoor_indicators": sorted(INDOOR_INDICATORS),
            "outdoor_indicators": sorted(OUTDOOR_INDICATORS),
            "rule": "indoor = has indoor indicator and no outdoor indicator; outdoor = reverse",
            "note": "transparent object-presence proxy, not real scene labels",
        },
        "indoor": {
            "num_images": len(indoor_ids),
            "num_gt": sum(1 for a in index["annotations"] if a["image_id"] in indoor_ids),
            "metrics": evaluate_predictions(subset_index(index, indoor_ids), preds),
        },
        "outdoor": {
            "num_images": len(outdoor_ids),
            "num_gt": sum(1 for a in index["annotations"] if a["image_id"] in outdoor_ids),
            "metrics": evaluate_predictions(subset_index(index, outdoor_ids), preds),
        },
    }
    write_json(cache_path, result)
    return result


def compact_metrics(m: dict[str, Any] | None) -> dict[str, Any] | None:
    if not m:
        return None
    keys = ("mAP", "AP50", "AP75", "APs", "APm", "APl", "num_images", "num_gt", "num_predictions")
    return {k: m.get(k) for k in keys}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-scene-proxy", action="store_true")
    args = parser.parse_args(argv)

    index = json.loads((args.out_dir / "index_coco.json").read_text(encoding="utf-8"))
    obstacle_index = json.loads((args.out_dir / "index_obstacles.json").read_text(encoding="utf-8"))
    summary: dict[str, Any] = {
        "coco": {},
        "obstacles": {},
        "robustness": {},
        "tracking": {},
        "finetune": {},
        "gaps": {},
    }

    for model in COCO_MODELS:
        m = load_json(args.out_dir / f"metrics_{model}_coco.json")
        if not m:
            continue
        entry = {
            "adapter": m.get("framework"),
            "license": m.get("license"),
            "weights_mb": m.get("weights_mb"),
            "params_millions": m.get("params_millions"),
            "num_images": m.get("num_images_evaluated"),
            "full_run_predict_s": m.get("full_run_predict_s"),
            "num_predictions": m.get("num_predictions"),
            "latency_single_image": m.get("latency_single_image"),
            "vram_mb": m.get("vram_mb"),
            "metrics": compact_metrics(m.get("metrics")),
        }
        if not args.skip_scene_proxy:
            proxy = scene_proxy_eval(args.out_dir, index, model, m)
            if proxy:
                entry["scene_proxy"] = {
                    "indoor": {"num_images": proxy["indoor"]["num_images"], **compact_metrics(proxy["indoor"]["metrics"])},
                    "outdoor": {"num_images": proxy["outdoor"]["num_images"], **compact_metrics(proxy["outdoor"]["metrics"])},
                }
        summary["coco"][model] = entry

    for model in OBSTACLE_MODELS:
        m = load_json(args.out_dir / f"metrics_{model}_obstacles.json")
        if not m:
            continue
        metrics = m.get("metrics") or {}
        summary["obstacles"][model] = {
            "adapter": m.get("framework"),
            "license": m.get("license"),
            "weights_mb": m.get("weights_mb"),
            "params_millions": m.get("params_millions"),
            "num_images": m.get("num_images_evaluated"),
            "full_run_predict_s": m.get("full_run_predict_s"),
            "num_predictions": m.get("num_predictions"),
            "prompts": m.get("prompts"),
            "latency_single_image": m.get("latency_single_image"),
            "vram_mb": m.get("vram_mb"),
            "metrics": compact_metrics(metrics),
            "per_class_ap": metrics.get("per_class_ap"),
            "per_class_ap50": metrics.get("per_class_ap50"),
        }

    for model in ROBUSTNESS_MODELS:
        m = load_json(args.out_dir / f"metrics_robustness_{model}.json")
        if not m:
            continue
        summary["robustness"][model] = {
            "num_images": m.get("num_images"),
            "conditions": {
                name: {
                    "num_gt": entry.get("num_gt"),
                    "num_predictions_kept": entry.get("num_predictions_kept"),
                    "elapsed_s": entry.get("elapsed_s"),
                    "metrics": compact_metrics(entry.get("metrics")),
                }
                for name, entry in m.get("conditions", {}).items()
            },
        }

    tracking = load_json(args.out_dir / "metrics_tracking.json")
    if tracking:
        summary["tracking"] = {
            "model": tracking.get("model"),
            "source": tracking.get("source"),
            "num_sequences": tracking.get("num_sequences"),
            "total_frames": tracking.get("total_frames"),
            "trackers": {
                name: {
                    "pooled": entry.get("pooled"),
                    "alerts": entry.get("alerts"),
                }
                for name, entry in tracking.get("trackers", {}).items()
            },
        }

    base_ft = load_json(args.out_dir / "metrics_yolo11n_coco_imgsz512.json")
    tuned_ft = load_json(args.out_dir / "metrics_yolo11n-coco128-ft_coco_imgsz512.json")
    train_summary = load_json(args.out_dir / "finetune" / "yolo11n_coco128_summary.json")
    if base_ft and tuned_ft:
        base_m = compact_metrics(base_ft.get("metrics"))
        tuned_m = compact_metrics(tuned_ft.get("metrics"))
        summary["finetune"] = {
            "purpose": "pipeline-validation fine-tune only; COCO128 is a 128-image COCO train2017 subset, NOT obstacle/key data",
            "dataset": "coco128 (train2017 subset)",
            "epochs": (train_summary or {}).get("epochs"),
            "imgsz": (train_summary or {}).get("imgsz", base_ft.get("imgsz")),
            "batch": (train_summary or {}).get("batch"),
            "train_time_s": (train_summary or {}).get("train_time_s"),
            "train_internal_metrics": (train_summary or {}).get("results_dict"),
            "baseline_imgsz512": {
                "weights": base_ft.get("model"),
                "metrics": base_m,
                "latency_single_image": base_ft.get("latency_single_image"),
            },
            "finetuned_imgsz512": {
                "weights": tuned_ft.get("model"),
                "metrics": tuned_m,
                "latency_single_image": tuned_ft.get("latency_single_image"),
            },
            "delta_mAP": round((tuned_m or {}).get("mAP", 0.0) - (base_m or {}).get("mAP", 0.0), 4),
        }

    coco_classes = {c["name"] for c in index["categories"]}
    obstacle_classes = {c["name"] for c in obstacle_index["categories"]}
    key_matches = sorted(
        c for c in (coco_classes | obstacle_classes)
        if c.lower() in {"key", "keys"} or c.lower().startswith("key ")
    )
    summary["gaps"] = {
        "keys_in_coco80": "key" in {c.lower() for c in coco_classes},
        "keys_in_obstacle_eval_classes": "key" in {c.lower() for c in obstacle_classes},
        "classes_containing_key": key_matches,
        "note": "COCO 80 and the Open Images obstacle subset contain no 'key' class; no key detector metric exists. Keys require collecting a real labelled key split and fine-tuning/evaluating later.",
        "obstacle_classes_coco_detectors": "Door/Stairs/Ladder/Door handle are not COCO classes, so COCO detectors cannot emit them; they are evaluated with open-vocabulary OWL-ViT and YOLO-World.",
    }

    write_json(args.out_dir / "phase3_summary.json", summary)

    lines = ["# Phase 3 metrics summary (auto-generated)", ""]
    lines.append("## COCO val2017 (4,952 images) — full COCOeval bbox mAP")
    lines.append("")
    lines.append("| Model | mAP | AP50 | AP75 | APs | APm | APl | Median ms | Peak VRAM MB | Params M |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, e in summary["coco"].items():
        mt = e["metrics"] or {}
        lines.append(
            f"| {name} | {mt.get('mAP')} | {mt.get('AP50')} | {mt.get('AP75')} | {mt.get('APs')} | {mt.get('APm')} | {mt.get('APl')} | "
            f"{(e.get('latency_single_image') or {}).get('median_ms')} | {(e.get('vram_mb') or {}).get('peak_allocated_full_run')} | {e.get('params_millions')} |"
        )
    lines += ["", "## Open Images obstacle subset (278 images; zero-shot classes)", ""]
    lines.append("| Model | mAP | AP50 | Door AP | Door handle AP | Ladder AP | Stairs AP | Median ms | Peak VRAM MB | Params M |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, e in summary["obstacles"].items():
        mt = e["metrics"] or {}
        pc = e.get("per_class_ap") or {}
        lines.append(
            f"| {name} | {mt.get('mAP')} | {mt.get('AP50')} | {pc.get('Door')} | {pc.get('Door handle')} | {pc.get('Ladder')} | {pc.get('Stairs')} | "
            f"{(e.get('latency_single_image') or {}).get('median_ms')} | {(e.get('vram_mb') or {}).get('peak_allocated_full_run')} | {e.get('params_millions')} |"
        )
    lines += ["", "## Robustness (500-image COCO val sample, 5 conditions)", ""]
    lines.append("| Model | Condition | mAP | AP50 | APs | APm | APl | Num GT |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for model, e in summary["robustness"].items():
        for cond, c in e["conditions"].items():
            mt = c["metrics"] or {}
            lines.append(
                f"| {model} | {cond} | {mt.get('mAP')} | {mt.get('AP50')} | {mt.get('APs')} | {mt.get('APm')} | {mt.get('APl')} | {c.get('num_gt')} |"
            )
    if summary["tracking"]:
        lines += ["", "## Tracking on 12 synthetic 16-frame camera pans (192 frames)", ""]
        lines.append("| Tracker | MOTA | IDF1 | ID switches | FP | FN | Matches | Raw alerts | Dedup alerts | Suppression |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for name, e in summary["tracking"]["trackers"].items():
            p = e["pooled"] or {}
            a = e["alerts"] or {}
            lines.append(
                f"| {name} | {p.get('mota')} | {p.get('idf1')} | {p.get('id_switches')} | {p.get('false_positives')} | {p.get('false_negatives')} | "
                f"{p.get('matches')} | {a.get('raw_candidate_alerts')} | {a.get('dedup_alerts')} | {a.get('suppression_ratio')} |"
            )
    if summary["finetune"]:
        ft = summary["finetune"]
        lines += ["", "## Fine-tune pipeline smoke run (YOLO11n on COCO128, evaluated on COCO val2017 @ 512 px)", ""]
        lines.append("| Weights | mAP | AP50 | AP75 | APs | APm | APl | Median ms |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for label, key in (("COCO-pretrained", "baseline_imgsz512"), ("COCO128 fine-tuned (10 epochs)", "finetuned_imgsz512")):
            entry = ft.get(key) or {}
            mt = entry.get("metrics") or {}
            lines.append(
                f"| {label} | {mt.get('mAP')} | {mt.get('AP50')} | {mt.get('AP75')} | {mt.get('APs')} | {mt.get('APm')} | {mt.get('APl')} | "
                f"{(entry.get('latency_single_image') or {}).get('median_ms')} |"
            )
        lines += [
            "",
            f"Delta mAP vs pretrained at 512 px: {ft.get('delta_mAP')}. COCO128 is a 128-image COCO train2017 "
            "subset used only to validate the training pipeline; it is NOT obstacle/key training data. "
            "The internal validation mAP on overlapping COCO128 images is not a held-out metric.",
        ]
    lines += [
        "",
        "## Known measurement gaps",
        "",
        f"- Keys: COCO 80 / obstacle subset matches = {key_matches or 'none'}. No key metric can be reported; real labelled key data is required.",
        "- COCO detectors cannot output Door/Stairs/Ladder/Door handle; use OWL-ViT/YOLO-World zero-shot (or a fine-tuned obstacle model).",
        "- Robustness conditions are synthetic corruptions and scene groups are object-presence proxies; real phone captures are still needed.",
        "",
    ]
    (args.out_dir / "phase3_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
