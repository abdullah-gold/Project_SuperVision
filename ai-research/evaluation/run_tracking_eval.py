#!/usr/bin/env python3
"""Tracking and alert-deduplication evaluation on synthetic camera-pan sequences.

There is no real phone video yet, so this builds reproducible sequences from COCO
val2017 stills: a 16-frame horizontal pan (crop window moves 160 px across the image,
recomputing legal GT boxes per frame). YOLO11n detections at conf=0.05 are fed to
ByteTrack (Ultralytics), an in-repo IoU tracker, and an in-repo centroid tracker.
Metrics are CLEAR-MOT style (MOTA, IDF1, ID switches) and alert gate statistics.

Example:
    uv run python ai-research/evaluation/run_tracking_eval.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

AI_RESEARCH = Path(__file__).resolve().parents[1]
if str(AI_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_RESEARCH))

from evaluation.coco_metrics import DEFAULT_DATA_ROOT, write_json  # noqa: E402
from tracking import AlertGate, ByteTrackTracker, CentroidTracker, IoUTracker, evaluate_tracking  # noqa: E402

DEFAULT_OUT_DIR = Path("/mnt/supervision-ai/experiments/phase3")
DEFAULT_INDEX = DEFAULT_OUT_DIR / "index_coco.json"


def build_sequences(
    index: dict[str, Any],
    *,
    seed: int = 42,
    num_sequences: int = 12,
    frames_per_sequence: int = 16,
) -> list[dict[str, Any]]:
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in index["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    def trackable(ann: dict[str, Any], margin: int, width: int) -> bool:
        x, y, w, h = ann["bbox"]
        return (
            w >= 45
            and h >= 45
            and w * h >= 2500
            and x >= 0
            and x + w <= width - margin
            and x + w <= width
        )

    candidates = []
    for im in index["images"]:
        width, height = int(im["width"]), int(im["height"])
        if width < 500 or height < 320:
            continue
        margin = min(160, int(0.25 * width))
        crop_w = width - margin
        if crop_w < 360:
            continue
        valid = [a for a in anns_by_image.get(im["id"], []) if trackable(a, margin, width)]
        if len(valid) >= 2:
            candidates.append((im, margin, valid))

    rng = random.Random(seed)
    selected = rng.sample(candidates, min(num_sequences, len(candidates)))
    sequences = []
    for seq_idx, (im, margin, _valid) in enumerate(selected):
        width, height = int(im["width"]), int(im["height"])
        crop_w = width - margin
        offsets = [int(round(margin * f / (frames_per_sequence - 1))) for f in range(frames_per_sequence)]
        sequences.append(
            {
                "sequence_id": seq_idx,
                "image_id": im["id"],
                "file_name": im["file_name"],
                "width": width,
                "height": height,
                "margin": margin,
                "crop_w": crop_w,
                "offsets": offsets,
                "frames": frames_per_sequence,
                "annotations": anns_by_image.get(im["id"], []),
            }
        )
    return sequences


def run_detector(sequence: dict[str, Any], model: Any, data_root: Path, class_to_id: dict[str, int]) -> list[list[list[float]]]:
    detections_per_frame: list[list[list[float]]] = []
    with Image.open(data_root / sequence["file_name"]) as pil:
        pil = pil.convert("RGB")
        for offset in sequence["offsets"]:
            crop = pil.crop((offset, 0, offset + sequence["crop_w"], sequence["height"]))
            result = model.predict(
                source=crop,
                imgsz=640,
                conf=0.05,
                iou=0.7,
                max_det=100,
                half=False,
                device=0,
                verbose=False,
            )[0]
            rows: list[list[float]] = []
            boxes = result.boxes
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                for box, score, cls in zip(xyxy, confs, classes, strict=True):
                    name = model.names[int(cls)]
                    category_id = class_to_id.get(name)
                    if category_id is None:
                        continue
                    rows.append([float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score), category_id])
            detections_per_frame.append(rows)
    return detections_per_frame


def gt_frames_for_sequence(sequence: dict[str, Any], class_to_id: dict[str, int]) -> list[list[list[float]]]:
    frames: list[list[list[float]]] = []
    for offset in sequence["offsets"]:
        rows: list[list[float]] = []
        for gt_id, ann in enumerate(sequence["annotations"]):
            x, y, w, h = (float(v) for v in ann["bbox"])
            x2 = x + w
            if x < offset or x2 > offset + sequence["crop_w"]:
                continue
            if w * h < 100:
                continue
            rows.append([gt_id, x - offset, y, x2 - offset, y + h, ann["category_id"]])
        frames.append(rows)
    return frames


def prefix_ids(frame: list[list[float]], offset: int) -> list[list[float]]:
    return [[row[0] + offset, *row[1:]] for row in frame]


def normalize_pred_frame(tracked: np.ndarray) -> list[list[float]]:
    # tracker output: [x1,y1,x2,y2,track_id,score,cls] -> metrics: [track_id,x1,y1,x2,y2,cls]
    return [
        [float(r[4]), float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[6])]
        for r in tracked
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/mnt/supervision-ai/models/detection/yolo11n.pt"))
    parser.add_argument("--model-name", default="yolo11n")
    parser.add_argument("--index-json", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-sequences", type=int, default=12)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--alert-min-score", type=float, default=0.25)
    parser.add_argument("--rearm-after-frames", type=int, default=12)
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    suffix = f"_{args.tag}" if args.tag else ""
    out_path = args.out_dir / f"metrics_tracking{suffix}.json"
    index = json.loads(args.index_json.read_text(encoding="utf-8"))
    class_to_id = {category["name"]: category["id"] for category in index["categories"]}
    sequences = build_sequences(
        index, seed=args.seed, num_sequences=args.num_sequences, frames_per_sequence=args.frames
    )
    if not sequences:
        raise RuntimeError("No candidate COCO images for camera-pan sequences")

    model = YOLO(str(args.model))
    model.to("cuda")
    tracker_factories: dict[str, Any] = {
        "bytetrack": lambda: ByteTrackTracker(),
        "iou": lambda: IoUTracker(iou_threshold=0.3, max_age=30, min_score=0.25),
        "centroid": lambda: CentroidTracker(max_distance=0.15, max_age=30, min_score=0.25),
    }
    pooled_gt: dict[str, list[list[list[float]]]] = {name: [] for name in tracker_factories}
    pooled_pred: dict[str, list[list[list[float]]]] = {name: [] for name in tracker_factories}
    alert_stats: dict[str, dict[str, Any]] = {
        name: {"raw_alerts": 0, "dedup_alerts": 0, "frames": 0, "alerts_per_sequence": []}
        for name in tracker_factories
    }

    t0 = time.perf_counter()
    seq_meta = []
    for sequence in sequences:
        det_frames = run_detector(sequence, model, args.data_root, class_to_id)
        gt_frames = gt_frames_for_sequence(sequence, class_to_id)
        seq_meta.append(
            {
                "sequence_id": sequence["sequence_id"],
                "image_id": sequence["image_id"],
                "file_name": sequence["file_name"],
                "frames": sequence["frames"],
                "crop_w": sequence["crop_w"],
                "pan_px": sequence["margin"],
                "gt_detections": sum(len(f) for f in gt_frames),
                "detections": sum(len(f) for f in det_frames),
            }
        )
        for name, factory in tracker_factories.items():
            tracker = factory()
            gate = AlertGate(
                rearm_after_frames=args.rearm_after_frames,
                min_score=args.alert_min_score,
            )
            local_pred_frames: list[list[list[float]]] = []
            for frame_idx, dets in enumerate(det_frames):
                det_arr = np.asarray(dets, dtype=np.float32).reshape(-1, 6) if dets else np.zeros((0, 6), dtype=np.float32)
                tracked = tracker.update(
                    det_arr, frame_idx, frame_shape=(sequence["height"], sequence["crop_w"])
                )
                local_pred_frames.append(normalize_pred_frame(tracked))
                emitted = gate.update(tracked, frame_idx)
                alert_stats[name]["raw_alerts"] += int((tracked[:, 5] >= args.alert_min_score).sum()) if tracked.size else 0
                alert_stats[name]["dedup_alerts"] += len(emitted)
                alert_stats[name]["frames"] += 1
            id_offset = (sequence["sequence_id"] + 1) * 100_000
            pooled_gt[name].extend(prefix_ids(f, id_offset) for f in gt_frames)
            pooled_pred[name].extend(prefix_ids(f, id_offset) for f in local_pred_frames)
            alert_stats[name]["alerts_per_sequence"].append(
                {
                    "sequence_id": sequence["sequence_id"],
                    "unique_tracks": len({int(r[0]) for f in local_pred_frames for r in f}),
                }
            )
        print(
            f"sequence {sequence['sequence_id']} image={sequence['image_id']} "
            f"frames={sequence['frames']} gt={sum(len(f) for f in gt_frames)} "
            f"det={sum(len(f) for f in det_frames)}",
            flush=True,
        )

    tracker_results: dict[str, Any] = {}
    for name in tracker_factories:
        pooled = evaluate_tracking(pooled_gt[name], pooled_pred[name], iou_threshold=0.5)
        per_sequence = [
            {
                "sequence_id": sequence["sequence_id"],
                "metrics": evaluate_tracking(
                    pooled_gt[name][i * args.frames : (i + 1) * args.frames],
                    pooled_pred[name][i * args.frames : (i + 1) * args.frames],
                    iou_threshold=0.5,
                ),
            }
            for i, sequence in enumerate(sequences)
        ]
        stats = alert_stats[name]
        raw, dedup = stats["raw_alerts"], stats["dedup_alerts"]
        tracker_results[name] = {
            "pooled": pooled,
            "per_sequence": per_sequence,
            "alerts": {
                "raw_candidate_alerts": raw,
                "dedup_alerts": dedup,
                "suppression_ratio": round(1.0 - dedup / raw, 4) if raw else 0.0,
                "min_score": args.alert_min_score,
                "rearm_after_frames": args.rearm_after_frames,
                "frames": stats["frames"],
            },
        }
        print(
            f"[{name}] MOTA={pooled['mota']} IDF1={pooled['idf1']} IDSW={pooled['id_switches']} "
            f"FP={pooled['false_positives']} FN={pooled['false_negatives']} "
            f"alerts={dedup}/{raw}",
            flush=True,
        )

    out = {
        "model": args.model_name,
        "weights": str(args.model),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "source": "synthetic horizontal camera pan over COCO val2017 stills",
        "seed": args.seed,
        "frames_per_sequence": args.frames,
        "num_sequences": len(sequences),
        "total_frames": len(sequences) * args.frames,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "detector_conf": 0.05,
        "sequences": seq_meta,
        "trackers": tracker_results,
        "notes": {
            "bytetrack": "Ultralytics BYTETracker with bytetrack.yaml thresholds",
            "iou": "Hungarian IoU tracker (threshold 0.3, max_age 30, min new-track score 0.25)",
            "centroid": "Hungarian centroid tracker (max distance 0.15 image diagonal, max_age 30, min new-track score 0.25)",
            "alert_gate": "one alert per track ID, re-arm after absent > rearm_after_frames; all classes gated at score >= alert_min_score",
        },
    }
    write_json(out_path, out)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
