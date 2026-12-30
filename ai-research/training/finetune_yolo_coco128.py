#!/usr/bin/env python3
"""Phase 3 fine-tuning smoke experiment: YOLO11n on Ultralytics COCO128.

COCO128 is a tiny 128-image COCO train2017 subset (disjoint from COCO val2017).
It is used here only to validate the real fine-tuning pipeline end-to-end on this
Pascal 4 GiB GPU because no labelled obstacle/key training split exists yet. Do not
treat this as a production obstacle/key model; see documentation/phase_3_computer_vision.md.

Example:
    uv run python ai-research/training/finetune_yolo_coco128.py \
        --epochs 10 --imgsz 512 --batch 8 --name yolo11n_coco128
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULT_PROJECT = Path("/mnt/supervision-ai/experiments/phase3/finetune")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/mnt/supervision-ai/models/detection/yolo11n.pt"))
    parser.add_argument("--data", default="coco128.yaml")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default="yolo11n_coco128")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    t0 = time.perf_counter()
    train_result = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        plots=False,
        val=True,
        verbose=False,
        cache=False,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    save_dir = Path(model.trainer.save_dir)
    best_path = save_dir / "weights" / "best.pt"
    last_path = save_dir / "weights" / "last.pt"
    summary = {
        "model": str(args.model),
        "dataset": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "train_time_s": elapsed,
        "save_dir": str(save_dir),
        "best_weights": str(best_path) if best_path.exists() else None,
        "last_weights": str(last_path) if last_path.exists() else None,
        "results_dict": getattr(train_result, "results_dict", None),
        "speed": getattr(train_result, "speed", None),
    }
    out_path = args.project / f"{args.name}_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
