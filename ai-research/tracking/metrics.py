"""CLEAR-MOT style multi-object tracking metrics (MOTA, IDF1, ID switches).

GT rows: ``[gt_id, x1, y1, x2, y2, cls]``. Tracked rows: ``[track_id, x1, y1, x2, y2, cls]``.
Frames are lists of rows (empty list = no objects). Matching uses Hungarian assignment
on IoU with same-class and IoU >= threshold gates.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .trackers import box_iou


def _match_frame(
    gt: np.ndarray, pred: np.ndarray, iou_threshold: float
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    matched: list[tuple[int, int, float]] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    if len(gt) and len(pred):
        cost = np.full((len(gt), len(pred)), 1e6, dtype=np.float32)
        for i in range(len(gt)):
            ious = box_iou(gt[i, 1:5], pred[:, 1:5])
            for j in range(len(pred)):
                if int(round(float(gt[i, 5]))) == int(round(float(pred[j, 5]))) and ious[j] >= iou_threshold:
                    cost[i, j] = 1.0 - float(ious[j])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols, strict=True):
            if cost[i, j] <= 1e6 - 1:
                iou = 1.0 - float(cost[i, j])
                matched.append((int(i), int(j), iou))
                matched_gt.add(int(i))
                matched_pred.add(int(j))
    fn = [i for i in range(len(gt)) if i not in matched_gt]
    fp = [j for j in range(len(pred)) if j not in matched_pred]
    return matched, fn, fp


def evaluate_tracking(
    gt_frames: Sequence[Sequence[Sequence[float]] | np.ndarray],
    pred_frames: Sequence[Sequence[Sequence[float]] | np.ndarray],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    if len(gt_frames) != len(pred_frames):
        raise ValueError("gt_frames and pred_frames must have the same length")
    num_gt = num_pred = matches = fp = fn = id_switches = 0
    iou_sum = 0.0
    last_match: dict[int, int] = {}  # gt_id -> track_id
    # Track-level match counts for IDF1: (gt_id, track_id) -> matched frames
    pair_counts: dict[tuple[int, int], int] = {}
    for g_raw, p_raw in zip(gt_frames, pred_frames, strict=True):
        gt = np.asarray(g_raw, dtype=np.float32).reshape(-1, 6)
        pred = np.asarray(p_raw, dtype=np.float32).reshape(-1, 6)
        num_gt += len(gt)
        num_pred += len(pred)
        matched, frame_fn, frame_fp = _match_frame(gt, pred, iou_threshold)
        fn += len(frame_fn)
        fp += len(frame_fp)
        for i, j, iou in matched:
            matches += 1
            iou_sum += iou
            gt_id = int(round(float(gt[i, 0])))
            track_id = int(round(float(pred[j, 0])))
            pair_counts[(gt_id, track_id)] = pair_counts.get((gt_id, track_id), 0) + 1
            if gt_id in last_match and last_match[gt_id] != track_id:
                id_switches += 1
            last_match[gt_id] = track_id

    # IDF1: one-to-one global assignment maximizing matched frames (IDTP).
    gt_ids = sorted({int(round(float(row[0]))) for frame in gt_frames for row in frame})
    pred_ids = sorted({int(round(float(row[0]))) for frame in pred_frames for row in frame})
    idtp = 0
    if gt_ids and pred_ids and pair_counts:
        scores = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        gt_index = {g: i for i, g in enumerate(gt_ids)}
        pred_index = {p: j for j, p in enumerate(pred_ids)}
        for (g, p), count in pair_counts.items():
            scores[gt_index[g], pred_index[p]] = count
        rows, cols = linear_sum_assignment(-scores)
        idtp = int(scores[rows, cols].sum())
    idfn = num_gt - idtp
    idfp = num_pred - idtp
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else 0.0
    mota = 1.0 - (fn + fp + id_switches) / num_gt if num_gt else 0.0
    motp = iou_sum / matches if matches else None
    recall = matches / num_gt if num_gt else 0.0
    precision = matches / num_pred if num_pred else 0.0
    return {
        "frames": len(gt_frames),
        "num_gt_detections": num_gt,
        "num_pred_detections": num_pred,
        "matches": matches,
        "false_negatives": fn,
        "false_positives": fp,
        "id_switches": id_switches,
        "mota": round(float(mota), 4),
        "motp_iou": round(float(motp), 4) if motp is not None else None,
        "idf1": round(float(idf1), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "iou_threshold": iou_threshold,
    }
