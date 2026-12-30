"""Tracker wrappers with a common numpy interface.

Detection arrays are ``(N, 6)`` float rows: ``[x1, y1, x2, y2, score, cls]``.
Tracked output arrays are ``(M, 7)`` float rows: ``[x1, y1, x2, y2, track_id, score, cls]``.

``ByteTrackTracker`` wraps Ultralytics' BYTETracker (AGPL-3.0) with the standard
``bytetrack.yaml`` thresholds. ``IoUTracker`` and ``CentroidTracker`` are small,
dependency-free baselines implemented here for comparison and unit tests.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _as_detections(detections: np.ndarray | list[list[float]] | None) -> np.ndarray:
    if detections is None:
        return np.zeros((0, 6), dtype=np.float32)
    arr = np.asarray(detections, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 6), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"detections must have shape (N, 6), got {arr.shape}")
    return arr


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one xyxy box and an (N, 4) array of xyxy boxes."""
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


class _BaseSimpleTracker:
    def __init__(self, *, max_age: int = 30, min_score: float = 0.0) -> None:
        self.max_age = max_age
        self.min_score = min_score
        self._next_id = 1
        self._tracks: dict[int, dict[str, Any]] = {}

    def _new_track(self, det: np.ndarray, frame_idx: int) -> None:
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = {
            "box": det[:4].astype(np.float32).copy(),
            "score": float(det[4]),
            "cls": int(round(float(det[5]))),
            "last_frame": frame_idx,
        }

    def _prune(self, frame_idx: int) -> None:
        stale = [tid for tid, tr in self._tracks.items() if frame_idx - tr["last_frame"] > self.max_age]
        for tid in stale:
            del self._tracks[tid]

    def _output(self, frame_idx: int) -> np.ndarray:
        rows = []
        for tid, tr in self._tracks.items():
            if tr["last_frame"] == frame_idx:
                rows.append([*tr["box"], tid, tr["score"], tr["cls"]])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 7)

    def _associate(
        self,
        detections: np.ndarray,
        frame_idx: int,
        cost_fn: Any,
        match_threshold: float,
    ) -> None:
        dets = detections[detections[:, 4] >= self.min_score]
        tids = [tid for tid, tr in self._tracks.items() if frame_idx - tr["last_frame"] <= self.max_age]
        matched_det: set[int] = set()
        matched_track: set[int] = set()
        if tids and len(dets):
            cost = np.full((len(tids), len(dets)), 1e6, dtype=np.float32)
            for i, tid in enumerate(tids):
                tr = self._tracks[tid]
                for j, det in enumerate(dets):
                    if int(round(float(det[5]))) != tr["cls"]:
                        continue
                    c = cost_fn(tr["box"], det[:4])
                    if c <= match_threshold:
                        cost[i, j] = c
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] > match_threshold:
                    continue
                tid = tids[int(i)]
                det = dets[int(j)]
                tr = self._tracks[tid]
                tr["box"] = det[:4].astype(np.float32).copy()
                tr["score"] = float(det[4])
                tr["cls"] = int(round(float(det[5])))
                tr["last_frame"] = frame_idx
                matched_track.add(tid)
                matched_det.add(int(j))
        for j, det in enumerate(dets):
            if int(j) not in matched_det:
                self._new_track(det, frame_idx)
        self._prune(frame_idx)


class IoUTracker(_BaseSimpleTracker):
    """Greedy-assignment-free Hungarian IoU tracker with class-consistent matching."""

    def __init__(self, *, iou_threshold: float = 0.3, max_age: int = 30, min_score: float = 0.0) -> None:
        super().__init__(max_age=max_age, min_score=min_score)
        self.iou_threshold = iou_threshold

    def update(
        self,
        detections: np.ndarray | list[list[float]] | None,
        frame_idx: int,
        frame_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        dets = _as_detections(detections)
        self._associate(dets, frame_idx, lambda box, d: 1.0 - float(box_iou(box, d[None, :])[0]), 1.0 - self.iou_threshold)
        return self._output(frame_idx)


class CentroidTracker(_BaseSimpleTracker):
    """Hungarian nearest-centroid tracker (distance gated as a fraction of image diagonal)."""

    def __init__(
        self,
        *,
        max_distance: float = 0.15,
        max_age: int = 30,
        min_score: float = 0.0,
    ) -> None:
        super().__init__(max_age=max_age, min_score=min_score)
        self.max_distance = max_distance

    def update(
        self,
        detections: np.ndarray | list[list[float]] | None,
        frame_idx: int,
        frame_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        dets = _as_detections(detections)
        if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
            diag = float(np.hypot(frame_shape[0], frame_shape[1]))
        else:
            diag = 1000.0
        threshold = self.max_distance

        def cost(box: np.ndarray, d: np.ndarray) -> float:
            ca = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
            cb = np.array([(d[0] + d[2]) / 2.0, (d[1] + d[3]) / 2.0])
            return float(np.linalg.norm(ca - cb) / diag)

        self._associate(dets, frame_idx, cost, threshold)
        return self._output(frame_idx)


class _ResultsLike:
    """Minimal Results-like adapter expected by Ultralytics BYTETracker."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if self.xyxy.shape[0] != self.conf.shape[0] or self.xyxy.shape[0] != self.cls.shape[0]:
            raise ValueError("xyxy, conf, cls must have matching lengths")

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy[:, 0], self.xyxy[:, 1], self.xyxy[:, 2], self.xyxy[:, 3]
        return np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], axis=1).astype(np.float32)

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, idx: Any) -> _ResultsLike:
        if isinstance(idx, np.ndarray) and idx.dtype == np.bool_:
            return _ResultsLike(self.xyxy[idx], self.conf[idx], self.cls[idx])
        return _ResultsLike(self.xyxy[idx], self.conf[idx], self.cls[idx])


class ByteTrackTracker:
    """Wrapper around Ultralytics BYTETracker with standard bytetrack.yaml thresholds."""

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
    ) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.args = SimpleNamespace(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        self.tracker = BYTETracker(self.args)

    def update(
        self,
        detections: np.ndarray | list[list[float]] | None,
        frame_idx: int,
        frame_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        dets = _as_detections(detections)
        results = _ResultsLike(dets[:, :4], dets[:, 4], dets[:, 5])
        out = np.asarray(self.tracker.update(results), dtype=np.float32)
        if out.size == 0:
            return np.zeros((0, 7), dtype=np.float32)
        # [x1, y1, x2, y2, track_id, score, cls, idx] -> drop idx
        return out[:, :7].astype(np.float32)
