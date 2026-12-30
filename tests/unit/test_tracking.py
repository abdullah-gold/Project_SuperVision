"""Unit tests for Phase 3 trackers, tracking metrics, and alert deduplication."""

from __future__ import annotations

import numpy as np
from tracking import AlertGate, ByteTrackTracker, CentroidTracker, IoUTracker, evaluate_tracking


def _dets(frame: int) -> np.ndarray:
    # Two persistent, slowly moving objects; object 2 disappears on frames 1 and 2.
    rows = [
        [10.0 + frame, 10.0, 110.0 + frame, 110.0, 0.9, 1],
        [200.0 - frame, 100.0, 300.0 - frame, 220.0, 0.85, 2],
    ]
    if frame in (1, 2):
        rows = rows[:1]
    return np.asarray(rows, dtype=np.float32)


def test_iou_and_centroid_trackers_keep_ids_across_short_gap() -> None:
    for cls in (IoUTracker, CentroidTracker):
        tracker = cls(max_age=5)
        ids_frame0 = tracker.update(_dets(0), 0, frame_shape=(480, 640))[:, 4].tolist()
        assert sorted(ids_frame0) == [1.0, 2.0]
        # Frame 1: object 2 missing; object 1 keeps ID 1.
        out1 = tracker.update(_dets(1), 1, frame_shape=(480, 640))
        assert out1[:, 4].tolist() == [1.0]
        # Frame 3: object 2 returns after a 2-frame gap; same ID 2 recovered.
        out3 = tracker.update(_dets(3), 3, frame_shape=(480, 640))
        assert sorted(out3[:, 4].tolist()) == [1.0, 2.0]


def test_centroid_tracker_rejects_far_jump() -> None:
    tracker = CentroidTracker(max_distance=0.05, max_age=5)
    first = tracker.update([[10, 10, 110, 110, 0.9, 1]], 0, frame_shape=(480, 640))
    assert first[0, 4] == 1.0
    # Jump > 5% of diagonal (800 px): center moves 400 px.
    second = tracker.update([[410, 10, 510, 110, 0.9, 1]], 1, frame_shape=(480, 640))
    assert second[0, 4] == 2.0


def test_bytetrack_wrapper_persists_identity() -> None:
    tracker = ByteTrackTracker()
    out0 = tracker.update(_dets(0), 0, frame_shape=(480, 640))
    assert out0.shape == (2, 7)
    first_ids = sorted(out0[:, 4].tolist())
    out1 = tracker.update(_dets(1), 1, frame_shape=(480, 640))
    assert out1.shape[0] == 1
    assert out1[0, 4] == first_ids[0]
    out3 = tracker.update(_dets(3), 3, frame_shape=(480, 640))
    ids3 = out3[:, 4].tolist()
    assert first_ids[0] in ids3
    assert len(ids3) == 2


def test_evaluate_tracking_perfect_and_id_switch() -> None:
    gt = [
        [[1, 10, 10, 110, 110, 1], [2, 200, 100, 300, 220, 2]],
        [[1, 12, 10, 112, 110, 1], [2, 198, 100, 298, 220, 2]],
    ]
    perfect = [
        [[5, 10, 10, 110, 110, 1], [6, 200, 100, 300, 220, 2]],
        [[5, 12, 10, 112, 110, 1], [6, 198, 100, 298, 220, 2]],
    ]
    m = evaluate_tracking(gt, perfect)
    assert m["mota"] == 1.0
    assert m["idf1"] == 1.0
    assert m["id_switches"] == 0
    # Same object gets a new track ID in frame 2 -> one ID switch, IDF1 < 1.
    switched = [
        [[5, 10, 10, 110, 110, 1], [6, 200, 100, 300, 220, 2]],
        [[7, 12, 10, 112, 110, 1], [6, 198, 100, 298, 220, 2]],
    ]
    bad = evaluate_tracking(gt, switched)
    assert bad["id_switches"] == 1
    assert bad["mota"] == 1.0 - 1.0 / 4.0
    assert bad["idf1"] < 1.0


def test_alert_gate_dedups_and_rearms() -> None:
    gate = AlertGate(rearm_after_frames=2, min_score=0.5)
    row = [[10, 10, 50, 50, 7, 0.9, 1]]
    assert len(gate.update(row, 0)) == 1
    assert len(gate.update(row, 1)) == 0
    assert len(gate.update(row, 2)) == 0
    # Absent for 3 frames (> rearm_after_frames) -> alert re-arms for the same track.
    for frame in (3, 4, 5):
        assert gate.update([], frame) == []
    assert len(gate.update(row, 6)) == 1
    # Low-confidence detections do not alert.
    low = [[10, 10, 50, 50, 8, 0.2, 1]]
    assert gate.update(low, 7) == []
