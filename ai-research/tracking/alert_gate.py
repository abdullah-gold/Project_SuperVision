"""Track-aware alert deduplication.

A tracked object should trigger one alert when first seen, not one per frame. The gate
tracks which IDs have already alerted and only re-arms an ID after it has been absent
for ``rearm_after_frames`` frames (or after an optional cooldown), so a persistent
obstacle produces a single announcement.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


class AlertGate:
    def __init__(
        self,
        *,
        rearm_after_frames: int = 8,
        min_score: float = 0.25,
        target_classes: Iterable[int] | None = None,
    ) -> None:
        self.rearm_after_frames = rearm_after_frames
        self.min_score = min_score
        self.target_classes = set(target_classes) if target_classes is not None else None
        self._last_seen: dict[int, int] = {}
        self._last_alerted: dict[int, int] = {}
        self._absent_frames: dict[int, int] = {}

    def _eligible(self, row: np.ndarray) -> bool:
        if float(row[5]) < self.min_score:
            return False
        if self.target_classes is not None and int(round(float(row[6]))) not in self.target_classes:
            return False
        return True

    def update(self, tracked_rows: np.ndarray | list[list[float]] | None, frame_idx: int) -> list[dict[str, Any]]:
        rows = np.asarray(tracked_rows if tracked_rows is not None else [], dtype=np.float32)
        rows = rows.reshape(-1, 7) if rows.size else np.zeros((0, 7), dtype=np.float32)
        present: set[int] = set()
        emitted: list[dict[str, Any]] = []
        for row in rows:
            if not self._eligible(row):
                continue
            tid = int(round(float(row[4])))
            present.add(tid)
            self._last_seen[tid] = frame_idx
            self._absent_frames[tid] = 0
            if tid not in self._last_alerted:
                self._last_alerted[tid] = frame_idx
                emitted.append(
                    {
                        "track_id": tid,
                        "frame": frame_idx,
                        "score": float(row[5]),
                        "cls": int(round(float(row[6]))),
                        "reason": "new_track",
                    }
                )
        # Age out tracks that are not present in this frame.
        for tid in list(self._absent_frames):
            if tid not in present:
                self._absent_frames[tid] = self._absent_frames.get(tid, 0) + 1
                if self._absent_frames[tid] > self.rearm_after_frames:
                    self._last_alerted.pop(tid, None)
                    self._absent_frames.pop(tid, None)
        return emitted

    def reset(self) -> None:
        self._last_seen.clear()
        self._last_alerted.clear()
        self._absent_frames.clear()
