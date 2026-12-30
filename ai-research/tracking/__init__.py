"""Lightweight multi-object trackers and alert deduplication for Phase 3."""

from .alert_gate import AlertGate
from .metrics import evaluate_tracking
from .trackers import ByteTrackTracker, CentroidTracker, IoUTracker

__all__ = [
    "AlertGate",
    "ByteTrackTracker",
    "CentroidTracker",
    "IoUTracker",
    "evaluate_tracking",
]
