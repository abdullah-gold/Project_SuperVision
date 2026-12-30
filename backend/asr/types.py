"""Data types shared by ASR engines and services."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ASRSegment:
    text: str
    start_s: float | None = None
    end_s: float | None = None
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ASRResult:
    text: str
    engine: str
    language: str
    latency_ms: float
    audio_duration_s: float
    segments: list[ASRSegment] = field(default_factory=list)
    confidence: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        """Real-time factor = processing latency / audio duration (lower is faster)."""
        duration = float(self.audio_duration_s)
        return (self.latency_ms / 1000.0) / duration if duration > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "engine": self.engine,
            "language": self.language,
            "latency_ms": self.latency_ms,
            "audio_duration_s": self.audio_duration_s,
            "rtf": round(self.rtf, 5),
            "segments": [segment.to_dict() for segment in self.segments],
            "confidence": self.confidence,
            "meta": self.meta,
        }
