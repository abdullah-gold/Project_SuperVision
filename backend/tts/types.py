"""Data types shared by TTS engines, streaming sessions and services."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class TTSResult:
    """One synthesized audio clip (mono float32 in [-1, 1])."""

    text: str
    engine: str
    voice: str
    language: str
    sample_rate: int
    audio: np.ndarray = field(repr=False)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def audio_duration_s(self) -> float:
        return float(len(self.audio)) / float(self.sample_rate) if self.sample_rate else 0.0

    @property
    def rtf(self) -> float:
        """Real-time factor = synthesis latency / audio duration (lower is faster)."""
        duration = self.audio_duration_s
        return (self.latency_ms / 1000.0) / duration if duration > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "engine": self.engine,
            "voice": self.voice,
            "language": self.language,
            "sample_rate": self.sample_rate,
            "audio_duration_s": round(self.audio_duration_s, 4),
            "samples": len(self.audio),
            "latency_ms": self.latency_ms,
            "rtf": round(self.rtf, 5),
            "meta": self.meta,
        }


@dataclass
class TTSChunk:
    """One streamed sentence/clause chunk produced by ``TTSService.stream``."""

    index: int
    text: str
    audio: np.ndarray = field(repr=False)
    sample_rate: int
    engine: str
    voice: str
    language: str
    synthesis_ms: float
    elapsed_ms: float

    @property
    def audio_duration_s(self) -> float:
        return float(len(self.audio)) / float(self.sample_rate) if self.sample_rate else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "engine": self.engine,
            "voice": self.voice,
            "language": self.language,
            "sample_rate": self.sample_rate,
            "audio_duration_s": round(self.audio_duration_s, 4),
            "synthesis_ms": round(self.synthesis_ms, 3),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass
class StreamStats:
    """Outcome of an interruptible streaming synthesis session."""

    chunks: int = 0
    cancelled: bool = False
    first_chunk_ms: float | None = None
    total_ms: float = 0.0
    audio_duration_s: float = 0.0
    cancel_latency_ms: float | None = None
    discarded_after_cancel: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
