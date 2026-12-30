"""Data types shared by OCR engines and services."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class OCRLine:
    text: str
    confidence: float = 0.0
    box: list[float] | None = None  # [x1, y1, x2, y2] in prepared-image pixels

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OCRResult:
    text: str
    engine: str
    language: str
    latency_ms: float
    lines: list[OCRLine] = field(default_factory=list)
    confidence: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "engine": self.engine,
            "language": self.language,
            "latency_ms": self.latency_ms,
            "lines": [line.to_dict() for line in self.lines],
            "confidence": self.confidence,
            "meta": self.meta,
        }
