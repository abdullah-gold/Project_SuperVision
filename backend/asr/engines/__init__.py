"""ASR engine registry (lazy imports keep backend startup light)."""

from __future__ import annotations

from typing import Any

from .bangla_zipformer import BanglaZipformerEngine
from .shobdo_ear import ShobdoEarEngine
from .whisper_ct2 import FasterWhisperEngine, ShobdoV3MobileEngine, WhisperSmallEngine

ENGINES = ("bangla_zipformer", "shobdo_v3_mobile", "whisper_small", "shobdo_ear")


def create_engine(name: str, **kwargs: Any) -> Any:
    key = name.lower().strip()
    if key == "bangla_zipformer":
        return BanglaZipformerEngine(**kwargs)
    if key == "shobdo_v3_mobile":
        return ShobdoV3MobileEngine(**kwargs)
    if key == "whisper_small":
        return WhisperSmallEngine(**kwargs)
    if key == "shobdo_ear":
        return ShobdoEarEngine(**kwargs)
    raise ValueError(f"Unknown ASR engine: {name!r}; expected one of {ENGINES}")


__all__ = [
    "ENGINES",
    "BanglaZipformerEngine",
    "FasterWhisperEngine",
    "ShobdoEarEngine",
    "ShobdoV3MobileEngine",
    "WhisperSmallEngine",
    "create_engine",
]
