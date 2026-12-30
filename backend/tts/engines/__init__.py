"""TTS engine registry (lazy imports keep backend startup light)."""

from __future__ import annotations

from typing import Any

from .mms_tts import MMSTTSEngine, TTSInputError
from .piper_engine import PiperTTSEngine
from .shobdo_voice import ShobdoVoiceEngine

ENGINES = ("shobdo_voice", "piper_bn", "piper_en", "mms_tts_bn", "mms_tts_eng")


def create_engine(name: str, **kwargs: Any) -> Any:
    key = name.lower().strip()
    if key == "shobdo_voice":
        return ShobdoVoiceEngine(**kwargs)
    if key == "piper_bn":
        kwargs.setdefault("name", "piper_bn")
        kwargs.setdefault("voice_model", "bn_BD-google-medium")
        kwargs.setdefault("language", "bn")
        return PiperTTSEngine(**kwargs)
    if key == "piper_en":
        kwargs.setdefault("name", "piper_en")
        kwargs.setdefault("voice_model", "en_US-lessac-medium")
        kwargs.setdefault("language", "en")
        return PiperTTSEngine(**kwargs)
    if key == "mms_tts_bn":
        kwargs.setdefault("name", "mms_tts_bn")
        kwargs.setdefault("model_dir", "/mnt/supervision-ai/models/tts/mms_tts_ben")
        kwargs.setdefault("language", "bn")
        return MMSTTSEngine(**kwargs)
    if key == "mms_tts_eng":
        kwargs.setdefault("name", "mms_tts_eng")
        kwargs.setdefault("model_dir", "/mnt/supervision-ai/models/tts/mms_tts_eng")
        kwargs.setdefault("language", "en")
        return MMSTTSEngine(**kwargs)
    raise ValueError(f"Unknown TTS engine: {name!r}; expected one of {ENGINES}")


__all__ = [
    "ENGINES",
    "MMSTTSEngine",
    "PiperTTSEngine",
    "ShobdoVoiceEngine",
    "TTSInputError",
    "create_engine",
]
