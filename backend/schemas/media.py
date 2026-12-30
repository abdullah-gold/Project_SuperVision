"""OCR/ASR/TTS request schemas (Phase 9)."""

from __future__ import annotations

from pydantic import Field, field_validator

from .common import StrictModel

OCR_LANGUAGE_PATTERN = r"^[a-z]{2,5}(\+[a-z]{2,5}){0,3}$"
LANGUAGE_PATTERN = r"^[a-z]{2,5}$"
VOICE_PATTERN = r"^[A-Za-z0-9_:-]{1,64}$"


class TTSRequest(StrictModel):
    text: str = Field(min_length=1, max_length=1000)
    voice: str | None = Field(default=None, pattern=VOICE_PATTERN)
    language: str | None = Field(default=None, pattern=LANGUAGE_PATTERN)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


__all__ = ["LANGUAGE_PATTERN", "OCR_LANGUAGE_PATTERN", "VOICE_PATTERN", "TTSRequest"]
