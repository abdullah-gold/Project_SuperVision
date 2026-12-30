"""OCR engine registry (lazy imports keep backend startup light)."""

from __future__ import annotations

from typing import Any

from .easyocr import EasyOCREngine
from .shobdo import ShobdoReadEngine
from .tesseract import TesseractEngine

ENGINES = ("tesseract", "easyocr", "shobdo")


def create_engine(name: str, **kwargs: Any) -> Any:
    key = name.lower().strip()
    if key == "tesseract":
        return TesseractEngine(**kwargs)
    if key == "easyocr":
        return EasyOCREngine(**kwargs)
    if key == "shobdo":
        return ShobdoReadEngine(**kwargs)
    raise ValueError(f"Unknown OCR engine: {name!r}; expected one of {ENGINES}")


__all__ = ["ENGINES", "EasyOCREngine", "ShobdoReadEngine", "TesseractEngine", "create_engine"]
