"""Tesseract 5 OCR engine wrapper (system package; ben + eng traineddata)."""

from __future__ import annotations

import time
from typing import Any

from ..preprocess import join_lines_text, prepare_image, sort_reading_order
from ..types import OCRLine, OCRResult


class TesseractEngine:
    name = "tesseract"
    license = "Apache-2.0 (Tesseract code); traineddata licenses vary (ben/eng see tessdata)"

    def __init__(
        self,
        *,
        language: str = "ben+eng",
        psm: int = 6,
        max_side: int = 1280,
        autocontrast: bool = False,
        grayscale: bool = False,
    ) -> None:
        self.language = language
        self.psm = psm
        self.max_side = max_side
        self.autocontrast = autocontrast
        self.grayscale = grayscale
        self._pytesseract: Any = None
        self._load_s: float | None = None
        self._version: str | None = None
        self._langs: list[str] = []

    def load(self) -> None:
        if self._pytesseract is not None:
            return
        t0 = time.perf_counter()
        import pytesseract
        from pytesseract import Output

        self._output = Output
        self._version = str(pytesseract.get_tesseract_version())
        self._langs = list(pytesseract.get_languages(config=""))
        wanted = [part for part in self.language.split("+") if part]
        missing = [lang for lang in wanted if lang not in self._langs]
        if missing:
            raise RuntimeError(
                f"Tesseract language data missing: {missing}; available={self._langs}. "
                "Install tesseract-ocr-ben / tesseract-ocr-eng."
            )
        self._pytesseract = pytesseract
        self._load_s = round(time.perf_counter() - t0, 4)

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "language": self.language,
            "psm": self.psm,
            "max_side": self.max_side,
            "tesseract_version": self._version,
            "available_languages": self._langs,
            "model_load_s": self._load_s,
            "device": "cpu",
            "license": self.license,
        }

    def recognize(self, image: Any, *, language: str | None = None) -> OCRResult:
        self.load()
        lang = language or self.language
        t0 = time.perf_counter()
        prepared = prepare_image(
            image,
            max_side=self.max_side,
            autocontrast=self.autocontrast,
            grayscale=self.grayscale,
        )
        config = f"--oem 3 --psm {self.psm}"
        data = self._pytesseract.image_to_data(
            prepared, lang=lang, config=config, output_type=self._output.DICT
        )
        grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
        n = len(data.get("text", []))
        for i in range(n):
            text = str(data["text"][i]).strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < 0:
                continue
            key = (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            )
            left = float(data["left"][i])
            top = float(data["top"][i])
            width = float(data["width"][i])
            height = float(data["height"][i])
            entry = grouped.setdefault(
                key,
                {"tokens": [], "confs": [], "box": [left, top, left + width, top + height]},
            )
            entry["tokens"].append(text)
            entry["confs"].append(conf / 100.0)
            box = entry["box"]
            box[0] = min(box[0], left)
            box[1] = min(box[1], top)
            box[2] = max(box[2], left + width)
            box[3] = max(box[3], top + height)
        lines: list[dict[str, Any]] = []
        for entry in grouped.values():
            text = " ".join(entry["tokens"]).strip()
            if not text:
                continue
            lines.append(
                {
                    "text": text,
                    "confidence": round(sum(entry["confs"]) / len(entry["confs"]), 4),
                    "box": entry["box"],
                }
            )
        lines = sort_reading_order(lines)
        text = join_lines_text(lines)
        if not text:
            # Fallback for edge cases where image_to_data yields no confident tokens.
            raw = self._pytesseract.image_to_string(prepared, lang=lang, config=config)
            text = " ".join(raw.split())
        confidence = (
            round(sum(line["confidence"] for line in lines) / len(lines), 4) if lines else 0.0
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ocr_lines = [
            OCRLine(text=str(line["text"]), confidence=float(line["confidence"]), box=line["box"])
            for line in lines
        ]
        return OCRResult(
            text=text,
            engine=self.name,
            language=lang,
            latency_ms=round(latency_ms, 3),
            lines=ocr_lines,
            confidence=confidence,
            meta={"psm": self.psm, "tesseract_version": self._version},
        )
