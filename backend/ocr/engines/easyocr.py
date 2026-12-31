"""EasyOCR local engine wrapper (PyTorch; Bengali + English models)."""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any

from ..preprocess import join_lines_text, prepare_image, sort_reading_order
from ..types import OCRLine, OCRResult

DEFAULT_MODEL_DIR = Path("/mnt/supervision-ai/models/ocr/easyocr")

logger = logging.getLogger("supervision.ocr.easyocr")


def _is_cuda_oom(exc: BaseException) -> bool:
    """Recognize PyTorch CUDA out-of-memory errors without importing torch here."""
    name = type(exc).__name__.lower()
    if "outofmemory" in name or "out of memory" in str(exc).lower():
        return True
    return isinstance(exc, RuntimeError) and "cuda" in str(exc).lower() and "memory" in str(exc).lower()


class EasyOCREngine:
    name = "easyocr"
    license = "Apache-2.0 (EasyOCR code); model weights see EasyOCR model card"

    def __init__(
        self,
        *,
        language: str = "bn+en",
        gpu: bool = True,
        max_side: int = 1280,
        canvas_size: int = 1600,
        model_storage_directory: str | Path = DEFAULT_MODEL_DIR,
        download_enabled: bool = True,
        min_confidence: float = 0.0,
        autocontrast: bool = False,
        grayscale: bool = False,
    ) -> None:
        self.language = language
        self.gpu = gpu
        self.max_side = max_side
        self.canvas_size = canvas_size
        self.model_storage_directory = Path(model_storage_directory)
        self.download_enabled = download_enabled
        self.min_confidence = min_confidence
        self.autocontrast = autocontrast
        self.grayscale = grayscale
        self._reader: Any = None
        self._load_s: float | None = None
        self._torch: Any = None

    @property
    def languages(self) -> list[str]:
        return [part for part in self.language.split("+") if part]

    def _create_reader(self, easyocr: Any, *, use_gpu: bool) -> Any:
        return easyocr.Reader(
            self.languages,
            gpu=use_gpu,
            model_storage_directory=str(self.model_storage_directory),
            user_network_directory=str(self.model_storage_directory),
            download_enabled=self.download_enabled,
            verbose=False,
        )

    def _release_cuda_cache(self) -> None:
        gc.collect()
        try:
            self._torch.cuda.empty_cache()
        except Exception:
            logger.debug("CUDA cache cleanup failed", exc_info=True)

    def load(self) -> None:
        if self._reader is not None:
            return
        t0 = time.perf_counter()
        import easyocr
        import torch

        self._torch = torch
        self.model_storage_directory.mkdir(parents=True, exist_ok=True)
        use_gpu = bool(self.gpu and torch.cuda.is_available())
        try:
            self._reader = self._create_reader(easyocr, use_gpu=use_gpu)
        except Exception as exc:
            if not (use_gpu and _is_cuda_oom(exc)):
                raise
            # Phase 13 safety net: a 4 GiB card shared with the local LLM can run out of
            # memory; keep OCR working by falling back to the CPU reader for this process.
            logger.warning("EasyOCR CUDA out of memory while loading; falling back to CPU")
            self.gpu = False
            self._release_cuda_cache()
            use_gpu = False
            self._reader = self._create_reader(easyocr, use_gpu=False)
        self._using_gpu = use_gpu
        self._load_s = round(time.perf_counter() - t0, 4)

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "language": self.language,
            "max_side": self.max_side,
            "canvas_size": self.canvas_size,
            "model_storage_directory": str(self.model_storage_directory),
            "model_load_s": self._load_s,
            "device": "cuda" if getattr(self, "_using_gpu", False) else "cpu",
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
        import numpy as np

        image_array = np.asarray(prepared)
        readtext_kwargs = {
            "decoder": "greedy",
            "batch_size": 1,
            "workers": 0,
            "detail": 1,
            "paragraph": False,
            "mag_ratio": 1.0,
            "canvas_size": self.canvas_size,
        }
        try:
            results = self._reader.readtext(image_array, **readtext_kwargs)
        except Exception as exc:
            if not (getattr(self, "_using_gpu", False) and _is_cuda_oom(exc)):
                raise
            logger.warning("EasyOCR CUDA out of memory during inference; falling back to CPU")
            self._reader = None
            self.gpu = False
            self._using_gpu = False
            self._release_cuda_cache()
            self.load()
            results = self._reader.readtext(image_array, **readtext_kwargs)
        if getattr(self, "_using_gpu", False):
            self._torch.cuda.synchronize()
        lines: list[dict[str, Any]] = []
        for item in results:
            box, text, conf = item[0], str(item[1]), float(item[2])
            text = " ".join(text.split())
            if not text:
                continue
            conf = max(0.0, min(1.0, conf))
            if conf < self.min_confidence:
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            lines.append(
                {
                    "text": text,
                    "confidence": round(conf, 4),
                    "box": [min(xs), min(ys), max(xs), max(ys)],
                }
            )
        lines = sort_reading_order(lines)
        text = join_lines_text(lines)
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
            meta={"languages": self.languages, "canvas_size": self.canvas_size},
        )
