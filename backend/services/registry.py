"""Lazy service registry: constructs heavy AI libraries only when first used (Phase 9).

The FastAPI app never loads CLIP, OCR, ASR, TTS or an LLM at import time. Each accessor
creates its object on first call under a lock and reuses it afterwards. Tests can inject
fake factories so API tests stay offline and fast.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.config import Settings

logger = logging.getLogger("supervision.services")


def _safe_info(obj: Any) -> dict[str, Any]:
    if obj is None or not hasattr(obj, "info"):
        return {}
    try:
        info = obj.info()
        return dict(info) if isinstance(info, dict) else {}
    except Exception:  # noqa: BLE001 - info must never break status reporting
        return {}


def tesseract_language(value: str) -> str:
    """Map config language codes (bn+en) to Tesseract names (ben+eng)."""
    mapping = {"bn": "ben", "en": "eng"}
    parts = [part.strip() for part in str(value or "").split("+") if part.strip()]
    if not parts:
        return "ben+eng"
    return "+".join(mapping.get(part, part) for part in parts)


class ServiceRegistry:
    """Owns lazily created AI services for one app instance."""

    def __init__(
        self,
        settings: Settings,
        *,
        memory_factory: Callable[[], Any] | None = None,
        brain_factory: Callable[[Any], Any] | None = None,
        ocr_factory: Callable[[], Any] | None = None,
        asr_factory: Callable[[], Any] | None = None,
        tts_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._memory: Any | None = None
        self._brain: Any | None = None
        self._ocr: Any | None = None
        self._asr: Any | None = None
        self._tts: Any | None = None
        self._memory_factory = memory_factory or self._default_memory
        self._brain_factory = brain_factory or self._default_brain
        self._ocr_factory = ocr_factory or self._default_ocr
        self._asr_factory = asr_factory or self._default_asr
        self._tts_factory = tts_factory or self._default_tts

    # ------------------------------------------------------------------ defaults
    def _default_memory(self) -> Any:
        from backend.visual_memory import VisualMemoryService

        return VisualMemoryService(
            base_dir=self.settings.visual_memory_dir,
            settings=self.settings,
        )

    def _default_brain(self, memory: Any) -> Any:
        from backend.brain import Brain, BrainConfig

        return Brain(memory=memory, config=BrainConfig.from_settings(self.settings))

    def _default_ocr(self) -> Any:
        from backend.ocr.engines import create_engine

        name = self.settings.ocr_engine.lower().strip()
        language = self.settings.ocr_language
        max_side = int(self.settings.ocr_max_side)
        if name == "easyocr":
            return create_engine(
                name,
                language=language,
                gpu=bool(self.settings.ocr_gpu),
                max_side=max_side,
                model_storage_directory=self.settings.ocr_models_dir / "easyocr",
                download_enabled=False,
            )
        if name == "tesseract":
            return create_engine(
                name,
                language=tesseract_language(language),
                max_side=max_side,
            )
        if name == "shobdo":
            return create_engine(
                name,
                language=language,
                max_side=max_side,
                model_dir=self.settings.ocr_models_dir / "shobdo_read",
            )
        # Let the engine registry raise its clear ValueError for unknown names.
        return create_engine(name)

    def _default_asr(self) -> Any:
        from backend.asr.engines import create_engine

        name = self.settings.asr_engine.lower().strip()
        kwargs: dict[str, Any] = {}
        model_dir = self.settings.asr_models_dir / name
        if name in ("bangla_zipformer", "shobdo_v3_mobile", "whisper_small", "shobdo_ear"):
            kwargs["model_dir"] = model_dir
        return create_engine(name, **kwargs)

    def _default_tts(self) -> Any:
        from backend.tts import TTSService, create_engine

        name = self.settings.tts_engine.lower().strip()
        kwargs: dict[str, Any] = {}
        if name == "shobdo_voice":
            kwargs["upstream_dir"] = self.settings.tts_models_dir / "shobdo" / "upstream"
            kwargs["language"] = self.settings.tts_language
            if self.settings.tts_voice:
                kwargs["default_voice"] = self.settings.tts_voice
        engine = create_engine(name, **kwargs)
        return TTSService(engine, default_language=self.settings.tts_language)

    # ------------------------------------------------------------------ accessors
    def memory(self) -> Any:
        with self._lock:
            if self._memory is None:
                self._memory = self._memory_factory()
            return self._memory

    def brain(self) -> Any:
        with self._lock:
            if self._brain is None:
                self._brain = self._brain_factory(self.memory())
            return self._brain

    def ocr_engine(self) -> Any:
        with self._lock:
            if self._ocr is None:
                self._ocr = self._ocr_factory()
            return self._ocr

    def asr_engine(self) -> Any:
        with self._lock:
            if self._asr is None:
                self._asr = self._asr_factory()
            return self._asr

    def tts_service(self) -> Any:
        with self._lock:
            if self._tts is None:
                self._tts = self._tts_factory()
            return self._tts

    # ------------------------------------------------------------------ info/close
    def info(self) -> dict[str, Any]:
        with self._lock:
            memory, brain, ocr, asr, tts = (
                self._memory,
                self._brain,
                self._ocr,
                self._asr,
                self._tts,
            )
        tts_engine = getattr(tts, "engine", None) if tts is not None else None
        return {
            "memory": {
                "configured": True,
                "instantiated": memory is not None,
                "store_dir": str(Path(self.settings.visual_memory_dir)),
            },
            "brain": {
                "instantiated": brain is not None,
                "info": _safe_info(brain) if brain is not None else {},
            },
            "ocr": {
                "engine": self.settings.ocr_engine,
                "language": self.settings.ocr_language,
                "cloud_enabled": bool(self.settings.ocr_cloud_enabled),
                "instantiated": ocr is not None,
                "info": _safe_info(ocr) if ocr is not None else {},
            },
            "asr": {
                "engine": self.settings.asr_engine,
                "language": self.settings.asr_language,
                "cloud_enabled": bool(self.settings.asr_cloud_enabled),
                "instantiated": asr is not None,
                "info": _safe_info(asr) if asr is not None else {},
            },
            "tts": {
                "engine": self.settings.tts_engine,
                "language": self.settings.tts_language,
                "cloud_enabled": bool(self.settings.tts_cloud_enabled),
                "instantiated": tts is not None,
                "info": _safe_info(tts_engine) if tts_engine is not None else {},
            },
        }

    def instantiated(self) -> dict[str, bool]:
        with self._lock:
            return {
                "memory": self._memory is not None,
                "brain": self._brain is not None,
                "ocr": self._ocr is not None,
                "asr": self._asr is not None,
                "tts": self._tts is not None,
            }

    def close(self) -> None:
        with self._lock:
            brain, memory = self._brain, self._memory
            self._brain = None
            self._memory = None
            self._ocr = None
            self._asr = None
            self._tts = None
        for name, obj in (("brain", brain), ("memory", memory)):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:  # noqa: BLE001 - shutdown must continue
                    logger.warning("service_close_failed service=%s error_type=%s", name, "close")


__all__ = ["ServiceRegistry", "tesseract_language"]
