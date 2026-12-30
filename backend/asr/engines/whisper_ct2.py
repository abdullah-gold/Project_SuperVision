"""Shared CTranslate2 / faster-whisper ASR engine wrapper.

Used for:
  * ``shobdo_v3_mobile`` — Shobdo-ASR-v3-Mobile (Apache-2.0, full fine-tune of
    openai/whisper-small; CTranslate2 INT8) for Bangla + Banglish.
  * ``whisper_small`` — openai/whisper-small (MIT) multilingual baseline via
    Systran/faster-whisper-small.

Decoding is deterministic: beam search (beam_size=5), temperature=0.0, no VAD, and
no conditioning on previous text (each utterance is decoded independently). Latency
includes the full lazy segment generator (feature extraction + encoder + decoder).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import TARGET_SR, duration_s, resample_audio
from ..types import ASRResult, ASRSegment


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 1)


class FasterWhisperEngine:
    name = "faster_whisper"
    license = "MIT"
    default_model_dir = Path("/mnt/supervision-ai/models/asr/whisper_small")

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        beam_size: int = 5,
        language: str | None = None,
        name: str | None = None,
        license: str | None = None,
    ) -> None:
        if name:
            self.name = name
        if license:
            self.license = license
        self.model_dir = Path(model_dir) if model_dir is not None else self.default_model_dir
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = max(1, int(cpu_threads))
        self.beam_size = int(beam_size)
        self.language = language
        self._model: Any = None
        self._load_s: float | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not (self.model_dir / "model.bin").is_file():
            raise FileNotFoundError(
                f"faster-whisper model.bin not found in {self.model_dir}. "
                "Download the CTranslate2 snapshot for this engine."
            )
        if self.device == "cuda":
            # CTranslate2 uses CUDA directly; on this torch-cu126 setup cuBLAS is only
            # discoverable after torch has loaded its bundled NVIDIA runtime libraries.
            # torch is a pinned project dependency, so a failed import is a real error.
            import torch  # noqa: F401

        t0 = time.perf_counter()
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            str(self.model_dir),
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            num_workers=1,
        )
        self._load_s = round(time.perf_counter() - t0, 4)

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SR,
        *,
        language: str | None = None,
    ) -> ASRResult:
        self.load()
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if int(sample_rate) != TARGET_SR:
            arr = resample_audio(arr, int(sample_rate), TARGET_SR)
        duration = duration_s(arr, TARGET_SR)
        lang = language or self.language or None
        t0 = time.perf_counter()
        segments_iter, info = self._model.transcribe(
            arr,
            language=lang,
            task="transcribe",
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            word_timestamps=False,
            temperature=0.0,
        )
        segments = list(segments_iter)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        texts: list[str] = []
        out_segments: list[ASRSegment] = []
        logprobs: list[float] = []
        no_speech: list[float] = []
        for seg in segments:
            text = str(seg.text).strip()
            if text:
                texts.append(text)
            logprobs.append(float(seg.avg_logprob))
            no_speech.append(float(seg.no_speech_prob))
            out_segments.append(
                ASRSegment(
                    text=text,
                    start_s=round(float(seg.start), 3),
                    end_s=round(float(seg.end), 3),
                    confidence=round(math.exp(min(0.0, float(seg.avg_logprob))), 4),
                )
            )
        confidence = (
            round(sum(seg.confidence or 0.0 for seg in out_segments) / len(out_segments), 4)
            if out_segments
            else None
        )
        return ASRResult(
            text=" ".join(" ".join(texts).split()),
            engine=self.name,
            language=str(getattr(info, "language", lang) or lang or "auto"),
            latency_ms=round(latency_ms, 3),
            audio_duration_s=round(duration, 3),
            segments=out_segments,
            confidence=confidence,
            meta={
                "requested_language": lang,
                "detected_language": getattr(info, "language", None),
                "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
                "avg_logprob_mean": round(sum(logprobs) / len(logprobs), 4) if logprobs else None,
                "max_no_speech_prob": round(max(no_speech), 4) if no_speech else None,
                "device": self.device,
                "compute_type": self.compute_type,
                "beam_size": self.beam_size,
                "segments": len(out_segments),
            },
        )

    def info(self) -> dict[str, Any]:
        try:
            import ctranslate2
            import faster_whisper

            versions = {
                "faster_whisper": faster_whisper.__version__,
                "ctranslate2": ctranslate2.__version__,
            }
        except ImportError:  # pragma: no cover - optional metadata
            versions = {}
        return {
            "engine": self.name,
            "model_dir": str(self.model_dir),
            "model_size_mb": _dir_size_mb(self.model_dir),
            "format": "CTranslate2",
            "device": self.device,
            "compute_type": self.compute_type,
            "cpu_threads": self.cpu_threads,
            "beam_size": self.beam_size,
            "default_language": self.language,
            "load_s": self._load_s,
            "license": self.license,
            **versions,
        }


class ShobdoV3MobileEngine(FasterWhisperEngine):
    name = "shobdo_v3_mobile"
    license = "Apache-2.0 (Shobdo-ASR-v3-Mobile weights); base openai/whisper-small MIT"
    default_model_dir = Path("/mnt/supervision-ai/models/asr/shobdo_v3_mobile/ct2-int8")

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("language", "bn")
        super().__init__(**kwargs)

    def info(self) -> dict[str, Any]:
        info = super().info()
        info.update(
            {
                "model": "muhib-karim/shobdo-v3-asr-mobile (ct2-int8)",
                "architecture": "Whisper-small (244M) full fine-tune, Bangla/Banglish",
                "parameters": "244M",
            }
        )
        return info


class WhisperSmallEngine(FasterWhisperEngine):
    name = "whisper_small"
    license = "MIT (openai/whisper-small)"
    default_model_dir = Path("/mnt/supervision-ai/models/asr/whisper_small")

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("language", None)
        super().__init__(**kwargs)

    def info(self) -> dict[str, Any]:
        info = super().info()
        info.update(
            {
                "model": "Systran/faster-whisper-small (openai/whisper-small)",
                "architecture": "Whisper-small multilingual (244M)",
                "parameters": "244M",
            }
        )
        return info
