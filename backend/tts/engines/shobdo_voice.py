"""Shobdo Voice v2 Pro ONNX INT8 TTS engine (CPU, Apache-2.0).

Upstream: https://github.com/muhib-karim/shobdo (pinned commit db650b3f), model
``web/models/shobdo-voice-v2-pro-int8.onnx`` (9.5 MB, 24 kHz, 4 speakers). It is a
Bangla-native source-filter neural TTS with Bangla and English G2P, designed for
offline/Banglish use. The upstream Python package is loaded from a pinned snapshot under
``/mnt/supervision-ai/models/tts/shobdo/upstream`` (not vendored into this repo).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import audio_stats, finalize_audio
from ..types import TTSResult

DEFAULT_UPSTREAM_DIR = Path("/mnt/supervision-ai/models/tts/shobdo/upstream")
MODEL_RELATIVE = Path("web/models/shobdo-voice-v2-pro-int8.onnx")
PINNED_COMMIT = "db650b3f92f6af3b5e00f08e4392f2c08493b72f"


class ShobdoVoiceEngine:
    name = "shobdo_voice"
    license = "Apache-2.0 (muhib-karim/shobdo repo and Shobdo Voice v2 Pro weights)"

    def __init__(
        self,
        *,
        upstream_dir: str | Path = DEFAULT_UPSTREAM_DIR,
        threads: int = 4,
        default_voice: str = "bd_female",
        language: str = "bn",
    ) -> None:
        self.upstream_dir = Path(upstream_dir)
        self.threads = max(1, int(threads))
        self._default_voice = default_voice
        self.language = language
        self._engine: Any = None
        self._voices: list[str] = []
        self._sample_rate = 24000
        self._load_s: float | None = None

    @property
    def model_path(self) -> Path:
        return self.upstream_dir / MODEL_RELATIVE

    def load(self) -> None:
        if self._engine is not None:
            return
        model_path = self.model_path
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Shobdo Voice model not found: {model_path}. Clone muhib-karim/shobdo "
                f"at {PINNED_COMMIT} with shobdo/ and shobdo_voice/ under "
                f"{self.upstream_dir} and place the v2-pro model in web/models/."
            )
        t0 = time.perf_counter()
        if str(self.upstream_dir) not in sys.path:
            sys.path.insert(0, str(self.upstream_dir))
        from shobdo import VoiceONNX  # type: ignore[import-not-found]

        self._engine = VoiceONNX(model_path, threads=self.threads)
        self._voices = list(self._engine.meta.get("voices", []))
        self._sample_rate = int(self._engine.meta.get("sample_rate", 24000))
        if self._default_voice not in self._voices and self._voices:
            self._default_voice = self._voices[0]
        self._load_s = round(time.perf_counter() - t0, 4)

    def default_voice(self) -> str:
        self.load()
        return self._default_voice

    def voices(self) -> list[str]:
        self.load()
        return list(self._voices)

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> TTSResult:
        self.load()
        clean = " ".join(str(text or "").split())
        if not clean:
            raise ValueError("TTS text is empty")
        if not 0.5 <= float(speed) <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        voice_id = voice or self._default_voice
        if voice_id not in self._voices:
            raise ValueError(f"Unknown Shobdo Voice voice: {voice_id!r}; expected {self._voices}")
        t0 = time.perf_counter()
        try:
            clip, sample_rate = self._engine.speak(clean, voice=voice_id, speed=float(speed))
        except Exception as exc:
            raise ValueError(f"Shobdo Voice could not synthesize text: {exc}") from exc
        audio = finalize_audio(np.asarray(clip, dtype=np.float32))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TTSResult(
            text=clean,
            engine=self.name,
            voice=voice_id,
            language=language or self.language,
            sample_rate=int(sample_rate),
            audio=audio,
            latency_ms=round(latency_ms, 3),
            meta={
                "speed": float(speed),
                "native_sample_rate": self._sample_rate,
                "device": "cpu",
                "pin_commit": PINNED_COMMIT,
                "sample_rate_reported": int(sample_rate),
            },
        )

    def _meta_without_loading(self) -> dict[str, Any]:
        """Read the JSON sidecar directly so ``info()`` stays lightweight."""
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.is_file():
            return {}
        try:
            import json

            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def info(self) -> dict[str, Any]:
        meta = (
            self._engine.meta
            if self._engine is not None
            else self._meta_without_loading()
        )
        sample_rate = int(meta.get("sample_rate", self._sample_rate) or self._sample_rate)
        voices = list(self._voices or meta.get("voices", []))
        default_voice = self._default_voice
        if voices and default_voice not in voices:
            default_voice = voices[0]
        size_mb = (
            round(self.model_path.stat().st_size / (1024 * 1024), 1)
            if self.model_path.is_file()
            else 0.0
        )
        return {
            "engine": self.name,
            "model": "muhib-karim/shobdo Voice v2 Pro INT8 (4.5M-param source-filter family)",
            "model_dir": str(self.model_path.parent),
            "model_file_mb": size_mb,
            "format": "ONNX INT8 (shobdo upstream snapshot)",
            "native_sample_rate": sample_rate,
            "voices": voices,
            "default_voice": default_voice,
            "locales": ["bn-IN", "bn-BD", "en-US"],
            "device": "cpu",
            "num_threads": self.threads,
            "pin_commit": PINNED_COMMIT,
            "load_s": self._load_s,
            "license": self.license,
        }


def audio_stats_for_clip(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    return audio_stats(audio, sample_rate)
