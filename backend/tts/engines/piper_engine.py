"""Piper ONNX TTS engine (CPU, MIT code; voice model cards on rhasspy/piper-voices).

Two registered variants use the same class with different voices:

  * ``piper_bn`` — ``bn_BD-google-medium`` (16 speakers, 22.05 kHz, 74 MB ONNX)
  * ``piper_en`` — ``en_US-lessac-medium`` (1 speaker, 22.05 kHz, 60 MB ONNX)

Piper uses espeak-ng phonemisation; the Bengali voice can also phonemise Latin-script
text, so it is evaluated on Bengali and Bengali-English mixed prompts.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import TARGET_SR, audio_stats, finalize_audio, resample_audio
from ..types import TTSResult

DEFAULT_PIPER_DIR = Path("/mnt/supervision-ai/models/tts/piper")


class PiperTTSEngine:
    license = "MIT (piper-tts) / voice model card on rhasspy/piper-voices"

    def __init__(
        self,
        *,
        name: str = "piper_bn",
        voice_model: str = "bn_BD-google-medium",
        model_dir: str | Path = DEFAULT_PIPER_DIR,
        speaker_id: int = 0,
        language: str = "bn",
        sample_rate_out: int | None = None,
    ) -> None:
        self.name = name
        self.voice_model = voice_model
        self.model_dir = Path(model_dir)
        self.speaker_id = int(speaker_id)
        self.language = language
        self.sample_rate_out = sample_rate_out
        self._voice: Any = None
        self._load_s: float | None = None
        self._native_sr: int | None = None
        self._num_speakers: int | None = None

    def _paths(self) -> tuple[Path, Path]:
        """Resolve both flat (``piper/<voice>.onnx``) and subdirectory layouts."""
        flat = self.model_dir / f"{self.voice_model}.onnx"
        nested = self.model_dir / self.voice_model / f"{self.voice_model}.onnx"
        onnx_path = nested if nested.is_file() or not flat.is_file() else flat
        return onnx_path, Path(str(onnx_path) + ".json")

    def load(self) -> None:
        if self._voice is not None:
            return
        onnx_path, config_path = self._paths()
        if not onnx_path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                f"Piper voice files missing for {self.voice_model!r}: {onnx_path}. "
                "Download the voice from rhasspy/piper-voices."
            )
        t0 = time.perf_counter()
        try:
            from piper_tts import PiperVoice
        except ImportError:  # pragma: no cover - older piper-tts package name
            from piper import PiperVoice  # type: ignore[no-redef]
        self._voice = PiperVoice.load(str(onnx_path), config_path=str(config_path))
        self._native_sr = int(self._voice.config.sample_rate)
        self._num_speakers = int(getattr(self._voice.config, "num_speakers", 1) or 1)
        self._load_s = round(time.perf_counter() - t0, 4)

    def default_voice(self) -> str:
        if self._num_speakers and self._num_speakers > 1:
            return f"{self.voice_model}:speaker{self.speaker_id}"
        return self.voice_model

    def voices(self) -> list[str]:
        self.load()
        if self._num_speakers and self._num_speakers > 1:
            return [f"{self.voice_model}:speaker{i}" for i in range(self._num_speakers)]
        return [self.voice_model]

    def _parse_voice(self, voice: str | None) -> tuple[str, int]:
        self.load()
        if not voice:
            return self.default_voice(), self.speaker_id
        if voice in (self.voice_model, self.default_voice()):
            return voice, self.speaker_id
        prefix = f"{self.voice_model}:speaker"
        if voice.startswith(prefix):
            try:
                index = int(voice[len(prefix) :])
            except ValueError as exc:
                raise ValueError(f"Invalid Piper voice id: {voice!r}") from exc
            if 0 <= index < int(self._num_speakers or 1):
                return voice, index
        raise ValueError(
            f"Unknown voice {voice!r} for {self.name}; expected one of {self.voices()}"
        )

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
        voice_label, speaker_id = self._parse_voice(voice)
        try:
            from piper_tts import SynthesisConfig
        except ImportError:  # pragma: no cover
            from piper import SynthesisConfig  # type: ignore[no-redef]
        config = SynthesisConfig(
            speaker_id=speaker_id if (self._num_speakers or 1) > 1 else None,
            length_scale=1.0 / float(speed),
            normalize_audio=True,
            volume=1.0,
        )
        t0 = time.perf_counter()
        parts = list(self._voice.synthesize(clean, syn_config=config))
        if not parts:
            raise RuntimeError(f"Piper voice {self.voice_model!r} returned no audio")
        sample_rate = int(parts[0].sample_rate)
        audio = np.concatenate(
            [np.asarray(part.audio_float_array, dtype=np.float32).reshape(-1) for part in parts]
        )
        audio = finalize_audio(audio)
        if self.sample_rate_out and self.sample_rate_out != sample_rate:
            audio = resample_audio(audio, sample_rate, self.sample_rate_out)
            sample_rate = int(self.sample_rate_out)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TTSResult(
            text=clean,
            engine=self.name,
            voice=voice_label,
            language=language or self.language,
            sample_rate=sample_rate,
            audio=audio,
            latency_ms=round(latency_ms, 3),
            meta={
                "voice_model": self.voice_model,
                "speaker_id": speaker_id,
                "speed": float(speed),
                "native_sample_rate": self._native_sr,
                "device": "cpu",
                "segments": len(parts),
            },
        )

    def info(self) -> dict[str, Any]:
        onnx_path, config_path = self._paths()
        size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 1) if onnx_path.is_file() else 0.0
        return {
            "engine": self.name,
            "model": f"rhasspy/piper-voices {self.voice_model}",
            "model_dir": str(onnx_path.parent),
            "model_file_mb": size_mb,
            "config_file": str(config_path),
            "format": "ONNX (piper-tts)",
            "native_sample_rate": self._native_sr,
            "num_speakers": self._num_speakers,
            "default_speaker_id": self.speaker_id,
            "device": "cpu",
            "load_s": self._load_s,
            "license": self.license,
        }


def audio_summary_for_result(result: TTSResult) -> dict[str, Any]:
    """Small helper used by tests/evaluation to keep stats consistent."""
    return audio_stats(resample_audio(result.audio, result.sample_rate, TARGET_SR), TARGET_SR)
