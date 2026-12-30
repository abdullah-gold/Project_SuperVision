"""Meta MMS-TTS VITS engines via Transformers (CPU baseline; CC-BY-NC-4.0 weights).

Registered variants:

  * ``mms_tts_bn`` — ``facebook/mms-tts-ben`` (16 kHz, Bengali script)
  * ``mms_tts_eng`` — ``facebook/mms-tts-eng`` (16 kHz, Latin script)

These single-language models only accept text in their training script; unsupported
script input raises ``TTSInputError`` (for example, pure English text on the Bengali
model). The weights are CC-BY-NC-4.0 (non-commercial); keep that in mind before any
commercial deployment. Inference is stochastic; a fixed torch seed is applied per call
for reproducible evaluation.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..audio import finalize_audio
from ..types import TTSResult


class TTSInputError(ValueError):
    """The engine cannot pronounce the supplied text/script (not a crash)."""


class MMSTTSEngine:
    license = "CC-BY-NC-4.0 (facebook/mms-tts weights); Transformers Apache-2.0"

    def __init__(
        self,
        *,
        name: str = "mms_tts_bn",
        model_dir: str | Path = "/mnt/supervision-ai/models/tts/mms_tts_ben",
        language: str = "bn",
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.name = name
        self.model_dir = Path(model_dir)
        self.language = language
        self.device = device
        self.seed = int(seed)
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._sample_rate = 16000
        self._load_s: float | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not (self.model_dir / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"MMS-TTS model files missing in {self.model_dir}. Download "
                "facebook/mms-tts-ben or facebook/mms-tts-eng (model.safetensors + tokenizer)."
            )
        t0 = time.perf_counter()
        import torch
        from transformers import AutoTokenizer, VitsModel

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self._model = VitsModel.from_pretrained(str(self.model_dir))
        self._model.eval()
        if self.device == "cuda" and torch.cuda.is_available():
            self._model.to("cuda")
        else:
            self.device = "cpu"
        self._sample_rate = int(self._model.config.sampling_rate)
        self._load_s = round(time.perf_counter() - t0, 4)

    def default_voice(self) -> str:
        return "default"

    def voices(self) -> list[str]:
        return ["default"]

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> TTSResult:
        del voice, speed  # single-speaker models; speed is controlled via model config
        self.load()
        clean = " ".join(str(text or "").split())
        if not clean:
            raise ValueError("TTS text is empty")
        torch = self._torch
        t0 = time.perf_counter()
        try:
            inputs = self._tokenizer(clean, return_tensors="pt")
            if "input_ids" in inputs and int(inputs["input_ids"].shape[-1]) == 0:
                raise ValueError("empty tokenization")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            torch.manual_seed(self.seed)
            with torch.inference_mode():
                waveform = self._model(**inputs).waveform
            audio = waveform[0].detach().cpu().to(torch.float32).numpy()
        except Exception as exc:
            raise TTSInputError(
                f"{self.name} cannot synthesize this text/script ({type(exc).__name__})"
            ) from exc
        audio = finalize_audio(audio)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TTSResult(
            text=clean,
            engine=self.name,
            voice="default",
            language=language or self.language,
            sample_rate=self._sample_rate,
            audio=audio,
            latency_ms=round(latency_ms, 3),
            meta={
                "device": self.device,
                "seed": self.seed,
                "speed_control": "fixed model speaking_rate",
                "samples": len(audio),
            },
        )

    def info(self) -> dict[str, Any]:
        dir_size = (
            round(
                sum(f.stat().st_size for f in self.model_dir.rglob("*") if f.is_file())
                / (1024 * 1024),
                1,
            )
            if self.model_dir.is_dir()
            else 0.0
        )
        return {
            "engine": self.name,
            "model": f"facebook/mms-tts-{'ben' if self.language == 'bn' else 'eng'}",
            "model_dir": str(self.model_dir),
            "model_size_mb": dir_size,
            "architecture": "VITS (Transformers, stochastic duration predictor)",
            "format": "PyTorch safetensors",
            "native_sample_rate": self._sample_rate,
            "device": self.device,
            "seed": self.seed,
            "load_s": self._load_s,
            "license": self.license,
        }
