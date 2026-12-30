"""Bangla Zipformer ONNX INT8 ASR engine (CPU, CC-BY-SA-4.0 model weights).

Model: SayedShaun/bangla-zipformer-onnx — non-streaming Zipformer2 transducer
(65.5M parameters, int8 ~71 MB), decoded with ``sherpa-onnx`` (Apache-2.0).
Not a streaming model and trained on utterances up to ~20 s; longer audio is split at
low-energy points before decoding (see ``backend.asr.audio.split_long_audio``).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import TARGET_SR, duration_s, resample_audio, split_long_audio
from ..types import ASRResult

DEFAULT_MODEL_DIR = Path("/mnt/supervision-ai/models/asr/bangla_zipformer")


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 1)


class BanglaZipformerEngine:
    name = "bangla_zipformer"
    license = "CC-BY-SA-4.0 (model weights); sherpa-onnx Apache-2.0"

    def __init__(
        self,
        *,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        num_threads: int = 4,
        decoding_method: str = "modified_beam_search",
        max_active_paths: int = 4,
        max_audio_s: float = 18.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.num_threads = max(1, int(num_threads))
        self.decoding_method = decoding_method
        self.max_active_paths = int(max_active_paths)
        self.max_audio_s = float(max_audio_s)
        self._recognizer: Any = None
        self._load_s: float | None = None

    def _files(self) -> dict[str, Path]:
        return {
            "encoder": self.model_dir / "int8" / "encoder.onnx",
            "decoder": self.model_dir / "int8" / "decoder.onnx",
            "joiner": self.model_dir / "int8" / "joiner.onnx",
            "tokens": self.model_dir / "tokens.txt",
        }

    def load(self) -> None:
        if self._recognizer is not None:
            return
        files = self._files()
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Bangla Zipformer model files missing: "
                + ", ".join(missing)
                + ". Download SayedShaun/bangla-zipformer-onnx int8/* + tokens.txt."
            )
        t0 = time.perf_counter()
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            tokens=str(files["tokens"]),
            num_threads=self.num_threads,
            sample_rate=TARGET_SR,
            feature_dim=80,
            decoding_method=self.decoding_method,
            max_active_paths=self.max_active_paths,
            provider="cpu",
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
        t0 = time.perf_counter()
        chunks = split_long_audio(arr, sample_rate=TARGET_SR, max_s=self.max_audio_s)
        texts: list[str] = []
        for chunk in chunks:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(TARGET_SR, chunk)
            self._recognizer.decode_stream(stream)
            text = str(stream.result.text).strip()
            if text:
                texts.append(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ASRResult(
            text=" ".join(" ".join(texts).split()),
            engine=self.name,
            language=language or "bn",
            latency_ms=round(latency_ms, 3),
            audio_duration_s=round(duration, 3),
            confidence=None,
            meta={
                "decoding_method": self.decoding_method,
                "max_active_paths": self.max_active_paths,
                "num_threads": self.num_threads,
                "chunks": len(chunks),
                "max_audio_s": self.max_audio_s,
                "bengali_only_model": True,
            },
        )

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "model": "SayedShaun/bangla-zipformer-onnx (int8)",
            "model_dir": str(self.model_dir),
            "model_size_mb": _dir_size_mb(self.model_dir),
            "parameters": "65.5M",
            "architecture": "Zipformer2 transducer (non-streaming, icefall/sherpa-onnx)",
            "device": "cpu",
            "num_threads": self.num_threads,
            "decoding_method": self.decoding_method,
            "max_active_paths": self.max_active_paths,
            "max_audio_s": self.max_audio_s,
            "load_s": self._load_s,
            "license": self.license,
        }
