"""Shared fakes and harness for Phase 9 API integration tests (offline, no real models)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.asr.types import ASRResult
from backend.brain import Brain, BrainConfig
from backend.core.config import Settings
from backend.main import create_app
from backend.ocr.types import OCRResult
from backend.services.monitor import Monitor
from backend.services.queue import JobQueue
from backend.services.registry import ServiceRegistry
from backend.tts.types import TTSResult
from backend.visual_memory import VisualMemoryService

TOKEN = "integration-secret-token-value"
TERMINAL = {"succeeded", "failed", "cancelled"}


class FakeEmbedder:
    """Deterministic 5-dim colour embedder (matches the Phase 7/8 test helper)."""

    COLOR_INDEX: ClassVar[dict[str, int]] = {"red": 0, "green": 1, "blue": 2, "yellow": 3}

    def embed_image(self, image: Image.Image) -> np.ndarray:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
        vector = np.zeros(5, dtype=np.float32)
        vector[int(np.argmax(arr))] = 1.0
        return vector

    def embed_text(self, text: str) -> np.ndarray:
        lowered = str(text).lower()
        vector = np.zeros(5, dtype=np.float32)
        for word, index in self.COLOR_INDEX.items():
            if word in lowered:
                vector[index] = 1.0
                break
        else:
            vector[4] = 1.0
        return vector

    def info(self) -> dict[str, Any]:
        return {"engine": "fake", "model": "fake-clip", "embedding_dim": 5}


class FakeBrain:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.text = "fake reply"
        self.error: Exception | None = None
        self.delay_s = 0.0
        self.block_gate: threading.Event | None = None
        self.entered = threading.Event()
        self.closed = False

    def handle(
        self,
        text: str,
        *,
        session_id: str = "default",
        visual_context: Any = None,
        now: Any = None,
        debug: bool = False,
    ) -> Any:
        if self.block_gate is not None:
            self.entered.set()
            self.block_gate.wait(timeout=5.0)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        items = list(visual_context or [])
        self.calls.append(
            {
                "text": text,
                "session_id": session_id,
                "visual_context": items if visual_context is not None else None,
                "debug": debug,
                "now": now,
            }
        )

        def to_dict() -> dict[str, Any]:
            return {
                "text": f"{self.text}:{text}",
                "session_id": session_id,
                "intent": "general_chat",
                "route": "llm_chat",
                "language": "en",
                "llm_used": False,
                "tools_used": [],
                "tool_results": [],
                "sources": [],
                "uncertainty": None,
                "query_original": None,
                "query_used": None,
                "translated": False,
                "translation_source": None,
                "routing_source": None,
                "llm_calls": [],
                "latency_ms": 1.25,
                "decision": {},
                "context": {"visual_items": len(items)},
                "error": None,
            }

        return SimpleNamespace(to_dict=to_dict)

    def info(self) -> dict[str, Any]:
        return {
            "config": {"model": "fake-model", "base_url": "http://127.0.0.1:11434"},
            "llm": {"local_only": True, "available": False},
            "tools": [{"name": "memory_search"}, {"name": "memory_recent"}],
            "allowed_permissions": ["read"],
            "context": {"sessions": len(self.calls)},
            "memory_configured": True,
        }

    def close(self) -> None:
        self.closed = True


class NoLLM:
    """LLM stub that fails the test if a deterministic route calls it."""

    def info(self) -> dict[str, Any]:
        return {"backend": "fake", "local_only": True, "available": False}

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM must not be called for deterministic replies")

    def close(self) -> None:
        pass


class FakeOCR:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.text = "hello ocr"
        self.error: Exception | None = None

    def recognize(self, image: Image.Image, *, language: str | None = None) -> OCRResult:
        if self.error is not None:
            raise self.error
        self.calls.append({"size": image.size, "mode": image.mode, "language": language})
        return OCRResult(
            text=self.text,
            engine="fake_ocr",
            language=language or "bn+en",
            latency_ms=2.5,
            lines=[],
            confidence=0.9,
            meta={},
        )

    def info(self) -> dict[str, Any]:
        return {"engine": "fake_ocr"}


class FakeASR:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.text = "হ্যালো"
        self.error: Exception | None = None

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
    ) -> ASRResult:
        if self.error is not None:
            raise self.error
        self.calls.append(
            {
                "samples": len(audio),
                "sample_rate": int(sample_rate),
                "language": language,
                "peak": float(np.max(np.abs(audio))) if len(audio) else 0.0,
            }
        )
        return ASRResult(
            text=self.text,
            engine="fake_asr",
            language=language or "bn",
            latency_ms=3.0,
            audio_duration_s=len(audio) / float(sample_rate),
            meta={},
        )

    def info(self) -> dict[str, Any]:
        return {"engine": "fake_asr"}


class FakeTTS:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.block_gate: threading.Event | None = None
        self.entered = threading.Event()

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> TTSResult:
        if self.block_gate is not None:
            self.entered.set()
            self.block_gate.wait(timeout=5.0)
        if self.error is not None:
            raise self.error
        self.calls.append(
            {"text": text, "voice": voice, "language": language, "speed": float(speed)}
        )
        audio = np.full(int(16000 * 0.1), 0.1, dtype=np.float32)
        return TTSResult(
            text=text,
            engine="fake_tts",
            voice=voice or "fake-voice",
            language=language or "bn",
            sample_rate=16000,
            audio=audio,
            latency_ms=4.0,
            meta={"speed": float(speed)},
        )

    def info(self) -> dict[str, Any]:
        return {"engine": "fake_tts"}


class Harness:
    def __init__(
        self,
        *,
        app: Any,
        client: TestClient,
        settings: Settings,
        fakes: dict[str, Any],
        memory_holder: dict[str, Any],
        gpu_calls: list[int],
    ) -> None:
        self.app = app
        self.client = client
        self.settings = settings
        self.fakes = fakes
        self.memory_holder = memory_holder
        self.gpu_calls = gpu_calls

    @property
    def token(self) -> str:
        return self.settings.api_token

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.settings.api_token}"} if self.settings.api_token else {}

    def poll_job(self, job_id: str, *, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/v1/jobs/{job_id}", headers=self.headers)
            assert response.status_code == 200, response.text
            last = response.json()
            if last.get("status") in TERMINAL:
                return last
            time.sleep(0.01)
        raise AssertionError(f"job did not finish in {timeout}s: {last}")

    def close(self) -> None:
        self.client.__exit__(None, None, None)


def build_harness(
    base_dir: Path,
    *,
    api_token: str = TOKEN,
    client_addr: tuple[str, int] = ("127.0.0.1", 50000),
    real_brain: bool = False,
    **overrides: Any,
) -> Harness:
    base_dir.mkdir(parents=True, exist_ok=True)
    settings_kwargs: dict[str, Any] = {
        "data_dir": base_dir / "data",
        "api_token": api_token,
        "ssl_certfile": "",
        "ssl_keyfile": "",
        "monitor_gpu_enabled": True,
        "gpu_monitor_cache_s": 60.0,
        "queue_workers": 1,
        "queue_max_pending": 8,
        "request_timeout_s": 5.0,
        "job_retention_s": 3600.0,
        "ws_heartbeat_s": 1.0,
        "ws_max_message_bytes": 4096,
        "rate_limit_per_minute": 1000,
        "llm_base_url": "http://127.0.0.1:11434",
    }
    settings_kwargs.update(overrides)
    settings = Settings(**settings_kwargs)
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    embedder = FakeEmbedder()
    fakes: dict[str, Any] = {
        "brain": FakeBrain(),
        "ocr": FakeOCR(),
        "asr": FakeASR(),
        "tts": FakeTTS(),
        "embedder": embedder,
    }
    memory_holder: dict[str, Any] = {}

    def memory_factory() -> VisualMemoryService:
        service = VisualMemoryService(
            base_dir=settings.visual_memory_dir,
            embedder=embedder,
            settings=settings,
            match_threshold=0.2,
        )
        memory_holder["service"] = service
        return service

    if real_brain:

        def brain_factory(memory: Any) -> Any:
            return Brain(
                llm=NoLLM(),
                memory=memory,
                config=BrainConfig(
                    model="fake-model",
                    base_url="http://127.0.0.1:11434",
                    timeout_s=1.0,
                ),
            )
    else:

        def brain_factory(_memory: Any) -> Any:
            return fakes["brain"]

    registry = ServiceRegistry(
        settings,
        memory_factory=memory_factory,
        brain_factory=brain_factory,
        ocr_factory=lambda: fakes["ocr"],
        asr_factory=lambda: fakes["asr"],
        tts_factory=lambda: fakes["tts"],
    )
    queue = JobQueue(
        max_workers=int(settings.queue_workers),
        max_pending=int(settings.queue_max_pending),
        retention_s=float(settings.job_retention_s),
    )
    gpu_calls: list[int] = []

    def gpu_runner() -> dict[str, Any]:
        gpu_calls.append(1)
        return {
            "available": True,
            "name": "Fake GPU",
            "memory_used_mb": 123.0,
            "memory_total_mb": 4096.0,
            "utilization_percent": 7.5,
        }

    monitor = Monitor(settings, gpu_runner=gpu_runner)
    app = create_app(settings, services=registry, queue=queue, monitor=monitor)
    client = TestClient(app, client=client_addr)
    client.__enter__()
    return Harness(
        app=app,
        client=client,
        settings=settings,
        fakes=fakes,
        memory_holder=memory_holder,
        gpu_calls=gpu_calls,
    )


def solid_image(color: tuple[int, int, int], size: tuple[int, int] = (8, 8), fmt: str = "PNG") -> bytes:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def wav_bytes(duration_s: float = 0.2, sample_rate: int = 16000, frequency: float = 440.0) -> bytes:
    import io

    import soundfile as sf

    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / float(sample_rate)
    audio = 0.2 * np.sin(2.0 * np.pi * frequency * t)
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


__all__ = [
    "TOKEN",
    "FakeASR",
    "FakeBrain",
    "FakeEmbedder",
    "FakeOCR",
    "FakeTTS",
    "Harness",
    "NoLLM",
    "build_harness",
    "solid_image",
    "wav_bytes",
]
