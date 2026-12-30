"""Streaming and interruptible TTS synthesis.

The phone plays audio chunk-by-chunk. To support barge-in, ``TTSService.stream`` splits
the input into sentence/clause chunks and checks an ``InterruptToken`` before and after
each engine call. ``InterruptibleStream.cancel()`` can be called from any thread (for
example, when voice-activity detection detects the user speaking); once cancelled, no
further audio chunk is yielded and any in-flight chunk is discarded.

A single neural network call cannot be preempted mid-call; barge-in latency is therefore
bounded by the duration of one chunk synthesis. Callers can lower ``max_chunk_chars`` to
shrink that bound at the cost of slightly more engine calls.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from .text import normalize_tts_text, split_text_for_tts
from .types import StreamStats, TTSChunk, TTSResult


class InterruptToken:
    """Thread-safe cancellation flag for a streaming synthesis session."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class InterruptibleStream:
    """Iterator over ``TTSChunk`` that stops when cancelled.

    Iterate the object directly (``for chunk in stream``) or use ``next(stream)``.
    ``stats`` is filled while consuming and after the iterator finishes/cancels.
    """

    def __init__(
        self,
        service: TTSService,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        token: InterruptToken | None = None,
    ) -> None:
        self._service = service
        self._text = text
        self._voice = voice
        self._language = language
        self._speed = speed
        self._token = token or InterruptToken()
        self._start = time.perf_counter()
        self._closed = False
        self._cancel_requested_at: float | None = None
        self.stats = StreamStats()

    @property
    def token(self) -> InterruptToken:
        return self._token

    def cancel(self) -> None:
        """Request barge-in. Safe to call from another thread; idempotent."""
        if not self._token.is_cancelled():
            self._cancel_requested_at = time.perf_counter()
            self._token.cancel()

    def __iter__(self) -> Iterator[TTSChunk]:
        if self._closed:
            return
        self._closed = True
        try:
            chunks = split_text_for_tts(self._text, max_chars=self._service.max_chunk_chars)
            for index, chunk_text in enumerate(chunks):
                if self._token.is_cancelled():
                    self.stats.cancelled = True
                    break
                t0 = time.perf_counter()
                result = self._service.engine.synthesize(
                    chunk_text,
                    voice=self._voice,
                    language=self._language or self._service.default_language,
                    speed=self._speed,
                )
                synthesis_ms = (time.perf_counter() - t0) * 1000.0
                if self._token.is_cancelled():
                    # Barge-in arrived while this chunk was being synthesized: drop it.
                    self.stats.cancelled = True
                    self.stats.discarded_after_cancel += 1
                    break
                elapsed_ms = (time.perf_counter() - self._start) * 1000.0
                if self.stats.first_chunk_ms is None:
                    self.stats.first_chunk_ms = round(elapsed_ms, 3)
                self.stats.chunks += 1
                self.stats.audio_duration_s = round(
                    self.stats.audio_duration_s + result.audio_duration_s, 4
                )
                yield TTSChunk(
                    index=index,
                    text=chunk_text,
                    audio=result.audio,
                    sample_rate=result.sample_rate,
                    engine=result.engine,
                    voice=result.voice,
                    language=result.language,
                    synthesis_ms=synthesis_ms,
                    elapsed_ms=elapsed_ms,
                )
        finally:
            self.stats.total_ms = round((time.perf_counter() - self._start) * 1000.0, 3)
            if self._cancel_requested_at is not None:
                self.stats.cancel_latency_ms = round(
                    (time.perf_counter() - self._cancel_requested_at) * 1000.0, 3
                )


class TTSService:
    """High-level TTS facade around one loaded engine."""

    def __init__(self, engine: Any, *, max_chunk_chars: int = 180, default_language: str = "bn"):
        if max_chunk_chars < 8:
            raise ValueError("max_chunk_chars must be >= 8")
        self.engine = engine
        self.max_chunk_chars = int(max_chunk_chars)
        self.default_language = default_language

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> TTSResult:
        """Synthesize the full text in one engine call (use ``stream`` for long text)."""
        clean = normalize_tts_text(text)
        if not clean:
            raise ValueError("TTS text is empty")
        return self.engine.synthesize(
            clean,
            voice=voice,
            language=language or self.default_language,
            speed=speed,
        )

    def stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
        token: InterruptToken | None = None,
    ) -> InterruptibleStream:
        """Return a lazy interruptible iterator of sentence/clause audio chunks."""
        return InterruptibleStream(
            self,
            text,
            voice=voice,
            language=language,
            speed=speed,
            token=token,
        )

    def synthesize_chunks(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> list[TTSChunk]:
        """Convenience: collect all chunks from a non-cancelled stream."""
        return list(self.stream(text, voice=voice, language=language, speed=speed))


def concatenate_chunks(chunks: list[TTSChunk]) -> tuple[np.ndarray, int]:
    """Join chunks assumed to share one sample rate (returns audio and sample rate)."""
    if not chunks:
        return np.zeros((0,), dtype=np.float32), 0
    sample_rate = chunks[0].sample_rate
    if any(c.sample_rate != sample_rate for c in chunks):
        raise ValueError("Cannot concatenate chunks with different sample rates")
    audio = np.concatenate([np.asarray(c.audio, dtype=np.float32) for c in chunks])
    return audio.astype(np.float32, copy=False), sample_rate
