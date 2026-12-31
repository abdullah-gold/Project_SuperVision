"""Job callables executed inside queue worker threads (Phase 9).

Every function returned here is JSON-serializable in its result and converts expected
failures to safe ``TaskError`` codes/messages. Closures capture only request data and
the lazy ``ServiceRegistry``; no FastAPI request/response objects are touched in a
worker thread.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from backend.context_manager import VisualContextItem, ensure_utc
from backend.visual_memory.service import ObservationExistsError

from ..schemas.chat import ChatRequest
from ..schemas.media import TTSRequest
from .errors import TaskError
from .media import decode_audio_bytes, decode_image_bytes, encode_wav_base64
from .registry import ServiceRegistry


def public_observation(data: dict[str, Any]) -> dict[str, Any]:
    """Strip the server-local image path before returning observation metadata."""
    payload = dict(data)
    payload.pop("image_path", None)
    return payload


def public_search_result(data: dict[str, Any]) -> dict[str, Any]:
    payload = dict(data)
    matches = payload.get("matches")
    if isinstance(matches, list):
        payload["matches"] = [
            public_observation(match) if isinstance(match, dict) else match for match in matches
        ]
    return payload


def build_visual_context(items: list[Any], *, now: datetime | None = None) -> list[VisualContextItem]:
    """Convert validated API visual-context inputs into brain context items.

    A missing timestamp is treated as the current time (fresh observation supplied by the
    client); supplied timestamps are normalised to UTC and subject to the normal TTL.
    """
    reference = ensure_utc(now) if now is not None else datetime.now(UTC)
    result: list[VisualContextItem] = []
    for item in items:
        timestamp = ensure_utc(item.timestamp) if item.timestamp is not None else reference
        result.append(
            VisualContextItem(
                observation_id=item.observation_id,
                description=item.description,
                timestamp=timestamp,
                confidence=float(item.confidence),
                source=item.source,
                tags=tuple(item.tags),
                score=item.score,
            )
        )
    return result


# ------------------------------------------------------------------ chat
def chat_task(services: ServiceRegistry, request: ChatRequest) -> Callable[[], dict[str, Any]]:
    def task() -> dict[str, Any]:
        visual = build_visual_context(request.visual_context)
        brain = services.brain()
        reply = brain.handle(
            request.text,
            session_id=request.session_id,
            visual_context=visual or None,
            debug=bool(request.debug),
        )
        return reply.to_dict()

    return task


# ------------------------------------------------------------------ OCR
def ocr_task(
    services: ServiceRegistry,
    raw: bytes,
    *,
    language: str | None = None,
) -> Callable[[], dict[str, Any]]:
    # OCR engines downscale to settings.ocr_max_side anyway; decoding larger JPEG uploads
    # directly at that scale avoids a full 12 MP decode (Phase 13, opt-out via config).
    settings = getattr(services, "settings", None)
    draft_side: int | None = None
    if settings is not None and bool(getattr(settings, "ocr_jpeg_draft", True)):
        draft_side = int(getattr(settings, "ocr_max_side", 0) or 0) or None

    def task() -> dict[str, Any]:
        image = decode_image_bytes(raw, draft_side=draft_side)
        engine = services.ocr_engine()
        try:
            result = engine.recognize(image, language=language)
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            raise TaskError(
                "engine_unavailable",
                "OCR engine or model files are not available locally.",
                status_code=503,
            ) from exc
        except ValueError as exc:
            raise TaskError(
                "invalid_image", "Could not process the uploaded image.", status_code=400
            ) from exc
        return result.to_dict()

    return task


# ------------------------------------------------------------------ ASR
def asr_task(
    services: ServiceRegistry,
    raw: bytes,
    *,
    language: str | None = None,
    max_audio_s: float = 60.0,
) -> Callable[[], dict[str, Any]]:
    def task() -> dict[str, Any]:
        audio, duration = decode_audio_bytes(raw, max_audio_s=max_audio_s)
        engine = services.asr_engine()
        try:
            result = engine.transcribe(audio, 16000, language=language)
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            raise TaskError(
                "engine_unavailable",
                "ASR engine or model files are not available locally.",
                status_code=503,
            ) from exc
        except ValueError as exc:
            raise TaskError(
                "invalid_audio", "Could not transcribe the uploaded audio.", status_code=400
            ) from exc
        payload = result.to_dict()
        payload["decoded_duration_s"] = round(float(duration), 3)
        return payload

    return task


# ------------------------------------------------------------------ TTS
def tts_task(services: ServiceRegistry, request: TTSRequest) -> Callable[[], dict[str, Any]]:
    def task() -> dict[str, Any]:
        service = services.tts_service()
        try:
            result = service.synthesize(
                request.text,
                voice=request.voice,
                language=request.language,
                speed=request.speed,
            )
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            raise TaskError(
                "engine_unavailable",
                "TTS engine or model files are not available locally.",
                status_code=503,
            ) from exc
        except ValueError as exc:
            raise TaskError(
                "invalid_tts_input",
                "TTS input is invalid or could not be synthesized.",
                status_code=400,
            ) from exc
        payload = result.to_dict()
        encoded = encode_wav_base64(result.audio, result.sample_rate)
        payload["audio_wav_base64"] = encoded
        # Exact decoded WAV byte length (base64 padding is excluded before * 3 // 4).
        payload["audio_wav_bytes"] = int(len(encoded.rstrip("=")) * 3 // 4)
        return payload

    return task


# ------------------------------------------------------------------ visual memory
def memory_save_task(
    services: ServiceRegistry,
    raw: bytes,
    *,
    confidence: float,
    timestamp: datetime | None = None,
    description: str | None = None,
    source: str | None = None,
    tags: list[str] | None = None,
    observation_id: str | None = None,
) -> Callable[[], dict[str, Any]]:
    def task() -> dict[str, Any]:
        image = decode_image_bytes(raw)
        memory = services.memory()
        try:
            observation = memory.save(
                image,
                confidence=confidence,
                timestamp=timestamp,
                description=description,
                source=source,
                tags=tags,
                observation_id=observation_id,
            )
        except ObservationExistsError as exc:
            raise TaskError(
                "observation_exists", "An observation with that id already exists.", 409
            ) from exc
        except (ValueError, TypeError) as exc:
            message = str(exc)[:200] or "Invalid observation input."
            raise TaskError("invalid_observation", message, 400) from exc
        return public_observation(observation.to_dict())

    return task


def memory_search_text_task(
    services: ServiceRegistry,
    *,
    query_text: str,
    top_k: int = 10,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    min_confidence: float | None = None,
    source: str | None = None,
    tags: list[str] | None = None,
) -> Callable[[], dict[str, Any]]:
    def task() -> dict[str, Any]:
        try:
            result = services.memory().search(
                query_text=query_text,
                top_k=top_k,
                start_time=start_time,
                end_time=end_time,
                min_confidence=min_confidence,
                source=source,
                tags=tags,
            )
        except ValueError as exc:
            message = str(exc)[:200] or "Invalid search query."
            raise TaskError("invalid_query", message, 400) from exc
        return public_search_result(result.to_dict())

    return task


def memory_search_image_task(
    services: ServiceRegistry,
    raw: bytes,
    *,
    top_k: int = 10,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    min_confidence: float | None = None,
    source: str | None = None,
    tags: list[str] | None = None,
) -> Callable[[], dict[str, Any]]:
    def task() -> dict[str, Any]:
        image = decode_image_bytes(raw)
        try:
            result = services.memory().search(
                query_image=image,
                top_k=top_k,
                start_time=start_time,
                end_time=end_time,
                min_confidence=min_confidence,
                source=source,
                tags=tags,
            )
        except ValueError as exc:
            message = str(exc)[:200] or "Invalid search query."
            raise TaskError("invalid_query", message, 400) from exc
        return public_search_result(result.to_dict())

    return task


__all__ = [
    "asr_task",
    "build_visual_context",
    "chat_task",
    "memory_save_task",
    "memory_search_image_task",
    "memory_search_text_task",
    "ocr_task",
    "public_observation",
    "public_search_result",
    "tts_task",
]
