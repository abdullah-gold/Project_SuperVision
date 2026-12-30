"""Local-first TTS engines, streaming/interruption and guarded cloud adapters (Phase 6)."""

from .audio import DEFAULT_PEAK, TARGET_SR, audio_stats, finalize_audio, resample_audio
from .cloud import (
    CLOUD_PROVIDERS,
    AzureTTSEngine,
    CloudTTSDisabled,
    CloudTTSNotConfigured,
    CloudTTSRequestError,
    CloudTTSUnavailable,
    GoogleCloudTTSEngine,
    cloud_language_code,
    create_cloud_engine,
)
from .engines import ENGINES, MMSTTSEngine, PiperTTSEngine, ShobdoVoiceEngine, TTSInputError
from .engines import create_engine as create_engine
from .service import (
    InterruptibleStream,
    InterruptToken,
    TTSService,
    concatenate_chunks,
)
from .text import normalize_tts_text, split_text_for_tts
from .types import StreamStats, TTSChunk, TTSResult

__all__ = [
    "CLOUD_PROVIDERS",
    "DEFAULT_PEAK",
    "ENGINES",
    "TARGET_SR",
    "AzureTTSEngine",
    "CloudTTSDisabled",
    "CloudTTSNotConfigured",
    "CloudTTSRequestError",
    "CloudTTSUnavailable",
    "GoogleCloudTTSEngine",
    "InterruptToken",
    "InterruptibleStream",
    "MMSTTSEngine",
    "PiperTTSEngine",
    "ShobdoVoiceEngine",
    "StreamStats",
    "TTSChunk",
    "TTSInputError",
    "TTSResult",
    "TTSService",
    "audio_stats",
    "cloud_language_code",
    "concatenate_chunks",
    "create_cloud_engine",
    "create_engine",
    "finalize_audio",
    "normalize_tts_text",
    "resample_audio",
    "split_text_for_tts",
]
