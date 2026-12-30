"""Optional cloud TTS adapters (disabled by default; never called without keys/permission).

Phase 6 is local-first. These adapters exist so paid/cloud speech synthesis can be
plugged in later once the user supplies credentials. Guard rails mirror Phases 4–5:

  * ``SUPERVISION_TTS_CLOUD_ENABLED=false`` by default. Even if API keys are present
    in the environment, no request is sent unless cloud TTS is explicitly enabled.
  * Missing/invalid credentials raise ``CloudTTSNotConfigured`` before any network call.
  * Errors never echo API keys or full request URLs.
  * Adapters are not part of the local evaluation runner (``run_tts_eval.py``).

Supported providers (REST; live calls never exercised in Phase 6 because no keys were
provided):
  * ``google_cloud_tts`` — Text-to-Speech v1 ``text:synthesize`` (LINEAR16)
    env: ``SUPERVISION_GOOGLE_CLOUD_TTS_API_KEY``
  * ``azure_tts`` — Azure AI Speech text-to-speech REST (SSML, RIFF WAV)
    env: ``SUPERVISION_AZURE_TTS_REGION``, ``SUPERVISION_AZURE_TTS_KEY``
"""

from __future__ import annotations

import base64
import re
import time
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

import httpx
import numpy as np

from ..core.config import Settings, get_settings
from .audio import TARGET_SR, finalize_audio, resample_audio
from .types import TTSResult

GOOGLE_TTS_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
AZURE_TTS_PATH = "/cognitiveservices/v1"
CLOUD_PROVIDERS = ("google_cloud_tts", "azure_tts")
_REGION_RE = re.compile(r"^[a-z0-9]{2,32}$")

_LANGUAGE_MAP = {
    "bn": "bn-IN",
    "ben": "bn-IN",
    "bengali": "bn-IN",
    "bn-in": "bn-IN",
    "bn-bd": "bn-BD",
    "bn+en": "bn-IN",
    "en": "en-US",
    "eng": "en-US",
    "english": "en-US",
    "en-us": "en-US",
    "en-gb": "en-GB",
}
_AZURE_DEFAULT_VOICE = {
    "bn-IN": "bn-IN-TanishaaNeural",
    "bn-BD": "bn-BD-NabanitaNeural",
    "en-US": "en-US-AriaNeural",
    "en-GB": "en-GB-SoniaNeural",
}


class CloudTTSUnavailable(RuntimeError):
    """Base error for cloud TTS adapters that are disabled or not configured."""


class CloudTTSDisabled(CloudTTSUnavailable):
    """Cloud TTS was requested while SUPERVISION_TTS_CLOUD_ENABLED is false."""


class CloudTTSNotConfigured(CloudTTSUnavailable):
    """Cloud TTS credentials/region are missing or invalid."""


class CloudTTSRequestError(CloudTTSUnavailable):
    """Cloud TTS request failed or returned an invalid/error response."""


def cloud_language_code(language: str) -> str:
    key = str(language or "bn").strip().lower()
    if key in _LANGUAGE_MAP:
        return _LANGUAGE_MAP[key]
    first = key.replace("+", ",").split(",")[0].strip()
    return _LANGUAGE_MAP.get(first, "bn-IN")


def _decode_cloud_audio(raw: bytes, requested_sr: int) -> tuple[np.ndarray, int]:
    """Decode WAV (RIFF) or raw little-endian PCM16 bytes into mono float32 audio."""
    if not raw:
        raise CloudTTSRequestError("Cloud TTS returned empty audio")
    if raw[:4] == b"RIFF":
        import soundfile as sf

        try:
            data, sr = sf.read(BytesIO(raw), dtype="float32", always_2d=True)
        except Exception as exc:
            raise CloudTTSRequestError("Cloud TTS returned undecodable WAV audio") from exc
        if data.size == 0:
            raise CloudTTSRequestError("Cloud TTS returned empty WAV audio")
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        arr = np.asarray(mono, dtype=np.float32)
        sr = int(sr)
        if sr != requested_sr:
            arr = resample_audio(arr, sr, requested_sr)
            sr = int(requested_sr)
        return finalize_audio(arr), sr
    if len(raw) % 2 != 0:
        raise CloudTTSRequestError("Cloud TTS returned malformed PCM16 audio")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if arr.size == 0:
        raise CloudTTSRequestError("Cloud TTS returned empty PCM audio")
    return finalize_audio(arr), int(requested_sr)


class _CloudEngineBase:
    name = "cloud_tts"
    provider = "cloud_tts"
    required_env: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        enabled: bool = False,
        language: str = "bn",
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.language = language
        self.timeout_s = float(timeout_s)
        self._client = client
        self._load_s: float | None = None

    def is_configured(self) -> bool:
        raise NotImplementedError

    def missing_configuration(self) -> list[str]:
        raise NotImplementedError

    def load(self) -> None:
        """Validate configuration without making any network request."""
        if not self.enabled:
            raise CloudTTSDisabled(
                "Cloud TTS is disabled (SUPERVISION_TTS_CLOUD_ENABLED=false). "
                "Local TTS engines are used by default."
            )
        missing = self.missing_configuration()
        if missing:
            raise CloudTTSNotConfigured(
                f"Cloud TTS provider {self.provider!r} is missing or has invalid configuration: "
                + ", ".join(missing)
            )
        if self._load_s is None:
            self._load_s = 0.0

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "provider": self.provider,
            "enabled": self.enabled,
            "configured": self.is_configured(),
            "cloud": True,
            "language": self.language,
            "timeout_s": self.timeout_s,
            "required_env": list(self.required_env),
            "load_s": self._load_s,
        }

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
        lang = language or self.language
        t0 = time.perf_counter()
        audio, sample_rate, meta = self._synthesize_impl(clean, lang, voice, float(speed))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TTSResult(
            text=clean,
            engine=self.name,
            voice=voice or str(meta.get("voice", "default")),
            language=lang,
            sample_rate=int(sample_rate),
            audio=finalize_audio(audio),
            latency_ms=round(latency_ms, 3),
            meta={"provider": self.provider, "cloud": True, "billed_call": True, **meta},
        )

    def _synthesize_impl(
        self, text: str, language: str, voice: str | None, speed: float
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        raise NotImplementedError


class GoogleCloudTTSEngine(_CloudEngineBase):
    name = "google_cloud_tts"
    provider = "google_cloud_tts"
    required_env = ("SUPERVISION_GOOGLE_CLOUD_TTS_API_KEY",)

    def __init__(
        self,
        *,
        api_key: str = "",
        enabled: bool = False,
        language: str = "bn",
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(enabled=enabled, language=language, timeout_s=timeout_s, client=client)
        self._api_key = api_key

    def missing_configuration(self) -> list[str]:
        return [] if self._api_key else ["SUPERVISION_GOOGLE_CLOUD_TTS_API_KEY"]

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _synthesize_impl(
        self, text: str, language: str, voice: str | None, speed: float
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        code = cloud_language_code(language)
        voice_cfg: dict[str, Any] = {"languageCode": code}
        if voice:
            voice_cfg["name"] = voice
        payload = {
            "input": {"text": text},
            "voice": voice_cfg,
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": TARGET_SR,
                "speakingRate": max(0.25, min(4.0, float(speed))),
            },
        }
        headers = {"Content-Type": "application/json"}
        try:
            if self._client is not None:
                response = self._client.post(
                    GOOGLE_TTS_URL,
                    params={"key": self._api_key},
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(
                        GOOGLE_TTS_URL,
                        params={"key": self._api_key},
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_s,
                    )
        except httpx.HTTPError as exc:
            raise CloudTTSRequestError(
                f"Google Cloud TTS request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 400:
            raise CloudTTSRequestError(f"Google Cloud TTS returned HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise CloudTTSRequestError("Google Cloud TTS returned an invalid response") from exc
        if isinstance(data, dict) and "error" in data:
            message = str(data["error"].get("message", "unknown error"))[:200]
            raise CloudTTSRequestError(f"Google Cloud TTS API error: {message}")
        if not isinstance(data, dict) or not data.get("audioContent"):
            raise CloudTTSRequestError("Google Cloud TTS response missing audioContent")
        try:
            raw = base64.b64decode(str(data["audioContent"]), validate=True)
        except Exception as exc:
            raise CloudTTSRequestError("Google Cloud TTS returned invalid base64 audio") from exc
        audio, sr = _decode_cloud_audio(raw, TARGET_SR)
        return audio, sr, {
            "language_code": code,
            "requested_voice": voice or "default",
            "voice": voice or f"{code}-default",
            "encoding": "LINEAR16",
        }


class AzureTTSEngine(_CloudEngineBase):
    name = "azure_tts"
    provider = "azure_tts"
    required_env = ("SUPERVISION_AZURE_TTS_REGION", "SUPERVISION_AZURE_TTS_KEY")

    def __init__(
        self,
        *,
        region: str = "",
        api_key: str = "",
        enabled: bool = False,
        language: str = "bn",
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(enabled=enabled, language=language, timeout_s=timeout_s, client=client)
        self._region = region.strip().lower()
        self._api_key = api_key

    def missing_configuration(self) -> list[str]:
        missing = []
        if not self._region or not _REGION_RE.match(self._region):
            missing.append("SUPERVISION_AZURE_TTS_REGION")
        if not self._api_key:
            missing.append("SUPERVISION_AZURE_TTS_KEY")
        return missing

    def is_configured(self) -> bool:
        return bool(self._region and _REGION_RE.match(self._region) and self._api_key)

    def _synthesize_impl(
        self, text: str, language: str, voice: str | None, speed: float
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        code = cloud_language_code(language)
        voice_name = voice or _AZURE_DEFAULT_VOICE.get(code, "en-US-AriaNeural")
        rate = f"{round((max(0.5, min(2.0, float(speed))) - 1.0) * 100):+d}%"
        ssml = (
            f"<speak version='1.0' xml:lang='{code}'>"
            f"<voice xml:lang='{code}' name='{escape(voice_name)}'>"
            f"<prosody rate='{rate}'>{escape(text)}</prosody>"
            "</voice></speak>"
        )
        url = f"https://{self._region}.tts.speech.microsoft.com{AZURE_TTS_PATH}"
        headers = {
            "Ocp-Apim-Subscription-Key": self._api_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm",
            "User-Agent": "SuperVisionAI",
        }
        try:
            if self._client is not None:
                response = self._client.post(
                    url, headers=headers, content=ssml.encode("utf-8"), timeout=self.timeout_s
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(
                        url, headers=headers, content=ssml.encode("utf-8"), timeout=self.timeout_s
                    )
        except httpx.HTTPError as exc:
            raise CloudTTSRequestError(f"Azure TTS request failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise CloudTTSRequestError(f"Azure TTS returned HTTP {response.status_code}")
        audio, sr = _decode_cloud_audio(response.content, TARGET_SR)
        return audio, sr, {
            "language_code": code,
            "requested_voice": voice_name,
            "voice": voice_name,
            "format": "riff-16khz-16bit-mono-pcm",
        }


def create_cloud_engine(
    provider: str,
    *,
    settings: Settings | None = None,
    language: str | None = None,
    timeout_s: float = 30.0,
    client: httpx.Client | None = None,
) -> _CloudEngineBase:
    """Create a cloud TTS adapter. Does not load or call the network."""
    cfg = settings or get_settings()
    key = provider.lower().strip()
    lang = language or cfg.tts_language
    common = {
        "enabled": cfg.tts_cloud_enabled,
        "language": lang,
        "timeout_s": timeout_s,
        "client": client,
    }
    if key in ("google_cloud_tts", "google", "gcp"):
        return GoogleCloudTTSEngine(api_key=cfg.google_cloud_tts_api_key, **common)
    if key in ("azure_tts", "azure"):
        return AzureTTSEngine(
            region=cfg.azure_tts_region,
            api_key=cfg.azure_tts_key,
            **common,
        )
    raise ValueError(f"Unknown cloud TTS provider: {provider!r}; expected one of {CLOUD_PROVIDERS}")
