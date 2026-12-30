"""Optional cloud ASR adapters (disabled by default; never called without keys/permission).

Phase 5 is local-first. These adapters exist so paid/cloud speech APIs can be plugged
in later during testing once the user supplies credentials. Guard rails mirror the
Phase 4 cloud OCR adapters:

  * ``SUPERVISION_ASR_CLOUD_ENABLED=false`` by default. Even if API keys are present
    in the environment, no request is sent unless cloud ASR is explicitly enabled.
  * Missing credentials raise ``CloudASRNotConfigured`` before any network call.
  * Errors never echo API keys or full request URLs.
  * Adapters are not part of the local evaluation runner (``run_asr_eval.py``), which
    only benchmarks local engines.

Supported providers (REST; live calls not exercised in Phase 5 because no keys were
provided during development):
  * ``google_cloud_speech`` — Speech-to-Text v1 ``speech:recognize``
    env: ``SUPERVISION_GOOGLE_CLOUD_SPEECH_API_KEY``
  * ``azure_speech`` — Speech-to-Text short-audio REST endpoint
    env: ``SUPERVISION_AZURE_SPEECH_REGION``, ``SUPERVISION_AZURE_SPEECH_KEY``
"""

from __future__ import annotations

import base64
import re
import time
from io import BytesIO
from typing import Any

import httpx
import numpy as np

from ..core.config import Settings, get_settings
from .audio import TARGET_SR, duration_s
from .types import ASRResult

GOOGLE_SPEECH_URL = "https://speech.googleapis.com/v1/speech:recognize"
AZURE_STT_PATH = "/speech/recognition/conversation/cognitiveservices/v1"
CLOUD_PROVIDERS = ("google_cloud_speech", "azure_speech")

_LANGUAGE_MAP = {
    "bn": "bn-IN",
    "ben": "bn-IN",
    "bengali": "bn-IN",
    "bn-in": "bn-IN",
    "bn-bd": "bn-BD",
    "en": "en-US",
    "eng": "en-US",
    "english": "en-US",
    "en-us": "en-US",
    "en-gb": "en-GB",
}
_REGION_RE = re.compile(r"^[a-z0-9]{2,32}$")


class CloudASRUnavailable(RuntimeError):
    """Base error for cloud ASR adapters that are disabled or not configured."""


class CloudASRDisabled(CloudASRUnavailable):
    """Cloud ASR was requested while SUPERVISION_ASR_CLOUD_ENABLED is false."""


class CloudASRNotConfigured(CloudASRUnavailable):
    """Cloud ASR credentials/region are missing or invalid."""


class CloudASRRequestError(CloudASRUnavailable):
    """Cloud ASR request failed or returned an invalid/error response."""


def cloud_language_code(language: str) -> str:
    key = str(language or "bn").strip().lower()
    if key in _LANGUAGE_MAP:
        return _LANGUAGE_MAP[key]
    first = key.replace("+", ",").split(",")[0].strip()
    return _LANGUAGE_MAP.get(first, "en-US")


def _encode_wav(audio: Any, sample_rate: int) -> bytes:
    """Encode mono float PCM as 16-bit PCM WAV for REST upload."""
    import soundfile as sf

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    buffer = BytesIO()
    sf.write(buffer, arr, int(sample_rate), format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class _CloudEngineBase:
    name = "cloud"
    provider = "cloud"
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
            raise CloudASRDisabled(
                "Cloud ASR is disabled (SUPERVISION_ASR_CLOUD_ENABLED=false). "
                "Local ASR engines are used by default."
            )
        missing = self.missing_configuration()
        if missing:
            raise CloudASRNotConfigured(
                f"Cloud ASR provider {self.provider!r} is missing or has invalid configuration: "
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
            "model_load_s": self._load_s,
        }

    def transcribe(
        self,
        audio: Any,
        sample_rate: int = TARGET_SR,
        *,
        language: str | None = None,
    ) -> ASRResult:
        self.load()
        lang = language or self.language
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        t0 = time.perf_counter()
        text, confidence, meta = self._transcribe_impl(arr, int(sample_rate), lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ASRResult(
            text=" ".join(str(text).split()),
            engine=self.name,
            language=lang,
            latency_ms=round(latency_ms, 3),
            audio_duration_s=round(duration_s(arr, int(sample_rate)), 3),
            confidence=confidence,
            meta={"provider": self.provider, "cloud": True, "billed_call": True, **meta},
        )

    def _transcribe_impl(
        self, audio: np.ndarray, sample_rate: int, language: str
    ) -> tuple[str, float | None, dict[str, Any]]:
        raise NotImplementedError


class GoogleCloudSpeechEngine(_CloudEngineBase):
    name = "google_cloud_speech"
    provider = "google_cloud_speech"
    required_env = ("SUPERVISION_GOOGLE_CLOUD_SPEECH_API_KEY",)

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
        return [] if self._api_key else ["SUPERVISION_GOOGLE_CLOUD_SPEECH_API_KEY"]

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _transcribe_impl(
        self, audio: np.ndarray, sample_rate: int, language: str
    ) -> tuple[str, float | None, dict[str, Any]]:
        code = cloud_language_code(language)
        payload = {
            "config": {
                "encoding": "LINEAR16",
                "sampleRateHertz": int(sample_rate),
                "languageCode": code,
                "enableAutomaticPunctuation": True,
            },
            "audio": {"content": base64.b64encode(_encode_wav(audio, sample_rate)).decode("ascii")},
        }
        headers = {"Content-Type": "application/json"}
        try:
            if self._client is not None:
                response = self._client.post(
                    GOOGLE_SPEECH_URL,
                    params={"key": self._api_key},
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(
                        GOOGLE_SPEECH_URL,
                        params={"key": self._api_key},
                        headers=headers,
                        json=payload,
                    )
        except httpx.HTTPError as exc:
            raise CloudASRRequestError(
                f"Google Cloud Speech request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 400:
            raise CloudASRRequestError(
                f"Google Cloud Speech returned HTTP {response.status_code}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise CloudASRRequestError("Google Cloud Speech returned an invalid response") from exc
        if isinstance(data, dict) and "error" in data:
            message = str(data["error"].get("message", "unknown error"))[:200]
            raise CloudASRRequestError(f"Google Cloud Speech API error: {message}")
        results = data.get("results", []) if isinstance(data, dict) else []
        parts: list[str] = []
        confidences: list[float] = []
        for result in results:
            alternatives = result.get("alternatives") or []
            if not alternatives:
                continue
            alt = alternatives[0]
            transcript = str(alt.get("transcript", "")).strip()
            if transcript:
                parts.append(transcript)
            if alt.get("confidence") is not None:
                confidences.append(float(alt["confidence"]))
        confidence = round(sum(confidences) / len(confidences), 4) if confidences else None
        return " ".join(parts), confidence, {"language_code": code, "results": len(results)}


class AzureSpeechEngine(_CloudEngineBase):
    name = "azure_speech"
    provider = "azure_speech"
    required_env = ("SUPERVISION_AZURE_SPEECH_REGION", "SUPERVISION_AZURE_SPEECH_KEY")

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
            missing.append("SUPERVISION_AZURE_SPEECH_REGION")
        if not self._api_key:
            missing.append("SUPERVISION_AZURE_SPEECH_KEY")
        return missing

    def is_configured(self) -> bool:
        return bool(self._region and _REGION_RE.match(self._region) and self._api_key)

    def _transcribe_impl(
        self, audio: np.ndarray, sample_rate: int, language: str
    ) -> tuple[str, float | None, dict[str, Any]]:
        code = cloud_language_code(language)
        url = f"https://{self._region}.stt.speech.microsoft.com{AZURE_STT_PATH}"
        params = {"language": code, "format": "detailed"}
        headers = {
            "Ocp-Apim-Subscription-Key": self._api_key,
            "Content-Type": f"audio/wav; codecs=audio/pcm; samplerate={int(sample_rate)}",
            "Accept": "application/json",
        }
        content = _encode_wav(audio, sample_rate)
        try:
            if self._client is not None:
                response = self._client.post(
                    url, params=params, headers=headers, content=content, timeout=self.timeout_s
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(url, params=params, headers=headers, content=content)
        except httpx.HTTPError as exc:
            raise CloudASRRequestError(
                f"Azure Speech request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 400:
            raise CloudASRRequestError(f"Azure Speech returned HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise CloudASRRequestError("Azure Speech returned an invalid response") from exc
        if not isinstance(data, dict):
            raise CloudASRRequestError("Azure Speech returned an invalid response")
        status = str(data.get("RecognitionStatus", ""))
        text = str(data.get("DisplayText", "") or "").strip()
        confidence: float | None = None
        nbest = data.get("NBest") or []
        if isinstance(nbest, list) and nbest and isinstance(nbest[0], dict):
            if not text:
                text = str(nbest[0].get("Display", "") or nbest[0].get("Lexical", "") or "").strip()
            if nbest[0].get("Confidence") is not None:
                confidence = round(float(nbest[0]["Confidence"]), 4)
        if status and status not in ("Success",):
            text = "" if status == "NoMatch" else text
        return text, confidence, {"language_code": code, "recognition_status": status}


def create_cloud_engine(
    provider: str,
    *,
    settings: Settings | None = None,
    language: str | None = None,
    timeout_s: float = 30.0,
    client: httpx.Client | None = None,
) -> _CloudEngineBase:
    """Create a cloud ASR adapter. Does not load or call the network."""
    cfg = settings or get_settings()
    key = provider.lower().strip()
    lang = language or cfg.asr_language
    common = {
        "enabled": cfg.asr_cloud_enabled,
        "language": lang,
        "timeout_s": timeout_s,
        "client": client,
    }
    if key in ("google_cloud_speech", "google", "gcp"):
        return GoogleCloudSpeechEngine(api_key=cfg.google_cloud_speech_api_key, **common)
    if key in ("azure_speech", "azure"):
        return AzureSpeechEngine(
            region=cfg.azure_speech_region,
            api_key=cfg.azure_speech_key,
            **common,
        )
    raise ValueError(
        f"Unknown cloud ASR provider: {provider!r}; expected one of {CLOUD_PROVIDERS}"
    )
