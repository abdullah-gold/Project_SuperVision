"""Optional cloud OCR adapters (disabled by default; never called without keys/permission).

Phase 4 is local-only by default. These adapters exist so paid/cloud OCR APIs can be
plugged in later during testing once the user provides credentials. Guard rails:

  * ``SUPERVISION_OCR_CLOUD_ENABLED=false`` by default. Even if API keys are present in
    the environment, no request is sent unless cloud OCR is explicitly enabled.
  * Missing credentials raise ``CloudOCRNotConfigured`` before any network call.
  * Errors never echo API keys or full request URLs.
  * Adapters are not part of the local evaluation runner (``run_ocr_eval.py``), which
    only benchmarks local engines.

Supported providers (REST; live calls not exercised in Phase 4 because no keys were
provided during development):
  * ``google_cloud_vision`` — Cloud Vision ``DOCUMENT_TEXT_DETECTION``
    env: ``SUPERVISION_GOOGLE_CLOUD_VISION_API_KEY``
  * ``azure_ai_vision`` — Image Analysis 4.0 Read feature
    env: ``SUPERVISION_AZURE_VISION_ENDPOINT``, ``SUPERVISION_AZURE_VISION_KEY``
"""

from __future__ import annotations

import base64
import time
from io import BytesIO
from typing import Any

import httpx

from ..core.config import Settings, get_settings
from .preprocess import load_image_rgb
from .types import OCRLine, OCRResult

GOOGLE_VISION_URL = "https://vision.googleapis.com/v1/images:annotate"
AZURE_API_VERSION = "2024-02-01"
CLOUD_PROVIDERS = ("google_cloud_vision", "azure_ai_vision")

_LANGUAGE_MAP = {
    "bn": "bn",
    "ben": "bn",
    "bengali": "bn",
    "en": "en",
    "eng": "en",
    "english": "en",
}


class CloudOCRUnavailable(RuntimeError):
    """Base error for cloud OCR adapters that are disabled or not configured."""


class CloudOCRDisabled(CloudOCRUnavailable):
    """Cloud OCR was requested while SUPERVISION_OCR_CLOUD_ENABLED is false."""


class CloudOCRNotConfigured(CloudOCRUnavailable):
    """Cloud OCR credentials/endpoint are missing."""


class CloudOCRRequestError(CloudOCRUnavailable):
    """Cloud OCR request failed or returned an invalid/error response."""


def language_hints(language: str) -> list[str]:
    hints: list[str] = []
    for part in str(language).replace("+", ",").replace("|", ",").split(","):
        code = _LANGUAGE_MAP.get(part.strip().lower())
        if code and code not in hints:
            hints.append(code)
    return hints or ["en"]


def _encode_png(image: Any) -> bytes:
    rgb = load_image_rgb(image)
    buffer = BytesIO()
    rgb.save(buffer, format="PNG")
    return buffer.getvalue()


class _CloudEngineBase:
    name = "cloud"
    provider = "cloud"
    required_env: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        enabled: bool = False,
        language: str = "bn+en",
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
            raise CloudOCRDisabled(
                "Cloud OCR is disabled (SUPERVISION_OCR_CLOUD_ENABLED=false). "
                "Local OCR engines are used by default."
            )
        missing = self.missing_configuration()
        if missing:
            raise CloudOCRNotConfigured(
                f"Cloud OCR provider {self.provider!r} is missing configuration: "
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

    def recognize(self, image: Any, *, language: str | None = None) -> OCRResult:
        self.load()
        lang = language or self.language
        t0 = time.perf_counter()
        text, lines, meta = self._recognize_impl(image, lang)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return OCRResult(
            text=" ".join(str(text).split()),
            engine=self.name,
            language=lang,
            latency_ms=round(latency_ms, 3),
            lines=lines,
            confidence=None,
            meta={"provider": self.provider, "cloud": True, "billed_call": True, **meta},
        )

    def _recognize_impl(self, image: Any, language: str) -> tuple[str, list[OCRLine], dict[str, Any]]:
        raise NotImplementedError


class GoogleCloudVisionEngine(_CloudEngineBase):
    name = "google_cloud_vision"
    provider = "google_cloud_vision"
    required_env = ("SUPERVISION_GOOGLE_CLOUD_VISION_API_KEY",)

    def __init__(
        self,
        *,
        api_key: str = "",
        enabled: bool = False,
        language: str = "bn+en",
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            enabled=enabled, language=language, timeout_s=timeout_s, client=client
        )
        self._api_key = api_key

    def missing_configuration(self) -> list[str]:
        return [] if self._api_key else ["SUPERVISION_GOOGLE_CLOUD_VISION_API_KEY"]

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _recognize_impl(self, image: Any, language: str) -> tuple[str, list[OCRLine], dict[str, Any]]:
        payload = {
            "requests": [
                {
                    "image": {"content": base64.b64encode(_encode_png(image)).decode("ascii")},
                    "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
                    "imageContext": {"languageHints": language_hints(language)},
                }
            ]
        }
        headers = {"Content-Type": "application/json"}
        try:
            if self._client is not None:
                response = self._client.post(
                    GOOGLE_VISION_URL,
                    params={"key": self._api_key},
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(
                        GOOGLE_VISION_URL,
                        params={"key": self._api_key},
                        headers=headers,
                        json=payload,
                    )
        except httpx.HTTPError as exc:
            raise CloudOCRRequestError(
                f"Google Cloud Vision request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 400:
            raise CloudOCRRequestError(
                f"Google Cloud Vision returned HTTP {response.status_code}"
            )
        try:
            data = response.json()
            first = data["responses"][0]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise CloudOCRRequestError("Google Cloud Vision returned an invalid response") from exc
        if "error" in first:
            message = str(first["error"].get("message", "unknown error"))[:200]
            raise CloudOCRRequestError(f"Google Cloud Vision API error: {message}")
        annotation = first.get("fullTextAnnotation", {})
        text = str(annotation.get("text", ""))
        lines: list[OCRLine] = []
        for page in annotation.get("pages", []):
            for block in page.get("blocks", []):
                for paragraph in block.get("paragraphs", []):
                    for line in paragraph.get("lines", []):
                        line_text = "".join(
                            str(symbol.get("text", "")) for symbol in line.get("symbols", [])
                        )
                        if not line_text.strip():
                            continue
                        box = _vision_box(line.get("boundingBox", {}).get("vertices", []))
                        lines.append(OCRLine(text=line_text.strip(), confidence=0.0, box=box))
        return text, lines, {"language_hints": language_hints(language)}


class AzureAIVisionReadEngine(_CloudEngineBase):
    name = "azure_ai_vision"
    provider = "azure_ai_vision"
    required_env = ("SUPERVISION_AZURE_VISION_ENDPOINT", "SUPERVISION_AZURE_VISION_KEY")

    def __init__(
        self,
        *,
        endpoint: str = "",
        api_key: str = "",
        enabled: bool = False,
        language: str = "bn+en",
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            enabled=enabled, language=language, timeout_s=timeout_s, client=client
        )
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key

    def missing_configuration(self) -> list[str]:
        missing = []
        if not self._endpoint:
            missing.append("SUPERVISION_AZURE_VISION_ENDPOINT")
        if not self._api_key:
            missing.append("SUPERVISION_AZURE_VISION_KEY")
        return missing

    def is_configured(self) -> bool:
        return bool(self._endpoint and self._api_key)

    def _recognize_impl(self, image: Any, language: str) -> tuple[str, list[OCRLine], dict[str, Any]]:
        url = f"{self._endpoint}/computervision/imageanalysis:analyze"
        params = {"api-version": AZURE_API_VERSION, "features": "read"}
        headers = {
            "Ocp-Apim-Subscription-Key": self._api_key,
            "Content-Type": "application/octet-stream",
        }
        content = _encode_png(image)
        try:
            if self._client is not None:
                response = self._client.post(
                    url, params=params, headers=headers, content=content, timeout=self.timeout_s
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.post(
                        url, params=params, headers=headers, content=content
                    )
        except httpx.HTTPError as exc:
            raise CloudOCRRequestError(
                f"Azure AI Vision request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 400:
            raise CloudOCRRequestError(f"Azure AI Vision returned HTTP {response.status_code}")
        try:
            data = response.json()
            read_result = data["readResult"]
            text = str(read_result.get("content", ""))
            lines = [
                OCRLine(
                    text=str(line.get("content", "")).strip(),
                    confidence=0.0,
                    box=_polygon_box(line.get("boundingPolygon", [])),
                )
                for line in read_result.get("lines", [])
                if str(line.get("content", "")).strip()
            ]
        except (ValueError, KeyError, TypeError) as exc:
            raise CloudOCRRequestError("Azure AI Vision returned an invalid response") from exc
        return text, lines, {"api_version": AZURE_API_VERSION}


def _vision_box(vertices: list[dict[str, Any]]) -> list[float] | None:
    if not vertices:
        return None
    xs = [float(v.get("x", 0.0)) for v in vertices]
    ys = [float(v.get("y", 0.0)) for v in vertices]
    return [min(xs), min(ys), max(xs), max(ys)]


def _polygon_box(points: list[dict[str, Any]]) -> list[float] | None:
    if not points:
        return None
    xs = [float(p.get("x", 0.0)) for p in points]
    ys = [float(p.get("y", 0.0)) for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def create_cloud_engine(
    provider: str,
    *,
    settings: Settings | None = None,
    language: str | None = None,
    timeout_s: float = 30.0,
    client: httpx.Client | None = None,
) -> _CloudEngineBase:
    """Create a cloud OCR adapter. Does not load or call the network."""
    cfg = settings or get_settings()
    key = provider.lower().strip()
    lang = language or cfg.ocr_language
    common = {
        "enabled": cfg.ocr_cloud_enabled,
        "language": lang,
        "timeout_s": timeout_s,
        "client": client,
    }
    if key in ("google_cloud_vision", "google", "gcp"):
        return GoogleCloudVisionEngine(api_key=cfg.google_cloud_vision_api_key, **common)
    if key in ("azure_ai_vision", "azure"):
        return AzureAIVisionReadEngine(
            endpoint=cfg.azure_vision_endpoint,
            api_key=cfg.azure_vision_key,
            **common,
        )
    raise ValueError(
        f"Unknown cloud OCR provider: {provider!r}; expected one of {CLOUD_PROVIDERS}"
    )
