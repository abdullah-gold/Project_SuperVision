"""Local-first OCR engines and text metrics for Super Vision AI (Phase 4)."""

from .cloud import (
    CLOUD_PROVIDERS,
    AzureAIVisionReadEngine,
    CloudOCRDisabled,
    CloudOCRNotConfigured,
    CloudOCRRequestError,
    CloudOCRUnavailable,
    GoogleCloudVisionEngine,
    create_cloud_engine,
)
from .text import (
    char_error_rate,
    evaluate_ocr_pairs,
    levenshtein,
    normalize_text,
    word_error_rate,
)
from .types import OCRLine, OCRResult

__all__ = [
    "CLOUD_PROVIDERS",
    "AzureAIVisionReadEngine",
    "CloudOCRDisabled",
    "CloudOCRNotConfigured",
    "CloudOCRRequestError",
    "CloudOCRUnavailable",
    "GoogleCloudVisionEngine",
    "OCRLine",
    "OCRResult",
    "char_error_rate",
    "create_cloud_engine",
    "evaluate_ocr_pairs",
    "levenshtein",
    "normalize_text",
    "word_error_rate",
]
