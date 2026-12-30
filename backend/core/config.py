"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings. All fields can be overridden via SUPERVISION_* env vars."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="SUPERVISION_",
        extra="ignore",
    )

    app_name: str = "Super Vision AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    host: str = "127.0.0.1"
    port: int = 8000

    # Long random string, required before exposing the server on the LAN.
    api_token: str = ""

    # Dedicated NVMe partition mounted at /mnt/supervision-ai.
    data_dir: Path = Field(default=Path("/mnt/supervision-ai"))

    max_upload_mb: int = 20

    # OCR (Phase 4): local-first defaults. Cloud OCR is opt-in only.
    ocr_engine: str = "easyocr"
    ocr_language: str = "bn+en"
    ocr_max_side: int = 1280
    ocr_cloud_enabled: bool = False
    google_cloud_vision_api_key: str = ""
    azure_vision_endpoint: str = ""
    azure_vision_key: str = ""

    # ASR (Phase 5): local-first defaults. Cloud ASR is opt-in only.
    asr_engine: str = "bangla_zipformer"
    asr_language: str = "bn"
    asr_cloud_enabled: bool = False
    google_cloud_speech_api_key: str = ""
    azure_speech_region: str = ""
    azure_speech_key: str = ""

    # TTS (Phase 6): local-first defaults. Cloud TTS is opt-in only.
    tts_engine: str = "shobdo_voice"
    tts_language: str = "bn"
    tts_voice: str = ""
    tts_cloud_enabled: bool = False
    google_cloud_tts_api_key: str = ""
    azure_tts_region: str = ""
    azure_tts_key: str = ""

    # Visual memory (Phase 7): local CLIP embeddings, no cloud calls.
    visual_memory_embedding_model: str = "ViT-B/32"
    visual_memory_embedding_device: str = "cpu"
    visual_memory_match_threshold: float = 0.20

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def ocr_models_dir(self) -> Path:
        return self.models_dir / "ocr"

    @property
    def asr_models_dir(self) -> Path:
        return self.models_dir / "asr"

    @property
    def tts_models_dir(self) -> Path:
        return self.models_dir / "tts"

    @property
    def embedding_models_dir(self) -> Path:
        return self.models_dir / "embeddings"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def storage_dir(self) -> Path:
        return self.data_dir / "storage"

    @property
    def visual_memory_dir(self) -> Path:
        return self.storage_dir / "visual_memory"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def database_path(self) -> Path:
        return self.storage_dir / "database" / "supervision.db"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.database_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
