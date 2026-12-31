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
    # Phase 14 local LAN TLS: set both paths to serve HTTPS/WSS. Leave both empty
    # for loopback-only HTTP development. Generate certs with scripts/generate_tls_certs.sh.
    ssl_certfile: str = ""
    ssl_keyfile: str = ""

    # Long random string, required before exposing the server on the LAN.
    api_token: str = ""

    # Dedicated NVMe partition mounted at /mnt/supervision-ai.
    data_dir: Path = Field(default=Path("/mnt/supervision-ai"))

    max_upload_mb: int = 20

    # Backend server (Phase 9): single inference worker by default so heavy models
    # never run concurrently on the 4 GiB GPU / 15 GiB RAM machine.
    queue_workers: int = 1
    queue_max_pending: int = 16
    request_timeout_s: float = 180.0
    job_retention_s: float = 3600.0
    ws_heartbeat_s: float = 20.0
    ws_max_message_bytes: int = 16384
    monitor_gpu_enabled: bool = True
    gpu_monitor_cache_s: float = 2.0
    rate_limit_per_minute: int = 120

    # Database/storage (Phase 10): local SQLite app database under
    # <data_dir>/storage/database/supervision.db, merged via Alembic migrations.
    database_echo: bool = False
    job_persist_result_max_bytes: int = Field(default=2_000_000, ge=0)
    job_history_retention_days: int = Field(default=7, ge=0)
    chat_history_retention_days: int = Field(default=30, ge=0)
    # 0 disables automatic visual-memory retention; visual memory is user-controlled and
    # is only pruned explicitly with a confirmation phrase.
    visual_memory_retention_days: int = Field(default=0, ge=0)
    backup_keep: int = Field(default=5, ge=1)
    # 0 means no application storage quota check (disk free space is still reported).
    storage_quota_gb: float = Field(default=0.0, ge=0.0)

    # OCR (Phase 4): local-first defaults. Cloud OCR is opt-in only.
    ocr_engine: str = "easyocr"
    ocr_language: str = "bn+en"
    ocr_max_side: int = 1280
    # Phase 13: run EasyOCR on CUDA when available (falls back to CPU on missing CUDA or
    # out-of-memory); measured ~5x faster than CPU on 12 MP phone photos. Set false to force CPU.
    ocr_gpu: bool = True
    # Phase 13: decode large JPEG uploads at a reduced DCT scale that is still >= ocr_max_side
    # before OCR (skips full 12 MP decode; measured ~3.7x faster decode with identical text).
    ocr_jpeg_draft: bool = True
    ocr_cloud_enabled: bool = False
    google_cloud_vision_api_key: str = ""
    azure_vision_endpoint: str = ""
    azure_vision_key: str = ""

    # ASR (Phase 5): local-first defaults. Cloud ASR is opt-in only.
    asr_engine: str = "bangla_zipformer"
    asr_language: str = "bn"
    asr_max_audio_s: float = 60.0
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

    # Personal AI brain / LLM (Phase 8): loopback Ollama only, cloud models blocked.
    llm_model: str = "qwen3.5:0.8b"
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_timeout_s: float = 120.0
    llm_temperature: float = 0.2
    llm_max_tokens: int = 256
    llm_context_tokens: int = 4096
    llm_seed: int = 42
    llm_top_k: int = 3
    llm_max_prompt_tokens: int = 1536
    llm_visual_ttl_s: float = 300.0
    brain_max_history_turns: int = 40

    @property
    def tls_enabled(self) -> bool:
        return bool(self.ssl_certfile.strip() and self.ssl_keyfile.strip())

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
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def database_dir(self) -> Path:
        return self.storage_dir / "database"

    @property
    def database_path(self) -> Path:
        return self.database_dir / "supervision.db"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.database_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
