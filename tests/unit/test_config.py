from pathlib import Path

from backend.core.config import Settings


def test_paths_derive_from_data_dir(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert settings.models_dir == tmp_path / "models"
    assert settings.datasets_dir == tmp_path / "datasets"
    assert settings.storage_dir == tmp_path / "storage"
    assert settings.embedding_models_dir == tmp_path / "models" / "embeddings"
    assert settings.visual_memory_dir == tmp_path / "storage" / "visual_memory"
    assert settings.logs_dir == tmp_path / "logs"
    assert settings.database_path == tmp_path / "storage" / "database" / "supervision.db"
    assert settings.database_url.startswith("sqlite:///")


def test_default_host_is_local() -> None:
    assert Settings().host == "127.0.0.1"
