from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.core.config import Settings
from backend.visual_memory import (
    CLIPEmbedder,
    EmbeddingModelNotFound,
    ObservationExistsError,
    VisualMemoryService,
)
from backend.visual_memory.store import (
    MemoryStore,
    decode_embedding,
    encode_embedding,
    normalize_embedding,
)

WEIGHTS = Path("/mnt/supervision-ai/models/embeddings/clip/ViT-B-32.pt")
COLOR_INDEX = {"red": 0, "green": 1, "blue": 2, "yellow": 3}
T0 = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)


class FakeEmbedder:
    """Deterministic 5-D embedder: 4 colour axes + 1 unknown-text axis."""

    def __init__(self) -> None:
        self.image_calls = 0
        self.text_calls = 0

    def info(self) -> dict[str, Any]:
        return {"engine": "fake", "model": "fake-clip", "embedding_dim": 5}

    def embed_image(self, image: Image.Image) -> np.ndarray:
        self.image_calls += 1
        arr = np.asarray(image.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
        vector = np.zeros(5, dtype=np.float32)
        index = int(np.argmax(arr))
        # Map RGB channel dominance to a stable fake axis.
        vector[index] = 1.0
        return vector

    def embed_text(self, text: str) -> np.ndarray:
        self.text_calls += 1
        vector = np.zeros(5, dtype=np.float32)
        cleaned = text.strip().lower()
        if cleaned in COLOR_INDEX:
            vector[COLOR_INDEX[cleaned]] = 1.0
        else:
            vector[4] = 1.0
        return vector


def solid(color: tuple[int, int, int], size: tuple[int, int] = (24, 24)) -> Image.Image:
    return Image.new("RGB", size, color)


def make_service(tmp_path: Path, *, threshold: float = 0.5) -> tuple[VisualMemoryService, FakeEmbedder]:
    embedder = FakeEmbedder()
    service = VisualMemoryService(tmp_path / "memory", embedder=embedder, match_threshold=threshold)
    return service, embedder


# ---------------------------------------------------------------- embeddings / store


def test_embedding_normalisation_and_binary_roundtrip() -> None:
    vec = encode_embedding([3.0, 4.0, 0.0])
    restored = decode_embedding(vec)
    assert restored.dtype == np.float32
    assert np.allclose(restored, [0.6, 0.8, 0.0], atol=1e-6)
    assert float(np.linalg.norm(restored)) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="empty"):
        normalize_embedding([])
    with pytest.raises(ValueError, match="zero norm"):
        normalize_embedding([0.0, 0.0])
    with pytest.raises(ValueError, match="NaN"):
        normalize_embedding([math.nan, 1.0])


def test_store_persists_across_reopen(tmp_path: Path) -> None:
    base = tmp_path / "store"
    store = MemoryStore(base)
    assert store.count() == 0
    from backend.visual_memory.types import Observation

    obs = Observation(
        id="obs1",
        timestamp=T0,
        confidence=0.75,
        image_path=str((store.images_dir / "obs1.png").resolve()),
        description="test",
        source="unit",
        tags=("a", "b"),
        width=10,
        height=10,
        image_sha256="abc",
        embedding_model="fake",
        created_at=T0,
        extra={"k": "v"},
    )
    store.add(obs, [1.0, 0.0, 0.0], image_file="obs1.png")
    assert store.count() == 1
    with pytest.raises(ObservationExistsError):
        store.add(obs, [1.0, 0.0, 0.0], image_file="obs1.png")
    store.close()

    reopened = MemoryStore(base)
    loaded = reopened.get("obs1")
    assert loaded is not None
    assert loaded.timestamp == T0
    assert loaded.confidence == pytest.approx(0.75)
    assert loaded.tags == ("a", "b")
    assert loaded.extra == {"k": "v"}
    assert reopened.embedding_models() == {"fake"}
    reopened.close()


# ---------------------------------------------------------------- save


def test_save_persists_timestamp_confidence_and_metadata(tmp_path: Path) -> None:
    service, embedder = make_service(tmp_path)
    obs = service.save(
        solid((255, 0, 0)),
        confidence=0.82,
        timestamp=T0,
        description="red square",
        source="unit-test",
        tags=["demo", "demo", " red "],
        extra={"class": "square"},
        observation_id="obs-1",
    )
    assert obs.id == "obs-1"
    assert obs.timestamp == T0
    assert obs.confidence == pytest.approx(0.82)
    assert obs.tags == ("demo", "red")
    assert obs.description == "red square"
    assert obs.source == "unit-test"
    assert obs.width == 24 and obs.height == 24
    assert Path(obs.image_path).is_file()
    assert obs.image_sha256
    assert obs.embedding_model == "fake-clip"
    payload = obs.to_dict()
    assert payload["timestamp"] == "2026-12-30T12:00:00Z"
    assert payload["confidence"] == pytest.approx(0.82)
    assert payload["extra"] == {"class": "square"}
    assert embedder.image_calls == 1
    assert service.count() == 1

    # Saved from a file path too; EXIF/format handling stores the original bytes format.
    source_path = tmp_path / "blue.png"
    solid((0, 0, 255)).save(source_path)
    from_file = service.save(source_path, confidence=0.5, timestamp=T0 + timedelta(seconds=5))
    assert Path(from_file.image_path).suffix == ".png"
    assert Path(from_file.image_path).is_file()
    assert service.count() == 2
    assert service.get(from_file.id) is not None


def test_save_validation_errors(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    image = solid((255, 0, 0))
    with pytest.raises(ValueError, match="confidence"):
        service.save(image, confidence=1.5)
    with pytest.raises(ValueError, match="confidence"):
        service.save(image, confidence=-0.1)
    with pytest.raises(ValueError, match="confidence"):
        service.save(image, confidence=math.nan)
    with pytest.raises(ValueError, match="observation_id"):
        service.save(image, confidence=0.5, observation_id="../escape")
    with pytest.raises(ValueError, match="observation_id"):
        service.save(image, confidence=0.5, observation_id="")
    with pytest.raises(TypeError, match="tags"):
        service.save(image, confidence=0.5, tags=[1, 2])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="description"):
        service.save(image, confidence=0.5, description="x" * 2001)
    with pytest.raises(ValueError, match="source"):
        service.save(image, confidence=0.5, source="x" * 129)
    with pytest.raises(ValueError, match="JSON"):
        service.save(image, confidence=0.5, extra={"bad": object()})
    with pytest.raises(ValueError, match="extra"):
        service.save(image, confidence=0.5, extra={"big": "x" * 20000})
    with pytest.raises(FileNotFoundError):
        service.save(tmp_path / "missing.png", confidence=0.5)
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        service.save(corrupt, confidence=0.5)
    assert service.count() == 0
    assert list(service.store.images_dir.iterdir()) == []


def test_save_duplicate_id_and_empty_image(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    service.save(solid((255, 0, 0)), confidence=0.5, observation_id="dup")
    with pytest.raises(ObservationExistsError):
        service.save(solid((0, 255, 0)), confidence=0.5, observation_id="dup")
    assert service.count() == 1
    with pytest.raises(ValueError, match="no pixels"):
        service.save(Image.new("RGB", (0, 0)), confidence=0.5)


# ---------------------------------------------------------------- search


def test_search_text_image_filters_and_ordering(tmp_path: Path) -> None:
    service, embedder = make_service(tmp_path)
    red = service.save(
        solid((255, 0, 0)),
        confidence=0.9,
        timestamp=T0,
        description="red",
        source="phone",
        tags=["warm", "indoor"],
        observation_id="red",
    )
    blue = service.save(
        solid((0, 0, 255)),
        confidence=0.4,
        timestamp=T0 + timedelta(hours=1),
        description="blue",
        source="phone",
        tags=["cool", "indoor"],
        observation_id="blue",
    )
    service.save(
        solid((0, 255, 0)),
        confidence=0.8,
        timestamp=T0 + timedelta(hours=2),
        description="green",
        source="glasses",
        tags=["cool", "outdoor"],
        observation_id="green",
    )

    result = service.search_by_text("red", top_k=3)
    assert result.query_type == "text"
    assert result.match_threshold == 0.5
    assert result.uncertain is False
    assert result.best_score == pytest.approx(1.0)
    assert "not a calibrated probability" in result.note
    # Ties (score 0) are broken by newest observation timestamp, then id.
    assert [m.observation.id for m in result.matches] == ["red", "green", "blue"]
    assert result.matches[0].score == pytest.approx(1.0)
    assert result.matches[0].low_similarity is False
    assert result.matches[1].low_similarity is True
    payload = result.matches[0].to_dict()
    assert payload["id"] == "red"
    assert payload["timestamp"] == "2026-12-30T12:00:00Z"
    assert payload["confidence"] == pytest.approx(0.9)

    by_image = service.search_by_image(solid((0, 0, 255)), top_k=2)
    assert by_image.query_type == "image"
    assert by_image.matches[0].observation.id == "blue"
    assert by_image.best_score == pytest.approx(1.0)
    assert len(by_image.matches) == 2
    assert by_image.uncertain is False

    # Filters: time window, confidence, source, tags.
    only_blue_window = service.search_by_text(
        "blue", start_time=T0 + timedelta(minutes=30), end_time=T0 + timedelta(hours=1, minutes=30)
    )
    assert [m.observation.id for m in only_blue_window.matches] == ["blue"]
    confident = service.search_by_text("red", min_confidence=0.85)
    assert [m.observation.id for m in confident.matches] == ["red"]
    from_glasses = service.search_by_text("red", source="glasses")
    assert [m.observation.id for m in from_glasses.matches] == ["green"]
    cool = service.search_by_text("blue", tags=["cool"])
    assert {m.observation.id for m in cool.matches} == {"blue", "green"}
    cool_indoor = service.search_by_text("blue", tags=["cool", "indoor"])
    assert [m.observation.id for m in cool_indoor.matches] == ["blue"]
    # Time/confidence/source filters are applied before ranking; a restrictive filter
    # can exclude the best semantic match and raise uncertainty.
    no_candidates = service.search_by_text("red", min_confidence=0.99)
    assert no_candidates.matches == ()
    assert no_candidates.uncertain is True
    assert no_candidates.best_score is None

    # list_observations mirrors filters and orders newest first.
    listed = service.list_observations()
    assert [o.id for o in listed] == ["green", "blue", "red"]
    assert [o.id for o in service.list_observations(tags=["indoor"], limit=1)] == ["blue"]
    assert [o.id for o in service.list_observations(source="phone", min_confidence=0.5)] == ["red"]
    assert embedder.text_calls >= 5
    assert red.tags == ("warm", "indoor") and blue.tags == ("cool", "indoor")


def test_search_uncertainty_and_empty_store(tmp_path: Path) -> None:
    service, embedder = make_service(tmp_path, threshold=0.5)
    empty = service.search_by_text("red")
    assert empty.matches == ()
    assert empty.uncertain is True
    assert empty.best_score is None
    assert "uncertain=true" in empty.note
    # No candidates -> no embedding run needed.
    assert embedder.text_calls == 0

    service.save(solid((255, 0, 0)), confidence=0.9, observation_id="red")
    unknown = service.search_by_text("unknown query")
    assert unknown.uncertain is True
    assert unknown.best_score == pytest.approx(0.0)
    assert unknown.matches[0].low_similarity is True
    assert unknown.matches[0].score == pytest.approx(0.0)


def test_search_validation(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    service.save(solid((255, 0, 0)), confidence=0.9, observation_id="red", timestamp=T0)
    with pytest.raises(ValueError, match="exactly one"):
        service.search()
    with pytest.raises(ValueError, match="exactly one"):
        service.search(query_text="red", query_image=solid((255, 0, 0)))
    with pytest.raises(ValueError, match="Query text is empty"):
        service.search_by_text("   ")
    with pytest.raises(ValueError, match="top_k"):
        service.search_by_text("red", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        service.search_by_text("red", top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="end_time"):
        service.search_by_text(
            "red", start_time=T0 + timedelta(hours=1), end_time=T0
        )
    with pytest.raises(ValueError, match="limit"):
        service.list_observations(limit=0)


# ---------------------------------------------------------------- delete / prune / stats


def test_delete_removes_row_and_image_file(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    obs = service.save(solid((255, 0, 0)), confidence=0.9, observation_id="red")
    path = Path(obs.image_path)
    assert path.is_file()
    assert service.delete("red") is True
    assert service.get("red") is None
    assert not path.exists()
    assert service.count() == 0
    assert service.delete("red") is False
    result = service.search_by_text("red")
    assert result.matches == () and result.uncertain is True

    service.save(solid((0, 0, 255)), confidence=0.9, observation_id="blue")
    service.save(solid((0, 255, 0)), confidence=0.9, observation_id="green")
    assert service.delete_all() == 2
    assert service.count() == 0
    assert list(service.store.images_dir.iterdir()) == []


def test_prune_before_and_older_than(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path)
    old = service.save(solid((255, 0, 0)), confidence=0.9, timestamp=T0, observation_id="old")
    service.save(
        solid((0, 0, 255)),
        confidence=0.9,
        timestamp=T0 + timedelta(days=10),
        observation_id="new",
    )
    assert service.prune_before(T0 + timedelta(days=1)) == 1
    assert service.get("old") is None
    assert not Path(old.image_path).exists()
    assert service.get("new") is not None
    assert service.prune_before(T0 + timedelta(days=1)) == 0
    assert service.prune_older_than(5, now=T0 + timedelta(days=20)) == 1
    assert service.count() == 0
    with pytest.raises(ValueError, match="days"):
        service.prune_older_than(-1)
    with pytest.raises(ValueError, match="days"):
        service.prune_older_than(math.inf)
    with pytest.raises(TypeError, match="cutoff"):
        service.prune_before("2026-01-01")  # type: ignore[arg-type]


def test_stats_and_settings_defaults(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert settings.embedding_models_dir == tmp_path / "models" / "embeddings"
    assert settings.visual_memory_dir == tmp_path / "storage" / "visual_memory"
    assert settings.visual_memory_embedding_model == "ViT-B/32"
    assert settings.visual_memory_embedding_device == "cpu"
    assert settings.visual_memory_match_threshold == pytest.approx(0.20)

    service, _ = make_service(tmp_path)
    service.save(solid((255, 0, 0)), confidence=0.9, observation_id="red")
    stats = service.stats()
    assert stats["service"] == "visual_memory"
    assert stats["count"] == 1
    assert stats["image_files"] == 1
    assert stats["image_bytes"] > 0
    assert stats["db_bytes"] > 0
    assert stats["embedding_model"]["model"] == "fake-clip"
    assert stats["embedding_models_in_store"] == ["fake-clip"]
    assert "not a calibrated probability" in stats["uncertainty_note"]
    with pytest.raises(ValueError, match="match_threshold"):
        VisualMemoryService(tmp_path / "bad", embedder=FakeEmbedder(), match_threshold=1.5)


# ---------------------------------------------------------------- CLIP embedder


def test_clip_missing_weights_does_not_download(tmp_path: Path) -> None:
    embedder = CLIPEmbedder(cache_dir=tmp_path / "missing")
    assert embedder.loaded is False
    assert embedder.info()["weights_present"] is False
    with pytest.raises(EmbeddingModelNotFound, match="CLIP weights missing"):
        embedder.load()
    with pytest.raises(ValueError, match="Unsupported CLIP model"):
        CLIPEmbedder(model_name="nope")
    with pytest.raises(ValueError, match="device"):
        CLIPEmbedder(device="tpu")


def test_clip_local_engine_smoke(tmp_path: Path) -> None:
    if not WEIGHTS.is_file():
        pytest.skip("CLIP ViT-B/32 weights not present")
    embedder = CLIPEmbedder(cache_dir=WEIGHTS.parent)
    info = embedder.info()
    assert info["weights_present"] is True
    assert info["embedding_dim"] == 512
    assert info["device"] == "cpu"
    assert embedder.loaded is False  # lazy

    with VisualMemoryService(
        tmp_path / "memory", embedder=embedder, match_threshold=0.20
    ) as service:
        image = solid((220, 30, 30), (64, 64))
        first = service.save(
            image,
            confidence=0.91,
            timestamp=T0,
            description="red square",
            source="clip-smoke",
            observation_id="clip-red",
        )
        second = service.save(
            solid((30, 30, 220), (64, 64)),
            confidence=0.88,
            timestamp=T0 + timedelta(minutes=1),
            description="blue square",
            source="clip-smoke",
            observation_id="clip-blue",
        )
        assert embedder.loaded is True
        assert first.embedding_model == "ViT-B/32"
        assert Path(first.image_path).is_file() and Path(second.image_path).is_file()

        # Image query for a saved image returns itself first at cosine ~1.0.
        result = service.search_by_image(image, top_k=2)
        assert result.matches[0].observation.id == "clip-red"
        assert result.matches[0].score > 0.999
        assert result.match_threshold == pytest.approx(0.20)
        assert result.note
        assert result.uncertain is False

        # Text query returns ranked observations with timestamps + confidence + note.
        text_result = service.search_by_text("a red square", top_k=2)
        assert text_result.query_type == "text"
        assert len(text_result.matches) == 2
        for match in text_result.matches:
            assert -1.0001 <= match.score <= 1.0001
            assert match.observation.timestamp is not None
            assert 0.0 <= match.observation.confidence <= 1.0
        assert text_result.note

        # Restrictive metadata filter excludes all candidates -> explicit uncertainty.
        none = service.search_by_text("red", source="other-source")
        assert none.matches == () and none.uncertain is True

        assert service.delete("clip-red") is True
        assert not Path(first.image_path).exists()
        assert service.get("clip-red") is None
        remaining = service.search_by_image(image, top_k=2)
        assert all(m.observation.id != "clip-red" for m in remaining.matches)
        assert service.delete_all() == 1
        assert service.stats()["count"] == 0
        assert json.dumps(service.stats())
