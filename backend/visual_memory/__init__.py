"""User-controlled visual memory (Phase 7): save/search/delete selected observations."""

from .embedder import CLIPEmbedder, EmbeddingModelNotFound
from .service import VisualMemoryService
from .store import ObservationExistsError
from .types import MemoryMatch, MemorySearchResult, Observation

__all__ = [
    "CLIPEmbedder",
    "EmbeddingModelNotFound",
    "MemoryMatch",
    "MemorySearchResult",
    "Observation",
    "ObservationExistsError",
    "VisualMemoryService",
]
