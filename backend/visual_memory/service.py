"""User-controlled visual memory service: save, search, delete, prune observations.

Design rules (Phase 7 / project architecture):
- Only explicitly saved observations are stored; there is no automatic frame capture.
- Every observation and every search match carries its timestamp and confidence, and
  search responses explicitly state uncertainty (similarity is a CLIP cosine score, not
  a calibrated probability; ``uncertain`` is raised when the best score is below the
  configured threshold).
- Images and embeddings stay on the local data disk; delete/prune/delete_all remove
  both the database row and the stored image file.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import threading
import uuid
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Self

import numpy as np
from PIL import Image, ImageOps

from ..core.config import Settings, get_settings
from .embedder import CLIPEmbedder
from .store import MemoryStore, ObservationExistsError, normalize_embedding
from .types import MemoryMatch, MemorySearchResult, Observation, ensure_utc, now_utc

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MAX_DESCRIPTION = 2000
_MAX_SOURCE = 128
_MAX_TAGS = 32
_MAX_TAG_LEN = 64
_MAX_EXTRA_BYTES = 16384
_EXT_BY_FORMAT = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "GIF": ".gif",
    "TIFF": ".tiff",
}
_SEARCH_NOTE = (
    "Matches are ranked by CLIP embedding cosine similarity, which is not a calibrated "
    "probability. Every result includes its observation timestamp and stored confidence. "
    "uncertain=true when there are no matches or the best similarity is below the "
    "configured threshold; low_similarity marks individual weak matches."
)


class VisualMemoryService:
    """Local visual memory API backed by SQLite + image files + CLIP embeddings."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        embedder: Any | None = None,
        settings: Settings | None = None,
        match_threshold: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.base_dir = Path(base_dir) if base_dir is not None else self.settings.visual_memory_dir
        self.store = MemoryStore(self.base_dir)
        self.embedder = embedder or CLIPEmbedder(
            model_name=self.settings.visual_memory_embedding_model,
            device=self.settings.visual_memory_embedding_device,
            cache_dir=self.settings.embedding_models_dir / "clip",
        )
        threshold = (
            self.settings.visual_memory_match_threshold
            if match_threshold is None
            else match_threshold
        )
        threshold = float(threshold)
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("match_threshold must be between -1 and 1")
        self.match_threshold = threshold
        self._write_lock = threading.RLock()

    # ------------------------------------------------------------------ helpers
    def _embedder_info(self) -> dict[str, Any]:
        try:
            info = self.embedder.info()
            return dict(info) if isinstance(info, dict) else {"model": str(info)}
        except Exception:  # noqa: BLE001 - metadata must never break a save
            return {"model": type(self.embedder).__name__}

    def _embedder_model_id(self) -> str:
        info = self._embedder_info()
        return str(info.get("model") or info.get("engine") or type(self.embedder).__name__)

    @staticmethod
    def _validate_confidence(confidence: Any) -> float:
        try:
            value = float(confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence must be a number between 0 and 1") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        return value

    @staticmethod
    def _validate_time(value: datetime | None, *, name: str) -> datetime | None:
        if value is None:
            return None
        if not isinstance(value, datetime):
            raise TypeError(f"{name} must be a datetime")
        return ensure_utc(value)

    @staticmethod
    def _normalize_tags(tags: Iterable[str] | str | None) -> tuple[str, ...]:
        if tags is None:
            return ()
        if isinstance(tags, str):
            tags = [tags]
        cleaned: list[str] = []
        seen: set[str] = set()
        for tag in tags:
            if not isinstance(tag, str):
                raise TypeError("tags must be strings")
            item = " ".join(tag.split())
            if not item:
                continue
            if len(item) > _MAX_TAG_LEN:
                raise ValueError(f"each tag must be at most {_MAX_TAG_LEN} characters")
            if item not in seen:
                seen.add(item)
                cleaned.append(item)
        if len(cleaned) > _MAX_TAGS:
            raise ValueError(f"at most {_MAX_TAGS} tags are allowed")
        return tuple(cleaned)

    @staticmethod
    def _prepare_image(source: Image.Image | str | Path) -> tuple[bytes, Image.Image, str, int, int]:
        """Return (stored_bytes, RGB image for embedding, extension, width, height)."""
        if isinstance(source, Image.Image):
            image = source
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("Image has no pixels")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            raw = buffer.getvalue()
            ext = ".png"
            rgb = image.convert("RGB")
            return raw, rgb, ext, width, height

        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        raw = path.read_bytes()
        if not raw:
            raise ValueError("Image file is empty")
        try:
            with Image.open(io.BytesIO(raw)) as opened:
                opened.load()
                fmt = (opened.format or "").upper()
                transposed = ImageOps.exif_transpose(opened)
                width, height = transposed.size
                rgb = transposed.convert("RGB")
        except Exception as exc:  # surface as a clear input error
            raise ValueError(f"Unsupported or corrupt image: {path}") from exc
        if width <= 0 or height <= 0:
            raise ValueError("Image has no pixels")
        ext = _EXT_BY_FORMAT.get(fmt) or path.suffix.lower() or ".img"
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
            ext = ".img"
        return raw, rgb, ext, width, height

    def _unlink_image(self, observation: Observation) -> None:
        try:
            target = Path(observation.image_path).resolve()
            images_dir = self.store.images_dir.resolve()
        except OSError:
            return
        if target.parent != images_dir:
            return
        try:
            target.unlink()
        except FileNotFoundError:
            pass

    @staticmethod
    def _filter_tags(observation: Observation, required: tuple[str, ...]) -> bool:
        return all(tag in observation.tags for tag in required)

    # ------------------------------------------------------------------ save
    def save(
        self,
        image: Image.Image | str | Path,
        *,
        confidence: float,
        timestamp: datetime | None = None,
        description: str | None = None,
        source: str | None = None,
        tags: Iterable[str] | str | None = None,
        extra: dict[str, Any] | None = None,
        observation_id: str | None = None,
    ) -> Observation:
        """Embed and persist one selected observation (explicit user action only)."""
        conf = self._validate_confidence(confidence)
        observed_at = self._validate_time(timestamp, name="timestamp") or now_utc()
        if description is not None:
            description = str(description).strip() or None
            if description is not None and len(description) > _MAX_DESCRIPTION:
                raise ValueError(f"description must be at most {_MAX_DESCRIPTION} characters")
        if source is not None:
            source = str(source).strip() or None
            if source is not None and len(source) > _MAX_SOURCE:
                raise ValueError(f"source must be at most {_MAX_SOURCE} characters")
        clean_tags = self._normalize_tags(tags)
        extra_dict = dict(extra or {})
        try:
            extra_json = json.dumps(extra_dict, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("extra must be JSON-serializable") from exc
        if len(extra_json.encode("utf-8")) > _MAX_EXTRA_BYTES:
            raise ValueError(f"extra must be at most {_MAX_EXTRA_BYTES} bytes of JSON")

        if observation_id is None:
            obs_id = uuid.uuid4().hex
        else:
            obs_id = str(observation_id).strip()
            if not _ID_RE.fullmatch(obs_id):
                raise ValueError(
                    "observation_id must be 1-64 chars of letters, digits, '_', '-', or '.'"
                )

        with self._write_lock:
            if self.store.get(obs_id) is not None:
                raise ObservationExistsError(f"Observation id already exists: {obs_id!r}")
            raw, rgb, ext, width, height = self._prepare_image(image)
            embedding = normalize_embedding(self.embedder.embed_image(rgb))
            image_file = f"{obs_id}{ext}"
            target = self.store.images_dir / image_file
            try:
                with target.open("xb") as handle:
                    handle.write(raw)
                try:
                    os.chmod(target, 0o600)
                except OSError:
                    pass
            except FileExistsError as exc:
                raise ObservationExistsError(f"Observation id already exists: {obs_id!r}") from exc
            observation = Observation(
                id=obs_id,
                timestamp=observed_at,
                confidence=conf,
                image_path=str(target.resolve()),
                description=description,
                source=source,
                tags=clean_tags,
                width=width,
                height=height,
                image_sha256=hashlib.sha256(raw).hexdigest(),
                embedding_model=self._embedder_model_id(),
                created_at=now_utc(),
                extra=extra_dict,
            )
            try:
                return self.store.add(observation, embedding, image_file=image_file)
            except Exception:
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                raise

    # ------------------------------------------------------------------ read
    def get(self, observation_id: str) -> Observation | None:
        return self.store.get(observation_id)

    def count(self) -> int:
        return self.store.count()

    def list_observations(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        tags: Iterable[str] | str | None = None,
        limit: int | None = None,
    ) -> list[Observation]:
        start = self._validate_time(start_time, name="start_time")
        end = self._validate_time(end_time, name="end_time")
        if start and end and end < start:
            raise ValueError("end_time must not be before start_time")
        if min_confidence is not None:
            min_confidence = self._validate_confidence(min_confidence)
        if limit is not None and int(limit) < 1:
            raise ValueError("limit must be >= 1")
        required_tags = self._normalize_tags(tags)
        observations = self.store.list(
            start_time=start,
            end_time=end,
            min_confidence=min_confidence,
            source=source,
            limit=None if required_tags else limit,
        )
        if required_tags:
            observations = [obs for obs in observations if self._filter_tags(obs, required_tags)]
        if limit is not None:
            observations = observations[: int(limit)]
        return observations

    def search(
        self,
        *,
        query_text: str | None = None,
        query_image: Image.Image | str | Path | None = None,
        top_k: int = 10,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        tags: Iterable[str] | str | None = None,
    ) -> MemorySearchResult:
        """Search saved observations by text or image query (embedding similarity)."""
        if (query_text is None) == (query_image is None):
            raise ValueError("Provide exactly one of query_text or query_image")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 1000:
            raise ValueError("top_k must be an integer between 1 and 1000")
        start = self._validate_time(start_time, name="start_time")
        end = self._validate_time(end_time, name="end_time")
        if start and end and end < start:
            raise ValueError("end_time must not be before start_time")
        if min_confidence is not None:
            min_confidence = self._validate_confidence(min_confidence)
        required_tags = self._normalize_tags(tags)

        query_type = "text" if query_text is not None else "image"
        clean_text: str | None = None
        query_rgb: Image.Image | None = None
        if query_text is not None:
            clean_text = " ".join(str(query_text).split())
            if not clean_text:
                raise ValueError("Query text is empty")
        else:
            _, query_rgb, _, _, _ = self._prepare_image(query_image)  # type: ignore[arg-type]

        candidates = self.store.candidates(
            start_time=start,
            end_time=end,
            min_confidence=min_confidence,
            source=source,
        )
        if required_tags:
            candidates = [
                (obs, vec) for obs, vec in candidates if self._filter_tags(obs, required_tags)
            ]
        if not candidates:
            return MemorySearchResult(
                query_type=query_type,
                matches=(),
                match_threshold=self.match_threshold,
                uncertain=True,
                note=_SEARCH_NOTE,
                best_score=None,
            )

        if query_type == "text":
            assert clean_text is not None
            query_vec = normalize_embedding(self.embedder.embed_text(clean_text))
        else:
            assert query_rgb is not None
            query_vec = normalize_embedding(self.embedder.embed_image(query_rgb))

        observations = [obs for obs, _ in candidates]
        dims = {vec.size for _, vec in candidates}
        if dims != {query_vec.size}:
            raise ValueError(
                f"Embedding dimension mismatch: query {query_vec.size}, stored {sorted(dims)}"
            )
        matrix = np.stack([vec for _, vec in candidates]).astype(np.float32, copy=False)
        scores = matrix @ query_vec
        ranked = sorted(
            range(len(candidates)),
            key=lambda i: (
                -float(scores[i]),
                -observations[i].timestamp.timestamp(),
                observations[i].id,
            ),
        )[:top_k]
        matches = tuple(
            MemoryMatch(
                observation=observations[i],
                score=float(scores[i]),
                low_similarity=bool(float(scores[i]) < self.match_threshold),
            )
            for i in ranked
        )
        best_score = float(scores[ranked[0]]) if ranked else None
        uncertain = best_score is None or best_score < self.match_threshold
        return MemorySearchResult(
            query_type=query_type,
            matches=matches,
            match_threshold=self.match_threshold,
            uncertain=uncertain,
            note=_SEARCH_NOTE,
            best_score=best_score,
        )

    def search_by_text(self, query_text: str, **kwargs: Any) -> MemorySearchResult:
        return self.search(query_text=query_text, **kwargs)

    def search_by_image(self, query_image: Image.Image | str | Path, **kwargs: Any) -> MemorySearchResult:
        return self.search(query_image=query_image, **kwargs)

    # ------------------------------------------------------------------ delete
    def delete(self, observation_id: str) -> bool:
        """Delete one observation, its embedding row, and its stored image file."""
        with self._write_lock:
            observation = self.store.delete(observation_id)
            if observation is None:
                return False
            self._unlink_image(observation)
            return True

    def delete_all(self) -> int:
        """Delete every saved observation (user 'forget everything' operation)."""
        with self._write_lock:
            observations = self.store.delete_all()
            for observation in observations:
                self._unlink_image(observation)
            # Remove any stray image files so no private image survives a wipe.
            for path in self.store.images_dir.iterdir():
                if path.is_file():
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
            return len(observations)

    def prune_before(self, cutoff: datetime) -> int:
        """Delete observations observed strictly before ``cutoff`` (UTC)."""
        cutoff_utc = self._validate_time(cutoff, name="cutoff")
        assert cutoff_utc is not None
        with self._write_lock:
            observations = self.store.delete_before(cutoff_utc)
            for observation in observations:
                self._unlink_image(observation)
            return len(observations)

    def prune_older_than(self, days: float, *, now: datetime | None = None) -> int:
        """Delete observations older than ``days`` days (retention helper)."""
        try:
            days_value = float(days)
        except (TypeError, ValueError) as exc:
            raise ValueError("days must be a non-negative number") from exc
        if not math.isfinite(days_value) or days_value < 0:
            raise ValueError("days must be a non-negative number")
        reference = self._validate_time(now, name="now") or now_utc()
        assert reference is not None
        return self.prune_before(reference - timedelta(days=days_value))

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        count = self.store.count()
        image_files = [p for p in self.store.images_dir.iterdir() if p.is_file()]
        image_bytes = sum(p.stat().st_size for p in image_files)
        db_bytes = 0
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(self.store.db_path) + suffix)
            if candidate.is_file():
                db_bytes += candidate.stat().st_size
        info = self._embedder_info()
        return {
            "service": "visual_memory",
            "count": count,
            "image_files": len(image_files),
            "image_bytes": image_bytes,
            "db_bytes": db_bytes,
            "store_dir": str(self.base_dir.resolve()),
            "embedding_model": info,
            "match_threshold": self.match_threshold,
            "uncertainty_note": _SEARCH_NOTE,
            "embedding_models_in_store": sorted(self.store.embedding_models()),
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
