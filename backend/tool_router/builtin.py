"""Built-in read-only tools for the local visual assistant (Phase 8).

All tools here are read-only over the local visual memory or the local clock. There are
no tools for shell access, arbitrary files, network requests, cloud calls, or memory
mutation/deletion (deletion stays in the explicit user-controlled memory API/UI).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from backend.visual_memory import Observation, VisualMemoryService
from backend.visual_memory.types import utc_iso

from .router import ToolRouter
from .types import JSONDict, ToolSpec


def _observation_summary(observation: Observation) -> JSONDict:
    return {
        "id": observation.id,
        "timestamp": utc_iso(observation.timestamp),
        "confidence": round(float(observation.confidence), 6),
        "description": observation.description,
        "source": observation.source,
        "tags": list(observation.tags),
        "width": observation.width,
        "height": observation.height,
        "has_image": bool(observation.image_path),
    }


def memory_search_handler(memory: VisualMemoryService) -> Callable[[JSONDict], JSONDict]:
    def handler(args: JSONDict) -> JSONDict:
        query = str(args["query"]).strip()
        top_k = int(args.get("top_k", 3))
        result = memory.search_by_text(query, top_k=top_k)
        matches = []
        for match in result.matches:
            item = _observation_summary(match.observation)
            item["score"] = round(float(match.score), 6)
            item["low_similarity"] = bool(match.low_similarity)
            matches.append(item)
        return {
            "query": query,
            "query_type": result.query_type,
            "matches": matches,
            "best_score": None if result.best_score is None else round(float(result.best_score), 6),
            "match_threshold": float(result.match_threshold),
            "uncertain": bool(result.uncertain),
            "note": result.note,
        }

    return handler


def memory_recent_handler(memory: VisualMemoryService) -> Callable[[JSONDict], JSONDict]:
    def handler(args: JSONDict) -> JSONDict:
        limit = int(args.get("limit", 5))
        observations = memory.list_observations(limit=limit)
        return {
            "limit": limit,
            "count": len(observations),
            "observations": [_observation_summary(obs) for obs in observations],
            "note": "Newest saved observations first; timestamps are UTC and confidence is model confidence.",
        }

    return handler


def memory_stats_handler(memory: VisualMemoryService) -> Callable[[JSONDict], JSONDict]:
    def handler(_args: JSONDict) -> JSONDict:
        stats = memory.stats()
        return {
            "service": stats.get("service", "visual_memory"),
            "count": stats.get("count"),
            "image_files": stats.get("image_files"),
            "image_bytes": stats.get("image_bytes"),
            "db_bytes": stats.get("db_bytes"),
            "embedding_model": stats.get("embedding_model"),
            "match_threshold": stats.get("match_threshold"),
            "uncertainty_note": stats.get("uncertainty_note"),
            "embedding_models_in_store": stats.get("embedding_models_in_store", []),
        }

    return handler


def register_builtin_tools(
    router: ToolRouter,
    *,
    memory: VisualMemoryService | None = None,
    clock: Callable[[], datetime] | None = None,
) -> ToolRouter:
    """Register the standard read-only tools on ``router``."""
    router.register(
        ToolSpec(
            name="memory_search",
            description=(
                "Search the user's locally saved visual observations using a short English "
                "text query. Returns saved observations with UTC timestamp, model confidence, "
                "cosine score, low_similarity flag, uncertain flag and an uncertainty note. "
                "This tool only searches already-saved observations."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 200,
                        "description": "Short search query (English works best with CLIP).",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "Number of matches to return (default 3).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=memory_search_handler(memory) if memory is not None else _missing_memory,
            permission="read",
        )
    )
    router.register(
        ToolSpec(
            name="memory_recent",
            description=(
                "List the most recently saved visual observations (newest first) with UTC "
                "timestamp, confidence and description. Use for 'recent photos/observations'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "How many observations to return (default 5).",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=memory_recent_handler(memory) if memory is not None else _missing_memory,
            permission="read",
        )
    )
    router.register(
        ToolSpec(
            name="memory_stats",
            description=(
                "Return local visual-memory statistics: saved observation count, image/DB "
                "sizes, embedding model and match threshold."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=memory_stats_handler(memory) if memory is not None else _missing_memory,
            permission="read",
        )
    )
    now_fn = clock or (lambda: datetime.now(UTC))
    router.register(
        ToolSpec(
            name="clock_now",
            description="Return the current local UTC time (ISO-8601).",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=lambda _args: {"utc": now_fn().astimezone(UTC).isoformat().replace("+00:00", "Z")},
            permission="read",
        )
    )
    return router


def _missing_memory(_args: JSONDict) -> Any:
    raise RuntimeError("visual memory service is not configured for this tool router")
