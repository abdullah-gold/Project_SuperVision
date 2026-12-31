"""Storage and retention request schemas (Phase 10)."""

from __future__ import annotations

from pydantic import Field

from .common import StrictModel


class RetentionApplyRequest(StrictModel):
    """Explicit confirmation payload for applying local retention policies."""

    confirm: bool = False
    include_visual_memory: bool = False
    confirm_visual_memory: str | None = Field(default=None, max_length=64)


__all__ = ["RetentionApplyRequest"]
