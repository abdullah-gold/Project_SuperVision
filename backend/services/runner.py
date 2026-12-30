"""Helpers to submit jobs and await results without blocking the event loop (Phase 9)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from .errors import JobNotCancellableError, JobNotFoundError, TaskError
from .queue import JobQueue


async def submit_and_wait(
    queue: JobQueue,
    kind: str,
    func: Callable[[], Any],
    *,
    timeout_s: float,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Submit a job and wait for completion in a thread, returning its final snapshot.

    A request that exceeds ``timeout_s`` returns a ``TaskError`` with status 504. If the
    job is still queued it is cancelled; a running job is allowed to finish in the
    background (its result stays inspectable via the jobs API until retention expires).
    """
    job = queue.submit(kind, func, meta=meta)
    snapshot = await asyncio.to_thread(queue.wait, job.id, timeout_s)
    if snapshot.get("status") in ("queued", "running"):
        try:
            queue.cancel(job.id)
        except (JobNotCancellableError, JobNotFoundError):
            pass
        raise TaskError(
            "timeout",
            "Task did not finish before the request timeout.",
            status_code=504,
        )
    return snapshot


__all__ = ["submit_and_wait"]
