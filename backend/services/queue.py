"""Bounded background job queue for isolated inference (Phase 9/10).

Request handlers never run heavy models on the event loop. They submit a callable to this
queue and either await its result with ``asyncio.to_thread(queue.wait, ...)`` or return a
202 job handle. Workers are plain daemon threads (named ``sv-job-N``), bounded by
``max_workers`` and ``max_pending`` so the server cannot be flooded into GPU/RAM
overcommit. Live job state stays in memory; Phase 10 adds an optional persistence callback
so sanitized snapshots survive restarts. Persistence failures are logged and never break
job execution.
"""

from __future__ import annotations

import copy
import json
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .errors import (
    JobNotCancellableError,
    JobNotFoundError,
    QueueClosedError,
    QueueFullError,
    TaskError,
)

logger = logging.getLogger("supervision.queue")

KIND_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
MAX_RESULT_BYTES = 24 * 1024 * 1024
MAX_ERROR_CHARS = 300
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
PersistenceCallback = Callable[[dict[str, Any]], None]


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _json_safe_result(value: Any) -> Any:
    """Validate that a task result is finite JSON and return a detached copy."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TaskError(
            "non_serializable_result",
            "Job result is not JSON-serializable.",
            status_code=500,
        ) from exc
    if len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
        raise TaskError(
            "result_too_large",
            "Job result exceeds the in-memory limit.",
            status_code=500,
        )
    return copy.deepcopy(json.loads(encoded))


@dataclass
class Job:
    """Mutable job record; all mutation happens while holding ``JobQueue._lock``."""

    id: str
    kind: str
    func: Callable[[], Any]
    created_at: datetime
    meta: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: Any = None
    error: dict[str, Any] | None = None
    done: threading.Event = field(default_factory=threading.Event, repr=False)

    def snapshot(self, *, include_result: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": _iso(self.created_at),
            "started_at": _iso(self.started_at),
            "finished_at": _iso(self.finished_at),
            "queue_wait_ms": (
                round((self.started_at - self.created_at).total_seconds() * 1000.0, 3)
                if self.started_at is not None
                else None
            ),
            "duration_ms": (
                round((self.finished_at - self.started_at).total_seconds() * 1000.0, 3)
                if self.started_at is not None and self.finished_at is not None
                else None
            ),
        }
        if include_result and self.status == "succeeded":
            payload["result"] = copy.deepcopy(self.result)
        payload["error"] = copy.deepcopy(self.error) if self.error is not None else None
        if self.meta:
            payload["meta"] = copy.deepcopy(self.meta)
        return payload


class JobQueue:
    """Bounded FIFO job queue with worker threads, status snapshots and cancellation."""

    def __init__(
        self,
        *,
        max_workers: int = 1,
        max_pending: int = 16,
        retention_s: float = 3600.0,
        max_records: int = 1000,
        clock: Callable[[], datetime] | None = None,
        persistence: PersistenceCallback | None = None,
    ) -> None:
        if int(max_workers) < 1:
            raise ValueError("max_workers must be >= 1")
        if int(max_pending) < 1:
            raise ValueError("max_pending must be >= 1")
        if float(retention_s) <= 0:
            raise ValueError("retention_s must be positive")
        if int(max_records) < 1:
            raise ValueError("max_records must be >= 1")
        self.max_workers = int(max_workers)
        self.max_pending = int(max_pending)
        self.retention_s = float(retention_s)
        self.max_records = int(max_records)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._persistence: PersistenceCallback | None = persistence
        self._lock = threading.RLock()
        self._queue: queue.Queue[Job | None] = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._workers: list[threading.Thread] = []
        self._started = False
        self._closed = False
        self._queued = 0
        self._running = 0
        self._submitted_total = 0
        self._succeeded_total = 0
        self._failed_total = 0
        self._cancelled_total = 0
        self._rejected_total = 0
        self._completed_events = 0

    # ------------------------------------------------------------------ persistence
    def set_persistence(self, callback: PersistenceCallback | None) -> None:
        """Attach/detach a snapshot persistence hook (called under the queue lock)."""
        with self._lock:
            self._persistence = callback

    def _persist_locked(self, job: Job) -> None:
        callback = self._persistence
        if callback is None:
            return
        try:
            callback(job.snapshot(include_result=True))
        except Exception as exc:  # noqa: BLE001 - persistence must never break job execution
            logger.warning(
                "job_persist_failed job_id=%s kind=%s error_type=%s",
                job.id,
                job.kind,
                type(exc).__name__,
            )

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            self._ensure_workers_locked()

    def _ensure_workers_locked(self) -> None:
        if self._closed:
            raise QueueClosedError("job queue is closed")
        if self._started:
            return
        self._started = True
        for index in range(self.max_workers):
            thread = threading.Thread(
                target=self._worker,
                name=f"sv-job-{index + 1}",
                daemon=True,
            )
            self._workers.append(thread)
            thread.start()

    def shutdown(
        self,
        *,
        cancel_pending: bool = True,
        wait: bool = True,
        timeout: float = 5.0,
    ) -> None:
        with self._lock:
            if self._closed:
                workers = list(self._workers)
            else:
                self._closed = True
                if cancel_pending:
                    now = self._clock()
                    for job in self._jobs.values():
                        if job.status == "queued":
                            job.status = "cancelled"
                            job.finished_at = now
                            job.error = {
                                "code": "cancelled",
                                "message": "Job cancelled during server shutdown.",
                                "status_code": 409,
                            }
                            self._queued = max(0, self._queued - 1)
                            self._cancelled_total += 1
                            self._persist_locked(job)
                            job.done.set()
                for _ in self._workers:
                    self._queue.put(None)
                workers = list(self._workers)
        if wait:
            deadline = time.monotonic() + max(0.0, float(timeout))
            for thread in workers:
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)

    # ------------------------------------------------------------------ worker
    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                with self._lock:
                    if job.status != "queued":
                        continue
                    job.status = "running"
                    job.started_at = self._clock()
                    self._queued = max(0, self._queued - 1)
                    self._running += 1
                    self._persist_locked(job)
                try:
                    raw_result = job.func()
                    result = _json_safe_result(raw_result)
                    with self._lock:
                        job.result = result
                        job.status = "succeeded"
                        self._succeeded_total += 1
                except TaskError as exc:
                    safe = {
                        "code": exc.code,
                        "message": exc.message[:MAX_ERROR_CHARS],
                        "status_code": exc.status_code,
                    }
                    with self._lock:
                        job.error = safe
                        job.status = "failed"
                        self._failed_total += 1
                except Exception as exc:  # noqa: BLE001 - never leak exception text to clients
                    logger.warning(
                        "job_failed kind=%s code=internal_error error_type=%s",
                        job.kind,
                        type(exc).__name__,
                    )
                    with self._lock:
                        job.error = {
                            "code": "internal_error",
                            "message": "Task execution failed.",
                            "status_code": 500,
                        }
                        job.status = "failed"
                        self._failed_total += 1
                finally:
                    with self._lock:
                        job.finished_at = self._clock()
                        self._running = max(0, self._running - 1)
                        self._completed_events += 1
                        self._persist_locked(job)
                        job.done.set()
                        self._prune_locked()
            finally:
                self._queue.task_done()

    # ------------------------------------------------------------------ submit / inspect
    def submit(
        self,
        kind: str,
        func: Callable[[], Any],
        *,
        meta: dict[str, Any] | None = None,
    ) -> Job:
        if not isinstance(kind, str) or not KIND_RE.fullmatch(kind):
            raise ValueError("kind must be 2-41 chars: lowercase letters, digits, underscore")
        if not callable(func):
            raise TypeError("func must be callable")
        with self._lock:
            if self._closed:
                raise QueueClosedError("job queue is closed")
            self._prune_locked()
            if self._queued + self._running >= self.max_pending:
                self._rejected_total += 1
                raise QueueFullError(
                    f"queue is full (max_pending={self.max_pending}); retry later"
                )
            self._ensure_workers_locked()
            now = self._clock()
            job_id = f"job_{uuid.uuid4().hex[:24]}"
            job = Job(
                id=job_id,
                kind=kind,
                func=func,
                created_at=now,
                meta=dict(meta or {}),
            )
            self._jobs[job_id] = job
            self._queued += 1
            self._submitted_total += 1
            self._prune_locked()
            self._persist_locked(job)
            self._queue.put(job)
            return job

    def get(self, job_id: str, *, include_result: bool = True) -> dict[str, Any]:
        with self._lock:
            self._prune_locked()
            job = self._jobs.get(str(job_id))
            if job is None:
                raise JobNotFoundError(job_id)
            return job.snapshot(include_result=include_result)

    def wait(self, job_id: str, timeout: float | None = None) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(str(job_id))
            if job is None:
                raise JobNotFoundError(job_id)
            done = job.done
        done.wait(timeout=timeout)
        with self._lock:
            current = self._jobs.get(str(job_id))
            if current is None:
                raise JobNotFoundError(job_id)
            return current.snapshot(include_result=True)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(str(job_id))
            if job is None:
                raise JobNotFoundError(job_id)
            if job.status != "queued":
                raise JobNotCancellableError(job.status)
            job.status = "cancelled"
            job.finished_at = self._clock()
            job.error = {
                "code": "cancelled",
                "message": "Job cancelled before it started.",
                "status_code": 409,
            }
            self._queued = max(0, self._queued - 1)
            self._cancelled_total += 1
            self._persist_locked(job)
            job.done.set()
            self._prune_locked()
            return job.snapshot(include_result=False)

    def list_jobs(self, *, limit: int = 50, include_result: bool = False) -> list[dict[str, Any]]:
        if int(limit) < 1:
            raise ValueError("limit must be >= 1")
        limit = min(int(limit), 500)
        with self._lock:
            self._prune_locked()
            jobs = list(self._jobs.values())[-limit:][::-1]
            return [job.snapshot(include_result=include_result) for job in jobs]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked()
            oldest = None
            for job in self._jobs.values():
                if job.status == "queued":
                    oldest = round((self._clock() - job.created_at).total_seconds(), 3)
                    break
            return {
                "max_workers": self.max_workers,
                "max_pending": self.max_pending,
                "workers_started": len(self._workers),
                "workers_alive": sum(1 for thread in self._workers if thread.is_alive()),
                "closed": self._closed,
                "queued": self._queued,
                "running": self._running,
                "unfinished": self._queued + self._running,
                "jobs_retained": len(self._jobs),
                "submitted_total": self._submitted_total,
                "succeeded_total": self._succeeded_total,
                "failed_total": self._failed_total,
                "cancelled_total": self._cancelled_total,
                "rejected_total": self._rejected_total,
                "oldest_queued_age_s": oldest,
            }

    # ------------------------------------------------------------------ retention
    def _prune_locked(self) -> None:
        now = self._clock()
        expired: list[str] = []
        for job_id, job in self._jobs.items():
            if (
                job.status in TERMINAL_STATUSES
                and job.finished_at is not None
                and (now - job.finished_at).total_seconds() > self.retention_s
            ):
                expired.append(job_id)
        for job_id in expired:
            self._jobs.pop(job_id, None)
        # Hard cap on retained records: drop oldest terminal jobs first.
        overflow = len(self._jobs) - self.max_records
        if overflow > 0:
            removable = [
                job_id
                for job_id, job in self._jobs.items()
                if job.status in TERMINAL_STATUSES
            ]
            for job_id in removable[:overflow]:
                self._jobs.pop(job_id, None)


__all__ = [
    "JOB_STATUSES",
    "MAX_RESULT_BYTES",
    "TERMINAL_STATUSES",
    "Job",
    "JobQueue",
]
