"""Service-layer errors with safe, client-visible messages (Phase 9)."""

from __future__ import annotations


class TaskError(RuntimeError):
    """A job failed with an explicit non-secret error code and HTTP status."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        self.code = str(code)
        self.message = str(message)
        self.status_code = int(status_code)
        super().__init__(f"{self.code}: {self.message}")

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "status_code": self.status_code,
        }


class QueueClosedError(RuntimeError):
    """The job queue is shutting down or already closed."""


class QueueFullError(RuntimeError):
    """The bounded queue already has the maximum number of unfinished jobs."""


class JobNotFoundError(KeyError):
    """No job with the requested id exists (or it was pruned after retention)."""


class JobNotCancellableError(RuntimeError):
    """Only queued jobs can be cancelled; running/finished jobs cannot."""

    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__(f"job cannot be cancelled in status {status!r}")


__all__ = [
    "JobNotCancellableError",
    "JobNotFoundError",
    "QueueClosedError",
    "QueueFullError",
    "TaskError",
]
