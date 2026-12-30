from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from backend.services import (
    JobNotCancellableError,
    JobNotFoundError,
    JobQueue,
    QueueClosedError,
    QueueFullError,
    TaskError,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
        self._lock = threading.Lock()

    def __call__(self) -> datetime:
        with self._lock:
            return self.now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.now = self.now + timedelta(seconds=seconds)


def make_queue(**kwargs) -> JobQueue:
    defaults = {
        "max_workers": 1,
        "max_pending": 8,
        "retention_s": 3600.0,
        "max_records": 100,
        "clock": FakeClock(),
    }
    defaults.update(kwargs)
    return JobQueue(**defaults)


def test_submit_wait_result_is_detached_json_copy() -> None:
    queue = make_queue()
    try:
        queue.start()
        original = {"items": [1, 2, 3], "nested": {"ok": True}}
        job = queue.submit("demo_kind", lambda: original)
        snapshot = queue.wait(job.id, timeout=5.0)
        assert snapshot["status"] == "succeeded"
        assert snapshot["result"] == original
        assert snapshot["error"] is None
        assert snapshot["queue_wait_ms"] is not None
        assert snapshot["duration_ms"] is not None
        assert snapshot["kind"] == "demo_kind"
        original["items"].append(99)
        again = queue.get(job.id)
        assert again["result"]["items"] == [1, 2, 3]
        again["result"]["items"].append(7)
        assert queue.get(job.id)["result"]["items"] == [1, 2, 3]
    finally:
        queue.shutdown()


def test_task_error_is_structured_and_internal_errors_are_redacted() -> None:
    queue = make_queue()
    try:
        def bad_input() -> dict:
            raise TaskError("invalid_image", "Uploaded file is not a supported image.", 400)

        def crash() -> dict:
            raise RuntimeError("secret internal path /home/user/private")

        def not_json() -> object:
            return object()

        j1 = queue.submit("task_a", bad_input)
        j2 = queue.submit("task_b", crash)
        j3 = queue.submit("task_c", not_json)
        s1 = queue.wait(j1.id, timeout=5.0)
        s2 = queue.wait(j2.id, timeout=5.0)
        s3 = queue.wait(j3.id, timeout=5.0)
        assert s1["status"] == "failed"
        assert s1["error"] == {
            "code": "invalid_image",
            "message": "Uploaded file is not a supported image.",
            "status_code": 400,
        }
        assert "result" not in s1
        assert s2["status"] == "failed"
        assert s2["error"]["code"] == "internal_error"
        assert s2["error"]["message"] == "Task execution failed."
        assert "secret" not in str(s2)
        assert s3["status"] == "failed"
        assert s3["error"]["code"] == "non_serializable_result"
        stats = queue.stats()
        assert stats["submitted_total"] == 3
        assert stats["failed_total"] == 3
        assert stats["succeeded_total"] == 0
    finally:
        queue.shutdown()


def test_single_worker_fifo_cancel_queued_and_running_state() -> None:
    queue = make_queue(max_workers=1, max_pending=4)
    gate = threading.Event()
    started = threading.Event()
    executed: list[str] = []

    def blocked() -> dict:
        started.set()
        assert gate.wait(timeout=5.0)
        executed.append("first")
        return {"which": "first"}

    try:
        queue.start()
        first = queue.submit("first", blocked)
        assert started.wait(timeout=5.0)
        second = queue.submit("second", lambda: executed.append("second") or {"which": "second"})
        third = queue.submit("third", lambda: executed.append("third") or {"which": "third"})
        time.sleep(0.05)
        stats = queue.stats()
        assert stats["running"] == 1
        assert stats["queued"] == 2
        assert stats["unfinished"] == 3
        assert queue.get(first.id)["status"] == "running"

        cancelled = queue.cancel(third.id)
        assert cancelled["status"] == "cancelled"
        assert cancelled["error"]["code"] == "cancelled"
        with pytest.raises(JobNotCancellableError):
            queue.cancel(first.id)
        with pytest.raises(JobNotCancellableError):
            queue.cancel(third.id)

        gate.set()
        assert queue.wait(first.id, timeout=5.0)["status"] == "succeeded"
        assert queue.wait(second.id, timeout=5.0)["status"] == "succeeded"
        assert queue.wait(third.id, timeout=5.0)["status"] == "cancelled"
        assert executed == ["first", "second"]
        stats = queue.stats()
        assert stats["submitted_total"] == 3
        assert stats["succeeded_total"] == 2
        assert stats["cancelled_total"] == 1
        assert stats["running"] == 0 and stats["queued"] == 0
    finally:
        gate.set()
        queue.shutdown()


def test_queue_full_and_submit_validation() -> None:
    queue = make_queue(max_workers=1, max_pending=2)
    gate = threading.Event()
    started = threading.Event()

    def blocked() -> dict:
        started.set()
        gate.wait(timeout=5.0)
        return {"ok": True}

    try:
        with pytest.raises(ValueError):
            queue.submit("Bad Kind", dict)
        with pytest.raises(ValueError):
            queue.submit("x", dict)
        with pytest.raises(TypeError):
            queue.submit("valid_kind", "not callable")  # type: ignore[arg-type]
        queue.start()
        first = queue.submit("first", blocked)
        assert started.wait(timeout=5.0)
        second = queue.submit("second", lambda: {"ok": 2})
        with pytest.raises(QueueFullError):
            queue.submit("third", lambda: {"ok": 3})
        assert queue.stats()["rejected_total"] == 1
        gate.set()
        assert queue.wait(first.id, timeout=5.0)["status"] == "succeeded"
        assert queue.wait(second.id, timeout=5.0)["status"] == "succeeded"
    finally:
        gate.set()
        queue.shutdown()


def test_wait_timeout_returns_current_snapshot() -> None:
    queue = make_queue()
    gate = threading.Event()
    started = threading.Event()

    def blocked() -> dict:
        started.set()
        gate.wait(timeout=5.0)
        return {"ok": True}

    try:
        queue.start()
        job = queue.submit("blocked", blocked)
        assert started.wait(timeout=5.0)
        snapshot = queue.wait(job.id, timeout=0.02)
        assert snapshot["status"] == "running"
        assert "result" not in snapshot
        gate.set()
        assert queue.wait(job.id, timeout=5.0)["status"] == "succeeded"
        with pytest.raises(JobNotFoundError):
            queue.wait("job_missing", timeout=0.01)
    finally:
        gate.set()
        queue.shutdown()


def test_list_jobs_newest_first_and_result_exclusion() -> None:
    queue = make_queue()
    try:
        queue.start()
        ids = []
        for index in range(3):
            job = queue.submit("demo", lambda index=index: {"index": index})
            ids.append(job.id)
            assert queue.wait(job.id, timeout=5.0)["status"] == "succeeded"
        listed = queue.list_jobs(limit=10, include_result=False)
        assert [row["job_id"] for row in listed] == list(reversed(ids))
        assert all("result" not in row for row in listed)
        limited = queue.list_jobs(limit=2)
        assert [row["job_id"] for row in limited] == list(reversed(ids))[:2]
        with pytest.raises(ValueError):
            queue.list_jobs(limit=0)
        with pytest.raises(JobNotFoundError):
            queue.get("job_unknown")
    finally:
        queue.shutdown()


def test_retention_and_max_records_prune_terminal_jobs() -> None:
    clock = FakeClock()
    queue = make_queue(retention_s=10.0, max_records=2, clock=clock)
    try:
        queue.start()
        jobs = []
        for index in range(3):
            job = queue.submit("demo", lambda index=index: {"index": index})
            assert queue.wait(job.id, timeout=5.0)["status"] == "succeeded"
            jobs.append(job)
        # max_records=2 drops the oldest terminal job on the next locked operation.
        assert [row["job_id"] for row in queue.list_jobs(limit=10)] == [
            jobs[2].id,
            jobs[1].id,
        ]
        with pytest.raises(JobNotFoundError):
            queue.get(jobs[0].id)
        clock.advance(11.0)
        with pytest.raises(JobNotFoundError):
            queue.get(jobs[1].id)
        clock.advance(11.0)
        with pytest.raises(JobNotFoundError):
            queue.get(jobs[2].id)
        assert queue.stats()["jobs_retained"] == 0
    finally:
        queue.shutdown()


def test_shutdown_cancels_pending_and_rejects_new_jobs() -> None:
    queue = make_queue(max_workers=1, max_pending=4)
    gate = threading.Event()
    started = threading.Event()

    def blocked() -> dict:
        started.set()
        assert gate.wait(timeout=5.0)
        return {"ok": True}

    queue.start()
    running = queue.submit("running", blocked)
    assert started.wait(timeout=5.0)
    queued = queue.submit("queued", lambda: {"never": True})
    gate.set()
    queue.shutdown(cancel_pending=True, wait=True, timeout=5.0)
    assert queue.get(running.id)["status"] == "succeeded"
    assert queue.get(queued.id)["status"] == "cancelled"
    assert queue.stats()["closed"] is True
    with pytest.raises(QueueClosedError):
        queue.submit("after", dict)
    # Idempotent shutdown.
    queue.shutdown(wait=False)
    assert queue.stats()["workers_alive"] == 0


def test_constructor_validates_arguments() -> None:
    with pytest.raises(ValueError):
        JobQueue(max_workers=0)
    with pytest.raises(ValueError):
        JobQueue(max_pending=0)
    with pytest.raises(ValueError):
        JobQueue(retention_s=0)
    with pytest.raises(ValueError):
        JobQueue(max_records=0)
