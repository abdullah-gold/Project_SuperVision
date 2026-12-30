"""In-memory sliding-window rate limiter for protected routes (Phase 9).

Limits are per client address and intentionally simple: no external store, bounded
memory per key (at most ``limit`` timestamps are kept), and thread-safe for use from
HTTP middleware and WebSocket handlers. A limit <= 0 disables limiting.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """Allow at most ``limit`` events per ``window_s`` seconds for each key."""

    def __init__(
        self,
        limit: int,
        window_s: float = 60.0,
        *,
        clock: Callable[[], float] | None = None,
        max_keys: int = 1024,
    ) -> None:
        self.limit = int(limit)
        self.window_s = float(window_s)
        if self.window_s <= 0:
            raise ValueError("window_s must be positive")
        if int(max_keys) < 1:
            raise ValueError("max_keys must be >= 1")
        self.max_keys = int(max_keys)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}
        self._rejected = 0

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def check(self, key: str) -> tuple[bool, float]:
        """Record an attempt for ``key``.

        Returns ``(allowed, retry_after_s)``. When rejected, no new timestamp is added
        and ``retry_after_s`` is the seconds until the oldest event leaves the window.
        """
        if not self.enabled:
            return True, 0.0
        now = self._clock()
        with self._lock:
            self._evict_stale_locked(now)
            bucket = self._events.get(key)
            if bucket is None:
                if len(self._events) >= self.max_keys:
                    # Drop the oldest key (dict preserves insertion order).
                    oldest = next(iter(self._events))
                    self._events.pop(oldest, None)
                bucket = deque()
                self._events[key] = bucket
            cutoff = now - self.window_s
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                self._rejected += 1
                wait = max(0.0, bucket[0] + self.window_s - now)
                return False, wait
            bucket.append(now)
            return True, 0.0

    def _evict_stale_locked(self, now: float) -> None:
        cutoff = now - self.window_s
        stale = [key for key, bucket in self._events.items() if not bucket or bucket[-1] <= cutoff]
        for key in stale:
            self._events.pop(key, None)

    def stats(self) -> dict[str, object]:
        with self._lock:
            self._evict_stale_locked(self._clock())
            return {
                "enabled": self.enabled,
                "limit": self.limit,
                "window_s": self.window_s,
                "active_keys": len(self._events),
                "rejected_total": self._rejected,
            }

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            self._rejected = 0


__all__ = ["SlidingWindowRateLimiter"]
