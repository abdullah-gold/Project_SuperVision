"""Process/host/GPU monitoring for the local server (Phase 9).

All values are measured locally with psutil and, when enabled, a short-timeout
``nvidia-smi`` subprocess. ``nvidia-smi`` is cached briefly so monitoring polls do not
spawn a process per request. Nothing here imports torch or loads models.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psutil

from backend.core.config import PROJECT_ROOT

logger = logging.getLogger("supervision.monitor")


def _iso_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


class Monitor:
    """Thread-safe request counters + on-demand system snapshots."""

    def __init__(
        self,
        settings: Any,
        *,
        gpu_runner: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._settings = settings
        self._started_mono = time.monotonic()
        self._started_at = datetime.now(UTC)
        self._lock = threading.Lock()
        self._process = psutil.Process()
        self._total_requests = 0
        self._in_flight = 0
        self._status_counts: dict[str, int] = {}
        self._latency_ms_sum = 0.0
        self._max_latency_ms = 0.0
        self._ws_connections = 0
        self._ws_connections_total = 0
        self._ws_messages = 0
        self._gpu_cache: tuple[float, dict[str, Any]] | None = None
        self._gpu_runner = gpu_runner or self._run_nvidia_smi
        # Prime psutil's non-blocking cpu_percent counters (best effort).
        with contextlib.suppress(Exception):
            self._process.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None)

    # ------------------------------------------------------------------ counters
    def request_started(self) -> None:
        with self._lock:
            self._total_requests += 1
            self._in_flight += 1

    def request_finished(self, status_code: int, duration_ms: float) -> None:
        bucket = f"{int(status_code) // 100}xx"
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._status_counts[bucket] = self._status_counts.get(bucket, 0) + 1
            self._latency_ms_sum += max(0.0, float(duration_ms))
            self._max_latency_ms = max(self._max_latency_ms, float(duration_ms))

    def ws_opened(self) -> None:
        with self._lock:
            self._ws_connections += 1
            self._ws_connections_total += 1

    def ws_closed(self) -> None:
        with self._lock:
            self._ws_connections = max(0, self._ws_connections - 1)

    def ws_message(self) -> None:
        with self._lock:
            self._ws_messages += 1

    @property
    def ws_connections(self) -> int:
        with self._lock:
            return self._ws_connections

    @property
    def uptime_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_mono)

    # ------------------------------------------------------------------ GPU
    def _run_nvidia_smi(self) -> dict[str, Any]:
        try:
            completed = subprocess.run(
                [
                    "/usr/bin/nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
        except FileNotFoundError:
            return {"available": False, "reason": "nvidia_smi_unavailable"}
        except subprocess.TimeoutExpired:
            return {"available": False, "reason": "nvidia_smi_timeout"}
        except Exception:  # noqa: BLE001 - monitoring must never raise
            return {"available": False, "reason": "nvidia_smi_error"}
        if completed.returncode != 0 or not completed.stdout.strip():
            return {"available": False, "reason": "nvidia_smi_error"}
        line = completed.stdout.strip().splitlines()[0]
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            return {"available": False, "reason": "nvidia_smi_parse_error"}
        try:
            return {
                "available": True,
                "name": parts[0],
                "memory_used_mb": _round(float(parts[1]), 1),
                "memory_total_mb": _round(float(parts[2]), 1),
                "utilization_percent": _round(float(parts[3]), 1),
            }
        except ValueError:
            return {"available": False, "reason": "nvidia_smi_parse_error"}

    def gpu_info(self) -> dict[str, Any]:
        if not bool(getattr(self._settings, "monitor_gpu_enabled", True)):
            return {"enabled": False, "available": False}
        cache_s = float(getattr(self._settings, "gpu_monitor_cache_s", 2.0))
        now = time.monotonic()
        if self._gpu_cache is not None:
            cached_at, payload = self._gpu_cache
            if now - cached_at <= cache_s:
                return dict(payload)
        try:
            payload = dict(self._gpu_runner() or {})
        except Exception:  # noqa: BLE001 - injectable runner must not crash monitoring
            payload = {"available": False, "reason": "nvidia_smi_error"}
        payload.setdefault("enabled", True)
        self._gpu_cache = (now, payload)
        return dict(payload)

    # ------------------------------------------------------------------ snapshot
    def snapshot(self, *, queue_stats: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            total = self._total_requests
            in_flight = self._in_flight
            status_counts = dict(self._status_counts)
            avg_latency = self._latency_ms_sum / total if total else 0.0
            max_latency = self._max_latency_ms
            ws_connections = self._ws_connections
            ws_connections_total = self._ws_connections_total
            ws_messages = self._ws_messages
            started_at = self._started_at

        try:
            system_cpu = _round(psutil.cpu_percent(interval=None), 1)
            process_cpu = _round(self._process.cpu_percent(interval=None), 1)
            vm = psutil.virtual_memory()
            memory = {
                "total_mb": _round(vm.total / (1024 * 1024), 1),
                "available_mb": _round(vm.available / (1024 * 1024), 1),
                "used_percent": _round(vm.percent, 1),
            }
        except Exception:  # noqa: BLE001
            system_cpu = None
            process_cpu = None
            memory = {}
        try:
            load_avg = [round(value, 2) for value in os.getloadavg()]
        except (OSError, AttributeError):
            load_avg = []
        try:
            process_info = self._process.memory_info()
            process = {
                "pid": self._process.pid,
                "rss_mb": _round(process_info.rss / (1024 * 1024), 1),
                "cpu_percent": process_cpu,
                "threads": self._process.num_threads(),
            }
        except Exception:  # noqa: BLE001
            process = {"pid": os.getpid(), "rss_mb": None, "cpu_percent": process_cpu, "threads": None}

        data_dir = getattr(self._settings, "data_dir", PROJECT_ROOT)
        disk_path = data_dir if getattr(data_dir, "exists", lambda: False)() else PROJECT_ROOT
        try:
            usage = shutil.disk_usage(disk_path)
            disk = {
                "path": str(disk_path),
                "total_gb": _round(usage.total / (1024**3), 2),
                "free_gb": _round(usage.free / (1024**3), 2),
                "used_percent": _round((usage.used / usage.total) * 100.0, 1)
                if usage.total
                else 0.0,
            }
        except OSError:
            disk = {"path": str(disk_path), "error": "unavailable"}

        payload: dict[str, Any] = {
            "timestamp": _iso_now(),
            "started_at": started_at.isoformat().replace("+00:00", "Z"),
            "uptime_s": _round(self.uptime_s, 3),
            "requests": {
                "total": total,
                "in_flight": in_flight,
                "by_status_class": status_counts,
                "avg_latency_ms": _round(avg_latency, 3),
                "max_latency_ms": _round(max_latency, 3),
            },
            "websocket": {
                "connections": ws_connections,
                "connections_total": ws_connections_total,
                "messages": ws_messages,
            },
            "process": process,
            "system": {
                "cpu_percent": system_cpu,
                "cpu_count": psutil.cpu_count(),
                "load_avg": load_avg,
                "memory": memory,
            },
            "disk": disk,
            "gpu": self.gpu_info(),
            "queue": dict(queue_stats),
            "monotonic_age_s": _round(now - self._started_mono, 3),
        }
        if extra:
            payload.update(extra)
        return payload

    def stats(self) -> dict[str, Any]:
        """Counters only (cheap; no psutil/GPU calls)."""
        with self._lock:
            return {
                "total_requests": self._total_requests,
                "in_flight": self._in_flight,
                "by_status_class": dict(self._status_counts),
                "ws_connections": self._ws_connections,
                "ws_connections_total": self._ws_connections_total,
                "ws_messages": self._ws_messages,
            }


__all__ = ["Monitor"]
