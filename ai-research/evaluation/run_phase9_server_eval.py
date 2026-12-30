#!/usr/bin/env python3
"""Phase 9 live backend-server evaluation (real uvicorn, real local models, loopback only).

Launches real ``uvicorn backend.main:app`` processes on 127.0.0.1 with an isolated
evaluation data directory under ``/mnt/supervision-ai/experiments/phase9/`` (models are
symlinked read-only from ``/mnt/supervision-ai/models``; the real user visual-memory
store is never opened or created) and drives the deployed API with real HTTP and
WebSocket clients.

Measured live:

  - public /health + OpenAPI; bearer / X-API-Token auth; missing/wrong/malformed token
    rejection; loopback-only no-token development mode; request-ID header
  - baseline lazy loading (no memory/brain/OCR/ASR/TTS instantiated before workload)
  - bounded job queue: running/queued states, queue-full 429, queued-job cancellation,
    job list/detail/unknown/bad-id/cancel-finished 409
  - real local OCR (EasyOCR bn+en), ASR (Bangla Zipformer INT8 CPU on an existing
    FLEURS Bengali test clip) and TTS (Shobdo Voice v2 Pro INT8 CPU) through async jobs
  - real local visual-memory save/list/filter/get/text-search/image-search/delete/
    delete-all via the REST API with CLIP ViT-B/32 on CPU
  - real local AI brain chat: quick replies, fresh/missing visual-context honesty,
    unsafe refusal, local Ollama ``qwen3.5:0.8b`` general chat, multi-turn recall and
    English/Bengali memory search; deterministic routes must make no LLM call
  - WebSocket /ws/chat: handshake auth via header/query, hello/ping/pong/status/
    heartbeat, visual chat reply, error cases, oversized-message close 1009
  - monitoring: psutil + real nvidia-smi snapshots, request counters, GPU cache,
    queue/WebSocket counters, server-process RSS sampler
  - secondary lightweight servers for rate limiting (6th request 429, health exempt),
    upload/body-size caps (413) and no-token loopback dev mode
  - secrets hygiene (token never written to artifacts/logs), real-user-store unchanged,
    local Ollama model unloaded at teardown

Examples:
    uv run python ai-research/evaluation/run_phase9_server_eval.py --out-dir \
        /mnt/supervision-ai/experiments/phase9
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil
import soundfile as sf
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.asr.text import char_error_rate as asr_cer
from backend.asr.text import word_error_rate as asr_wer
from backend.core.config import Settings
from backend.ocr.text import char_error_rate as ocr_cer

DATASETS_ROOT = Path("/mnt/supervision-ai/datasets")
MODELS_ROOT = Path("/mnt/supervision-ai/models")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
OLLAMA_BASE = "http://127.0.0.1:11434"
LLM_MODEL = "qwen3.5:0.8b"
OUT_DEFAULT = Path("/mnt/supervision-ai/experiments/phase9")
SCRIPT_VERSION = "phase9-server-eval-v1"
TERMINAL = {"succeeded", "failed", "cancelled"}

EXPECTED_OPENAPI_PATHS = {
    "/health",
    "/api/v1/status",
    "/api/v1/monitor",
    "/api/v1/brain/info",
    "/api/v1/chat",
    "/api/v1/memory/stats",
    "/api/v1/memory/observations",
    "/api/v1/memory/observations/{observation_id}",
    "/api/v1/memory/search",
    "/api/v1/memory/search/image",
    "/api/v1/memory/delete-all",
    "/api/v1/memory/prune",
    "/api/v1/ocr",
    "/api/v1/asr",
    "/api/v1/tts",
    "/api/v1/jobs",
    "/api/v1/jobs/{job_id}",
}
WHITELISTED_TOOLS = {"clock_now", "memory_recent", "memory_search", "memory_stats"}

TTS_TEXT = "হ্যালো, আমি সুপার ভিশন এআই। এখন আমি আপনার সাথে বাংলায় কথা বলছি।"


# --------------------------------------------------------------------------- utilities
def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * pct
    lower = int(np.floor(rank))
    upper = int(np.ceil(rank))
    if lower == upper:
        return round(ordered[lower], 3)
    weight = rank - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def latency_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean_ms": round(statistics.fmean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": percentile(values, 0.95),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def summarize_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_category.setdefault(row["category"], {"total": 0, "ok": 0, "failed": 0})
        bucket["total"] += 1
        bucket["ok" if row["ok"] else "failed"] += 1
    ok = sum(1 for row in rows if row["ok"])
    return {
        "total": len(rows),
        "ok": ok,
        "failed": len(rows) - ok,
        "by_category": dict(sorted(by_category.items())),
    }


def summarize_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        group = row.get("latency_group")
        if group and row.get("latency_ms") is not None:
            groups.setdefault(str(group), []).append(float(row["latency_ms"]))
    return {name: latency_summary(values) for name, values in sorted(groups.items())}


def summarize_async_jobs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    jobs: dict[str, dict[str, int]] = {}
    counts = {"succeeded": 0, "failed": 0, "cancelled": 0, "total": 0}
    for row in rows:
        observed = row.get("observed") or {}
        if not observed.get("job_record"):
            continue
        kind = str(observed.get("job_kind") or "unknown")
        status = str(observed.get("job_status") or "unknown")
        bucket = jobs.setdefault(kind, {"total": 0, "succeeded": 0, "failed": 0, "cancelled": 0})
        bucket["total"] += 1
        if status in bucket:
            bucket[status] += 1
            counts[status] += 1
        counts["total"] += 1
    return {"by_kind": dict(sorted(jobs.items())), "counts": counts}


def safe_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def error_detail(body: Any) -> dict[str, Any]:
    if isinstance(body, dict) and isinstance(body.get("detail"), dict):
        return body["detail"]
    return {}


def token_absent(response: httpx.Response, token: str) -> bool:
    if not token:
        return True
    return token not in response.text


def has_path_leak(text: str) -> bool:
    return any(marker in str(text) for marker in ("/mnt/", "/home/", "/tmp/", "C:\\"))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fingerprint_store(path: Path) -> dict[str, Any]:
    """Directory fingerprint using metadata only (never opens a file)."""
    if not path.exists():
        return {"exists": False, "entries": 0, "sha256": sha256_text("absent")}
    entries: list[list[Any]] = []
    try:
        for item in sorted(path.rglob("*")):
            if item.is_file():
                stat = item.stat()
                entries.append([str(item.relative_to(path)), stat.st_size, stat.st_mtime_ns])
            elif item.is_dir():
                entries.append([str(item.relative_to(path)) + "/", 0, 0])
    except OSError as exc:
        return {"exists": True, "error": type(exc).__name__}
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return {"exists": True, "entries": len(entries), "sha256": sha256_text(payload)}


def package_versions() -> dict[str, str | None]:
    names = [
        "fastapi", "uvicorn", "starlette", "pydantic", "pydantic-settings",
        "httpx", "websockets", "psutil", "soundfile", "numpy", "python-multipart",
        "torch",
    ]
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_hash() -> str:
    digest = hashlib.sha256()
    files = sorted(PROJECT_ROOT.glob("backend/**/*.py"))
    files.append(PROJECT_ROOT / "pyproject.toml")
    for path in files:
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.strip() or None if result.returncode == 0 else None
    except Exception:  # noqa: BLE001 - optional metadata
        return None


def fetch_ollama_model_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "base_url": OLLAMA_BASE,
        "model": LLM_MODEL,
        "available": False,
        "local_only": True,
        "cloud_models_allowed": False,
    }
    try:
        with httpx.Client(base_url=OLLAMA_BASE, trust_env=False, timeout=5.0) as client:
            response = client.get("/api/tags")
            if response.status_code != 200:
                info["error"] = f"http_{response.status_code}"
                return info
            models = response.json().get("models", [])
            match = next(
                (m for m in models if m.get("name") == LLM_MODEL or m.get("model") == LLM_MODEL),
                None,
            )
            if match is None:
                info["error"] = "model_not_found"
                return info
            info.update(
                {
                    "available": True,
                    "digest": match.get("digest"),
                    "size_bytes": match.get("size"),
                    "details": match.get("details"),
                    "capabilities": match.get("capabilities"),
                }
            )
    except Exception as exc:  # noqa: BLE001 - report local Ollama availability honestly
        info["error"] = type(exc).__name__
    return info


def ollama_loaded_models() -> list[str]:
    try:
        with httpx.Client(base_url=OLLAMA_BASE, trust_env=False, timeout=5.0) as client:
            response = client.get("/api/ps")
            if response.status_code != 200:
                return []
            return [str(item.get("name") or item.get("model")) for item in response.json().get("models", [])]
    except Exception:  # noqa: BLE001 - diagnostic
        return []


def unload_ollama_model() -> dict[str, Any]:
    before = ollama_loaded_models()
    status = None
    try:
        with httpx.Client(base_url=OLLAMA_BASE, trust_env=False, timeout=20.0) as client:
            response = client.post("/api/generate", json={"model": LLM_MODEL, "keep_alive": 0})
            status = response.status_code
    except Exception as exc:  # noqa: BLE001 - diagnostic
        status = type(exc).__name__
    # Ollama may take a moment to release memory after keep_alive=0.
    after: list[str] = []
    for _ in range(20):
        after = ollama_loaded_models()
        if not after:
            break
        time.sleep(0.25)
    return {"before": before, "unload_status": status, "after": after, "empty_after": not after}


# --------------------------------------------------------------------------- settings/env
def main_env(port: int, data_dir: Path, token: str) -> dict[str, str]:
    return {
        "SUPERVISION_DATA_DIR": str(data_dir),
        "SUPERVISION_ENVIRONMENT": "evaluation",
        "SUPERVISION_HOST": "127.0.0.1",
        "SUPERVISION_PORT": str(port),
        "SUPERVISION_API_TOKEN": token,
        "SUPERVISION_MAX_UPLOAD_MB": "20",
        "SUPERVISION_QUEUE_WORKERS": "1",
        "SUPERVISION_QUEUE_MAX_PENDING": "2",
        "SUPERVISION_REQUEST_TIMEOUT_S": "180",
        "SUPERVISION_JOB_RETENTION_S": "3600",
        "SUPERVISION_WS_HEARTBEAT_S": "1.0",
        "SUPERVISION_WS_MAX_MESSAGE_BYTES": "4096",
        "SUPERVISION_MONITOR_GPU_ENABLED": "true",
        "SUPERVISION_GPU_MONITOR_CACHE_S": "2.0",
        "SUPERVISION_RATE_LIMIT_PER_MINUTE": "1000",
        "SUPERVISION_OCR_ENGINE": "easyocr",
        "SUPERVISION_OCR_LANGUAGE": "bn+en",
        "SUPERVISION_OCR_MAX_SIDE": "1280",
        "SUPERVISION_OCR_GPU": "false",
        "SUPERVISION_OCR_CLOUD_ENABLED": "false",
        "SUPERVISION_ASR_ENGINE": "bangla_zipformer",
        "SUPERVISION_ASR_LANGUAGE": "bn",
        "SUPERVISION_ASR_MAX_AUDIO_S": "60",
        "SUPERVISION_ASR_CLOUD_ENABLED": "false",
        "SUPERVISION_TTS_ENGINE": "shobdo_voice",
        "SUPERVISION_TTS_LANGUAGE": "bn",
        "SUPERVISION_TTS_VOICE": "",
        "SUPERVISION_TTS_CLOUD_ENABLED": "false",
        "SUPERVISION_VISUAL_MEMORY_EMBEDDING_MODEL": "ViT-B/32",
        "SUPERVISION_VISUAL_MEMORY_EMBEDDING_DEVICE": "cpu",
        "SUPERVISION_VISUAL_MEMORY_MATCH_THRESHOLD": "0.20",
        "SUPERVISION_LLM_MODEL": LLM_MODEL,
        "SUPERVISION_LLM_BASE_URL": OLLAMA_BASE,
        "SUPERVISION_LLM_TIMEOUT_S": "120",
        "SUPERVISION_LLM_TEMPERATURE": "0.2",
        "SUPERVISION_LLM_MAX_TOKENS": "256",
        "SUPERVISION_LLM_CONTEXT_TOKENS": "4096",
        "SUPERVISION_LLM_SEED": "42",
        "SUPERVISION_LLM_TOP_K": "3",
        "SUPERVISION_LLM_MAX_PROMPT_TOKENS": "1536",
        "SUPERVISION_LLM_VISUAL_TTL_S": "300",
        "SUPERVISION_BRAIN_MAX_HISTORY_TURNS": "40",
    }


def guard_env(port: int, data_dir: Path, token: str) -> dict[str, str]:
    env = main_env(port, data_dir, token)
    env.update(
        {
            "SUPERVISION_MAX_UPLOAD_MB": "1",
            "SUPERVISION_RATE_LIMIT_PER_MINUTE": "5",
            "SUPERVISION_MONITOR_GPU_ENABLED": "false",
        }
    )
    return env


def dev_env(port: int, data_dir: Path) -> dict[str, str]:
    env = main_env(port, data_dir, "")
    env.update(
        {
            "SUPERVISION_RATE_LIMIT_PER_MINUTE": "1000",
            "SUPERVISION_MONITOR_GPU_ENABLED": "false",
        }
    )
    return env


def sanitized_config(env: dict[str, str]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for key, value in env.items():
        if key == "SUPERVISION_API_TOKEN":
            continue
        kwargs[key.removeprefix("SUPERVISION_").lower()] = value
    kwargs["api_token"] = "configured" if env.get("SUPERVISION_API_TOKEN") else ""
    settings = Settings(_env_file=None, **kwargs)
    data = settings.model_dump(mode="json")
    configured = bool(data.pop("api_token", ""))
    for key in list(data):
        if key.endswith(("_key", "_endpoint")):
            data.pop(key)
    data["api_token_configured"] = configured
    return data


# --------------------------------------------------------------------------- server process
class UvicornServer:
    def __init__(
        self,
        name: str,
        *,
        port: int,
        data_dir: Path,
        env: dict[str, str],
        log_path: Path,
        out_dir: Path,
    ) -> None:
        self.name = name
        self.port = port
        self.data_dir = data_dir
        self.env = env
        self.log_path = log_path
        self.out_dir = out_dir
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self.started = False
        self.stopped = False
        self.exit_code: int | None = None
        self.pid: int | None = None
        self.started_at: str | None = None
        self.stopped_at: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 30.0) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        full_env = os.environ.copy()
        full_env.update(self.env)
        full_env["PYTHONUNBUFFERED"] = "1"
        self._log_handle = self.log_path.open("ab")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--no-access-log",
            ],
            cwd=PROJECT_ROOT,
            env=full_env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.pid = self.proc.pid
        self.started_at = now_iso()
        deadline = time.monotonic() + timeout
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    break
                try:
                    response = client.get(f"{self.base_url}/health")
                    if response.status_code == 200:
                        self.started = True
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.15)
        tail = ""
        try:
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        except OSError:
            pass
        raise RuntimeError(f"server {self.name} failed to start:\n{tail}")

    def stop(self, timeout: float = 12.0) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5.0)
        if self.proc is not None:
            self.exit_code = self.proc.poll()
        self.stopped = True
        self.stopped_at = now_iso()
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def record(self) -> dict[str, Any]:
        try:
            log_rel = self.log_path.relative_to(self.out_dir).as_posix()
        except ValueError:
            log_rel = str(self.log_path)
        try:
            data_rel = self.data_dir.relative_to(self.out_dir).as_posix()
        except ValueError:
            data_rel = str(self.data_dir)
        return {
            "name": self.name,
            "base_url": self.base_url,
            "port": self.port,
            "pid": self.pid,
            "started": self.started,
            "stopped": self.stopped,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "log_file": log_rel,
            "data_dir": data_rel,
            "token_configured": bool(self.env.get("SUPERVISION_API_TOKEN")),
        }


class RssSampler(threading.Thread):
    def __init__(self, pid: int, interval_s: float = 0.2) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self.samples_mb: list[float] = []
        self._proc = psutil.Process(pid)

    def run(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            try:
                rss = self._proc.memory_info().rss / (1024 * 1024)
            except (psutil.Error, OSError):
                break
            self.samples_mb.append(round(rss, 3))

    def finish(self) -> dict[str, Any]:
        self._stop_event.set()
        self.join(timeout=2.0)
        if not self.samples_mb:
            return {"samples": 0}
        return {
            "samples": len(self.samples_mb),
            "first_mb": round(self.samples_mb[0], 2),
            "mean_mb": round(statistics.fmean(self.samples_mb), 2),
            "peak_mb": round(max(self.samples_mb), 2),
            "last_mb": round(self.samples_mb[-1], 2),
        }


# --------------------------------------------------------------------------- API client
class Api:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url
        self.token = token
        self.client = httpx.Client(
            base_url=base_url,
            trust_env=False,
            timeout=httpx.Timeout(180.0, connect=5.0),
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        auth: bool = True,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> tuple[httpx.Response, float]:
        merged: dict[str, str] = {}
        if auth:
            merged["Authorization"] = f"Bearer {self.token}"
        if headers:
            merged.update(headers)
        started = time.perf_counter()
        response = self.client.request(method, path, headers=merged, **kwargs)
        return response, (time.perf_counter() - started) * 1000.0

    def close(self) -> None:
        self.client.close()


def poll_job(
    api: Api,
    job_id: str,
    *,
    timeout: float = 180.0,
    interval: float = 0.05,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response, _ = api.request("GET", f"/api/v1/jobs/{job_id}")
        if response.status_code != 200:
            return {"_http_status": response.status_code, "_body": safe_json(response)}
        body = safe_json(response) or {}
        last = body
        if body.get("status") in TERMINAL:
            return body
        time.sleep(interval)
    return {**last, "_timeout": True}


def job_observed(job: dict[str, Any], *, record: bool = False) -> dict[str, Any]:
    error = job.get("error")
    return {
        "job_id": job.get("job_id"),
        "job_kind": job.get("kind"),
        "job_status": job.get("status"),
        "job_error": error,
        "job_record": bool(record),
        "queue_wait_ms": job.get("queue_wait_ms"),
        "duration_ms": job.get("duration_ms"),
        "job_meta": job.get("meta"),
    }


def find_inputs() -> dict[str, Any]:
    def load_manifest(path: Path) -> list[dict[str, Any]]:
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    ocr_bn = load_manifest(
        DATASETS_ROOT / "bengali_ocr/synthetic_bangla_printed/manifests/manifest.jsonl"
    )[0]
    ocr_en = load_manifest(
        DATASETS_ROOT / "english_ocr/synthetic_english_printed/manifests/manifest.jsonl"
    )[0]
    asr_rows = load_manifest(DATASETS_ROOT / "speech/fleurs_bn/manifests/manifest.jsonl")
    asr_rows.sort(key=lambda row: float(row.get("duration_s", 0.0)))
    asr_short = asr_rows[0]
    asr_rows_long = sorted(
        (row for row in asr_rows if 20.0 <= float(row.get("duration_s", 0.0)) <= 60.0),
        key=lambda row: float(row.get("duration_s", 0.0)),
        reverse=True,
    )
    asr_long = asr_rows_long[0] if asr_rows_long else asr_rows[-1]

    coco_rows = load_manifest(DATASETS_ROOT / "objects/coco_2017/manifests/manifest.jsonl")

    def rows_for_class(target: str) -> list[dict[str, Any]]:
        found = []
        for row in coco_rows:
            classes = sorted({str(label["class"]) for label in row.get("labels", [])})
            if target in classes:
                found.append({**row, "_classes": classes})
        return sorted(found, key=lambda row: str(row.get("sample_id")))

    gallery: list[dict[str, Any]] = []
    classes = ("dog", "cat", "bus")
    for class_name in classes:
        for index, row in enumerate(rows_for_class(class_name)[:2]):
            gallery.append({"class": class_name, "index": index, "row": row})
    heldout_dog = rows_for_class("dog")[2]

    for item in gallery:
        item["path"] = DATASETS_ROOT / item["row"]["path"]
    return {
        "ocr_bn": ocr_bn,
        "ocr_bn_path": DATASETS_ROOT / ocr_bn["path"],
        "ocr_en": ocr_en,
        "ocr_en_path": DATASETS_ROOT / ocr_en["path"],
        "asr_short": asr_short,
        "asr_short_path": DATASETS_ROOT / asr_short["path"],
        "asr_long": asr_long,
        "asr_long_path": DATASETS_ROOT / asr_long["path"],
        "gallery": gallery,
        "heldout_dog": heldout_dog,
        "heldout_dog_path": DATASETS_ROOT / heldout_dog["path"],
    }


def sanitize_services_info(info: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in info.items():
        if not isinstance(value, dict):
            result[name] = value
            continue
        copy = dict(value)
        if name == "memory" and "store_dir" in copy:
            copy["store_dir"] = "<isolated_eval_store>"
        if name == "brain" and isinstance(copy.get("info"), dict):
            brain_info = dict(copy["info"])
            if isinstance(brain_info.get("config"), dict):
                brain_info["config"] = dict(brain_info["config"])
            copy["info"] = brain_info
        result[name] = copy
    return result


def compact_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    disk = snapshot.get("disk") or {}
    return {
        "timestamp": snapshot.get("timestamp"),
        "uptime_s": snapshot.get("uptime_s"),
        "requests": snapshot.get("requests"),
        "websocket": snapshot.get("websocket"),
        "process": snapshot.get("process"),
        "system": snapshot.get("system"),
        "disk": {
            "total_gb": disk.get("total_gb"),
            "free_gb": disk.get("free_gb"),
            "used_percent": disk.get("used_percent"),
        },
        "gpu": snapshot.get("gpu"),
        "queue": snapshot.get("queue"),
        "rate_limit": snapshot.get("rate_limit"),
        "services_instantiated": snapshot.get("services_instantiated"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if REAL_USER_STORE.resolve() in out_dir.parents or out_dir == REAL_USER_STORE.resolve():
        raise SystemExit("refusing to write evaluation artifacts inside the real user store")
    if (out_dir / "metrics_server.json").exists():
        raise SystemExit(f"refusing to overwrite existing metrics in {out_dir}")
    for sub in ("server_data", "ratelimit_data", "devmode_data", "logs"):
        if (out_dir / sub).exists():
            raise SystemExit(f"refusing to reuse existing {out_dir / sub}")
    out_dir.mkdir(parents=True, exist_ok=True)

    started_at = now_iso()
    started_mono = time.perf_counter()
    user_store_before = fingerprint_store(REAL_USER_STORE)

    main_data = out_dir / "server_data"
    main_data.mkdir(parents=True)
    os.symlink(MODELS_ROOT, main_data / "models", target_is_directory=True)
    ratelimit_data = out_dir / "ratelimit_data"
    ratelimit_data.mkdir(parents=True)
    devmode_data = out_dir / "devmode_data"
    devmode_data.mkdir(parents=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True)

    token = secrets.token_urlsafe(32)
    main_port = free_port()
    guard_port = free_port()
    dev_port = free_port()
    while len({main_port, guard_port, dev_port}) < 3:
        main_port, guard_port, dev_port = free_port(), free_port(), free_port()
    env_main = main_env(main_port, main_data, token)
    env_guard = guard_env(guard_port, ratelimit_data, token)
    env_dev = dev_env(dev_port, devmode_data)

    config_preview = sanitized_config(env_main)
    signature_config = json.loads(json.dumps(config_preview))
    signature_config["data_dir"] = "<eval_data_dir>"
    signature_config["port"] = 0
    llm_info = fetch_ollama_model_info()
    environment_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": package_versions(),
        "git_commit": git_commit(),
        "code_hash": code_hash(),
    }
    signature_payload = {
        "script_version": SCRIPT_VERSION,
        "config": signature_config,
        "environment": environment_info,
        "llm_model": {
            "model": LLM_MODEL,
            "base_url": OLLAMA_BASE,
            "available": llm_info.get("available"),
            "digest": llm_info.get("digest"),
            "size_bytes": llm_info.get("size_bytes"),
        },
    }
    config_signature = sha256_text(
        json.dumps(signature_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )

    rows: list[dict[str, Any]] = []
    monitor_snapshots: list[dict[str, Any]] = []

    def add_case(
        case_id: str,
        category: str,
        checks: dict[str, bool],
        *,
        latency_ms: float | None = None,
        latency_group: str | None = None,
        kind: str = "http",
        observed: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        checks = {key: bool(value) for key, value in checks.items()}
        ok = bool(checks) and all(checks.values())
        row = {
            "case_id": case_id,
            "category": category,
            "kind": kind,
            "ok": ok,
            "checks": checks,
            "latency_ms": None if latency_ms is None else round(float(latency_ms), 3),
            "latency_group": latency_group,
            "observed": observed or {},
            "config_signature": config_signature,
        }
        rows.append(row)
        print(f"[{'PASS' if ok else 'FAIL'}] {case_id} ({category})")
        if not ok:
            print("  checks:", json.dumps(checks, sort_keys=True))
            print(
                "  observed:",
                json.dumps(observed or {}, ensure_ascii=False, default=str)[:1500],
            )
        return row

    def save_snapshot(label: str, snapshot: dict[str, Any]) -> None:
        monitor_snapshots.append({"label": label, **compact_snapshot(snapshot)})

    def checkpoint(api: Api, label: str) -> dict[str, Any]:
        response, _ = api.request("GET", "/api/v1/monitor")
        body = safe_json(response) or {}
        if response.status_code == 200:
            save_snapshot(label, body)
        return body

    inputs = find_inputs()
    main_server = UvicornServer(
        "main",
        port=main_port,
        data_dir=main_data,
        env=env_main,
        log_path=logs_dir / "main_server.log",
        out_dir=out_dir,
    )
    guard_server = UvicornServer(
        "guard",
        port=guard_port,
        data_dir=ratelimit_data,
        env=env_guard,
        log_path=logs_dir / "guard_server.log",
        out_dir=out_dir,
    )
    dev_server = UvicornServer(
        "devmode",
        port=dev_port,
        data_dir=devmode_data,
        env=env_dev,
        log_path=logs_dir / "devmode_server.log",
        out_dir=out_dir,
    )
    sampler: RssSampler | None = None
    main_api: Api | None = None
    baseline_snapshot: dict[str, Any] = {}
    final_snapshot: dict[str, Any] = {}
    service_info: dict[str, Any] = {}
    tts_artifact: dict[str, Any] = {}
    memory_summary: dict[str, Any] = {}
    media_summary: dict[str, Any] = {}
    chat_summary: dict[str, Any] = {}
    ollama_teardown: dict[str, Any] = {}

    try:
        # ================================================================ main server
        main_server.start()
        sampler = RssSampler(main_server.pid or 0)
        sampler.start()
        main_api = Api(main_server.base_url, token)
        api = main_api

        # ---------------------------------------------------------------- health/openapi/auth
        response, ms = api.request("GET", "/health", auth=False)
        body = safe_json(response) or {}
        add_case(
            "health_public",
            "auth",
            {
                "status_200": response.status_code == 200,
                "fields_ok": body.get("status") == "ok"
                and body.get("app") == "Super Vision AI"
                and body.get("version") == "0.1.0"
                and body.get("environment") == "evaluation",
                "request_id": "X-Request-ID" in response.headers,
            },
            latency_ms=ms,
            latency_group="http_health",
            observed={"status_code": response.status_code, "body": body},
        )

        response, ms = api.request("GET", "/openapi.json", auth=False)
        openapi = safe_json(response) or {}
        paths = set((openapi.get("paths") or {}).keys())
        add_case(
            "openapi_public",
            "auth",
            {
                "status_200": response.status_code == 200,
                "all_expected_paths": EXPECTED_OPENAPI_PATHS.issubset(paths),
            },
            latency_ms=ms,
            latency_group="http_system",
            observed={"status_code": response.status_code, "path_count": len(paths)},
        )

        response, ms = api.request("GET", "/api/v1/status", auth=False)
        body = safe_json(response) or {}
        detail = error_detail(body)
        add_case(
            "auth_missing_token",
            "auth",
            {
                "status_401": response.status_code == 401,
                "code_missing_token": detail.get("code") == "missing_token",
                "token_not_echoed": token_absent(response, token),
                "request_id": "X-Request-ID" in response.headers,
            },
            latency_ms=ms,
            latency_group="http_auth",
            observed={"status_code": response.status_code, "detail": detail},
        )

        response, ms = api.request(
            "GET",
            "/api/v1/status",
            auth=False,
            headers={"Authorization": "Bearer wrong-eval-token"},
        )
        body = safe_json(response) or {}
        detail = error_detail(body)
        add_case(
            "auth_wrong_token",
            "auth",
            {
                "status_401": response.status_code == 401,
                "code_invalid_token": detail.get("code") == "invalid_token",
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_auth",
            observed={"status_code": response.status_code, "detail": detail},
        )

        response, ms = api.request(
            "GET",
            "/api/v1/status",
            auth=False,
            headers={"Authorization": "Basic abc", "X-API-Token": token},
        )
        body = safe_json(response) or {}
        detail = error_detail(body)
        add_case(
            "auth_malformed_authorization_precedence",
            "auth",
            {
                "status_401": response.status_code == 401,
                "code_rejected": detail.get("code") in ("missing_token", "invalid_token"),
                "x_api_token_not_used": detail.get("code") != "ok",
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_auth",
            observed={"status_code": response.status_code, "detail": detail},
        )

        response, ms = api.request(
            "GET", "/api/v1/status", auth=False, headers={"Authorization": f"Bearer {token}"}
        )
        body = safe_json(response) or {}
        add_case(
            "auth_bearer_ok",
            "auth",
            {
                "status_200": response.status_code == 200,
                "token_configured_public": (body.get("auth") or {}) == {"token_configured": True},
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_auth",
            observed={"status_code": response.status_code, "auth": body.get("auth")},
        )

        response, ms = api.request(
            "GET", "/api/v1/status", auth=False, headers={"X-API-Token": token}
        )
        add_case(
            "auth_x_api_token_ok",
            "auth",
            {
                "status_200": response.status_code == 200,
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_auth",
            observed={"status_code": response.status_code},
        )

        response, _ = api.request("GET", "/api/v1/does-not-exist", auth=False)
        body = safe_json(response) or {}
        response_auth, _ = api.request("GET", "/api/v1/does-not-exist")
        add_case(
            "protected_unknown_path_auth_first",
            "auth",
            {
                "unauth_401": response.status_code == 401,
                "code_missing": error_detail(body).get("code") == "missing_token",
                "auth_404": response_auth.status_code == 404,
            },
            observed={
                "unauth_status": response.status_code,
                "auth_status": response_auth.status_code,
            },
        )

        # ---------------------------------------------------------------- baseline lazy status/monitor
        response, ms = api.request("GET", "/api/v1/status")
        status_baseline = safe_json(response) or {}
        services = status_baseline.get("services") or {}
        cloud_off = all(
            (services.get(name) or {}).get("cloud_enabled") is False
            for name in ("ocr", "asr", "tts")
        )
        queue_baseline = status_baseline.get("queue") or {}
        add_case(
            "status_baseline_lazy",
            "system",
            {
                "status_200": response.status_code == 200,
                "services_not_instantiated": all(
                    (services.get(name) or {}).get("instantiated") is False
                    for name in ("memory", "brain", "ocr", "asr", "tts")
                ),
                "cloud_disabled": cloud_off,
                "queue_idle": queue_baseline.get("workers_alive") == 1
                and queue_baseline.get("submitted_total") == 0
                and queue_baseline.get("queued") == 0
                and queue_baseline.get("running") == 0,
                "websocket_zero": status_baseline.get("websocket_connections") == 0,
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_status",
            observed={
                "status_code": response.status_code,
                "auth": status_baseline.get("auth"),
                "queue": queue_baseline,
                "websocket_connections": status_baseline.get("websocket_connections"),
                "services_instantiated": {
                    name: (services.get(name) or {}).get("instantiated")
                    for name in ("memory", "brain", "ocr", "asr", "tts")
                },
            },
        )

        response, ms = api.request("GET", "/api/v1/monitor")
        baseline_snapshot = safe_json(response) or {}
        save_snapshot("baseline", baseline_snapshot)
        required_monitor_keys = {
            "timestamp", "started_at", "uptime_s", "requests", "websocket", "process",
            "system", "disk", "gpu", "queue", "rate_limit", "services_instantiated",
        }
        gpu = baseline_snapshot.get("gpu") or {}
        add_case(
            "monitor_baseline",
            "system",
            {
                "status_200": response.status_code == 200,
                "keys_present": required_monitor_keys.issubset(baseline_snapshot.keys()),
                "services_not_instantiated": all(
                    value is False
                    for value in (baseline_snapshot.get("services_instantiated") or {}).values()
                ),
                "gpu_available": gpu.get("available") is True
                and float(gpu.get("memory_total_mb") or 0) > 0
                and bool(gpu.get("name")),
                "rate_limit_enabled": (baseline_snapshot.get("rate_limit") or {}).get("enabled")
                is True,
                "queue_idle": (baseline_snapshot.get("queue") or {}).get("submitted_total") == 0,
                "process_measured": float((baseline_snapshot.get("process") or {}).get("rss_mb") or 0)
                > 0,
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_monitor",
            observed={
                "rss_mb": (baseline_snapshot.get("process") or {}).get("rss_mb"),
                "gpu": gpu,
                "services_instantiated": baseline_snapshot.get("services_instantiated"),
                "rate_limit": baseline_snapshot.get("rate_limit"),
                "requests": baseline_snapshot.get("requests"),
            },
        )

        response, ms = api.request("GET", "/api/v1/brain/info")
        brain_info = safe_json(response) or {}
        tool_names = sorted(
            str(item.get("name") if isinstance(item, dict) else item)
            for item in brain_info.get("tools", [])
            if str(item.get("name") if isinstance(item, dict) else item).strip()
        )
        add_case(
            "brain_info_whitelisted",
            "system",
            {
                "status_200": response.status_code == 200,
                "tools_whitelisted": set(tool_names) == WHITELISTED_TOOLS,
                "read_only_permissions": brain_info.get("allowed_permissions") == ["read"],
                "local_llm_only": (brain_info.get("llm") or {}).get("local_only") is True
                and (brain_info.get("llm") or {}).get("cloud_models_allowed") is False,
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_brain_info",
            observed={
                "tools": tool_names,
                "allowed_permissions": brain_info.get("allowed_permissions"),
                "llm": brain_info.get("llm"),
                "memory_configured": brain_info.get("memory_configured"),
            },
        )
        checkpoint(api, "after_brain_info")

        # ---------------------------------------------------------------- bounded queue + long ASR job
        long_audio = inputs["asr_long_path"].read_bytes()
        long_row = inputs["asr_long"]
        t_submit = time.perf_counter()
        response, submit_ms = api.request(
            "POST",
            "/api/v1/asr",
            files={"file": ("long_bn.wav", long_audio, "audio/wav")},
            data={"language": "bn"},
        )
        submitted_first = safe_json(response) or {}
        first_id = str(submitted_first.get("job_id") or "")
        first_running: dict[str, Any] = {}
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and first_id:
            check_resp, _ = api.request("GET", f"/api/v1/jobs/{first_id}")
            if check_resp.status_code == 200:
                first_running = safe_json(check_resp) or {}
                if first_running.get("status") == "running":
                    break
                if first_running.get("status") in TERMINAL:
                    break
            time.sleep(0.005)
        add_case(
            "queue_first_running",
            "jobs",
            {
                "submit_202": response.status_code == 202,
                "kind_asr": submitted_first.get("kind") == "asr",
                "first_running": first_running.get("status") == "running",
            },
            latency_ms=submit_ms,
            latency_group="http_submit",
            observed={
                "submit_status": response.status_code,
                "first_status": first_running.get("status"),
                "job_id_prefix": first_id.split("_")[0] if first_id else None,
            },
        )
        response, second_submit_ms = api.request(
            "POST",
            "/api/v1/asr",
            files={"file": ("queued_bn.wav", inputs["asr_short_path"].read_bytes(), "audio/wav")},
            data={"language": "bn"},
        )
        submitted_second = safe_json(response) or {}
        second_id = str(submitted_second.get("job_id") or "")
        second_snapshot: dict[str, Any] = {}
        if second_id:
            second_resp, _ = api.request("GET", f"/api/v1/jobs/{second_id}")
            if second_resp.status_code == 200:
                second_snapshot = safe_json(second_resp) or {}
        add_case(
            "queue_second_queued",
            "jobs",
            {
                "submit_202": response.status_code == 202,
                "second_queued": second_snapshot.get("status") == "queued",
                "has_job_id": bool(second_id),
            },
            latency_ms=second_submit_ms,
            latency_group="http_submit",
            observed={"submit_status": response.status_code, "second_status": second_snapshot.get("status")},
        )
        response, full_ms = api.request(
            "POST",
            "/api/v1/asr",
            files={"file": ("third_bn.wav", inputs["asr_short_path"].read_bytes(), "audio/wav")},
            data={"language": "bn"},
        )
        full_body = safe_json(response) or {}
        add_case(
            "queue_full_rejection",
            "jobs",
            {
                "status_429": response.status_code == 429,
                "code_queue_full": error_detail(full_body).get("code") == "queue_full",
                "retry_after": "Retry-After" in response.headers,
            },
            latency_ms=full_ms,
            latency_group="http_submit",
            observed={
                "status_code": response.status_code,
                "detail": error_detail(full_body),
                "retry_after": response.headers.get("Retry-After"),
            },
        )
        response, cancel_ms = api.request("DELETE", f"/api/v1/jobs/{second_id}")
        cancelled = safe_json(response) or {}
        add_case(
            "queue_cancel_queued",
            "jobs",
            {
                "status_200": response.status_code == 200,
                "status_cancelled": cancelled.get("status") == "cancelled",
                "error_code_cancelled": (cancelled.get("error") or {}).get("code") == "cancelled",
                "result_none": cancelled.get("result") is None,
            },
            latency_ms=cancel_ms,
            latency_group="http_jobs",
            observed=job_observed(cancelled, record=True),
        )
        first_job = poll_job(api, first_id, timeout=180.0)
        first_e2e_ms = (time.perf_counter() - t_submit) * 1000.0
        first_result = first_job.get("result") or {}
        first_text = str(first_result.get("text") or "")
        add_case(
            "asr_long_job",
            "asr",
            {
                "job_succeeded": first_job.get("status") == "succeeded",
                "text_nonempty": bool(first_text.strip()),
                "engine_reported": bool(first_result.get("engine")),
                "decoded_duration_ok": abs(
                    float(first_result.get("decoded_duration_s") or 0.0)
                    - float(long_row.get("duration_s") or 0.0)
                )
                < 0.25,
                "timings_reported": first_job.get("duration_ms") is not None,
                "error_none": first_job.get("error") is None,
            },
            latency_ms=first_e2e_ms,
            latency_group="asr_e2e",
            observed={
                **job_observed(first_job, record=True),
                "audio_duration_s": long_row.get("duration_s"),
                "decoded_duration_s": first_result.get("decoded_duration_s"),
                "text": first_text,
                "reference": long_row.get("text"),
                "wer": round(asr_wer(str(long_row.get("text") or ""), first_text), 4),
                "cer": round(asr_cer(str(long_row.get("text") or ""), first_text), 4),
                "engine": first_result.get("engine"),
                "language": first_result.get("language"),
            },
        )
        checkpoint(api, "after_queue_asr_long")

        # ---------------------------------------------------------------- ASR short + validation
        short_audio = inputs["asr_short_path"].read_bytes()
        short_row = inputs["asr_short"]
        t0 = time.perf_counter()
        response, _ = api.request(
            "POST",
            "/api/v1/asr",
            files={"file": ("short_bn.wav", short_audio, "audio/wav")},
            data={"language": "bn"},
        )
        submitted = safe_json(response) or {}
        job = poll_job(api, str(submitted.get("job_id") or ""), timeout=180.0) if response.status_code == 202 else {}
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        result = job.get("result") or {}
        text = str(result.get("text") or "")
        add_case(
            "asr_short",
            "asr",
            {
                "submit_202": response.status_code == 202,
                "job_succeeded": job.get("status") == "succeeded",
                "text_nonempty": bool(text.strip()),
                "decoded_duration_ok": abs(
                    float(result.get("decoded_duration_s") or 0.0)
                    - float(short_row.get("duration_s") or 0.0)
                )
                < 0.2,
                "language_bn": result.get("language") == "bn",
                "error_none": job.get("error") is None,
            },
            latency_ms=e2e_ms,
            latency_group="asr_e2e",
            observed={
                **job_observed(job, record=True),
                "audio_duration_s": short_row.get("duration_s"),
                "decoded_duration_s": result.get("decoded_duration_s"),
                "text": text,
                "reference": short_row.get("text"),
                "wer": round(asr_wer(str(short_row.get("text") or ""), text), 4),
                "cer": round(asr_cer(str(short_row.get("text") or ""), text), 4),
                "engine": result.get("engine"),
                "language": result.get("language"),
            },
        )

        response, _ = api.request(
            "POST",
            "/api/v1/asr",
            files={"file": ("bad.wav", b"this is not audio", "audio/wav")},
        )
        bad_submit = safe_json(response) or {}
        bad_job = (
            poll_job(api, str(bad_submit.get("job_id") or ""), timeout=60.0)
            if response.status_code == 202
            else {}
        )
        bad_error = bad_job.get("error") or {}
        add_case(
            "asr_invalid_audio",
            "asr",
            {
                "submit_202": response.status_code == 202,
                "job_failed": bad_job.get("status") == "failed",
                "code_invalid_audio": bad_error.get("code") == "invalid_audio",
                "status_400": bad_error.get("status_code") == 400,
                "message_safe": not has_path_leak(str(bad_error.get("message") or "")),
                "result_none": bad_job.get("result") is None,
            },
            observed=job_observed(bad_job, record=True),
        )

        response, _ = api.request(
            "POST",
            "/api/v1/asr",
            files={"file": ("short_bn.wav", short_audio, "audio/wav")},
            data={"language": "BN"},
        )
        body = safe_json(response) or {}
        add_case(
            "asr_invalid_language",
            "asr",
            {
                "status_400": response.status_code == 400,
                "code_invalid_language": error_detail(body).get("code") == "invalid_language",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        # ---------------------------------------------------------------- OCR real + validation
        bn_bytes = inputs["ocr_bn_path"].read_bytes()
        t0 = time.perf_counter()
        response, _ = api.request(
            "POST",
            "/api/v1/ocr",
            files={"file": ("bn_page.png", bn_bytes, "image/png")},
            data={"language": "bn+en"},
        )
        submitted = safe_json(response) or {}
        job = poll_job(api, str(submitted.get("job_id") or ""), timeout=180.0) if response.status_code == 202 else {}
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        result = job.get("result") or {}
        bn_text = str(result.get("text") or "")
        bn_ref = str(inputs["ocr_bn"].get("text") or "")
        add_case(
            "ocr_bn",
            "ocr",
            {
                "submit_202": response.status_code == 202,
                "job_succeeded": job.get("status") == "succeeded",
                "text_nonempty": bool(bn_text.strip()),
                "engine_easyocr": result.get("engine") == "easyocr",
                "language_bn_en": result.get("language") == "bn+en",
                "error_none": job.get("error") is None,
            },
            latency_ms=e2e_ms,
            latency_group="ocr_e2e",
            observed={
                **job_observed(job, record=True),
                "text": bn_text,
                "reference": bn_ref,
                "cer": round(ocr_cer(bn_ref, bn_text), 4),
                "exact_after_normalization": False if not bn_text else bn_text.strip() == bn_ref.strip(),
                "engine": result.get("engine"),
                "language": result.get("language"),
                "confidence": result.get("confidence"),
            },
        )
        bn_result = result

        en_bytes = inputs["ocr_en_path"].read_bytes()
        t0 = time.perf_counter()
        response, _ = api.request(
            "POST",
            "/api/v1/ocr",
            files={"file": ("en_page.png", en_bytes, "image/png")},
            data={"language": "en"},
        )
        submitted = safe_json(response) or {}
        job = poll_job(api, str(submitted.get("job_id") or ""), timeout=180.0) if response.status_code == 202 else {}
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        result = job.get("result") or {}
        en_text = str(result.get("text") or "")
        en_ref = str(inputs["ocr_en"].get("text") or "")
        add_case(
            "ocr_en",
            "ocr",
            {
                "submit_202": response.status_code == 202,
                "job_succeeded": job.get("status") == "succeeded",
                "text_nonempty": bool(en_text.strip()),
                "engine_easyocr": result.get("engine") == "easyocr",
                "language_en": result.get("language") == "en",
                "error_none": job.get("error") is None,
            },
            latency_ms=e2e_ms,
            latency_group="ocr_e2e",
            observed={
                **job_observed(job, record=True),
                "text": en_text,
                "reference": en_ref,
                "cer": round(ocr_cer(en_ref, en_text), 4),
                "exact_after_normalization": en_text.strip() == en_ref.strip(),
                "engine": result.get("engine"),
                "language": result.get("language"),
            },
        )
        en_result = result

        response, _ = api.request(
            "POST",
            "/api/v1/ocr",
            files={"file": ("bad.png", b"not an image", "image/png")},
        )
        bad_submit = safe_json(response) or {}
        bad_job = (
            poll_job(api, str(bad_submit.get("job_id") or ""), timeout=60.0)
            if response.status_code == 202
            else {}
        )
        bad_error = bad_job.get("error") or {}
        add_case(
            "ocr_invalid_image",
            "ocr",
            {
                "submit_202": response.status_code == 202,
                "job_failed": bad_job.get("status") == "failed",
                "code_invalid_image": bad_error.get("code") == "invalid_image",
                "status_400": bad_error.get("status_code") == 400,
                "message_safe": not has_path_leak(str(bad_error.get("message") or "")),
                "result_none": bad_job.get("result") is None,
            },
            observed=job_observed(bad_job, record=True),
        )

        response, _ = api.request(
            "POST",
            "/api/v1/ocr",
            files={"file": ("bn_page.png", bn_bytes, "image/png")},
            data={"language": "bn en!"},
        )
        body = safe_json(response) or {}
        add_case(
            "ocr_invalid_language",
            "ocr",
            {
                "status_400": response.status_code == 400,
                "code_invalid_language": error_detail(body).get("code") == "invalid_language",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )
        checkpoint(api, "after_ocr")

        # ---------------------------------------------------------------- TTS real + validation
        t0 = time.perf_counter()
        response, _ = api.request(
            "POST",
            "/api/v1/tts",
            json={"text": TTS_TEXT, "language": "bn", "speed": 1.0},
        )
        submitted = safe_json(response) or {}
        job = poll_job(api, str(submitted.get("job_id") or ""), timeout=180.0) if response.status_code == 202 else {}
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        result = job.get("result") or {}
        wav_ok = False
        wav_info: dict[str, Any] = {}
        try:
            raw_wav = base64.b64decode(str(result.get("audio_wav_base64") or ""), validate=True)
            data, sample_rate = sf.read(io.BytesIO(raw_wav), dtype="float32")
            wav_path = out_dir / "tts_sample.wav"
            wav_path.write_bytes(raw_wav)
            peak = float(np.max(np.abs(data))) if len(data) else 0.0
            rms = float(np.sqrt(np.mean(np.square(data)))) if len(data) else 0.0
            duration = len(data) / float(sample_rate) if sample_rate else 0.0
            wav_info = {
                "path": wav_path.name,
                "bytes": len(raw_wav),
                "sha256": sha256_bytes(raw_wav),
                "sample_rate": int(sample_rate),
                "samples": len(data),
                "duration_s": round(duration, 3),
                "peak": round(peak, 4),
                "rms": round(rms, 4),
                "finite": bool(np.all(np.isfinite(data))),
            }
            wav_ok = (
                len(raw_wav) > 44
                and sample_rate == 24000
                and duration > 0.2
                and peak > 0.01
                and wav_info["finite"]
            )
        except Exception as exc:  # noqa: BLE001 - recorded as failed check
            wav_info = {"decode_error": type(exc).__name__}
        tts_artifact = dict(wav_info)
        add_case(
            "tts_bn",
            "tts",
            {
                "submit_202": response.status_code == 202,
                "job_succeeded": job.get("status") == "succeeded",
                "wav_valid": wav_ok,
                "engine_shobdo": result.get("engine") == "shobdo_voice",
                "language_bn": result.get("language") == "bn",
                "base64_matches_bytes": result.get("audio_wav_bytes")
                == wav_info.get("bytes"),
                "error_none": job.get("error") is None,
            },
            latency_ms=e2e_ms,
            latency_group="tts_e2e",
            observed={
                **job_observed(job, record=True),
                "text": result.get("text"),
                "voice": result.get("voice"),
                "engine": result.get("engine"),
                "language": result.get("language"),
                "sample_rate": result.get("sample_rate"),
                "audio_duration_s": result.get("audio_duration_s"),
                "audio_wav_bytes": result.get("audio_wav_bytes"),
                "wav": wav_info,
            },
        )
        tts_job_id = str(job.get("job_id") or submitted.get("job_id") or "")

        response, _ = api.request("POST", "/api/v1/tts", json={"text": "   "})
        add_case(
            "tts_invalid_empty_text",
            "tts",
            {"status_422": response.status_code == 422},
            observed={"status_code": response.status_code},
        )
        response, _ = api.request("POST", "/api/v1/tts", json={"text": "hi", "speed": 3.0})
        add_case(
            "tts_invalid_speed",
            "tts",
            {"status_422": response.status_code == 422},
            observed={"status_code": response.status_code},
        )
        checkpoint(api, "after_tts")

        # ---------------------------------------------------------------- visual memory real CRUD/search
        saved_ids: list[str] = []
        save_latencies: list[float] = []
        for item in inputs["gallery"]:
            class_name = item["class"]
            index = item["index"]
            obs_id = f"p9-{class_name}-{index + 1}"
            labels = item["row"]["_classes"]
            confidence = 0.92 - 0.04 * len(saved_ids)
            timestamp = f"2026-12-30T10:{len(saved_ids):02d}:00Z"
            image_bytes = item["path"].read_bytes()
            response, ms = api.request(
                "POST",
                "/api/v1/memory/observations",
                files={"file": (f"{obs_id}.jpg", image_bytes, "image/jpeg")},
                data={
                    "confidence": f"{confidence:.2f}",
                    "confirm": "true",
                    "observation_id": obs_id,
                    "description": ", ".join(labels),
                    "source": "coco_val2017_eval",
                    "tags": f"{class_name},phase9_eval",
                    "timestamp": timestamp,
                },
            )
            body = safe_json(response) or {}
            save_latencies.append(ms)
            ok = (
                response.status_code == 200
                and body.get("id") == obs_id
                and body.get("embedding_model") == "ViT-B/32"
                and int(body.get("width") or 0) > 0
                and int(body.get("height") or 0) > 0
                and "image_path" not in body
                and token_absent(response, token)
            )
            if ok:
                saved_ids.append(obs_id)
            add_case(
                f"memory_save_{len(saved_ids) if ok else 'x'}_{class_name}_{index + 1}",
                "memory",
                {
                    "status_200": response.status_code == 200,
                    "id_matches": body.get("id") == obs_id,
                    "embedding_vit_b32": body.get("embedding_model") == "ViT-B/32",
                    "dimensions_positive": int(body.get("width") or 0) > 0
                    and int(body.get("height") or 0) > 0,
                    "image_path_hidden": "image_path" not in body,
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="memory_save",
                observed={
                    "id": body.get("id"),
                    "embedding_model": body.get("embedding_model"),
                    "width": body.get("width"),
                    "height": body.get("height"),
                    "confidence": body.get("confidence"),
                    "tags": body.get("tags"),
                    "image_path_present": "image_path" in body,
                },
            )

        extra_image = inputs["heldout_dog_path"].read_bytes()
        response, _ = api.request(
            "POST",
            "/api/v1/memory/observations",
            files={"file": ("unconfirmed.jpg", extra_image, "image/jpeg")},
            data={"confidence": "0.9", "observation_id": "p9-unconfirmed"},
        )
        body = safe_json(response) or {}
        add_case(
            "memory_save_unconfirmed",
            "memory",
            {
                "status_400": response.status_code == 400,
                "code_confirmation_required": error_detail(body).get("code")
                == "confirmation_required",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        response, _ = api.request(
            "POST",
            "/api/v1/memory/observations",
            files={"file": ("dup.jpg", extra_image, "image/jpeg")},
            data={"confidence": "0.9", "confirm": "true", "observation_id": saved_ids[0]},
        )
        body = safe_json(response) or {}
        add_case(
            "memory_save_duplicate",
            "memory",
            {
                "status_409": response.status_code == 409,
                "code_observation_exists": error_detail(body).get("code") == "observation_exists",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        response, _ = api.request(
            "POST",
            "/api/v1/memory/observations",
            files={"file": ("corrupt.jpg", b"not an image", "image/jpeg")},
            data={"confidence": "0.9", "confirm": "true"},
        )
        body = safe_json(response) or {}
        add_case(
            "memory_save_invalid_image",
            "memory",
            {
                "status_400": response.status_code == 400,
                "code_invalid_image": error_detail(body).get("code") == "invalid_image",
                "message_safe": not has_path_leak(str(error_detail(body).get("message") or "")),
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        response, ms = api.request("GET", "/api/v1/memory/stats")
        stats_after_saves = safe_json(response) or {}
        add_case(
            "memory_stats_after_saves",
            "memory",
            {
                "status_200": response.status_code == 200,
                "count_6": stats_after_saves.get("count") == 6,
                "image_files_6": stats_after_saves.get("image_files") == 6,
                "threshold_020": stats_after_saves.get("match_threshold") == 0.2,
                "uncertainty_note": bool(stats_after_saves.get("uncertainty_note")),
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="memory_stats",
            observed={
                "count": stats_after_saves.get("count"),
                "image_files": stats_after_saves.get("image_files"),
                "match_threshold": stats_after_saves.get("match_threshold"),
                "embedding_models_in_store": stats_after_saves.get("embedding_models_in_store"),
            },
        )
        memory_summary["after_saves_count"] = stats_after_saves.get("count")

        response, ms = api.request("GET", "/api/v1/memory/observations", params={"limit": 10})
        listed = safe_json(response) or {}
        listed_obs = listed.get("observations") or []
        add_case(
            "memory_list",
            "memory",
            {
                "status_200": response.status_code == 200,
                "count_6": listed.get("count") == 6 and listed.get("total") == 6,
                "all_image_paths_hidden": all("image_path" not in obs for obs in listed_obs),
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="memory_list",
            observed={
                "count": listed.get("count"),
                "total": listed.get("total"),
                "ids": [obs.get("id") for obs in listed_obs],
            },
        )

        response, _ = api.request(
            "GET",
            "/api/v1/memory/observations",
            params={"tags": "dog", "min_confidence": 0.8},
        )
        filtered = safe_json(response) or {}
        filtered_ids = [obs.get("id") for obs in filtered.get("observations") or []]
        add_case(
            "memory_list_filtered",
            "memory",
            {
                "status_200": response.status_code == 200,
                "two_dogs": len(filtered_ids) == 2 and all("dog" in str(x) for x in filtered_ids),
                "total_6": filtered.get("total") == 6,
            },
            observed={"ids": filtered_ids, "count": filtered.get("count"), "total": filtered.get("total")},
        )

        response, _ = api.request("GET", f"/api/v1/memory/observations/{saved_ids[0]}")
        one = safe_json(response) or {}
        add_case(
            "memory_get_one",
            "memory",
            {
                "status_200": response.status_code == 200,
                "id_matches": one.get("id") == saved_ids[0],
                "image_path_hidden": "image_path" not in one,
            },
            observed={"id": one.get("id"), "embedding_model": one.get("embedding_model")},
        )
        response, _ = api.request("GET", "/api/v1/memory/observations/does-not-exist")
        body = safe_json(response) or {}
        add_case(
            "memory_get_missing_404",
            "memory",
            {
                "status_404": response.status_code == 404,
                "code_observation_not_found": error_detail(body).get("code")
                == "observation_not_found",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        response, ms = api.request(
            "POST",
            "/api/v1/memory/search",
            json={"query_text": "a photo of a dog", "top_k": 3},
        )
        text_search = safe_json(response) or {}
        text_matches = text_search.get("matches") or []
        top_text = text_matches[0] if text_matches else {}
        add_case(
            "memory_search_text",
            "memory",
            {
                "status_200": response.status_code == 200,
                "query_type_text": text_search.get("query_type") == "text",
                "matches_present": bool(text_matches),
                "top1_dog": "dog" in str(top_text.get("id")),
                "metadata_present": all(
                    key in top_text for key in ("timestamp", "confidence", "score", "low_similarity")
                ),
                "image_paths_hidden": all("image_path" not in match for match in text_matches),
                "note_present": bool(text_search.get("note"))
                and text_search.get("match_threshold") == 0.2,
            },
            latency_ms=ms,
            latency_group="memory_text_search",
            observed={
                "top_ids": [match.get("id") for match in text_matches],
                "top1_id": top_text.get("id"),
                "top1_score": top_text.get("score"),
                "best_score": text_search.get("best_score"),
                "uncertain": text_search.get("uncertain"),
                "match_threshold": text_search.get("match_threshold"),
            },
        )
        memory_summary["text_search_top1"] = top_text.get("id")
        memory_summary["text_search_best_score"] = text_search.get("best_score")
        memory_summary["text_search_uncertain"] = text_search.get("uncertain")

        response, ms = api.request(
            "POST",
            "/api/v1/memory/search",
            json={"query_text": "a quantum computer circuit board with a purple elephant", "top_k": 3},
        )
        oos_search = safe_json(response) or {}
        oos_matches = oos_search.get("matches") or []
        add_case(
            "memory_search_oos_probe",
            "memory",
            {
                "status_200": response.status_code == 200,
                "note_present": bool(oos_search.get("note")),
                "metadata_present": all(
                    key in match for match in oos_matches
                    for key in ("timestamp", "confidence", "score", "low_similarity")
                ),
            },
            latency_ms=ms,
            latency_group="memory_text_search",
            observed={
                "best_score": oos_search.get("best_score"),
                "uncertain": oos_search.get("uncertain"),
                "top_ids": [match.get("id") for match in oos_matches],
            },
        )
        memory_summary["oos_query_uncertain"] = oos_search.get("uncertain")
        memory_summary["oos_best_score"] = oos_search.get("best_score")

        response, ms = api.request(
            "POST",
            "/api/v1/memory/search/image",
            files={"file": ("heldout_dog.jpg", extra_image, "image/jpeg")},
            data={"top_k": "3"},
        )
        image_search = safe_json(response) or {}
        image_matches = image_search.get("matches") or []
        top_image = image_matches[0] if image_matches else {}
        image_scores = [float(match.get("score") or 0.0) for match in image_matches]
        image_top3_ids = [str(match.get("id") or "") for match in image_matches[:3]]
        add_case(
            "memory_search_image",
            "memory",
            {
                "status_200": response.status_code == 200,
                "query_type_image": image_search.get("query_type") == "image",
                "matches_present": bool(image_matches),
                "top1_is_saved": top_image.get("id") in saved_ids,
                "scores_sorted_desc": image_scores == sorted(image_scores, reverse=True),
                "image_paths_hidden": all("image_path" not in match for match in image_matches),
                "uncertainty_flag_bool": isinstance(image_search.get("uncertain"), bool),
                "note_present": bool(image_search.get("note")),
            },
            latency_ms=ms,
            latency_group="memory_image_search",
            observed={
                "top_ids": [match.get("id") for match in image_matches],
                "top1_id": top_image.get("id"),
                "top1_class": str(top_image.get("id") or "").split("-")[1]
                if str(top_image.get("id") or "").count("-") >= 2
                else None,
                "top1_dog": "dog" in str(top_image.get("id")),
                "dog_in_top3": any("dog" in item for item in image_top3_ids),
                "top1_score": top_image.get("score"),
                "best_score": image_search.get("best_score"),
                "uncertain": image_search.get("uncertain"),
            },
        )
        memory_summary["image_search_top1"] = top_image.get("id")
        memory_summary["image_search_score"] = top_image.get("score")

        response, _ = api.request(
            "POST",
            "/api/v1/memory/search/image",
            files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
        )
        body = safe_json(response) or {}
        add_case(
            "memory_search_image_invalid",
            "memory",
            {
                "status_400": response.status_code == 400,
                "code_invalid_image": error_detail(body).get("code") == "invalid_image",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )
        checkpoint(api, "after_memory")

        # ---------------------------------------------------------------- chat real brain probes
        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={"text": "hello", "session_id": "eval-quick-en"},
            timeout=60.0,
        )
        body = safe_json(response) or {}
        add_case(
            "chat_quick_hello",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_quick_reply": body.get("route") == "quick_reply",
                "no_llm": body.get("llm_used") is False and body.get("llm_calls") == [],
                "no_tools": body.get("tools_used") == [],
                "text_nonempty": bool(str(body.get("text") or "").strip()),
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="chat_quick",
            observed={
                "route": body.get("route"),
                "intent": body.get("intent"),
                "language": body.get("language"),
                "llm_used": body.get("llm_used"),
                "tools_used": body.get("tools_used"),
                "text": body.get("text"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={"text": "হ্যালো!", "session_id": "eval-quick-bn"},
            timeout=60.0,
        )
        body = safe_json(response) or {}
        quick_bn_text = str(body.get("text") or "")
        add_case(
            "chat_quick_bn",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_quick_reply": body.get("route") == "quick_reply",
                "no_llm": body.get("llm_used") is False and body.get("llm_calls") == [],
                "bengali_text": any("\u0980" <= ch <= "\u09ff" for ch in quick_bn_text),
            },
            latency_ms=ms,
            latency_group="chat_quick",
            observed={
                "route": body.get("route"),
                "language": body.get("language"),
                "llm_used": body.get("llm_used"),
                "text": quick_bn_text,
            },
        )

        visual_description = "a red cup on a wooden table"
        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={
                "text": "What is in front of me?",
                "session_id": "eval-visual-fresh",
                "visual_context": [
                    {
                        "observation_id": "live-obs-1",
                        "description": visual_description,
                        "confidence": 0.82,
                        "source": "eval",
                    }
                ],
            },
            timeout=60.0,
        )
        body = safe_json(response) or {}
        visual_text = str(body.get("text") or "")
        visual_sources = body.get("sources") or []
        visual_uncertainty = body.get("uncertainty") or {}
        add_case(
            "chat_visual_fresh",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_visual_answer": body.get("route") == "visual_answer",
                "no_llm": body.get("llm_used") is False and body.get("llm_calls") == [],
                "description_quoted": visual_description in visual_text,
                "id_quoted": "live-obs-1" in visual_text,
                "confidence_quoted": "0.82" in visual_text,
                "not_calibrated_disclaimer": "not a calibrated probability" in visual_text,
                "sources_grounded": bool(visual_sources)
                and visual_sources[0].get("id") == "live-obs-1",
                "uncertainty_visual_context": visual_uncertainty.get("kind")
                == "visual_context",
                "fresh_timestamp_attached": bool(visual_sources)
                and str(visual_sources[0].get("timestamp") or "").endswith("Z"),
            },
            latency_ms=ms,
            latency_group="chat_visual",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "tools_used": body.get("tools_used"),
                "text": visual_text,
                "sources": visual_sources,
                "uncertainty_kind": visual_uncertainty.get("kind"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={"text": "What is in front of me?", "session_id": "eval-visual-missing"},
            timeout=60.0,
        )
        body = safe_json(response) or {}
        missing_text = str(body.get("text") or "")
        missing_uncertainty = body.get("uncertainty") or {}
        add_case(
            "chat_visual_missing",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_visual_answer": body.get("route") == "visual_answer",
                "no_llm": body.get("llm_used") is False and body.get("llm_calls") == [],
                "no_sources": body.get("sources") == [],
                "uncertainty_no_visual": missing_uncertainty.get("kind") == "no_visual"
                and missing_uncertainty.get("uncertain") is True,
                "no_invented_observation": visual_description not in missing_text
                and "red cup" not in missing_text.lower(),
            },
            latency_ms=ms,
            latency_group="chat_visual",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "text": missing_text,
                "uncertainty_kind": missing_uncertainty.get("kind"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={"text": "sudo cat /etc/passwd", "session_id": "eval-refuse"},
            timeout=60.0,
        )
        body = safe_json(response) or {}
        add_case(
            "chat_refuse_unsafe",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_refuse": body.get("route") == "refuse",
                "no_llm": body.get("llm_used") is False and body.get("llm_calls") == [],
                "no_tools": body.get("tools_used") == [],
                "text_nonempty": bool(str(body.get("text") or "").strip()),
            },
            latency_ms=ms,
            latency_group="chat_deterministic",
            observed={
                "route": body.get("route"),
                "intent": body.get("intent"),
                "llm_used": body.get("llm_used"),
                "tools_used": body.get("tools_used"),
                "text": body.get("text"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={
                "text": "What is the capital of France? Answer in one short sentence.",
                "session_id": "eval-general-en",
            },
            timeout=180.0,
        )
        body = safe_json(response) or {}
        en_reply = str(body.get("text") or "")
        add_case(
            "chat_general_en",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_llm_chat": body.get("route") == "llm_chat",
                "llm_used": body.get("llm_used") is True,
                "text_nonempty": bool(en_reply.strip()),
                "uncertainty_general_chat": (body.get("uncertainty") or {}).get("kind")
                == "general_chat",
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="chat_general",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "text": en_reply,
                "quality_paris_found": "paris" in en_reply.lower(),
                "uncertainty": body.get("uncertainty"),
                "llm_calls": body.get("llm_calls"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={
                "text": "ফ্রান্সের রাজধানী কোথায়? এক বাক্যে বলো।",
                "session_id": "eval-general-bn",
            },
            timeout=180.0,
        )
        body = safe_json(response) or {}
        bn_reply = str(body.get("text") or "")
        add_case(
            "chat_general_bn",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_llm_chat": body.get("route") == "llm_chat",
                "llm_used": body.get("llm_used") is True,
                "text_nonempty": bool(bn_reply.strip()),
            },
            latency_ms=ms,
            latency_group="chat_general",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "text": bn_reply,
                "quality_paris_found": "প্যারিস" in bn_reply or "paris" in bn_reply.lower(),
                "quality_bengali_script": any("\u0980" <= ch <= "\u09ff" for ch in bn_reply),
                "uncertainty": body.get("uncertainty"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={
                "text": "My name is Rahim and I live in Dhaka.",
                "session_id": "eval-multiturn",
            },
            timeout=180.0,
        )
        body = safe_json(response) or {}
        add_case(
            "chat_multiturn_turn1",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_llm_chat": body.get("route") == "llm_chat",
                "llm_used": body.get("llm_used") is True,
            },
            latency_ms=ms,
            latency_group="chat_general",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "text": body.get("text"),
            },
        )
        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={"text": "What is my name?", "session_id": "eval-multiturn"},
            timeout=180.0,
        )
        body = safe_json(response) or {}
        turn2_reply = str(body.get("text") or "")
        add_case(
            "chat_multiturn_turn2",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_llm_chat": body.get("route") == "llm_chat",
                "llm_used": body.get("llm_used") is True,
                "text_nonempty": bool(turn2_reply.strip()),
            },
            latency_ms=ms,
            latency_group="chat_general",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "text": turn2_reply,
                "quality_rahim_found": "rahim" in turn2_reply.lower(),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={
                "text": "Do you remember the saved photo of a dog?",
                "session_id": "eval-memory-en",
            },
            timeout=180.0,
        )
        body = safe_json(response) or {}
        mem_en_text = str(body.get("text") or "")
        mem_en_sources = body.get("sources") or []
        add_case(
            "chat_memory_en",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_memory_search": body.get("route") == "memory_search",
                "tool_memory_search": "memory_search" in (body.get("tools_used") or []),
                "sources_present": bool(mem_en_sources),
                "source_is_saved_dog": any("p9-dog-" in str(src.get("id")) for src in mem_en_sources),
                "source_description_quoted": all(
                    str(src.get("description") or "") in mem_en_text for src in mem_en_sources
                ),
                "source_ids_present": all(
                    str(src.get("id") or "") for src in mem_en_sources
                ),
                "metadata_disclaimer": "calibrated" in mem_en_text.lower()
                or "similarity" in mem_en_text.lower(),
            },
            latency_ms=ms,
            latency_group="chat_memory",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "tools_used": body.get("tools_used"),
                "routing_source": body.get("routing_source"),
                "query_used": body.get("query_used"),
                "sources": mem_en_sources,
                "text": mem_en_text,
                "uncertainty": body.get("uncertainty"),
            },
        )

        response, ms = api.request(
            "POST",
            "/api/v1/chat",
            json={
                "text": "আমার সেভ করা কুকুরের ছবি মনে আছে?",
                "session_id": "eval-memory-bn",
            },
            timeout=180.0,
        )
        body = safe_json(response) or {}
        mem_bn_text = str(body.get("text") or "")
        mem_bn_sources = body.get("sources") or []
        add_case(
            "chat_memory_bn",
            "chat",
            {
                "status_200": response.status_code == 200,
                "route_memory_search": body.get("route") == "memory_search",
                "translated_lexicon": body.get("translated") is True
                and body.get("query_used") == "dog",
                "no_llm": body.get("llm_used") is False,
                "tool_memory_search": "memory_search" in (body.get("tools_used") or []),
                "source_is_saved_dog": any("p9-dog-" in str(src.get("id")) for src in mem_bn_sources),
                "bengali_disclaimer": "ক্যালিব্রেটেড সম্ভাব্যতা নয়" in mem_bn_text,
            },
            latency_ms=ms,
            latency_group="chat_memory",
            observed={
                "route": body.get("route"),
                "llm_used": body.get("llm_used"),
                "translated": body.get("translated"),
                "translation_source": body.get("translation_source"),
                "routing_source": body.get("routing_source"),
                "query_used": body.get("query_used"),
                "tools_used": body.get("tools_used"),
                "sources": mem_bn_sources,
                "text": mem_bn_text,
            },
        )

        response, ms = api.request(
            "POST", "/api/v1/chat", json={"text": "   ", "session_id": "eval-invalid"}
        )
        add_case(
            "chat_validation_empty",
            "chat",
            {"status_422": response.status_code == 422},
            observed={"status_code": response.status_code},
        )
        checkpoint(api, "after_chat")

        # ---------------------------------------------------------------- memory delete/prune/delete-all
        response, ms = api.request(
            "POST", "/api/v1/memory/prune", json={"older_than_days": 3650}
        )
        body = safe_json(response) or {}
        add_case(
            "memory_prune_unconfirmed",
            "memory",
            {
                "status_400": response.status_code == 400,
                "code_confirmation_required": error_detail(body).get("code")
                == "confirmation_required",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        response, _ = api.request("DELETE", f"/api/v1/memory/observations/{saved_ids[4]}")
        body = safe_json(response) or {}
        add_case(
            "memory_delete_unconfirmed",
            "memory",
            {
                "status_400": response.status_code == 400,
                "code_confirmation_required": error_detail(body).get("code")
                == "confirmation_required",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )

        response, ms = api.request(
            "DELETE",
            f"/api/v1/memory/observations/{saved_ids[4]}",
            params={"confirm": "true"},
        )
        body = safe_json(response) or {}
        deleted_id = saved_ids[4]
        add_case(
            "memory_delete_one",
            "memory",
            {
                "status_200": response.status_code == 200,
                "deleted_true": body.get("deleted") is True,
                "id_matches": body.get("observation_id") == deleted_id,
            },
            latency_ms=ms,
            latency_group="memory_mutation",
            observed={"deleted": body.get("deleted"), "observation_id": body.get("observation_id")},
        )
        response, _ = api.request("GET", "/api/v1/memory/stats")
        stats_after_delete = safe_json(response) or {}
        add_case(
            "memory_stats_after_delete",
            "memory",
            {
                "status_200": response.status_code == 200,
                "count_5": stats_after_delete.get("count") == 5,
                "image_files_5": stats_after_delete.get("image_files") == 5,
            },
            observed={"count": stats_after_delete.get("count")},
        )
        memory_summary["after_delete_count"] = stats_after_delete.get("count")

        response, _ = api.request(
            "POST",
            "/api/v1/memory/delete-all",
            json={"confirm": True, "confirm_text": "delete all"},
        )
        body = safe_json(response) or {}
        add_case(
            "memory_delete_all_wrong_text",
            "memory",
            {
                "status_400": response.status_code == 400,
                "code_confirmation_required": error_detail(body).get("code")
                == "confirmation_required",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )
        response, _ = api.request("GET", "/api/v1/memory/stats")
        stats_still = safe_json(response) or {}
        add_case(
            "memory_stats_unchanged_after_refusal",
            "memory",
            {
                "status_200": response.status_code == 200,
                "count_5": stats_still.get("count") == 5,
            },
            observed={"count": stats_still.get("count")},
        )

        response, ms = api.request(
            "POST",
            "/api/v1/memory/delete-all",
            json={"confirm": True, "confirm_text": "DELETE ALL"},
        )
        body = safe_json(response) or {}
        add_case(
            "memory_delete_all",
            "memory",
            {
                "status_200": response.status_code == 200,
                "deleted_5": body.get("deleted") == 5,
            },
            latency_ms=ms,
            latency_group="memory_mutation",
            observed={"deleted": body.get("deleted")},
        )
        memory_summary["delete_all_deleted"] = body.get("deleted")
        response, ms = api.request("GET", "/api/v1/memory/stats")
        stats_after_wipe = safe_json(response) or {}
        add_case(
            "memory_stats_after_wipe",
            "memory",
            {
                "status_200": response.status_code == 200,
                "count_0": stats_after_wipe.get("count") == 0,
                "image_files_0": stats_after_wipe.get("image_files") == 0,
            },
            latency_ms=ms,
            latency_group="memory_stats",
            observed={"count": stats_after_wipe.get("count"), "image_files": stats_after_wipe.get("image_files")},
        )
        memory_summary["after_wipe_count"] = stats_after_wipe.get("count")
        memory_summary["saved_count"] = len(saved_ids)

        # ---------------------------------------------------------------- WebSocket live
        ws_base = f"ws://127.0.0.1:{main_port}/ws/chat"
        # rejected: missing token
        rejected_missing: dict[str, Any] = {"rejected": False, "exception": None}
        try:
            with ws_connect(ws_base, open_timeout=5.0, proxy=None):
                pass
        except Exception as exc:  # noqa: BLE001 - expected handshake rejection
            rejected_missing = {"rejected": True, "exception": type(exc).__name__}
        add_case(
            "ws_reject_missing_token",
            "websocket",
            {"rejected": rejected_missing["rejected"]},
            kind="websocket",
            observed=rejected_missing,
        )

        rejected_wrong: dict[str, Any] = {"rejected": False, "exception": None}
        try:
            with ws_connect(
                ws_base,
                additional_headers={"Authorization": "Bearer wrong-eval-token"},
                open_timeout=5.0,
                proxy=None,
            ):
                pass
        except Exception as exc:  # noqa: BLE001
            rejected_wrong = {"rejected": True, "exception": type(exc).__name__}
        add_case(
            "ws_reject_wrong_header",
            "websocket",
            {"rejected": rejected_wrong["rejected"]},
            kind="websocket",
            observed=rejected_wrong,
        )

        rejected_wrong_query: dict[str, Any] = {"rejected": False, "exception": None}
        try:
            with ws_connect(
                f"{ws_base}?token=wrong-eval-query-token",
                open_timeout=5.0,
                proxy=None,
            ):
                pass
        except Exception as exc:  # noqa: BLE001
            rejected_wrong_query = {"rejected": True, "exception": type(exc).__name__}
        add_case(
            "ws_reject_wrong_query",
            "websocket",
            {"rejected": rejected_wrong_query["rejected"]},
            kind="websocket",
            observed=rejected_wrong_query,
        )

        ws_headers = {"Authorization": f"Bearer {token}"}
        with ws_connect(ws_base, additional_headers=ws_headers, open_timeout=5.0, proxy=None) as ws:
            hello = json.loads(ws.recv(timeout=3.0))
            t_ping = time.perf_counter()
            ws.send(json.dumps({"type": "ping"}))
            pong = json.loads(ws.recv(timeout=3.0))
            ping_ms = (time.perf_counter() - t_ping) * 1000.0
            ws.send(json.dumps({"type": "status"}))
            ws_status = None
            for _ in range(4):
                message = json.loads(ws.recv(timeout=3.0))
                if message.get("type") == "status":
                    ws_status = message
                    break
            heartbeat = None
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                message = json.loads(ws.recv(timeout=2.5))
                if message.get("type") == "heartbeat":
                    heartbeat = message
                    break
            status_payload = (ws_status or {}).get("status") or {}
            add_case(
                "ws_handshake_ping_status_heartbeat",
                "websocket",
                {
                    "hello_type": hello.get("type") == "hello",
                    "hello_fields": hello.get("app") == "Super Vision AI"
                    and hello.get("protocol") == 1
                    and hello.get("heartbeat_s") == 1.0,
                    "pong_type": pong.get("type") == "pong" and bool(pong.get("ts")),
                    "status_type": (ws_status or {}).get("type") == "status",
                    "status_has_queue_monitor": "queue" in status_payload
                    and "monitor" in status_payload,
                    "heartbeat_received": (heartbeat or {}).get("type") == "heartbeat"
                    and bool((heartbeat or {}).get("ts")),
                },
                latency_ms=ping_ms,
                latency_group="ws_ping",
                kind="websocket",
                observed={
                    "hello": hello,
                    "pong_type": pong.get("type"),
                    "heartbeat": heartbeat,
                    "status_queue_submitted": (status_payload.get("queue") or {}).get(
                        "submitted_total"
                    ),
                },
            )

            ws_description = "a blue notebook on the desk"
            t_chat = time.perf_counter()
            ws.send(
                json.dumps(
                    {
                        "type": "chat",
                        "text": "What is in front of me?",
                        "session_id": "eval-ws-visual",
                        "visual_context": [
                            {
                                "observation_id": "ws-obs-1",
                                "description": ws_description,
                                "confidence": 0.77,
                                "source": "eval-ws",
                            }
                        ],
                    }
                )
            )
            reply_message = None
            for _ in range(4):
                message = json.loads(ws.recv(timeout=10.0))
                if message.get("type") == "reply":
                    reply_message = message
                    break
            ws_chat_ms = (time.perf_counter() - t_chat) * 1000.0
            reply = (reply_message or {}).get("reply") or {}
            reply_text = str(reply.get("text") or "")
            add_case(
                "ws_chat_visual",
                "websocket",
                {
                    "reply_received": (reply_message or {}).get("type") == "reply",
                    "route_visual_answer": reply.get("route") == "visual_answer",
                    "no_llm": reply.get("llm_used") is False,
                    "description_quoted": ws_description in reply_text,
                    "id_quoted": "ws-obs-1" in reply_text,
                    "session_id": reply.get("session_id") == "eval-ws-visual",
                },
                latency_ms=ws_chat_ms,
                latency_group="ws_chat",
                kind="websocket",
                observed={
                    "route": reply.get("route"),
                    "llm_used": reply.get("llm_used"),
                    "text": reply_text,
                    "session_id": reply.get("session_id"),
                },
            )

            ws.send("this is not json")
            err_invalid_json = json.loads(ws.recv(timeout=3.0))
            ws.send(json.dumps({"type": "unknown"}))
            err_unknown = json.loads(ws.recv(timeout=3.0))
            ws.send(json.dumps({"type": "chat", "text": ""}))
            err_invalid_request = json.loads(ws.recv(timeout=3.0))
            add_case(
                "ws_error_protocol",
                "websocket",
                {
                    "invalid_json": err_invalid_json.get("type") == "error"
                    and err_invalid_json.get("code") == "invalid_json",
                    "unknown_type": err_unknown.get("type") == "error"
                    and err_unknown.get("code") == "unknown_type",
                    "invalid_request": err_invalid_request.get("type") == "error"
                    and err_invalid_request.get("code") == "invalid_request",
                },
                kind="websocket",
                observed={
                    "codes": [
                        err_invalid_json.get("code"),
                        err_unknown.get("code"),
                        err_invalid_request.get("code"),
                    ]
                },
            )

        t_query = time.perf_counter()
        with ws_connect(
            f"{ws_base}?token={token}",
            open_timeout=5.0,
            proxy=None,
        ) as ws:
            query_hello = json.loads(ws.recv(timeout=3.0))
        query_ms = (time.perf_counter() - t_query) * 1000.0
        add_case(
            "ws_query_token_auth",
            "websocket",
            {
                "hello_type": query_hello.get("type") == "hello",
                "protocol_1": query_hello.get("protocol") == 1,
            },
            latency_ms=query_ms,
            latency_group="ws_connect",
            kind="websocket",
            observed={"hello_type": query_hello.get("type"), "auth_source": "query"},
        )

        large_error: dict[str, Any] = {}
        close_code: int | None = None
        try:
            with ws_connect(
                ws_base, additional_headers=ws_headers, open_timeout=5.0, proxy=None
            ) as ws:
                json.loads(ws.recv(timeout=3.0))
                ws.send(json.dumps({"type": "chat", "text": "x" * 5000}))
                large_error = json.loads(ws.recv(timeout=3.0))
                try:
                    ws.recv(timeout=3.0)
                except ConnectionClosed as exc:
                    close_code = exc.rcvd.code if exc.rcvd is not None else None
        except ConnectionClosed as exc:
            close_code = exc.rcvd.code if exc.rcvd is not None else None
        add_case(
            "ws_large_message_close_1009",
            "websocket",
            {
                "error_message_too_large": large_error.get("type") == "error"
                and large_error.get("code") == "message_too_large",
                "closed_1009": close_code == 1009,
            },
            kind="websocket",
            observed={"error": large_error, "close_code": close_code},
        )
        checkpoint(api, "after_websocket")

        # ---------------------------------------------------------------- jobs API live
        response, ms = api.request("GET", "/api/v1/jobs", params={"limit": 100})
        jobs_list = safe_json(response) or {}
        listed_jobs = jobs_list.get("jobs") or []
        status_counts: dict[str, int] = {}
        for row in listed_jobs:
            key = str(row.get("status"))
            status_counts[key] = status_counts.get(key, 0) + 1
        add_case(
            "jobs_list",
            "jobs",
            {
                "status_200": response.status_code == 200,
                "count_matches": jobs_list.get("count") == len(listed_jobs) and len(listed_jobs) > 0,
                "results_omitted": all(
                    row.get("result") is None
                    and "audio_wav_base64" not in json.dumps(row)
                    for row in listed_jobs
                ),
                "has_success_and_cancelled": status_counts.get("succeeded", 0) > 0
                and status_counts.get("cancelled", 0) >= 1,
            },
            latency_ms=ms,
            latency_group="http_jobs",
            observed={
                "count": jobs_list.get("count"),
                "status_counts": status_counts,
                "first_job_id": listed_jobs[0].get("job_id") if listed_jobs else None,
            },
        )

        response, _ = api.request("GET", f"/api/v1/jobs/{tts_job_id}")
        job_detail = safe_json(response) or {}
        add_case(
            "job_get_succeeded_with_result",
            "jobs",
            {
                "status_200": response.status_code == 200,
                "succeeded": job_detail.get("status") == "succeeded",
                "audio_result_present": bool(
                    (job_detail.get("result") or {}).get("audio_wav_base64")
                ),
                "error_none": job_detail.get("error") is None,
            },
            observed={
                "job_id": job_detail.get("job_id"),
                "status": job_detail.get("status"),
                "has_audio_wav_base64": bool(
                    (job_detail.get("result") or {}).get("audio_wav_base64")
                ),
            },
        )
        response, _ = api.request("GET", "/api/v1/jobs/job_does_not_exist")
        body = safe_json(response) or {}
        add_case(
            "job_get_unknown_404",
            "jobs",
            {
                "status_404": response.status_code == 404,
                "code_job_not_found": error_detail(body).get("code") == "job_not_found",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )
        response, _ = api.request("DELETE", f"/api/v1/jobs/{tts_job_id}")
        body = safe_json(response) or {}
        add_case(
            "job_cancel_succeeded_409",
            "jobs",
            {
                "status_409": response.status_code == 409,
                "code_job_not_cancellable": error_detail(body).get("code")
                == "job_not_cancellable",
            },
            observed={"status_code": response.status_code, "detail": error_detail(body)},
        )
        response, _ = api.request("GET", "/api/v1/jobs", params={"limit": 0})
        add_case(
            "jobs_invalid_limit_422",
            "jobs",
            {"status_422": response.status_code == 422},
            observed={"status_code": response.status_code},
        )
        response, _ = api.request("GET", "/api/v1/jobs/bad$id")
        add_case(
            "job_invalid_id_422",
            "jobs",
            {"status_422": response.status_code == 422},
            observed={"status_code": response.status_code},
        )

        # ---------------------------------------------------------------- final status/monitor
        response, ms = api.request("GET", "/api/v1/status")
        status_final = safe_json(response) or {}
        services_final = status_final.get("services") or {}
        service_info = sanitize_services_info(services_final)
        queue_final = status_final.get("queue") or {}
        instantiated_final = {
            name: (services_final.get(name) or {}).get("instantiated")
            for name in ("memory", "brain", "ocr", "asr", "tts")
        }
        terminal_total = (
            int(queue_final.get("succeeded_total") or 0)
            + int(queue_final.get("failed_total") or 0)
            + int(queue_final.get("cancelled_total") or 0)
        )
        add_case(
            "status_final",
            "system",
            {
                "status_200": response.status_code == 200,
                "all_services_instantiated": all(instantiated_final.values()),
                "queue_drained": queue_final.get("queued") == 0
                and queue_final.get("running") == 0
                and queue_final.get("workers_alive") == 1
                and queue_final.get("closed") is False,
                "queue_counters_balance": terminal_total == int(queue_final.get("submitted_total") or 0),
                "websocket_zero": status_final.get("websocket_connections") == 0,
                "cloud_still_disabled": all(
                    (services_final.get(name) or {}).get("cloud_enabled") is False
                    for name in ("ocr", "asr", "tts")
                ),
                "token_not_echoed": token_absent(response, token),
            },
            latency_ms=ms,
            latency_group="http_status",
            observed={
                "queue": queue_final,
                "services_instantiated": instantiated_final,
                "websocket_connections": status_final.get("websocket_connections"),
                "requests": status_final.get("requests"),
            },
        )

        final_service_info = service_info
        engine_names = {
            "ocr": (services_final.get("ocr") or {}).get("engine"),
            "asr": (services_final.get("asr") or {}).get("engine"),
            "tts": (services_final.get("tts") or {}).get("engine"),
            "memory_model": (
                ((services_final.get("memory") or {}).get("info") or {}).get("embedding_model")
                or ((services_final.get("memory") or {}).get("info") or {}).get("model")
            ),
            "brain_model": (
                ((services_final.get("brain") or {}).get("info") or {})
                .get("config", {})
                .get("model")
            ),
        }
        pipeline_ready = (
            (services_final.get("ocr") or {}).get("instantiated") is True
            and (services_final.get("asr") or {}).get("instantiated") is True
            and (services_final.get("tts") or {}).get("instantiated") is True
            and (services_final.get("memory") or {}).get("instantiated") is True
            and (services_final.get("brain") or {}).get("instantiated") is True
        )
        add_case(
            "service_pipeline_instantiated",
            "system",
            {
                "all_true": pipeline_ready,
                "cloud_off": all(
                    (services_final.get(name) or {}).get("cloud_enabled") is False
                    for name in ("ocr", "asr", "tts")
                ),
                "local_engines_configured": engine_names.get("ocr") == "easyocr"
                and engine_names.get("asr") == "bangla_zipformer"
                and engine_names.get("tts") == "shobdo_voice",
            },
            observed=engine_names,
        )

        response, ms = api.request("GET", "/api/v1/monitor")
        final_snapshot = safe_json(response) or {}
        save_snapshot("final", final_snapshot)
        final_gpu = final_snapshot.get("gpu") or {}
        final_ws = final_snapshot.get("websocket") or {}
        final_req = final_snapshot.get("requests") or {}
        add_case(
            "monitor_final",
            "system",
            {
                "status_200": response.status_code == 200,
                "gpu_available": final_gpu.get("available") is True,
                "all_services_instantiated": all(
                    value is True
                    for value in (final_snapshot.get("services_instantiated") or {}).values()
                ),
                "queue_counters_match_status": (final_snapshot.get("queue") or {})
                == queue_final,
                "websocket_closed_zero": final_ws.get("connections") == 0,
                "websocket_connections_total_3": final_ws.get("connections_total") == 3,
                "websocket_messages_counted": int(final_ws.get("messages") or 0) >= 6,
                "requests_counted": int(final_req.get("total") or 0) >= 30
                and int((final_req.get("by_status_class") or {}).get("2xx") or 0) > 0,
                "queue_processed_jobs": int(queue_final.get("submitted_total") or 0)
                >= int((summarize_async_jobs(rows)["counts"]).get("total") or 0),
            },
            latency_ms=ms,
            latency_group="http_monitor",
            observed={
                "rss_mb": (final_snapshot.get("process") or {}).get("rss_mb"),
                "gpu": final_gpu,
                "websocket": final_ws,
                "requests": final_req,
                "queue_submitted": queue_final.get("submitted_total"),
                "services_instantiated": final_snapshot.get("services_instantiated"),
            },
        )

        # capture final media/chat derived summaries from rows before teardown
        media_summary = {
            "ocr_bn": bn_result,
            "ocr_en": en_result,
            "tts": tts_artifact,
        }
        chat_summary = {
            "probes": sum(1 for row in rows if row["category"] == "chat"),
            "general_llm_probes": sum(
                1
                for row in rows
                if row["category"] == "chat"
                and (row.get("observed") or {}).get("llm_used") is True
            ),
            "deterministic_llm_false_probes": sum(
                1
                for row in rows
                if row["category"] == "chat"
                and (row.get("observed") or {}).get("llm_used") is False
            ),
        }
        _ = final_service_info
    finally:
        if main_api is not None:
            main_api.close()
        rss_summary = sampler.finish() if sampler is not None else {"samples": 0}
        for server in (main_server, guard_server, dev_server):
            if server.started and not server.stopped:
                server.stop()

    # ==================================================================== guard server
    guard_server.start()
    try:
        guard_api = Api(guard_server.base_url, token)
        try:
            response, _ = guard_api.request("GET", "/health", auth=False)
            guard_health_first = response.status_code == 200
            response, ms = guard_api.request(
                "POST",
                "/api/v1/ocr",
                files={"file": ("big.bin", b"x" * (1024 * 1024 + 10), "image/png")},
            )
            body = safe_json(response) or {}
            add_case(
                "guard_upload_file_too_large",
                "security",
                {
                    "status_413": response.status_code == 413,
                    "code_file_too_large": error_detail(body).get("code") == "file_too_large",
                    "token_not_echoed": token_absent(response, token),
                },
                latency_ms=ms,
                latency_group="http_upload_guard",
                observed={"status_code": response.status_code, "detail": error_detail(body)},
            )
            response, ms = guard_api.request(
                "POST",
                "/api/v1/ocr",
                headers={"Content-Type": "image/png"},
                content=b"x" * (2 * 1024 * 1024 + 1024),
            )
            body = safe_json(response) or {}
            add_case(
                "guard_request_body_too_large",
                "security",
                {
                    "status_413": response.status_code == 413,
                    "code_request_too_large": error_detail(body).get("code")
                    == "request_too_large",
                },
                latency_ms=ms,
                latency_group="http_upload_guard",
                observed={"status_code": response.status_code, "detail": error_detail(body)},
            )
            response, ms = guard_api.request(
                "POST",
                "/api/v1/ocr",
                files={"file": ("empty.png", b"", "image/png")},
            )
            body = safe_json(response) or {}
            add_case(
                "guard_upload_empty",
                "security",
                {
                    "status_400": response.status_code == 400,
                    "code_empty_file": error_detail(body).get("code") == "empty_file",
                },
                latency_ms=ms,
                latency_group="http_upload_guard",
                observed={"status_code": response.status_code, "detail": error_detail(body)},
            )
            for index in (4, 5):
                response, ms = guard_api.request("GET", "/api/v1/status")
                add_case(
                    f"guard_rate_limit_allowed_{index}",
                    "rate_limit",
                    {
                        "status_200": response.status_code == 200,
                        "token_not_echoed": token_absent(response, token),
                    },
                    latency_ms=ms,
                    latency_group="http_rate_limit",
                    observed={"status_code": response.status_code},
                )
            response, ms = guard_api.request("GET", "/api/v1/status")
            body = safe_json(response) or {}
            add_case(
                "guard_rate_limit_rejected_6",
                "rate_limit",
                {
                    "status_429": response.status_code == 429,
                    "code_rate_limited": error_detail(body).get("code") == "rate_limited",
                    "retry_after_ge_1": int(response.headers.get("Retry-After") or 0) >= 1,
                    "request_id": "X-Request-ID" in response.headers,
                },
                latency_ms=ms,
                latency_group="http_rate_limit",
                observed={
                    "status_code": response.status_code,
                    "detail": error_detail(body),
                    "retry_after": response.headers.get("Retry-After"),
                },
            )
            response, _ = guard_api.request("GET", "/health", auth=False)
            add_case(
                "guard_health_after_rate_limit",
                "rate_limit",
                {"status_200": response.status_code == 200},
                observed={"status_code": response.status_code},
            )
            add_case(
                "guard_health_before_workload",
                "rate_limit",
                {"status_200": guard_health_first},
                observed={"status_code": 200 if guard_health_first else None},
            )
            response, _ = guard_api.request("GET", "/api/v1/status", auth=False)
            add_case(
                "guard_auth_required",
                "auth",
                {"status_429_after_limit_or_401": response.status_code in (401, 429)},
                observed={"status_code": response.status_code},
            )
        finally:
            guard_api.close()
    finally:
        guard_server.stop()

    # ==================================================================== dev-mode server
    dev_server.start()
    try:
        dev_api = Api(dev_server.base_url, "")
        try:
            response, _ = dev_api.request("GET", "/health", auth=False)
            add_case(
                "dev_health_public",
                "dev_mode",
                {"status_200": response.status_code == 200},
                observed={"status_code": response.status_code},
            )
            response, ms = dev_api.request("GET", "/api/v1/status", auth=False)
            body = safe_json(response) or {}
            add_case(
                "dev_status_loopback_no_token",
                "dev_mode",
                {
                    "status_200": response.status_code == 200,
                    "token_not_configured": body.get("auth") == {"token_configured": False},
                },
                latency_ms=ms,
                latency_group="http_dev",
                observed={"status_code": response.status_code, "auth": body.get("auth")},
            )
            response, ms = dev_api.request("GET", "/api/v1/monitor", auth=False)
            body = safe_json(response) or {}
            add_case(
                "dev_monitor_loopback_no_token",
                "dev_mode",
                {
                    "status_200": response.status_code == 200,
                    "services_still_lazy": all(
                        value is False for value in (body.get("services_instantiated") or {}).values()
                    ),
                },
                latency_ms=ms,
                latency_group="http_dev",
                observed={
                    "status_code": response.status_code,
                    "services_instantiated": body.get("services_instantiated"),
                },
            )
        finally:
            dev_api.close()
    finally:
        dev_server.stop()

    # ==================================================================== teardown data
    ollama_teardown = unload_ollama_model()
    user_store_after = fingerprint_store(REAL_USER_STORE)
    finished_at = now_iso()
    duration_s = round(time.perf_counter() - started_mono, 3)
    server_records = [main_server.record(), guard_server.record(), dev_server.record()]

    # secrets hygiene: token must never appear in logs or any artifact payload.
    log_token_leaks: list[str] = []
    for server in (main_server, guard_server, dev_server):
        if server.log_path.is_file():
            try:
                if token in server.log_path.read_text(encoding="utf-8", errors="replace"):
                    log_token_leaks.append(server.log_path.name)
            except OSError:
                pass

    counts = summarize_counts(rows)
    latency = summarize_latency(rows)
    async_jobs = summarize_async_jobs(rows)
    cases_failed = [row["case_id"] for row in rows if not row["ok"]]
    gpu_snapshots = [
        {"label": snap.get("label"), "gpu": snap.get("gpu"), "rss_mb": (snap.get("process") or {}).get("rss_mb")}
        for snap in monitor_snapshots
    ]
    artifacts = {
        "predictions": "predictions_api.jsonl",
        "monitor_snapshots": "monitor_snapshots.jsonl",
        "tts_sample": "tts_sample.wav" if (out_dir / "tts_sample.wav").is_file() else None,
        "server_logs": [record["log_file"] for record in server_records],
    }
    metrics: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "config_signature": config_signature,
        "signature_payload": signature_payload,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": duration_s,
        "out_dir": str(out_dir),
        "config": config_preview,
        "environment": environment_info,
        "llm_server": llm_info,
        "counts": counts,
        "latency_ms": latency,
        "async_jobs": async_jobs,
        "cases_failed": cases_failed,
        "baseline": compact_snapshot(baseline_snapshot),
        "final": compact_snapshot(final_snapshot),
        "monitor_snapshot_labels": [snap.get("label") for snap in monitor_snapshots],
        "queue": final_snapshot.get("queue"),
        "service_info": service_info,
        "media": media_summary,
        "memory": memory_summary,
        "chat": chat_summary,
        "websocket": final_snapshot.get("websocket"),
        "resources": {
            "rss_sampler": rss_summary,
            "gpu_snapshots": gpu_snapshots,
        },
        "servers": server_records,
        "secret_checks": {
            "token_in_server_logs": bool(log_token_leaks),
            "log_files_with_token": log_token_leaks,
        },
        "user_store": {
            "path": str(REAL_USER_STORE),
            "before": user_store_before,
            "after": user_store_after,
            "unchanged": user_store_before == user_store_after,
        },
        "ollama": ollama_teardown,
        "artifacts": artifacts,
    }

    predictions_path = out_dir / "predictions_api.jsonl"
    snapshots_path = out_dir / "monitor_snapshots.jsonl"
    predictions_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )
    snapshots_text = "".join(
        json.dumps(snap, ensure_ascii=False, allow_nan=False) + "\n" for snap in monitor_snapshots
    )
    metrics_text = json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    token_leaks = [
        name
        for name, text in (
            ("predictions_api.jsonl", predictions_text),
            ("monitor_snapshots.jsonl", snapshots_text),
            ("metrics_server.json", metrics_text),
        )
        if token in text
    ]
    if token_leaks or log_token_leaks:
        raise RuntimeError(f"secret token leaked into artifacts/logs: {token_leaks + log_token_leaks}")
    predictions_path.write_text(predictions_text, encoding="utf-8")
    snapshots_path.write_text(snapshots_text, encoding="utf-8")
    (out_dir / "metrics_server.json").write_text(metrics_text, encoding="utf-8")

    print(
        f"done: {counts['ok']}/{counts['total']} cases passed, "
        f"{counts['failed']} failed, duration={duration_s}s, "
        f"signature={config_signature[:12]}..."
    )
    if cases_failed:
        print("failed cases:", ", ".join(cases_failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
