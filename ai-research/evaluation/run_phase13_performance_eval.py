#!/usr/bin/env python3
"""Phase 13 real-time performance evaluation (real local models, isolated servers).

Runs the same end-to-end API workload against three isolated servers that differ only in
the Phase 13 OCR settings:

  baseline   SUPERVISION_OCR_GPU=false, SUPERVISION_OCR_JPEG_DRAFT=false  (pre-Phase 13)
  gpu_full   SUPERVISION_OCR_GPU=true,  SUPERVISION_OCR_JPEG_DRAFT=false  (GPU only)
  optimized  SUPERVISION_OCR_GPU=true,  SUPERVISION_OCR_JPEG_DRAFT=true   (Phase 13 default)

Workload per mode: a synthetic 12 MP phone-style JPEG with English + Bengali text through
``POST /api/v1/ocr`` (one cold call + three warm calls), a 16 kHz mono PCM16 FLEURS Bengali
clip through ``POST /api/v1/asr``, Bengali short/long TTS through ``POST /api/v1/tts``,
greeting quick reply + general chat LLM over ``/ws/chat`` (LLM unloaded first, then one warm
call), and visual-memory save (12 MP, cold + warm), text search, image search and confirmed
delete. Real local OCR/ASR/TTS/CLIP/LLM services are used; the Ollama LLM is unloaded with
``keep_alive: 0`` before the cold chat call so cold/warm numbers are honest.

The real user visual-memory store is never opened (only its metadata fingerprint is read
before/after); each mode uses its own data directory inside ``--out-dir``. No cloud API is
called and no model/dataset is downloaded.

Example:
    uv run python ai-research/evaluation/run_phase13_performance_eval.py \
        --out-dir /mnt/supervision-ai/experiments/phase13
"""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import hashlib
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
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf
import websockets
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = Path("/mnt/supervision-ai/models")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
FLEURS_BN_TEST = Path("/mnt/supervision-ai/datasets/speech/fleurs_bn/raw/test")
DEFAULT_OUT = Path("/mnt/supervision-ai/experiments/phase13")
SCRIPT_VERSION = "phase13-performance-eval-v1"

EN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BN_FONT = "/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf"

OCR_TEXT_EN = "SUPER VISION 123"
OCR_TEXT_BN = "আমার সামনে লাল বই আছে"
TTS_SHORT = "হ্যালো, আমি সুপার ভিশন।"
TTS_LONG = (
    "আপনার সামনে একটি লাল রঙের বই রয়েছে, এবং এর উপরে লেখা আছে সুপার ভিশন। "
    "আপনি চাইলে আমি বইটির নাম পড়ে শোনাতে পারি।"
)
QUICK_REPLY_TEXT = "hello"
LLM_TEXT = "Tell me something interesting about cameras."

MODES: list[tuple[str, bool, bool]] = [
    ("baseline", False, False),
    ("gpu_full", True, False),
    ("optimized", True, True),
]


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def user_store_fingerprint() -> dict[str, Any]:
    """Metadata-only fingerprint; never creates or opens the real user store."""
    path = REAL_USER_STORE
    if not path.exists():
        return {"exists": False, "entries": 0, "sha256": "absent"}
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
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {"exists": True, "entries": len(entries), "sha256": digest}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_phone_photo() -> bytes:
    """Synthetic 3024x4032 (12.1 MP) phone-style JPEG with clear English + Bengali labels."""
    image = Image.new("RGB", (3024, 4032), (236, 235, 230))
    draw = ImageDraw.Draw(image)
    for y in range(0, 4032, 140):
        shade = 214 + ((y // 140) % 3) * 6
        draw.rectangle((0, y, 3024, y + 70), fill=(shade, shade + 3, shade + 6))
    draw.rectangle((180, 1400, 2844, 2400), fill=(252, 252, 250))
    draw.rectangle((180, 1400, 2844, 2400), outline=(40, 40, 40), width=8)
    draw.text((280, 1600), OCR_TEXT_EN, fill=(8, 8, 8), font=ImageFont.truetype(EN_FONT, 190))
    draw.text((280, 1960), OCR_TEXT_BN, fill=(8, 8, 8), font=ImageFont.truetype(BN_FONT, 165))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def make_phone_asr_wav() -> tuple[bytes, dict[str, Any]]:
    """Pick a 3.5-7 s FLEURS Bengali clip and convert it to the app's 16 kHz mono PCM16 WAV."""
    candidates = sorted(FLEURS_BN_TEST.glob("*.wav")) if FLEURS_BN_TEST.is_dir() else []
    chosen: Path | None = None
    chosen_duration = 0.0
    for path in candidates:
        try:
            info = sf.info(str(path))
        except Exception:  # noqa: BLE001 - skip unreadable files
            continue
        if 3.5 <= float(info.duration) <= 7.0:
            chosen = path
            chosen_duration = float(info.duration)
            break
    if chosen is None:
        raise RuntimeError(f"no 3.5-7 s FLEURS Bengali test clip found under {FLEURS_BN_TEST}")
    data, rate = sf.read(str(chosen), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    if int(rate) != 16_000:
        pcm, _ = audioop.ratecv(pcm, 2, 1, int(rate), 16_000, None)
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(pcm)
    raw = out.getvalue()
    duration_s = round((len(pcm) // 2) / 16_000.0, 3)
    return raw, {
        "source_file": str(chosen),
        "source_duration_s": round(chosen_duration, 3),
        "source_sample_rate": int(rate),
        "wav_bytes": len(raw),
        "wav_duration_s": duration_s,
        "sha256": sha256_bytes(raw),
    }


def server_env(
    data_dir: Path, port: int, token: str, *, ocr_gpu: bool, ocr_jpeg_draft: bool
) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("SUPERVISION_")}
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "SUPERVISION_DATA_DIR": str(data_dir),
            "SUPERVISION_ENVIRONMENT": "evaluation",
            "SUPERVISION_HOST": "127.0.0.1",
            "SUPERVISION_PORT": str(port),
            "SUPERVISION_API_TOKEN": token,
            "SUPERVISION_MAX_UPLOAD_MB": "20",
            "SUPERVISION_QUEUE_WORKERS": "1",
            "SUPERVISION_QUEUE_MAX_PENDING": "16",
            "SUPERVISION_REQUEST_TIMEOUT_S": "180",
            "SUPERVISION_JOB_RETENTION_S": "3600",
            "SUPERVISION_WS_HEARTBEAT_S": "20.0",
            "SUPERVISION_WS_MAX_MESSAGE_BYTES": "16384",
            "SUPERVISION_MONITOR_GPU_ENABLED": "false",
            "SUPERVISION_RATE_LIMIT_PER_MINUTE": "1000",
            "SUPERVISION_OCR_ENGINE": "easyocr",
            "SUPERVISION_OCR_LANGUAGE": "bn+en",
            "SUPERVISION_OCR_MAX_SIDE": "1280",
            "SUPERVISION_OCR_GPU": "true" if ocr_gpu else "false",
            "SUPERVISION_OCR_JPEG_DRAFT": "true" if ocr_jpeg_draft else "false",
            "SUPERVISION_OCR_CLOUD_ENABLED": "false",
            "SUPERVISION_ASR_CLOUD_ENABLED": "false",
            "SUPERVISION_TTS_CLOUD_ENABLED": "false",
            "SUPERVISION_LLM_MODEL": "qwen3.5:0.8b",
            "SUPERVISION_LLM_BASE_URL": "http://127.0.0.1:11434",
            "SUPERVISION_VISUAL_MEMORY_EMBEDDING_DEVICE": "cpu",
        }
    )
    return env


def start_server(
    *,
    log_path: Path,
    data_dir: Path,
    port: int,
    token: str,
    ocr_gpu: bool,
    ocr_jpeg_draft: bool,
) -> subprocess.Popen[bytes]:
    data_dir.mkdir(parents=True, exist_ok=True)
    models_link = data_dir / "models"
    if not models_link.exists() and MODELS_ROOT.is_dir():
        models_link.symlink_to(MODELS_ROOT, target_is_directory=True)
    handle = log_path.open("wb")
    process = subprocess.Popen(
        [
            str(PROJECT_ROOT / ".venv/bin/python"),
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=PROJECT_ROOT,
        env=server_env(
            data_dir, port, token, ocr_gpu=ocr_gpu, ocr_jpeg_draft=ocr_jpeg_draft
        ),
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    process._log_handle = handle  # type: ignore[attr-defined]
    return process


def stop_server(process: subprocess.Popen[bytes]) -> None:
    try:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    except ProcessLookupError:
        pass
    finally:
        handle = getattr(process, "_log_handle", None)
        if handle is not None:
            handle.close()


def wait_for_health(base_url: str, process: subprocess.Popen[bytes], timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            response = httpx.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200 and response.json().get("status") == "ok":
                return True
        except Exception:  # noqa: BLE001 - retry until timeout
            _ = None
        time.sleep(0.25)
    return False


def wait_for_job(client: httpx.Client, base_url: str, job_id: str, timeout_s: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    delay = 0.1
    while time.monotonic() < deadline:
        response = client.get(f"{base_url}/api/v1/jobs/{job_id}")
        response.raise_for_status()
        body = response.json()
        status = body.get("status")
        if status == "succeeded":
            return body
        if status in {"failed", "cancelled", "expired"}:
            raise RuntimeError(f"job {job_id} ended with {status}: {body.get('error')}")
        time.sleep(delay)
        delay = min(delay + 0.05, 0.25)
    raise TimeoutError(f"job {job_id} did not finish in {timeout_s}s")


def submit_and_wait(
    client: httpx.Client,
    base_url: str,
    path: str,
    *,
    files: dict[str, Any] | None = None,
    data: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout_s: float = 240.0,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    started = time.perf_counter()
    response = client.post(f"{base_url}{path}", files=files, data=data, json=json_body)
    response.raise_for_status()
    submitted = response.json()
    job = wait_for_job(client, base_url, submitted["job_id"], timeout_s=timeout_s)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return submitted, job, elapsed_ms


def run_ws_chat(base_url: str, token: str, session_id: str, text: str) -> dict[str, Any]:
    ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/chat"
    headers = {"Authorization": f"Bearer {token}"}
    started = time.perf_counter()
    hello: dict[str, Any] = {}
    reply: dict[str, Any] = {}
    error: dict[str, Any] | None = None

    async def _exchange() -> None:
        nonlocal hello, reply, error
        async with websockets.connect(
            ws_url,
            additional_headers=headers,
            open_timeout=10,
            close_timeout=5,
            max_size=1_000_000,
        ) as socket:
            hello = json.loads(await socket.recv())
            await socket.send(json.dumps({"type": "chat", "text": text, "session_id": session_id}))
            while True:
                message = json.loads(await socket.recv())
                if message.get("type") == "reply":
                    reply = message
                    break
                if message.get("type") == "error":
                    error = message
                    break
                if message.get("type") == "heartbeat":
                    continue

    asyncio.run(_exchange())
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return {
        "hello": hello,
        "reply": reply,
        "error": error,
        "latency_ms": elapsed_ms,
    }


def gpu_used_mb() -> int | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(output.splitlines()[0])
    except Exception:  # noqa: BLE001 - GPU sampling is best-effort
        return None


class VramSampler:
    """Sample nvidia-smi memory in a background thread to capture peaks."""

    def __init__(self, interval_s: float = 0.4) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            value = gpu_used_mb()
            if value is not None:
                self.samples.append(value)
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        value = gpu_used_mb()
        if value is not None:
            self.samples.append(value)
        samples = sorted(self.samples)
        if not samples:
            return {"peak_mb": None, "min_mb": None, "last_mb": None, "samples": 0}
        return {
            "peak_mb": samples[-1],
            "min_mb": samples[0],
            "last_mb": samples[-1],
            "samples": len(samples),
        }


def decode_microbenchmark(photo_jpeg: bytes, iterations: int = 5) -> dict[str, Any]:
    """Measure local JPEG decode + OCR resize with and without the Phase 13 draft path."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from backend.ocr.preprocess import prepare_image
    from backend.services.media import decode_image_bytes

    def bench(draft_side: int | None) -> dict[str, Any]:
        timings: list[float] = []
        prepared_size: list[int] = []
        for index in range(iterations + 1):
            started = time.perf_counter()
            image = decode_image_bytes(photo_jpeg, draft_side=draft_side)
            prepared = prepare_image(image, max_side=1280)
            elapsed = (time.perf_counter() - started) * 1000.0
            if index == 0:
                continue  # first call warms imports/caches, not reported
            timings.append(elapsed)
            prepared_size = list(prepared.size)
        return {"median_ms": median_ms(timings), "runs_ms": [round(t, 1) for t in timings], "prepared_size": prepared_size}

    full = bench(None)
    draft = bench(1280)
    return {
        "iterations": iterations,
        "full_decode_prepare": full,
        "draft_decode_prepare": draft,
        "speedup": round(float(full["median_ms"]) / float(draft["median_ms"]), 2)
        if full["median_ms"] and draft["median_ms"]
        else None,
    }


def unload_ollama_model(model: str = "qwen3.5:0.8b") -> bool:
    try:
        response = httpx.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": 0,
            },
            timeout=60.0,
        )
        return response.status_code == 200
    except Exception:  # noqa: BLE001 - optional cleanup
        return False


def server_rss_mb(process: subprocess.Popen[bytes]) -> float | None:
    try:
        import psutil

        parent = psutil.Process(process.pid)
        total = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                continue
        return round(total / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001 - RSS sampling is best-effort
        return None


def median_ms(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def run_mode(
    *,
    mode: str,
    ocr_gpu: bool,
    ocr_jpeg_draft: bool,
    out_dir: Path,
    photo_jpeg: bytes,
    asr_wav: bytes,
    token: str,
) -> dict[str, Any]:
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    mode_dir = out_dir / "modes" / mode
    logs_dir = mode_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "uvicorn.log"
    server: subprocess.Popen[bytes] | None = None
    result: dict[str, Any] = {
        "mode": mode,
        "config": {"ocr_gpu": ocr_gpu, "ocr_jpeg_draft": ocr_jpeg_draft},
        "checks": [],
        "metrics": {},
    }

    def check(name: str, ok: bool, detail: str) -> None:
        result["checks"].append({"name": name, "ok": bool(ok), "detail": detail})

    sampler = VramSampler(interval_s=0.4)
    try:
        unload_ollama_model()
        time.sleep(0.5)
        vram_idle = gpu_used_mb()
        server = start_server(
            log_path=log_path,
            data_dir=mode_dir / "server_data",
            port=port,
            token=token,
            ocr_gpu=ocr_gpu,
            ocr_jpeg_draft=ocr_jpeg_draft,
        )
        healthy = wait_for_health(base_url, server)
        check("isolated server healthy", healthy, f"{base_url}/health")
        if not healthy:
            raise RuntimeError("server did not become healthy")
        sampler.start()
        headers = {"Authorization": f"Bearer {token}"}
        metrics = result["metrics"]
        timeout = httpx.Timeout(240.0, connect=5.0)

        with httpx.Client(timeout=timeout, headers=headers) as client:
            status = client.get(f"{base_url}/api/v1/status").json()
            services = {k: v.get("instantiated") for k, v in (status.get("services") or {}).items()}
            check(
                "services lazy before first use",
                not any(bool(v) for v in services.values()),
                f"services={services}",
            )
            metrics["vram_idle_mb"] = vram_idle

            # ------------------------------------------------------------------ OCR
            ocr_calls: list[dict[str, Any]] = []
            for index in range(4):
                submit, job, elapsed = submit_and_wait(
                    client,
                    base_url,
                    "/api/v1/ocr",
                    files={"file": ("capture.jpg", photo_jpeg, "image/jpeg")},
                )
                data = job.get("result") or {}
                ocr_calls.append(
                    {
                        "call": index,
                        "cold": index == 0,
                        "job_id": submit.get("job_id"),
                        "elapsed_ms": elapsed,
                        "engine_latency_ms": data.get("latency_ms"),
                        "text": data.get("text"),
                        "confidence": data.get("confidence"),
                        "engine": data.get("engine"),
                        "language": data.get("language"),
                    }
                )
            warm = [call["elapsed_ms"] for call in ocr_calls if not call["cold"]]
            texts = {str(call.get("text") or "") for call in ocr_calls}
            combined = " ".join(texts).upper()
            metrics["ocr"] = {
                "calls": ocr_calls,
                "cold_elapsed_ms": ocr_calls[0]["elapsed_ms"],
                "warm_elapsed_ms": warm,
                "warm_median_ms": median_ms(warm),
                "cold_engine_ms": ocr_calls[0]["engine_latency_ms"],
                "warm_engine_median_ms": median_ms(
                    [float(call["engine_latency_ms"] or 0.0) for call in ocr_calls if not call["cold"]]
                ),
                "vram_after_ocr_mb": gpu_used_mb(),
                "input_jpeg_bytes": len(photo_jpeg),
            }
            check(
                "OCR reproduces English label in every call",
                all(
                    "SUPER" in str(call.get("text") or "").upper()
                    and "VISION" in str(call.get("text") or "").upper()
                    and "123" in str(call.get("text") or "")
                    for call in ocr_calls
                ),
                f"texts={sorted(texts)}",
            )
            check(
                "OCR recovers part of the Bengali line in every call",
                all(
                    any(part in str(call.get("text") or "") for part in ("লাল", "বই", "আমার"))
                    for call in ocr_calls
                ),
                f"texts={sorted(texts)}",
            )
            check("OCR output is stable across the four calls", len(texts) == 1, f"distinct={len(texts)}")

            # ------------------------------------------------------------------ ASR
            asr_runs: list[dict[str, Any]] = []
            for index in range(2):
                submit, job, elapsed = submit_and_wait(
                    client,
                    base_url,
                    "/api/v1/asr",
                    files={"file": ("voice.wav", asr_wav, "audio/wav")},
                )
                data = job.get("result") or {}
                asr_runs.append(
                    {
                        "call": index,
                        "cold": index == 0,
                        "job_id": submit.get("job_id"),
                        "elapsed_ms": elapsed,
                        "engine_latency_ms": data.get("latency_ms"),
                        "text": data.get("text"),
                        "engine": data.get("engine"),
                        "audio_duration_s": data.get("audio_duration_s"),
                    }
                )
            metrics["asr"] = {
                "runs": asr_runs,
                "cold_elapsed_ms": asr_runs[0]["elapsed_ms"],
                "warm_elapsed_ms": asr_runs[1]["elapsed_ms"],
                "warm_engine_ms": asr_runs[1]["engine_latency_ms"],
            }
            asr_text = str(asr_runs[1].get("text") or "")
            check(
                "ASR returns non-empty Bengali text",
                bool(asr_text.strip()) and (asr_runs[1].get("engine") == "bangla_zipformer"),
                f"text={asr_text!r} engine={asr_runs[1].get('engine')}",
            )
            check(
                "ASR text is stable across repeated calls",
                asr_runs[0].get("text") == asr_runs[1].get("text"),
                f"calls={[run.get('text') for run in asr_runs]}",
            )

            # ------------------------------------------------------------------ TTS
            tts_runs: dict[str, Any] = {}
            for label, text in (("short", TTS_SHORT), ("long", TTS_LONG)):
                submit, job, elapsed = submit_and_wait(
                    client, base_url, "/api/v1/tts", json_body={"text": text}
                )
                data = job.get("result") or {}
                raw_wav = base64.b64decode(str(data.get("audio_wav_base64") or "") or "AAAA")
                wav_ok = raw_wav[:4] == b"RIFF" and raw_wav[8:12] == b"WAVE"
                duration_s = 0.0
                if wav_ok:
                    with wave.open(io.BytesIO(raw_wav), "rb") as parsed:
                        duration_s = round(parsed.getnframes() / parsed.getframerate(), 3)
                tts_runs[label] = {
                    "job_id": submit.get("job_id"),
                    "elapsed_ms": elapsed,
                    "engine_latency_ms": data.get("latency_ms"),
                    "engine": data.get("engine"),
                    "wav_bytes": len(raw_wav),
                    "duration_s": duration_s,
                    "sha256": sha256_bytes(raw_wav),
                }
                check(
                    f"TTS {label} returns a valid WAV",
                    wav_ok and duration_s >= 0.5,
                    f"bytes={len(raw_wav)} duration_s={duration_s}",
                )
            metrics["tts"] = tts_runs

            # ------------------------------------------------------------------ WS chat
            quick_session = f"phase13-{mode}-quick-" + secrets.token_hex(3)
            quick = run_ws_chat(base_url, token, quick_session, QUICK_REPLY_TEXT)
            quick_reply = (quick.get("reply") or {}).get("reply") or {}
            check(
                "greeting over /ws/chat is a quick reply (no LLM)",
                quick.get("error") is None
                and quick_reply.get("route") == "quick_reply"
                and quick_reply.get("llm_used") is False,
                f"route={quick_reply.get('route')} latency={quick.get('latency_ms')}ms",
            )
            llm_session = f"phase13-{mode}-llm-" + secrets.token_hex(3)
            llm_cold = run_ws_chat(base_url, token, llm_session, LLM_TEXT)
            llm_cold_reply = (llm_cold.get("reply") or {}).get("reply") or {}
            vram_after_llm = gpu_used_mb()
            llm_warm_runs: list[dict[str, Any]] = []
            for index in range(2):
                llm_session2 = f"phase13-{mode}-llm2-{index}-" + secrets.token_hex(3)
                llm_warm = run_ws_chat(base_url, token, llm_session2, LLM_TEXT)
                llm_warm_reply = (llm_warm.get("reply") or {}).get("reply") or {}
                llm_warm_runs.append(
                    {
                        "elapsed_ms": llm_warm.get("latency_ms"),
                        "route": llm_warm_reply.get("route"),
                        "server_ms": llm_warm_reply.get("latency_ms"),
                        "reply_chars": len(str(llm_warm_reply.get("text") or "")),
                        "error": llm_warm.get("error"),
                    }
                )
            llm_warm_median = median_ms([float(run["elapsed_ms"] or 0.0) for run in llm_warm_runs])
            check(
                "LLM general chat works cold and warm with route llm_chat",
                llm_cold.get("error") is None
                and all(run["error"] is None and run["route"] == "llm_chat" for run in llm_warm_runs)
                and llm_cold_reply.get("route") == "llm_chat"
                and bool(str(llm_cold_reply.get("text") or "").strip()),
                f"cold_route={llm_cold_reply.get('route')} "
                f"warm_routes={[run['route'] for run in llm_warm_runs]} "
                f"cold_ms={llm_cold.get('latency_ms')} warm_median_ms={llm_warm_median}",
            )
            metrics["chat_ws"] = {
                "quick_reply_ms": quick.get("latency_ms"),
                "quick_reply_route": quick_reply.get("route"),
                "quick_reply_server_ms": quick_reply.get("latency_ms"),
                "llm_cold_ms": llm_cold.get("latency_ms"),
                "llm_cold_route": llm_cold_reply.get("route"),
                "llm_cold_reply_chars": len(str(llm_cold_reply.get("text") or "")),
                "llm_warm_ms": llm_warm_median,
                "llm_warm_runs": llm_warm_runs,
                "vram_after_llm_mb": vram_after_llm,
            }

            # ------------------------------------------------------------------ visual memory
            mem_runs: list[dict[str, Any]] = []
            saved_ids: list[str] = []
            for index in range(2):
                started = time.perf_counter()
                save_response = client.post(
                    f"{base_url}/api/v1/memory/observations",
                    files={"file": ("observation.jpg", photo_jpeg, "image/jpeg")},
                    data={
                        "confidence": "0.8",
                        "confirm": "true",
                        "source": "android_camera",
                        "tags": "camera",
                    },
                    timeout=120.0,
                )
                save_response.raise_for_status()
                saved = save_response.json()
                if saved.get("id"):
                    saved_ids.append(str(saved["id"]))
                mem_runs.append(
                    {
                        "call": index,
                        "cold": index == 0,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
                        "id": saved.get("id"),
                        "width": saved.get("width"),
                        "height": saved.get("height"),
                    }
                )
            started = time.perf_counter()
            text_search_response = client.post(
                f"{base_url}/api/v1/memory/search",
                json={"query_text": "red book", "top_k": 5},
                timeout=120.0,
            )
            text_search_response.raise_for_status()
            text_search = text_search_response.json()
            text_search_ms = round((time.perf_counter() - started) * 1000.0, 1)
            started = time.perf_counter()
            image_search_response = client.post(
                f"{base_url}/api/v1/memory/search/image",
                files={"file": ("query.jpg", photo_jpeg, "image/jpeg")},
                data={"top_k": "5"},
                timeout=120.0,
            )
            image_search_response.raise_for_status()
            image_search = image_search_response.json()
            image_search_ms = round((time.perf_counter() - started) * 1000.0, 1)
            deleted_ids: list[str] = []
            for saved_id in saved_ids:
                delete_response = client.delete(
                    f"{base_url}/api/v1/memory/observations/{saved_id}?confirm=true"
                )
                delete_response.raise_for_status()
                if delete_response.json().get("deleted") is True:
                    deleted_ids.append(saved_id)
            stats_after = client.get(f"{base_url}/api/v1/memory/stats").json()
            check(
                "visual-memory save/search/delete works on the isolated store",
                len(saved_ids) == 2
                and len(deleted_ids) == 2
                and bool(text_search.get("matches"))
                and bool(image_search.get("matches"))
                and stats_after.get("count") == 0,
                f"saved={len(saved_ids)} deleted={len(deleted_ids)} "
                f"text_matches={len(text_search.get('matches') or [])} "
                f"image_matches={len(image_search.get('matches') or [])} count_after={stats_after.get('count')}",
            )
            metrics["memory"] = {
                "saves": mem_runs,
                "cold_save_ms": mem_runs[0]["elapsed_ms"],
                "warm_save_ms": mem_runs[1]["elapsed_ms"],
                "text_search_ms": text_search_ms,
                "text_best_score": text_search.get("best_score"),
                "text_matches": len(text_search.get("matches") or []),
                "image_search_ms": image_search_ms,
                "image_best_score": image_search.get("best_score"),
                "image_matches": len(image_search.get("matches") or []),
            }

            final_status = client.get(f"{base_url}/api/v1/status").json()
            final_services = {
                k: v.get("instantiated") for k, v in (final_status.get("services") or {}).items()
            }
            check(
                "services loaded on demand after use",
                all(bool(final_services.get(k)) for k in ("ocr", "asr", "tts", "memory")),
                f"services_after={final_services}",
            )
            metrics["server_rss_mb"] = server_rss_mb(server)
            metrics["queue_after"] = final_status.get("queue")
            metrics["vram_end_mb"] = gpu_used_mb()
    except Exception as exc:  # noqa: BLE001 - record the failure in the report
        check("mode completed without exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        vram = sampler.stop()
        result["metrics"]["vram"] = vram
        if server is not None:
            stop_server(server)
    result["ok"] = all(item["ok"] for item in result["checks"])
    return result


def scan_for_token(root: Path, token: str) -> list[str]:
    needle = token.encode("utf-8")
    hits: list[str] = []
    if not root.exists():
        return hits
    for path in root.rglob("*"):
        if path.is_file() and needle in path.read_bytes():
            hits.append(str(path.relative_to(root)))
    return hits


def build_summary_markdown(summary: dict[str, Any]) -> str:
    modes = summary["modes"]
    lines = [
        "# Phase 13 performance evaluation — measured results",
        "",
        f"- Generated: `{summary['finished_at']}`",
        f"- Script: `{summary['script_version']}`",
        f"- Overall: **{'PASS' if summary['ok'] else 'FAIL'}**",
        f"- Output: `{summary['out_dir']}`",
        "",
        "## End-to-end and server timings (ms, real local models, isolated servers)",
        "",
        "| Metric | baseline (CPU, full decode) | gpu_full (GPU, full decode) | optimized (GPU + JPEG draft) | speedup (base → opt) |",
        "|---|---|---|---|---|",
    ]

    def row(label: str, getter: Any, speedup: bool = True) -> None:
        values: list[str] = []
        nums: list[float | None] = []
        for mode_name, _, _ in MODES:
            try:
                value = getter(modes[mode_name]["metrics"])
            except Exception:  # noqa: BLE001 - missing metric shown as dash
                value = None
            if isinstance(value, (int, float)):
                values.append(f"{value:.1f}")
                nums.append(float(value))
            else:
                values.append("—")
                nums.append(None)
        ratio = "—"
        if speedup and nums[0] and nums[2]:
            ratio = f"{nums[0] / nums[2]:.2f}×"
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} | {ratio} |")

    row("OCR cold end-to-end (first call, includes model load)", lambda m: m["ocr"]["cold_elapsed_ms"])
    row("OCR warm end-to-end median (n=3)", lambda m: m["ocr"]["warm_median_ms"])
    row("OCR warm engine time median", lambda m: m["ocr"]["warm_engine_median_ms"])
    row("ASR cold end-to-end (first call, includes model load)", lambda m: m["asr"]["cold_elapsed_ms"])
    row("ASR warm end-to-end", lambda m: m["asr"]["warm_elapsed_ms"])
    row("ASR warm engine time", lambda m: m["asr"]["warm_engine_ms"])
    row("TTS short end-to-end (first use)", lambda m: m["tts"]["short"]["elapsed_ms"])
    row("TTS long end-to-end", lambda m: m["tts"]["long"]["elapsed_ms"])
    row("Chat quick reply over WS", lambda m: m["chat_ws"]["quick_reply_ms"])
    row("Chat LLM cold over WS (model unloaded first)", lambda m: m["chat_ws"]["llm_cold_ms"])
    row("Chat LLM warm over WS median (n=2)", lambda m: m["chat_ws"]["llm_warm_ms"])
    row("Memory save 12 MP cold (includes CLIP load)", lambda m: m["memory"]["cold_save_ms"])
    row("Memory save 12 MP warm", lambda m: m["memory"]["warm_save_ms"])
    row("Memory text search", lambda m: m["memory"]["text_search_ms"])
    row("Memory image search", lambda m: m["memory"]["image_search_ms"])
    row("GPU memory peak during mode (MiB)", lambda m: m["vram"]["peak_mb"], speedup=False)
    row("GPU memory after OCR (MiB)", lambda m: m["ocr"].get("vram_after_ocr_mb"), speedup=False)
    row("GPU memory after LLM loaded (MiB)", lambda m: m["chat_ws"].get("vram_after_llm_mb"), speedup=False)
    row("Server process RSS (MiB)", lambda m: m.get("server_rss_mb"), speedup=False)

    bench = summary.get("decode_microbenchmark") or {}
    if bench:
        full_bench = bench.get("full_decode_prepare") or {}
        draft_bench = bench.get("draft_decode_prepare") or {}
        lines += [
            "",
            "## Local JPEG decode microbenchmark (12 MP JPEG → RGB → OCR resize, 1280 px)",
            "",
            "| Path | Median ms | Runs ms | Prepared size | Speedup |",
            "|---|---|---|---|---|",
            f"| Full decode + prepare | {full_bench.get('median_ms')} | {full_bench.get('runs_ms')} | {full_bench.get('prepared_size')} | — |",
            f"| Draft DCT decode + prepare | {draft_bench.get('median_ms')} | {draft_bench.get('runs_ms')} | {draft_bench.get('prepared_size')} | {bench.get('speedup')}× |",
        ]

    base_ocr = (modes["baseline"]["metrics"].get("ocr") or {}).get("calls") or []
    opt_ocr = (modes["optimized"]["metrics"].get("ocr") or {}).get("calls") or []
    lines += [
        "",
        "## OCR output comparison",
        "",
        "| Mode | Text | Confidence (all 4 calls) |",
        "|---|---|---|",
    ]
    for mode_name, _, _ in MODES:
        calls = (modes[mode_name]["metrics"].get("ocr") or {}).get("calls") or []
        if not calls:
            continue
        text = str(calls[-1].get("text") or "").replace("|", "\\|")
        conf = ", ".join(f"{float(call['confidence']):.4f}" for call in calls if call.get("confidence") is not None)
        lines.append(f"| {mode_name} | `{text}` | {conf} |")
    if base_ocr and opt_ocr:
        lines += [
            "",
            f"- OCR text identical across all modes: **{summary['cross_mode']['ocr_texts_identical']}**",
            f"- ASR text identical across all modes: **{summary['cross_mode']['asr_texts_identical']}**",
            f"- TTS WAV byte length + duration identical across all modes: **{summary['cross_mode']['tts_shapes_identical']}** (PCM bytes are not bit-identical across separate processes; SHA-256 hashes are still recorded)",
            f"- ASR text: `{summary['cross_mode']['asr_text']}`",
        ]
    lines += [
        "",
        "## Checks",
        "",
        "| Mode | Check | Result | Detail |",
        "|---|---|---|---|",
    ]
    for mode_name, _, _ in MODES:
        for item in modes[mode_name]["checks"]:
            lines.append(
                f"| {mode_name} | {item['name']} | {'PASS' if item['ok'] else 'FAIL'} | {item['detail'].replace('|', '/')} |"
            )
    lines += [
        "",
        "## Limits",
        "",
        "- Latencies are single-run medians on this machine (Ryzen 5 3500X, GTX 1050 Ti 4 GiB,",
        "  Ollama `qwen3.5:0.8b` on GPU) with the live desktop/Ollama daemon present; they are not",
        "  a statistical benchmark across repeated full runs.",
        "- OCR input is a synthetic 12.1 MP phone-style JPEG with clear labels, not a real camera",
        "  frame; OCR quality across datasets is measured in Phase 4.",
        "- ASR input is a local FLEURS Bengali test clip converted to the app's 16 kHz mono PCM16",
        "  WAV format; real-phone microphone accuracy is validated separately in Phase 15.",
        "- The real user visual-memory store is never opened by this script (metadata fingerprint",
        "  compared before/after); all saves/searches/deletes use each mode's isolated data dir.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        print(f"ERROR: output directory already exists (refusing to overwrite): {out_dir}")
        return 2
    out_dir.mkdir(parents=True)
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir()

    started_at = now_iso()
    started = time.perf_counter()
    store_before = user_store_fingerprint()
    token = secrets.token_urlsafe(32)

    photo_jpeg = make_phone_photo()
    (artifacts_dir / "phone_photo_12mp.jpg").write_bytes(photo_jpeg)
    asr_wav, asr_info = make_phone_asr_wav()
    (artifacts_dir / "asr_phone_style_input.wav").write_bytes(asr_wav)
    decode_bench = decode_microbenchmark(photo_jpeg)
    print(
        "[phase13] local decode microbenchmark:",
        decode_bench["full_decode_prepare"]["median_ms"],
        "ms ->",
        decode_bench["draft_decode_prepare"]["median_ms"],
        "ms (",
        decode_bench["speedup"],
        "x )",
    )

    modes: dict[str, Any] = {}
    for mode_name, ocr_gpu, ocr_jpeg_draft in MODES:
        print(f"[phase13] running mode {mode_name} (ocr_gpu={ocr_gpu}, draft={ocr_jpeg_draft})")
        modes[mode_name] = run_mode(
            mode=mode_name,
            ocr_gpu=ocr_gpu,
            ocr_jpeg_draft=ocr_jpeg_draft,
            out_dir=out_dir,
            photo_jpeg=photo_jpeg,
            asr_wav=asr_wav,
            token=token,
        )

    store_after = user_store_fingerprint()
    token_hits = scan_for_token(out_dir, token)

    def collect(mode_name: str, *path: Any) -> Any:
        value: Any = modes.get(mode_name, {}).get("metrics", {})
        for key in path:
            if isinstance(key, int):
                if not isinstance(value, list) or not -len(value) <= key < len(value):
                    return None
                value = value[key]
            else:
                if not isinstance(value, dict) or key not in value:
                    return None
                value = value[key]
        return value

    ocr_texts = {
        mode_name: sorted(
            {str(call.get("text") or "") for call in (collect(mode_name, "ocr", "calls") or [])}
        )
        for mode_name, _, _ in MODES
    }
    asr_texts = {
        mode_name: collect(mode_name, "asr", "runs", 1, "text") for mode_name, _, _ in MODES
    }
    tts_hashes = {
        mode_name: {
            label: collect(mode_name, "tts", label, "sha256") for label in ("short", "long")
        }
        for mode_name, _, _ in MODES
    }
    tts_shapes = {
        mode_name: {
            label: (
                collect(mode_name, "tts", label, "wav_bytes"),
                collect(mode_name, "tts", label, "duration_s"),
            )
            for label in ("short", "long")
        }
        for mode_name, _, _ in MODES
    }
    cross_mode = {
        "ocr_texts": ocr_texts,
        "ocr_texts_identical": len({tuple(value) for value in ocr_texts.values()}) == 1,
        "asr_text": asr_texts.get("baseline"),
        "asr_texts_identical": len(set(asr_texts.values())) == 1,
        "tts_shapes": tts_shapes,
        "tts_shapes_identical": len({json.dumps(value, sort_keys=True) for value in tts_shapes.values()})
        == 1,
        "tts_hashes": tts_hashes,
        "tts_hashes_identical": len(
            {json.dumps(value, sort_keys=True) for value in tts_hashes.values()}
        )
        == 1,
    }

    all_checks: list[dict[str, Any]] = []
    for mode_name, _, _ in MODES:
        for item in modes[mode_name]["checks"]:
            all_checks.append({"mode": mode_name, **item})
    all_checks.append(
        {
            "mode": "global",
            "name": "real user visual-memory store metadata unchanged",
            "ok": store_before == store_after,
            "detail": f"entries={store_after.get('entries')} sha256={str(store_after.get('sha256'))[:16]}",
        }
    )
    all_checks.append(
        {
            "mode": "global",
            "name": "OCR text identical across modes (quality regression check)",
            "ok": bool(cross_mode["ocr_texts_identical"]),
            "detail": str(ocr_texts),
        }
    )
    all_checks.append(
        {
            "mode": "global",
            "name": "ASR text identical across modes",
            "ok": bool(cross_mode["asr_texts_identical"]),
            "detail": str(asr_texts),
        }
    )
    all_checks.append(
        {
            "mode": "global",
            "name": "generated API token absent from all saved artifacts",
            "ok": not token_hits,
            "detail": f"hits={token_hits}",
        }
    )
    ok = all(item["ok"] for item in all_checks)
    summary = {
        "script_version": SCRIPT_VERSION,
        "started_at": started_at,
        "finished_at": now_iso(),
        "duration_s": round(time.perf_counter() - started, 3),
        "ok": ok,
        "out_dir": str(out_dir),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "inputs": {
            "photo_jpeg_bytes": len(photo_jpeg),
            "photo_sha256": sha256_bytes(photo_jpeg),
            "asr_wav": asr_info,
        },
        "decode_microbenchmark": decode_bench,
        "modes": modes,
        "cross_mode": cross_mode,
        "checks": all_checks,
        "user_store_before": store_before,
        "user_store_after": store_after,
        "token_scan_hits": token_hits,
    }
    (out_dir / "phase13_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "phase13_metrics.json").write_text(
        json.dumps(
            {mode_name: modes[mode_name]["metrics"] for mode_name, _, _ in MODES},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    predictions = []
    for mode_name, _, _ in MODES:
        for call in collect(mode_name, "ocr", "calls") or []:
            predictions.append({"mode": mode_name, "kind": "ocr", **call})
        for run in collect(mode_name, "asr", "runs") or []:
            predictions.append({"mode": mode_name, "kind": "asr", **run})
    (out_dir / "phase13_predictions.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
        encoding="utf-8",
    )
    (out_dir / "phase13_summary.md").write_text(build_summary_markdown(summary), encoding="utf-8")
    print(json.dumps({"ok": ok, "out_dir": str(out_dir), "duration_s": summary["duration_s"]}, indent=2))
    for mode_name, _, _ in MODES:
        m = modes[mode_name]["metrics"]
        print(
            mode_name,
            "ocr_cold",
            (m.get("ocr") or {}).get("cold_elapsed_ms"),
            "ocr_warm_med",
            (m.get("ocr") or {}).get("warm_median_ms"),
            "asr_warm",
            (m.get("asr") or {}).get("warm_elapsed_ms"),
            "tts_long",
            ((m.get("tts") or {}).get("long") or {}).get("elapsed_ms"),
            "llm_cold",
            (m.get("chat_ws") or {}).get("llm_cold_ms"),
            "llm_warm",
            (m.get("chat_ws") or {}).get("llm_warm_ms"),
            "mem_save_warm",
            (m.get("memory") or {}).get("warm_save_ms"),
            "vram_peak",
            (m.get("vram") or {}).get("peak_mb"),
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
