#!/usr/bin/env python3
"""Phase 12 system-integration checks (real local backend, isolated data).

PC-side preflight (default, no phone required):
  - starts an isolated real ``uvicorn backend.main:app`` on 127.0.0.1 with a generated
    API token and a data directory inside the output folder (never the real user
    visual-memory store);
  - exercises the same HTTP/WebSocket contracts and app-exact payloads the Android
    client uses, with the real local OCR/ASR/TTS/CLIP/brain services: health/status/auth
    rejection, WS auth rejection, unknown-session 404, OCR job (no ``language`` field),
    Bengali + English TTS WAV (no ``language`` field), 16 kHz mono PCM16 TTS -> ASR
    round-trip (same WAV format ``WavRecorder`` produces, no ``language`` field), REST +
    WebSocket chat + persisted history, visual-memory save/list/search/delete with no
    pre-written description (on the isolated store);
  - verifies the real user visual-memory store metadata fingerprint is unchanged and
    the generated token is absent from saved artifacts;
  - preserves logs, generated media, predictions and metrics under ``--out-dir``
    (refuses to overwrite an existing directory).

Optional device checks are intentionally a separate manual/ADB session and are NOT
claimed by this PC-side preflight. No cloud API is called and no model/dataset is
downloaded; the local models directory is linked read-only into the isolated data dir.

Example:
    uv run python ai-research/evaluation/run_phase12_system_integration_check.py \
        --out-dir /mnt/supervision-ai/experiments/phase12_preflight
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
import subprocess
import sys
import time
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import websockets
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = Path("/mnt/supervision-ai/models")
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
DEFAULT_OUT = Path("/mnt/supervision-ai/experiments/phase12_preflight")
SCRIPT_VERSION = "phase12-pc-preflight-v2"
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def user_store_fingerprint() -> dict[str, Any]:
    """Metadata-only fingerprint; never creates or opens the real user store."""
    path = REAL_USER_STORE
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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def make_ocr_jpeg() -> bytes:
    image = Image.new("RGB", (720, 220), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 70), "SUPER VISION 123", fill="black", font=font(54))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def make_object_jpeg() -> bytes:
    image = Image.new("RGB", (320, 320), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 50, 270, 270), fill=(200, 30, 30))
    draw.rectangle((130, 130, 190, 190), fill=(250, 230, 40))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def server_env(data_dir: Path, port: int, token: str) -> dict[str, str]:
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
            "SUPERVISION_WS_HEARTBEAT_S": "5.0",
            "SUPERVISION_WS_MAX_MESSAGE_BYTES": "4096",
            "SUPERVISION_MONITOR_GPU_ENABLED": "false",
            "SUPERVISION_RATE_LIMIT_PER_MINUTE": "1000",
            "SUPERVISION_OCR_CLOUD_ENABLED": "false",
            "SUPERVISION_ASR_CLOUD_ENABLED": "false",
            "SUPERVISION_TTS_CLOUD_ENABLED": "false",
            "SUPERVISION_LLM_MODEL": "qwen3.5:0.8b",
            "SUPERVISION_LLM_BASE_URL": "http://127.0.0.1:11434",
            "SUPERVISION_VISUAL_MEMORY_EMBEDDING_DEVICE": "cpu",
        }
    )
    return env


def start_server(*, log_path: Path, data_dir: Path, port: int, token: str) -> subprocess.Popen[bytes]:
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
        env=server_env(data_dir, port, token),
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
        except Exception as exc:  # noqa: BLE001 - retry until timeout
            _ = type(exc).__name__
        time.sleep(0.25)
    return False


def wait_for_job(client: httpx.Client, base_url: str, job_id: str, timeout_s: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    delay = 0.3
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
        delay = min(delay + 0.2, 1.0)
    raise TimeoutError(f"job {job_id} did not finish in {timeout_s}s")


def submit_and_wait(
    client: httpx.Client,
    base_url: str,
    path: str,
    *,
    files: dict[str, Any] | None = None,
    data: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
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


def ws_without_token_status(base_url: str) -> dict[str, Any]:
    """Attempt the Android client's WS handshake with no credentials; expect rejection."""
    ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/chat"

    async def _attempt() -> dict[str, Any]:
        try:
            async with websockets.connect(ws_url, open_timeout=10, close_timeout=5):
                return {"rejected": False, "detail": "unexpectedly accepted"}
        except Exception as exc:  # noqa: BLE001 - rejection exception type varies by ws version
            status = getattr(getattr(exc, "response", None), "status_code", None)
            return {"rejected": True, "exception": type(exc).__name__, "http_status": status}

    return asyncio.run(_attempt())


def to_phone_16k_wav(wav_bytes: bytes) -> bytes:
    """Convert TTS WAV to the exact 16 kHz mono PCM16 WAV the Android recorder uploads."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        channels = source.getnchannels()
        width = source.getsampwidth()
        rate = source.getframerate()
        pcm = source.readframes(source.getnframes())
    if channels > 1:
        pcm = audioop.tomono(pcm, width, 0.5, 0.5)
    if rate != 16_000:
        pcm, _ = audioop.ratecv(pcm, width, 1, rate, 16_000, None)
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(pcm)
    return out.getvalue()


def scan_for_token(root: Path, token: str) -> list[str]:
    hits: list[str] = []
    if not token:
        return hits
    encoded = token.encode("utf-8")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() in {".wav", ".jpg", ".jpeg", ".png", ".apk", ".so"}:
            continue
        try:
            if path.stat().st_size > 8 * 1024 * 1024:
                continue
            if encoded in path.read_bytes():
                hits.append(str(path.relative_to(root)))
        except OSError:
            continue
    return hits


def write_summary(out_dir: Path, summary: dict[str, Any]) -> None:
    (out_dir / "phase12_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    checks = summary["checks"]
    lines = [
        "# Phase 12 PC-side system integration preflight",
        "",
        f"- Generated: `{summary['finished_at']}`",
        f"- Script: `{summary['script_version']}`",
        f"- Overall: **{'PASS' if summary['ok'] else 'FAIL'}**",
        f"- Output: `{out_dir}`",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for check in checks:
        lines.append(f"| {check['name']} | {'PASS' if check['ok'] else 'FAIL'} | {check['detail']} |")
    lines += [
        "",
        "## Measured values",
        "",
        "```json",
        json.dumps(summary["metrics"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Limits",
        "",
        "- PC-side preflight only: no Android device/emulator UI, CameraX, AudioRecord or",
        "  MediaPlayer playback was exercised by this run (device checks are a separate",
        "  manual/ADB session).",
        "- Microphone audio was simulated by feeding a locally synthesized WAV to `/asr`;",
        "  real phone-microphone speech remains to be verified.",
        "- The real user visual-memory store is never opened; all OCR/ASR/TTS/memory calls",
        "  use the isolated data directory inside this output folder.",
        "",
    ]
    (out_dir / "phase12_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        print(f"ERROR: output directory already exists (refusing to overwrite): {out_dir}")
        return 2
    out_dir.mkdir(parents=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir()
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir()

    started_at = now_iso()
    started = time.perf_counter()
    checks: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    store_before = user_store_fingerprint()
    token = secrets.token_urlsafe(32)
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    server: subprocess.Popen[bytes] | None = None
    log_path = logs_dir / "uvicorn_preflight.log"

    def check(name: str, ok: bool, detail: str) -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    try:
        server = start_server(log_path=log_path, data_dir=out_dir / "server_data", port=port, token=token)
        healthy = wait_for_health(base_url, server)
        check("isolated server healthy", healthy, f"{base_url}/health")
        if not healthy:
            raise RuntimeError("server did not become healthy")

        timeout = httpx.Timeout(60.0, connect=5.0)
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(timeout=timeout, headers=headers) as client:
            # ---------------------------------------------------------- public/config
            health = client.get(f"{base_url}/health").json()
            check(
                "public /health backward-compatible",
                health.get("status") == "ok" and health.get("app") == "Super Vision AI",
                json.dumps(health, ensure_ascii=False),
            )
            unauth = httpx.get(f"{base_url}/api/v1/status", timeout=5.0)
            check("protected route rejects missing token", unauth.status_code == 401, f"http={unauth.status_code}")
            status = client.get(f"{base_url}/api/v1/status").json()
            database = status.get("database") or {}
            services = {k: v.get("instantiated") for k, v in (status.get("services") or {}).items()}
            check(
                "status reports SQLite schema current and lazy services",
                database.get("ok") is True
                and database.get("backend") == "sqlite"
                and database.get("schema_current") is True
                and not any(bool(v) for v in services.values()),
                f"db={database.get('revision')} services={services}",
            )
            metrics["baseline_status"] = {"database": database, "services": services}

            # -------------------------------------------------------------- OCR
            ocr_jpeg = make_ocr_jpeg()
            (artifacts_dir / "ocr_input.jpg").write_bytes(ocr_jpeg)
            # App-exact: ApiClient.recognizeText omits ``language`` by default.
            ocr_submit, ocr_job, ocr_elapsed = submit_and_wait(
                client,
                base_url,
                "/api/v1/ocr",
                files={"file": ("capture.jpg", ocr_jpeg, "image/jpeg")},
            )
            ocr_result = ocr_job.get("result") or {}
            ocr_text = str(ocr_result.get("text") or "")
            check(
                "OCR job succeeds with real local engine (app-exact request)",
                ocr_job.get("status") == "succeeded"
                and bool(ocr_result.get("engine"))
                and str(ocr_result.get("language") or "") == "bn+en",
                f"engine={ocr_result.get('engine')} language={ocr_result.get('language')} "
                f"text={ocr_text!r} latency={ocr_result.get('latency_ms')}ms",
            )
            check(
                "OCR recovered at least part of the synthetic label",
                any(token_part in ocr_text.upper() for token_part in ("SUPER", "VISION", "123")),
                f"text={ocr_text!r}",
            )
            metrics["ocr"] = {
                "job_id": ocr_submit.get("job_id"),
                "elapsed_ms": ocr_elapsed,
                "result": {k: ocr_result.get(k) for k in ("text", "engine", "language", "confidence", "latency_ms")},
            }
            predictions.append({"kind": "ocr", "status": ocr_job.get("status"), "text": ocr_text})

            # -------------------------------------------------------------- TTS
            # App-exact: ApiClient.synthesizeSpeech sends only {"text": ...}.
            tts_text = "হ্যালো, আমি সুপার ভিশন।"
            tts_submit, tts_job, tts_elapsed = submit_and_wait(
                client,
                base_url,
                "/api/v1/tts",
                json_body={"text": tts_text},
                timeout_s=240.0,
            )
            tts_result = tts_job.get("result") or {}
            encoded_audio = str(tts_result.get("audio_wav_base64") or "")
            wav_bytes = base64.b64decode(encoded_audio) if encoded_audio else b""
            wav_path = artifacts_dir / "tts_bn.wav"
            wav_info: dict[str, Any] = {}
            if wav_bytes:
                wav_path.write_bytes(wav_bytes)
                with wave.open(str(wav_path), "rb") as wav_file:
                    frames = wav_file.getnframes()
                    rate = wav_file.getframerate()
                    wav_info = {
                        "channels": wav_file.getnchannels(),
                        "sample_width": wav_file.getsampwidth(),
                        "sample_rate": rate,
                        "frames": frames,
                        "duration_s": round(frames / rate, 3) if rate else 0.0,
                        "bytes": len(wav_bytes),
                        "sha256": sha256_bytes(wav_bytes),
                    }
            check(
                "TTS job returns a valid non-trivial WAV (app-exact Bengali request)",
                bool(wav_bytes)
                and wav_bytes[:4] == b"RIFF"
                and wav_bytes[8:12] == b"WAVE"
                and float(wav_info.get("duration_s") or 0.0) >= 0.5,
                f"engine={tts_result.get('engine')} wav={wav_info}",
            )

            # The app speaks English quick replies with the same no-language payload.
            tts_en_text = "Hello! I am Super Vision AI."
            tts_en_submit, tts_en_job, tts_en_elapsed = submit_and_wait(
                client,
                base_url,
                "/api/v1/tts",
                json_body={"text": tts_en_text},
                timeout_s=240.0,
            )
            tts_en_result = tts_en_job.get("result") or {}
            tts_en_b64 = str(tts_en_result.get("audio_wav_base64") or "")
            tts_en_wav = base64.b64decode(tts_en_b64) if tts_en_b64 else b""
            tts_en_info: dict[str, Any] = {}
            if tts_en_wav:
                tts_en_path = artifacts_dir / "tts_en.wav"
                tts_en_path.write_bytes(tts_en_wav)
                with wave.open(str(tts_en_path), "rb") as wav_file:
                    en_frames = wav_file.getnframes()
                    en_rate = wav_file.getframerate()
                    tts_en_info = {
                        "sample_rate": en_rate,
                        "duration_s": round(en_frames / en_rate, 3) if en_rate else 0.0,
                        "bytes": len(tts_en_wav),
                        "sha256": sha256_bytes(tts_en_wav),
                    }
            check(
                "TTS job returns a valid WAV for an English quick reply (app-exact request)",
                bool(tts_en_wav)
                and tts_en_wav[:4] == b"RIFF"
                and tts_en_wav[8:12] == b"WAVE"
                and float(tts_en_info.get("duration_s") or 0.0) >= 0.5,
                f"engine={tts_en_result.get('engine')} wav={tts_en_info}",
            )
            metrics["tts"] = {
                "job_id": tts_submit.get("job_id"),
                "elapsed_ms": tts_elapsed,
                "engine": tts_result.get("engine"),
                "latency_ms": tts_result.get("latency_ms"),
                "wav": wav_info,
                "english": {
                    "job_id": tts_en_submit.get("job_id"),
                    "elapsed_ms": tts_en_elapsed,
                    "engine": tts_en_result.get("engine"),
                    "latency_ms": tts_en_result.get("latency_ms"),
                    "wav": tts_en_info,
                },
            }
            predictions.append({"kind": "tts", "status": tts_job.get("status"), "wav": wav_info})
            predictions.append(
                {"kind": "tts_en", "status": tts_en_job.get("status"), "wav": tts_en_info}
            )

            # -------------------------------------------------------------- ASR
            phone_wav = to_phone_16k_wav(wav_bytes) if wav_bytes else b""
            if phone_wav:
                (artifacts_dir / "asr_phone_style_input.wav").write_bytes(phone_wav)
            with wave.open(io.BytesIO(phone_wav), "rb") as probe:
                phone_wav_info = {
                    "channels": probe.getnchannels(),
                    "sample_width": probe.getsampwidth(),
                    "sample_rate": probe.getframerate(),
                    "frames": probe.getnframes(),
                    "duration_s": round(probe.getnframes() / probe.getframerate(), 3),
                }
            asr_submit: dict[str, Any] = {}
            asr_job: dict[str, Any] = {}
            asr_elapsed = 0.0
            asr_result: dict[str, Any] = {}
            if phone_wav:
                # App-exact: 16 kHz mono PCM16 WAV, multipart field "file", no language.
                asr_submit, asr_job, asr_elapsed = submit_and_wait(
                    client,
                    base_url,
                    "/api/v1/asr",
                    files={"file": ("voice.wav", phone_wav, "audio/wav")},
                    timeout_s=240.0,
                )
                asr_result = asr_job.get("result") or {}
            asr_text = str(asr_result.get("text") or "")
            check(
                "ASR job succeeds on an app-style 16 kHz WAV (app-exact request)",
                asr_job.get("status") == "succeeded"
                and bool(asr_result.get("engine"))
                and phone_wav_info.get("sample_rate") == 16_000
                and phone_wav_info.get("channels") == 1
                and phone_wav_info.get("sample_width") == 2,
                f"engine={asr_result.get('engine')} language={asr_result.get('language')} "
                f"input={phone_wav_info} text={asr_text!r}",
            )
            check(
                "ASR round-trip returns some recognized speech",
                bool(asr_text.strip()),
                f"text={asr_text!r}",
            )
            metrics["asr"] = {
                "job_id": asr_submit.get("job_id"),
                "elapsed_ms": asr_elapsed,
                "input": phone_wav_info,
                "result": {
                    k: asr_result.get(k)
                    for k in ("text", "engine", "language", "confidence", "audio_duration_s", "latency_ms")
                },
            }
            predictions.append({"kind": "asr", "status": asr_job.get("status"), "text": asr_text})

            # -------------------------------------------------------------- REST chat
            session_id = "phase12-rest-" + secrets.token_hex(3)
            chat_started = time.perf_counter()
            chat_response = client.post(
                f"{base_url}/api/v1/chat",
                json={"text": "hello", "session_id": session_id},
            )
            chat_response.raise_for_status()
            chat = chat_response.json()
            chat_elapsed = round((time.perf_counter() - chat_started) * 1000.0, 1)
            check(
                "REST greeting is a deterministic quick reply (no LLM)",
                bool(chat.get("text"))
                and chat.get("route") == "quick_reply"
                and chat.get("llm_used") is False,
                f"route={chat.get('route')} llm_used={chat.get('llm_used')} latency={chat.get('latency_ms')}ms",
            )
            history = client.get(f"{base_url}/api/v1/chat/sessions/{session_id}?limit=20").json()
            messages = history.get("messages") or []
            check(
                "REST chat turn and reply are persisted",
                len(messages) == 2
                and messages[0].get("role") == "user"
                and messages[0].get("content") == "hello"
                and messages[1].get("role") == "assistant"
                and messages[1].get("content") == chat.get("text"),
                f"messages={[(m.get('role'), m.get('content')) for m in messages]}",
            )
            unknown_session = client.get(
                f"{base_url}/api/v1/chat/sessions/phase12-unknown-{secrets.token_hex(3)}?limit=100"
            )
            unknown_body = unknown_session.json() if unknown_session.content else {}
            unknown_detail = unknown_body.get("detail") if isinstance(unknown_body, dict) else {}
            check(
                "unknown chat session returns 404 session_not_found (client treats as empty history)",
                unknown_session.status_code == 404
                and isinstance(unknown_detail, dict)
                and unknown_detail.get("code") == "session_not_found",
                f"http={unknown_session.status_code} detail={unknown_detail}",
            )
            metrics["chat_rest"] = {
                "session_id": session_id,
                "elapsed_ms": chat_elapsed,
                "route": chat.get("route"),
                "intent": chat.get("intent"),
                "language": chat.get("language"),
                "reply_chars": len(str(chat.get("text") or "")),
                "reply_text": chat.get("text"),
            }
            predictions.append({"kind": "chat_rest", "route": chat.get("route"), "reply": chat.get("text")})

            # -------------------------------------------------------------- WS chat
            ws_session_id = "phase12-ws-" + secrets.token_hex(3)
            ws = run_ws_chat(base_url, token, ws_session_id, "hello")
            ws_reply = (ws.get("reply") or {}).get("reply") or {}
            ws_history = client.get(f"{base_url}/api/v1/chat/sessions/{ws_session_id}?limit=20").json()
            ws_messages = ws_history.get("messages") or []
            check(
                "WebSocket /ws/chat hello + chat/reply works and persists",
                (ws.get("hello") or {}).get("type") == "hello"
                and bool(ws_reply.get("text"))
                and ws.get("error") is None
                and len(ws_messages) == 2
                and ws_messages[1].get("content") == ws_reply.get("text"),
                f"hello={ws.get('hello')} reply_chars={len(str(ws_reply.get('text') or ''))} "
                f"history={len(ws_messages)} latency={ws.get('latency_ms')}ms",
            )
            metrics["chat_ws"] = {
                "session_id": ws_session_id,
                "elapsed_ms": ws.get("latency_ms"),
                "hello": ws.get("hello"),
                "reply_text": ws_reply.get("text"),
                "reply_route": ws_reply.get("route"),
            }
            predictions.append({"kind": "chat_ws", "route": ws_reply.get("route"), "reply": ws_reply.get("text")})

            ws_reject = ws_without_token_status(base_url)
            check(
                "WebSocket /ws/chat rejects a handshake without a token",
                bool(ws_reject.get("rejected")),
                f"result={ws_reject}",
            )
            metrics["chat_ws_auth_reject"] = ws_reject

            # -------------------------------------------------------------- memory
            object_jpeg = make_object_jpeg()
            (artifacts_dir / "memory_input.jpg").write_bytes(object_jpeg)
            mem_started = time.perf_counter()
            # App-exact: blank description is omitted, tags=camera, source=android_camera.
            save_response = client.post(
                f"{base_url}/api/v1/memory/observations",
                files={"file": ("observation.jpg", object_jpeg, "image/jpeg")},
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
            mem_save_ms = round((time.perf_counter() - mem_started) * 1000.0, 1)
            stats = client.get(f"{base_url}/api/v1/memory/stats").json()
            page = client.get(f"{base_url}/api/v1/memory/observations?limit=10").json()
            check(
                "visual-memory save/list works in isolated store (app-exact request)",
                bool(saved.get("id"))
                and stats.get("count") == 1
                and page.get("total") == 1
                and saved.get("source") == "android_camera"
                and saved.get("confidence") == 0.8
                and saved.get("description") is None
                and saved.get("tags") == ["camera"],
                f"id={saved.get('id')} count={stats.get('count')} total={page.get('total')} "
                f"description={saved.get('description')!r} tags={saved.get('tags')}",
            )

            search_started = time.perf_counter()
            search_response = client.post(
                f"{base_url}/api/v1/memory/search",
                json={"query_text": "red square", "top_k": 5},
                timeout=120.0,
            )
            search_response.raise_for_status()
            search = search_response.json()
            search_ms = round((time.perf_counter() - search_started) * 1000.0, 1)
            matches = search.get("matches") or []
            check(
                "visual-memory English text search returns the saved observation",
                bool(matches) and matches[0].get("id") == saved.get("id"),
                f"matches={len(matches)} best={search.get('best_score')} uncertain={search.get('uncertain')}",
            )
            check(
                "visual-memory search returns uncertainty note and timestamp/confidence",
                bool(search.get("note"))
                and bool(matches)
                and matches[0].get("timestamp") is not None
                and matches[0].get("confidence") is not None,
                f"note={str(search.get('note'))[:80]!r}",
            )

            delete_response = client.delete(f"{base_url}/api/v1/memory/observations/{saved.get('id')}?confirm=true")
            delete_response.raise_for_status()
            deleted = delete_response.json()
            stats_after = client.get(f"{base_url}/api/v1/memory/stats").json()
            check(
                "visual-memory confirmed delete works",
                deleted.get("deleted") is True and stats_after.get("count") == 0,
                f"deleted={deleted.get('deleted')} count_after={stats_after.get('count')}",
            )
            metrics["memory"] = {
                "id": saved.get("id"),
                "width": saved.get("width"),
                "height": saved.get("height"),
                "save_ms": mem_save_ms,
                "search_ms": search_ms,
                "search_matches": len(matches),
                "search_best_score": search.get("best_score"),
                "search_uncertain": search.get("uncertain"),
                "search_threshold": search.get("match_threshold"),
            }
            predictions.append(
                {"kind": "memory", "id": saved.get("id"), "matches": len(matches), "best_score": search.get("best_score")}
            )

            # -------------------------------------------------------------- final status
            final_status = client.get(f"{base_url}/api/v1/status").json()
            final_services = {
                k: v.get("instantiated") for k, v in (final_status.get("services") or {}).items()
            }
            check(
                "services were lazy before use and loaded on demand afterwards",
                all(bool(final_services.get(k)) for k in ("ocr", "asr", "tts", "memory")),
                f"services_after={final_services}",
            )
            metrics["services_after"] = final_services
            metrics["queue_after"] = final_status.get("queue")
    finally:
        if server is not None:
            stop_server(server)
        store_after = user_store_fingerprint()
        check(
            "real user visual-memory store metadata unchanged",
            store_before == store_after,
            f"exists={store_after.get('exists')} entries={store_after.get('entries')} "
            f"sha256={str(store_after.get('sha256'))[:16]}",
        )
        token_hits = scan_for_token(out_dir, token)
        check("generated API token absent from all saved artifacts", not token_hits, f"hits={token_hits}")
        secret_files = [
            str(path.relative_to(out_dir))
            for path in out_dir.rglob("*")
            if path.is_file() and (path.name == ".env" or path.name == ".pgpass")
        ]
        check("no .env/.pgpass copied into artifacts", not secret_files, f"files={secret_files}")
        all_ok = all(item["ok"] for item in checks)
        summary = {
            "script_version": SCRIPT_VERSION,
            "started_at": started_at,
            "finished_at": now_iso(),
            "duration_s": round(time.perf_counter() - started, 3),
            "ok": all_ok,
            "out_dir": str(out_dir),
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
            },
            "server_config": {
                "host": "127.0.0.1",
                "port": port,
                "data_dir": "server_data",
                "environment": "evaluation",
                "api_token_configured": True,
                "models_symlink": True,
                "cloud_adapters_enabled": False,
            },
            "checks": checks,
            "metrics": metrics,
            "predictions": predictions,
            "user_store_before": store_before,
            "user_store_after": store_after,
            "token_scan_hits": token_hits,
            "limits": [
                "PC-side preflight only; no Android device/emulator UI, camera, microphone or speaker test.",
                "ASR was tested with locally synthesized TTS WAV, not real phone microphone audio.",
                "Backend stays on local SQLite; PostgreSQL not integrated.",
            ],
        }
        (out_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
            encoding="utf-8",
        )
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_summary(out_dir, summary)
        print(json.dumps({"ok": all_ok, "out_dir": str(out_dir), "checks": checks}, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
