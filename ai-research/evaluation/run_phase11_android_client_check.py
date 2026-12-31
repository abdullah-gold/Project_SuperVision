#!/usr/bin/env python3
"""Phase 11 Android client verification harness (JVM build/tests + live local backend).

Runs from the repository root and preserves every artifact under
``/mnt/supervision-ai/experiments/phase11`` (never overwritten):

  1. Android debug build, JVM unit tests and Android lint via the Gradle wrapper
     (``assembleDebug testDebugUnitTest lintDebug``) with JDK 17 / SDK 35;
  2. copies the APK, JUnit XML reports, lint XML/HTML/text and build logs;
  3. starts an isolated ``uvicorn backend.main:app`` on 127.0.0.1 with a generated
     token and a data directory under the output folder (never the real user store),
     then runs the opt-in ``LiveBackendContractTest`` (health, status, auth rejection,
     REST chat + history, WebSocket hello/chat/reply + history) through the real
     Android Kotlin ``ApiClient``/``ChatSocket`` code;
  4. checks the APK manifest metadata, test/lint counts, token absence from all
     logs/artifacts and that the real user visual-memory store metadata is unchanged;
  5. writes ``phase11_summary.json`` and ``phase11_summary.md``.

This harness does not run an Android emulator or device: CameraX capture, mic
recording, speaker playback and Compose UI interaction still require real-device or
emulator testing. No model/dataset download and no cloud call is performed.

Example:
    uv run python ai-research/evaluation/run_phase11_android_client_check.py \
        --out-dir /mnt/supervision-ai/experiments/phase11
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANDROID_ROOT = PROJECT_ROOT / "android-app"
APK_PATH = ANDROID_ROOT / "app/build/outputs/apk/debug/app-debug.apk"
TEST_RESULTS_DIR = ANDROID_ROOT / "app/build/test-results/testDebugUnitTest"
LINT_XML = ANDROID_ROOT / "app/build/reports/lint-results-debug.xml"
LINT_HTML = ANDROID_ROOT / "app/build/reports/lint-results-debug.html"
LINT_TXT = ANDROID_ROOT / "app/build/reports/lint-results-debug.txt"
REAL_USER_STORE = Path("/mnt/supervision-ai/storage/visual_memory")
SDK_ROOT_DEFAULT = Path.home() / "Android" / "Sdk"
JAVA_HOME_DEFAULT = Path("/usr/lib/jvm/java-17-openjdk-amd64")
DEFAULT_OUT = Path("/mnt/supervision-ai/experiments/phase11")
SCRIPT_VERSION = "phase11-android-check-v1"


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


def toolchain_env(with_live: bool = False) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("SUPERVISION_LIVE_")}
    sdk = Path(os.environ.get("ANDROID_HOME", str(SDK_ROOT_DEFAULT)))
    env["JAVA_HOME"] = os.environ.get("JAVA_HOME", str(JAVA_HOME_DEFAULT))
    env["ANDROID_HOME"] = str(sdk)
    env["ANDROID_SDK_ROOT"] = str(sdk)
    env["PATH"] = f"{env['JAVA_HOME']}/bin:{env['PATH']}"
    if not with_live:
        env.pop("SUPERVISION_LIVE_URL", None)
        env.pop("SUPERVISION_LIVE_TOKEN", None)
    return env


def run_command(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    timeout_s: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        try:
            completed = subprocess.run(
                command,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
            returncode = completed.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            returncode = 124
            timed_out = True
    return {
        "command": command,
        "cwd": str(cwd.relative_to(PROJECT_ROOT)) if cwd.is_relative_to(PROJECT_ROOT) else str(cwd),
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_s": round(time.perf_counter() - started, 3),
        "log": log_path.name,
    }


def parse_junit(directory: Path) -> dict[str, Any]:
    tests: list[dict[str, Any]] = []
    if directory.is_dir():
        for xml_path in sorted(directory.glob("TEST-*.xml")):
            try:
                root = ET.parse(xml_path).getroot()
            except ET.ParseError:
                continue
            for case in root.iter("testcase"):
                failed = case.find("failure") is not None or case.find("error") is not None
                skipped = case.find("skipped") is not None
                tests.append(
                    {
                        "classname": case.attrib.get("classname", ""),
                        "name": case.attrib.get("name", ""),
                        "time_s": float(case.attrib.get("time", "0") or 0),
                        "failed": failed,
                        "skipped": skipped,
                    }
                )
    by_class: dict[str, dict[str, int]] = {}
    for test in tests:
        bucket = by_class.setdefault(
            test["classname"], {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
        )
        bucket["total"] += 1
        if test["failed"]:
            bucket["failed"] += 1
        elif test["skipped"]:
            bucket["skipped"] += 1
        else:
            bucket["passed"] += 1
    return {
        "total": len(tests),
        "passed": sum(1 for t in tests if not t["failed"] and not t["skipped"]),
        "failed": sum(1 for t in tests if t["failed"]),
        "skipped": sum(1 for t in tests if t["skipped"] and not t["failed"]),
        "duration_s": round(sum(t["time_s"] for t in tests), 3),
        "by_class": dict(sorted(by_class.items())),
        "cases": tests,
    }


def parse_lint(xml_path: Path) -> dict[str, Any]:
    if not xml_path.is_file():
        return {"available": False, "errors": None, "warnings": None, "issues": []}
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return {"available": False, "errors": None, "warnings": None, "issues": []}
    issues: list[dict[str, str]] = []
    for issue in root.iter("issue"):
        issues.append(
            {
                "id": issue.attrib.get("id", ""),
                "severity": issue.attrib.get("severity", ""),
                "message": issue.attrib.get("message", "")[:240],
            }
        )
    return {
        "available": True,
        "errors": sum(1 for i in issues if i["severity"] == "Error"),
        "warnings": sum(1 for i in issues if i["severity"] == "Warning"),
        "informational": sum(1 for i in issues if i["severity"] not in ("Error", "Warning")),
        "issues": issues,
    }


def parse_badging(text: str) -> dict[str, Any]:
    info: dict[str, Any] = {}
    package = re.search(r"package: name='([^']+)' versionCode='([^']+)' versionName='([^']+)'", text)
    if package:
        info["package"] = package.group(1)
        info["version_code"] = package.group(2)
        info["version_name"] = package.group(3)
    sdk = re.search(r"minSdkVersion:'([^']+)'", text)
    if sdk:
        info["min_sdk"] = sdk.group(1)
    target = re.search(r"targetSdkVersion:'([^']+)'", text)
    if target:
        info["target_sdk"] = target.group(1)
    label = re.search(r"application-label:'([^']*)'", text)
    if label:
        info["label_default"] = label.group(1)
    label_en = re.search(r"application-label-en:'([^']*)'", text)
    if label_en:
        info["label_en"] = label_en.group(1)
    permissions = re.findall(r"uses-permission: name='([^']+)'", text)
    info["permissions"] = permissions
    return info


def scan_for_token(root: Path, token: str) -> list[str]:
    hits: list[str] = []
    if not token:
        return hits
    encoded = token.encode("utf-8")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() in {".apk", ".jar", ".png", ".so"}:
            continue
        try:
            if path.stat().st_size > 8 * 1024 * 1024:
                continue
            if encoded in path.read_bytes():
                hits.append(str(path.relative_to(root)))
        except OSError:
            continue
    return hits


def copy_if_exists(source: Path, target: Path) -> bool:
    if not source.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    return True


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
        }
    )
    return env


def start_server(
    *,
    log_path: Path,
    data_dir: Path,
    port: int,
    token: str,
) -> subprocess.Popen[bytes]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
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


def wait_for_health(base_url: str, process: subprocess.Popen[bytes], timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            response = httpx.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200 and response.json().get("status") == "ok":
                return True
        except Exception:  # noqa: BLE001 - retry until timeout
            pass
        time.sleep(0.25)
    return False


def write_summary(out_dir: Path, summary: dict[str, Any]) -> None:
    (out_dir / "phase11_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    checks = summary.get("checks", [])
    lines = [
        "# Phase 11 Android client verification summary",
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
        lines.append(
            f"| {check['name']} | {'PASS' if check['ok'] else 'FAIL'} | {check['detail']} |"
        )
    lines += [
        "",
        "## Tests",
        "",
        f"- JVM unit tests (normal suite): {summary['unit_tests']['passed']} passed, "
        f"{summary['unit_tests']['failed']} failed, {summary['unit_tests']['skipped']} skipped "
        f"({summary['unit_tests']['total']} total, {summary['unit_tests']['duration_s']} s reported)",
        f"- Live backend contract tests: {summary['live_tests']['passed']} passed, "
        f"{summary['live_tests']['failed']} failed, {summary['live_tests']['skipped']} skipped "
        f"({summary['live_tests']['total']} total, {summary['live_tests']['duration_s']} s reported)",
        f"- Android lint: errors={summary['lint'].get('errors')}, "
        f"warnings={summary['lint'].get('warnings')}, "
        f"informational={summary['lint'].get('informational')}",
        f"- APK: `{summary['apk'].get('file')}` size {summary['apk'].get('bytes')} bytes, "
        f"sha256 `{summary['apk'].get('sha256')}`",
        f"- APK metadata: `{json.dumps(summary['apk'].get('badging', {}), ensure_ascii=False)}`",
        "",
        "## Limits",
        "",
        "- No Android emulator/device run: CameraX preview/capture, AudioRecord, MediaPlayer",
        "  and Compose UI interaction are compiled/linted but not exercised at runtime.",
        "- Live contract coverage is health/status/auth rejection/REST chat/history/WebSocket",
        "  chat; OCR/ASR/TTS/memory mutations were tested against MockWebServer contracts only.",
        "- The backend remains local SQLite; no PostgreSQL integration was added in Phase 11.",
        "",
    ]
    (out_dir / "phase11_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing build outputs")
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
    start_time = time.perf_counter()
    checks: list[dict[str, Any]] = []
    store_before = user_store_fingerprint()
    token = secrets.token_urlsafe(32)
    live_server: subprocess.Popen[bytes] | None = None
    live_data = out_dir / "live_server_data"
    gradle = str(ANDROID_ROOT / "gradlew")

    def check(name: str, ok: bool, detail: str) -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    unit = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "duration_s": 0.0, "by_class": {}}
    live = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "duration_s": 0.0, "by_class": {}}
    lint: dict[str, Any] = {"available": False, "errors": None, "warnings": None, "issues": []}
    apk: dict[str, Any] = {"exists": False}
    build: dict[str, Any] = {}
    live_run: dict[str, Any] = {}
    badging_text = ""

    try:
        if not args.skip_build:
            # Remove stale outputs so a failed task can never be reported from an older run.
            APK_PATH.unlink(missing_ok=True)
            shutil.rmtree(TEST_RESULTS_DIR, ignore_errors=True)
            for stale in (LINT_XML, LINT_HTML, LINT_TXT):
                stale.unlink(missing_ok=True)
            build = run_command(
                [gradle, "assembleDebug", "testDebugUnitTest", "lintDebug", "--no-daemon"],
                cwd=ANDROID_ROOT,
                env=toolchain_env(),
                log_path=logs_dir / "gradle_build_test_lint.log",
                timeout_s=1200.0,
            )
            check("gradle build/test/lint exit code", build["returncode"] == 0, f"rc={build['returncode']} in {build['duration_s']} s")
        else:
            check("gradle build skipped", True, "reused existing outputs")

        shutil.copy2(APK_PATH, artifacts_dir / "app-debug.apk") if APK_PATH.is_file() else None
        copy_if_exists(TEST_RESULTS_DIR, artifacts_dir / "unit-test-results")
        copy_if_exists(LINT_XML, artifacts_dir / LINT_XML.name)
        copy_if_exists(LINT_HTML, artifacts_dir / LINT_HTML.name)
        copy_if_exists(LINT_TXT, artifacts_dir / LINT_TXT.name)
        copy_if_exists(
            ANDROID_ROOT / "app/build/outputs/apk/debug/output-metadata.json",
            artifacts_dir / "output-metadata.json",
        )

        unit = parse_junit(TEST_RESULTS_DIR)
        check(
            "normal unit tests passed",
            unit["total"] > 0 and unit["failed"] == 0 and unit["passed"] == unit["total"] - unit["skipped"],
            f"passed={unit['passed']} failed={unit['failed']} skipped={unit['skipped']} total={unit['total']}",
        )
        check(
            "opt-in live test skipped in normal suite",
            unit["skipped"] == 1,
            f"skipped={unit['skipped']} (expected only LiveBackendContractTest)",
        )

        lint = parse_lint(LINT_XML)
        check(
            "android lint has no errors",
            lint.get("available") is True and lint.get("errors") == 0,
            f"errors={lint.get('errors')} warnings={lint.get('warnings')} informational={lint.get('informational')}",
        )

        if APK_PATH.is_file():
            saved_apk = artifacts_dir / "app-debug.apk"
            apk = {
                "exists": True,
                "file": "artifacts/app-debug.apk",
                "bytes": saved_apk.stat().st_size,
                "sha256": sha256_file(saved_apk),
            }
            sdk = Path(os.environ.get("ANDROID_HOME", str(SDK_ROOT_DEFAULT)))
            aapt2 = sdk / "build-tools/35.0.0/aapt2"
            if aapt2.is_file():
                result = subprocess.run(
                    [str(aapt2), "dump", "badging", str(APK_PATH)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                badging_text = result.stdout
                (artifacts_dir / "apk_badging.txt").write_text(badging_text, encoding="utf-8")
                apk["badging"] = parse_badging(badging_text)
        check(
            "debug APK built",
            bool(apk.get("exists")) and int(apk.get("bytes", 0)) > 0,
            f"bytes={apk.get('bytes')} sha256={apk.get('sha256')}",
        )
        badging = apk.get("badging", {})
        check(
            "APK metadata matches Phase 11 target",
            badging.get("package") == "com.supervision.ai"
            and badging.get("min_sdk") == "26"
            and badging.get("target_sdk") == "35",
            f"package={badging.get('package')} min={badging.get('min_sdk')} target={badging.get('target_sdk')}",
        )
        permissions = set(badging.get("permissions", []))
        required_permissions = {
            "android.permission.INTERNET",
            "android.permission.ACCESS_NETWORK_STATE",
            "android.permission.CAMERA",
            "android.permission.RECORD_AUDIO",
        }
        prohibited_permissions = {
            "android.permission.READ_EXTERNAL_STORAGE",
            "android.permission.WRITE_EXTERNAL_STORAGE",
            "android.permission.READ_MEDIA_IMAGES",
            "android.permission.READ_MEDIA_VIDEO",
            "android.permission.READ_MEDIA_AUDIO",
            "android.permission.ACCESS_FINE_LOCATION",
            "android.permission.ACCESS_COARSE_LOCATION",
            "android.permission.READ_CONTACTS",
            "android.permission.READ_SMS",
            "android.permission.CALL_PHONE",
        }
        check(
            "APK requests camera/mic/network and no storage/location/contacts permissions",
            required_permissions.issubset(permissions) and not (prohibited_permissions & permissions),
            f"permissions={sorted(permissions)}",
        )

        # ------------------------------------------------------- live local backend
        port = free_port()
        base_url = f"http://127.0.0.1:{port}"
        (out_dir / "live_server_config.json").write_text(
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": port,
                    "data_dir": "live_server_data",
                    "environment": "evaluation",
                    "api_token_configured": True,
                    "models_symlink": False,
                    "cloud_adapters_enabled": False,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        live_server = start_server(
            log_path=logs_dir / "uvicorn_live.log",
            data_dir=live_data,
            port=port,
            token=token,
        )
        healthy = wait_for_health(base_url, live_server)
        check("isolated live server healthy", healthy, f"{base_url}/health")
        if healthy:
            live_env = toolchain_env(with_live=True)
            live_env["SUPERVISION_LIVE_URL"] = base_url
            live_env["SUPERVISION_LIVE_TOKEN"] = token
            live_run = run_command(
                [
                    gradle,
                    "testDebugUnitTest",
                    "--tests",
                    "com.supervision.ai.data.LiveBackendContractTest",
                    "--no-daemon",
                ],
                cwd=ANDROID_ROOT,
                env=live_env,
                log_path=logs_dir / "gradle_live_backend_contract.log",
                timeout_s=600.0,
            )
            check("live backend contract test exit code", live_run["returncode"] == 0, f"rc={live_run['returncode']} in {live_run['duration_s']} s")
            live = parse_junit(TEST_RESULTS_DIR)
            copy_if_exists(TEST_RESULTS_DIR, artifacts_dir / "live-test-results")
            check(
                "live backend contract tests passed",
                live["total"] > 0 and live["failed"] == 0 and live["skipped"] == 0 and live["passed"] == live["total"],
                f"passed={live['passed']} failed={live['failed']} skipped={live['skipped']} total={live['total']}",
            )
            live_run.pop("command", None)
        else:
            live = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "duration_s": 0.0, "by_class": {}}
            check("live backend contract tests passed", False, "live server did not become healthy")
    finally:
        if live_server is not None:
            stop_server(live_server)
        store_after = user_store_fingerprint()
        check(
            "real user visual-memory store metadata unchanged",
            store_before == store_after,
            f"exists={store_after.get('exists')} entries={store_after.get('entries')} sha256={str(store_after.get('sha256'))[:16]}",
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
            "duration_s": round(time.perf_counter() - start_time, 3),
            "ok": all_ok,
            "out_dir": str(out_dir),
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "java_home": toolchain_env().get("JAVA_HOME"),
                "android_home": toolchain_env().get("ANDROID_HOME"),
            },
            "build": build,
            "live_run": live_run,
            "unit_tests": unit,
            "live_tests": live,
            "lint": lint,
            "apk": apk,
            "user_store_before": store_before,
            "user_store_after": store_after,
            "token_scan_hits": token_hits,
            "checks": checks,
            "limits": [
                "No Android emulator/device runtime UI, CameraX, mic or speaker test was run.",
                "Live contract tests cover health/status/auth rejection/REST chat/history/WebSocket chat only.",
                "OCR/ASR/TTS/memory mutation HTTP contracts are covered by MockWebServer JVM tests, not live model runs.",
                "Backend remains on local SQLite; PostgreSQL was not integrated.",
            ],
        }
        write_summary(out_dir, summary)
        print(json.dumps({"ok": all_ok, "out_dir": str(out_dir), "checks": checks}, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
