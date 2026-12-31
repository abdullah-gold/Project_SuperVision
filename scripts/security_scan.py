#!/usr/bin/env python3
"""Local privacy/security hygiene scan for Super Vision AI (Phase 14).

Checks are local-only and never print secret values:
  - `.env` is present, mode 600, git-ignored/untracked and contains a strong token
  - no configured secret value appears in tracked repository files
  - no tracked file looks like a private key
  - TLS cert/key pair (when configured) exists, key is mode 600, chain verifies, cert
    has not expired, and the Android raw CA matches the server CA
  - Android network security config forbids cleartext and trusts the local CA
  - `uv pip check` dependency consistency and Ruff bandit-style checks (no S101 in tests)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANDROID_NETWORK_CONFIG = (
    PROJECT_ROOT / "android-app/app/src/main/res/xml/network_security_config.xml"
)
ANDROID_MANIFEST = PROJECT_ROOT / "android-app/app/src/main/AndroidManifest.xml"
ANDROID_CA_PEM = PROJECT_ROOT / "android-app/app/src/main/res/raw/supervision_local_ca.pem"
SECRET_ENV_KEYS = (
    "SUPERVISION_API_TOKEN",
    "SUPERVISION_GOOGLE_CLOUD_VISION_API_KEY",
    "SUPERVISION_AZURE_VISION_KEY",
    "SUPERVISION_GOOGLE_CLOUD_SPEECH_API_KEY",
    "SUPERVISION_AZURE_SPEECH_KEY",
    "SUPERVISION_GOOGLE_CLOUD_TTS_API_KEY",
    "SUPERVISION_AZURE_TTS_KEY",
)


def parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_files() -> list[Path]:
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=True,
    )
    names = [item for item in completed.stdout.decode("utf-8", "replace").split("\0") if item]
    return [PROJECT_ROOT / name for name in names]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local security hygiene checks.")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    args = parser.parse_args()
    checks: list[tuple[str, bool, str]] = []

    def check(label: str, ok: bool, detail: str) -> None:
        checks.append((label, bool(ok), detail))

    env_path: Path = args.env_file
    check(".env exists", env_path.is_file(), str(env_path))
    if not env_path.is_file():
        return finish(checks)
    mode = stat.S_IMODE(env_path.stat().st_mode)
    check(".env mode is 600", (mode & 0o077) == 0, oct(mode))
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(env_path)], check=False, cwd=PROJECT_ROOT
    ).returncode == 0
    tracked_env = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(env_path)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
    ).returncode == 0
    check(".env is git-ignored and untracked", ignored and not tracked_env, "ignored/untracked")

    env = parse_env(env_path)
    token = env.get("SUPERVISION_API_TOKEN", "")
    check("API token configured and >=32 chars", len(token) >= 32, f"length={len(token)}")

    secrets = [env.get(key, "") for key in SECRET_ENV_KEYS]
    secrets = [value for value in secrets if len(value) >= 8]
    secret_hits: list[str] = []
    private_key_hits: list[str] = []
    # Regex (rather than a literal block header) so this scanner file does not match itself.
    private_key_re = re.compile(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")
    for path in tracked_files():
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if len(data) > 8 * 1024 * 1024:
            continue
        for secret in secrets:
            if secret.encode("utf-8") in data:
                secret_hits.append(str(path.relative_to(PROJECT_ROOT)))
                break
        if private_key_re.search(data):
            private_key_hits.append(str(path.relative_to(PROJECT_ROOT)))
    check("Configured secrets absent from tracked files", not secret_hits, f"hits={secret_hits}")
    check("No private keys in tracked files", not private_key_hits, f"hits={private_key_hits}")

    cert_raw = env.get("SUPERVISION_SSL_CERTFILE", "")
    key_raw = env.get("SUPERVISION_SSL_KEYFILE", "")
    tls_configured = bool(cert_raw and key_raw)
    tls_detail = "not configured"
    tls_ok = False
    android_ca_ok = False
    if tls_configured:
        cert = Path(cert_raw).expanduser()
        key = Path(key_raw).expanduser()
        ca = cert.parent / "ca.crt"
        tls_ok = cert.is_file() and key.is_file() and ca.is_file()
        if tls_ok:
            key_mode = stat.S_IMODE(key.stat().st_mode)
            key_private = (key_mode & 0o077) == 0
            verify = subprocess.run(
                ["openssl", "verify", "-CAfile", str(ca), str(cert)],
                check=False,
                capture_output=True,
                text=True,
            )
            dates = subprocess.run(
                ["openssl", "x509", "-in", str(cert), "-noout", "-checkend", "0"],
                check=False,
                capture_output=True,
            )
            tls_ok = key_private and verify.returncode == 0 and dates.returncode == 0
            tls_detail = (
                f"key_mode={oct(key_mode)} chain={'ok' if verify.returncode == 0 else 'fail'} "
                f"unexpired={dates.returncode == 0}"
            )
            android_ca_ok = ANDROID_CA_PEM.is_file() and (
                sha256_file(ANDROID_CA_PEM) == sha256_file(ca)
            )
        else:
            tls_detail = "cert/key/CA file missing"
    else:
        tls_detail = "SUPERVISION_SSL_CERTFILE/KEYFILE not both set"
    check("TLS cert/key/CA configured and valid", tls_ok, tls_detail)
    check("Android raw CA matches server CA", android_ca_ok, str(ANDROID_CA_PEM))

    network_config = (
        ANDROID_NETWORK_CONFIG.read_text(encoding="utf-8")
        if ANDROID_NETWORK_CONFIG.is_file()
        else ""
    )
    manifest = ANDROID_MANIFEST.read_text(encoding="utf-8") if ANDROID_MANIFEST.is_file() else ""
    android_ok = (
        'cleartextTrafficPermitted="false"' in network_config
        and "@raw/supervision_local_ca" in network_config
        and 'android:usesCleartextTraffic="false"' in manifest
    )
    check("Android forbids cleartext and trusts local CA", android_ok, "network_security_config")

    uv = shutil.which("uv")
    if uv:
        completed = subprocess.run(
            [uv, "pip", "check", "--python", sys.executable],
            check=False,
            capture_output=True,
            text=True,
        )
        detail = (completed.stdout or completed.stderr).strip().splitlines()[-1:]
        check(
            "Python dependency consistency (uv pip check)",
            completed.returncode == 0,
            detail[0] if detail else "ok",
        )
    else:
        check("Python dependency consistency (uv pip check)", False, "uv not found")

    ruff = Path(sys.executable).with_name("ruff")
    if ruff.is_file():
        completed = subprocess.run(
            [str(ruff), "check", "--select", "S", "--ignore", "S101", "backend"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        check("Ruff security rules (backend, excluding asserts)", completed.returncode == 0,
              "clean" if completed.returncode == 0 else completed.stdout[-200:].strip())
    else:
        check("Ruff security rules (backend, excluding asserts)", False, "ruff not found")

    return finish(checks)


def finish(checks: list[tuple[str, bool, str]]) -> int:
    failed = 0
    print("Super Vision AI — privacy/security scan")
    for label, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
        if not ok:
            failed += 1
    print(f"\nRESULT: {'ALL CHECKS PASSED' if failed == 0 else f'{failed} CHECK(S) FAILED'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
