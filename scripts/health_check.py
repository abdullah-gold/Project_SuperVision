#!/usr/bin/env python3
"""Phase 1 project health check.

Verifies Python, storage paths, configuration, FastAPI import, and CUDA usability
on the GTX 1050 Ti. Exit code 0 means all checks passed.
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"


def _check(label: str, ok: bool, detail: str) -> bool:
    print(f"[{PASS if ok else FAIL}] {label}: {detail}")
    return ok


def main() -> int:
    print("Super Vision AI — health check")
    print(f"Python: {platform.python_version()} ({sys.executable})")
    ok = True

    ok &= _check("Python 3.12", sys.version_info[:2] == (3, 12), platform.python_version())

    # Configuration
    try:
        from backend.core.config import get_settings

        settings = get_settings()
        _check("Config loaded", True, f"data_dir={settings.data_dir}")
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - diagnostic path
        print(f"[{FAIL}] Config loaded: {type(exc).__name__}: {exc}")
        return 1

    # Storage paths
    for name, path in (
        ("models_dir", settings.models_dir),
        ("datasets_dir", settings.datasets_dir),
        ("storage_dir", settings.storage_dir),
        ("logs_dir", settings.logs_dir),
    ):
        exists = path.is_dir()
        writable = exists and _is_writable(path)
        ok &= _check(name, exists and writable, f"{path} (exists={exists}, writable={writable})")

    usage = shutil.disk_usage(settings.data_dir if settings.data_dir.exists() else PROJECT_ROOT)
    free_gb = usage.free / (1024**3)
    ok &= _check("Free data disk", free_gb >= 5, f"{free_gb:.1f} GiB free")

    # FastAPI app import
    try:
        from backend.main import app

        routes = sorted({route.path for route in app.routes if hasattr(route, "path")})
        _check("FastAPI app", "/health" in routes, f"routes={routes}")
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - diagnostic path
        ok &= _check("FastAPI app", False, f"{type(exc).__name__}: {exc}")

    # PyTorch + CUDA
    try:
        import torch

        _check("PyTorch import", True, torch.__version__)
        cuda_available = torch.cuda.is_available()
        ok &= _check("CUDA available", cuda_available, str(cuda_available))
        if cuda_available:
            name = torch.cuda.get_device_name(0)
            capability = torch.cuda.get_device_capability(0)
            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / (1024**3) if hasattr(props, "total_memory") else 0.0
            print(f"       GPU: {name} | compute capability {capability[0]}.{capability[1]} | "
                  f"VRAM {total_gb:.2f} GiB")

            a = torch.randn(256, 256, device="cuda")
            b = torch.randn(256, 256, device="cuda")
            gpu_result = (a @ b).sum().item()
            cpu_result = (a.cpu() @ b.cpu()).sum().item()
            close = abs(gpu_result - cpu_result) < 1e-1
            ok &= _check("GPU tensor operation", close, f"gpu_sum={gpu_result:.4f}, "
                                                         f"cpu_sum={cpu_result:.4f}")
    except Exception as exc:  # noqa: BLE001 - report any import/runtime failure
        ok &= _check("PyTorch + CUDA", False, f"{type(exc).__name__}: {exc}")

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


def _is_writable(path: Path) -> bool:
    import os

    return os.access(path, os.W_OK | os.X_OK)


if __name__ == "__main__":
    raise SystemExit(main())
