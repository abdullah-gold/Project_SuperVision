# Phase 1 — Project Foundation Report

Date: 2026-12-29 · Status: **complete and verified**

## What was done

1. Dedicated AI storage on the NVMe SSD (`/dev/nvme0n1p4`, previously `Server` partition).
2. Created project at `/home/noxious/Documents/SuperVisionAI` and initialized Git.
3. Created a project-local Python 3.12 virtual environment with `uv`.
4. Installed pinned dependencies from `pyproject.toml` / `uv.lock`, including the
   Pascal-compatible PyTorch CUDA 12.6 build.
5. Added configuration management (pydantic-settings), `.env.example`, `.gitignore`.
6. Added minimal FastAPI app with `/health`, a comprehensive health-check script, and
   unit tests.
7. Verified GPU execution, tests, linting, and a live HTTP health endpoint.

## Storage setup (actual)

- Inspected `/dev/nvme0n1p4` read-only first: empty except `lost+found`.
- Formatted ext4: label `SuperVisionAI`, UUID `0d796281-d42b-44db-aea4-65fd98e7e73b`,
  1% reserved blocks.
- Mounted at `/mnt/supervision-ai`; `/etc/fstab` entry:
  `UUID=0d796281-d42b-44db-aea4-65fd98e7e73b /mnt/supervision-ai ext4 defaults,nofail,noatime 0 2`
- Created `models/`, `datasets/`, `storage/`, `logs/`, `backups/`; owner `noxious:noxious`.
- Project symlinks: `models`, `storage`, `logs`, `ai-research/datasets` → `/mnt/supervision-ai/...`.
- Verified with `mount -a` and `findmnt`; ~110 GiB free on the data partition.
- Partitions p3, p5 and SATA disks were not touched.

## Python environment (actual verified versions)

- Interpreter: Python 3.12.16 in `.venv` (managed by uv 0.13.9)
- `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `torchaudio==2.11.0+cu126`
- `fastapi==0.170.2`, `pydantic==2.14.4`, `uvicorn==0.58.0`
- `pytest==9.2.0`, `ruff==0.17.8`
- `.venv` size ≈ 6.6 GiB; root disk now ~43 GiB free.

## Commands executed

```bash
# Storage (sudo password provided by user; not stored anywhere)
sudo mount -o ro,noload /dev/nvme0n1p4 <tmpdir>   # inspection: only lost+found
sudo mkfs.ext4 -F -m 1 -L SuperVisionAI /dev/nvme0n1p4
# added fstab line by UUID, then:
sudo mount /mnt/supervision-ai
sudo chown noxious:noxious /mnt/supervision-ai

# Project
mkdir -p /home/noxious/Documents/SuperVisionAI/...
git init
uv sync
uv run python scripts/health_check.py
uv run pytest -q
uv run ruff check backend scripts tests
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000   # + curl /health
```

## Verification results (executed)

- **Health check:** all checks passed. `CUDA available: True`; GPU `NVIDIA GeForce GTX
  1050 Ti`, compute capability 6.1, VRAM 3.93 GiB; GPU 256×256 matmul matched CPU result
  (e.g. `-6539.5664` vs `-6539.5654`).
- **Unit tests:** 3 passed.
- **Lint:** `ruff check` — all checks passed.
- **Live server:** `GET http://127.0.0.1:8000/health` → HTTP 200
  `{"status":"ok","app":"Super Vision AI","version":"0.1.0","environment":"development"}`.
- **Storage:** models/datasets/storage/logs directories exist and are writable;
  109.5 GiB free on `/mnt/supervision-ai`.

## Files created

- `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `.env.example`
- `README.md`, `CLAUDE.md`, `AGENTS.md` (symlink to `CLAUDE.md`)
- `backend/main.py`, `backend/core/config.py`, package `__init__.py` files
- `scripts/health_check.py`, `scripts/run_server.sh`
- `tests/unit/test_health.py`, `tests/unit/test_config.py`
- `configs/README.md`
- `documentation/phase_0_environment_audit.md`, `documentation/phase_1_foundation.md`
- Empty skeleton dirs for future phases (ai-research, services, decision_engine,
  visual_memory, tool_router, security, android-app, tests, etc.)

## Known issues / notes

- Git repository initialized (branch `main`) but **no commit yet**; `git user.name` and
  `user.email` are not configured on this machine. Set them before the first commit.
- `.env` was not created; copy `.env.example` when configuration needs overriding.
- pytest shows one upstream Starlette/httpx deprecation warning; harmless.
- Runtime dependencies for OCR/TTS (`tesseract-ocr`, `tesseract-ocr-ben`, `espeak-ng`)
  and Android tooling are not installed yet; they belong to later phases.
- PyTorch is pinned to `2.14.1+cu126`; moving to newer CUDA 13 wheels will break GPU
  execution on this Pascal card.

## Next recommended phase

**Phase 2 — Dataset engineering.** Define dataset requirements, licenses, sources,
quality checks, splits, and preprocessing for detection, OCR, and speech; request
approval before any large downloads.
