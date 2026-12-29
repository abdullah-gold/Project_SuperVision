# scripts

Small operational helpers.

| Script | Purpose |
|---|---|
| `health_check.py` | Verifies Python env, config, storage symlinks/dirs, and CUDA tensor computation |
| `run_server.sh` | Starts the FastAPI server via `uv run uvicorn` (default `127.0.0.1:8000`; override with `SUPERVISION_HOST` / `SUPERVISION_PORT`) |

Dataset build/fetch/audit CLIs are in `ai-research/preprocessing/` — see its README.
