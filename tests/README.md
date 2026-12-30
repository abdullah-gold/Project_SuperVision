# tests

Pytest suite (`uv run pytest -q`).

| Folder | Contents |
|---|---|
| `unit/` | `test_config.py`, `test_health.py` (Phase 1); `test_preprocessing.py` (manifest, splits, audit, hashing, builders); `test_evaluation_metrics.py`, `test_tracking.py` (Phase 3); `test_ocr.py` (Phase 4); `test_asr.py` (Phase 5 — 13 core tests + 4 local-engine smoke tests) |
| `integration/` | Reserved: API/service integration tests once routers and services exist (Phase 9+) |
| `security/` | Reserved: auth, privacy, and tool-router safety tests (Phase 14) |
| `performance/` | Reserved: latency/VRAM benchmarks on target hardware (Phase 13) |

Unit tests must not hit the network or require downloaded datasets/GPU unless marked.
The four Phase 5 `local_engine_smoke` tests load the local ASR model weights from
`/mnt/supervision-ai/models/asr/` on CPU and skip automatically when those weights
are absent; they never call cloud APIs.

Useful commands:

```bash
uv run pytest -q
uv run pytest -q tests/unit/test_asr.py -k "not local_engine_smoke"  # fast ASR core only
```
