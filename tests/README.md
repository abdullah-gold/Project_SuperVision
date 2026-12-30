# tests

Pytest suite (`uv run pytest -q`).

| Folder | Contents |
|---|---|
| `unit/` | `test_config.py`, `test_health.py` (Phase 1); `test_preprocessing.py` (manifest, splits, audit, hashing, builders); `test_evaluation_metrics.py`, `test_tracking.py` (Phase 3); `test_ocr.py` (Phase 4); `test_asr.py` (Phase 5 — 13 core tests + 4 local-engine smoke tests); `test_tts.py` (Phase 6 — 11 core/cloud tests + 3 local-engine smoke tests covering 5 registered TTS engines) |
| `integration/` | Reserved: API/service integration tests once routers and services exist (Phase 9+) |
| `security/` | Reserved: auth, privacy, and tool-router safety tests (Phase 14) |
| `performance/` | Reserved: latency/VRAM benchmarks on target hardware (Phase 13) |

Unit tests must not hit the network or require downloaded datasets/GPU unless marked.
The four Phase 5 `local_engine_smoke` tests load the local ASR model weights from
`/mnt/supervision-ai/models/asr/` on CPU and skip automatically when those weights
are absent; they never call cloud APIs.

The three Phase 6 `test_tts.py` local-engine smoke tests load the local TTS model
weights from `/mnt/supervision-ai/models/tts/` on CPU and skip automatically when those
weights are absent; cloud TTS tests use mocked HTTP only and never call real endpoints.

Useful commands:

```bash
uv run pytest -q
uv run pytest -q tests/unit/test_asr.py -k "not local_engine_smoke"  # fast ASR core only
uv run pytest -q tests/unit/test_tts.py -k "not smoke"               # fast TTS core/cloud only
```
