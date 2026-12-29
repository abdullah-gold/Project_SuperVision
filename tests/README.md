# tests

Pytest suite (`uv run pytest -q`).

| Folder | Contents |
|---|---|
| `unit/` | `test_config.py`, `test_health.py` (Phase 1), `test_preprocessing.py` (manifest, splits, audit, hashing, builders) |
| `integration/` | Reserved: API/service integration tests once routers and services exist (Phase 9+) |
| `security/` | Reserved: auth, privacy, and tool-router safety tests (Phase 14) |
| `performance/` | Reserved: latency/VRAM benchmarks on target hardware (Phase 13) |

Unit tests must not hit the network or require downloaded datasets/GPU unless marked.
