# tests

Pytest suite (`uv run pytest -q`).

| Folder | Contents |
|---|---|
| `unit/` | `test_config.py`, `test_health.py` (Phase 1); `test_preprocessing.py` (manifest, splits, audit, hashing, builders); `test_evaluation_metrics.py`, `test_tracking.py` (Phase 3); `test_ocr.py` (Phase 4); `test_asr.py` (Phase 5 — 13 core tests + 4 local-engine smoke tests); `test_tts.py` (Phase 6 — 11 core/cloud tests + 3 local-engine smoke tests covering 5 registered TTS engines); `test_visual_memory.py` (Phase 7 — 12 core store/search/delete/validation/CLIP-guard tests + 1 local CLIP ViT-B/32 smoke test); `test_llm_client.py`, `test_context_manager.py`, `test_decision_engine.py`, `test_tool_router.py`, `test_brain.py` (Phase 8 — 114 collected tests across loopback/cloud rejection + tool-call parsing, history/budget/summary/visual freshness, routing/refusals/extraction, router permission/schema/redaction/audit, and brain orchestration/lexicon/grounded replies with fake LLM + fake embedder) |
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

The Phase 7 `test_visual_memory.py` tests use a deterministic fake embedder for fast
unit coverage; the one real CLIP ViT-B/32 smoke test loads weights from
`/mnt/supervision-ai/models/embeddings/clip/` on CPU and skips automatically if absent.
The real user memory store (`/mnt/supervision-ai/storage/visual_memory`) is never used
by tests.

The Phase 8 brain/LLM tests use fake/scripted LLM clients and a deterministic fake
embedder for fast unit coverage; they never call the local Ollama server or the
network. Live Ollama `qwen3.5:0.8b` behavior is measured only by
`ai-research/evaluation/run_brain_eval.py` (artifacts under
`/mnt/supervision-ai/experiments/phase8/`).

Useful commands:

```bash
uv run pytest -q
uv run pytest -q tests/unit/test_asr.py -k "not local_engine_smoke"  # fast ASR core only
uv run pytest -q tests/unit/test_tts.py -k "not smoke"               # fast TTS core/cloud only
uv run pytest -q tests/unit/test_visual_memory.py -k "not clip_local_engine_smoke"  # fast visual-memory core only
uv run pytest -q tests/unit/test_llm_client.py tests/unit/test_context_manager.py tests/unit/test_decision_engine.py tests/unit/test_tool_router.py tests/unit/test_brain.py  # fast Phase 8 brain/LLM core (fakes, no Ollama)
```
