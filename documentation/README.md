# documentation

Phase-by-phase reports for Super Vision AI. Each phase file records what was done,
files touched, commands run, actual measured results, limitations, and next steps.
`CLAUDE.md` (symlinked as `AGENTS.md`) is the contributor/agent rulebook and roadmap.

| Document | Phase | Status |
|---|---|---|
| `phase_0_environment_audit.md` | 0 — Environment audit | complete |
| `phase_1_foundation.md` | 1 — Project foundation | complete |
| `phase_2_dataset_engineering.md` | 2 — Dataset engineering | complete for approved Tier 1 data |
| `phase_3_computer_vision.md` | 3 — Computer vision | evaluation/tracking/fine-tune pipeline complete; obstacle/key fine-tune blocked on train split |
| `phase_4_ocr.md` | 4 — OCR (Bengali + English) | local baseline evaluated on real BanglaWild + synthetic checks; cloud adapters prepared, no live calls; real English benchmark pending |
| `phase_5_speech_recognition.md` | 5 — Speech recognition (Bengali + English + mixed) | local ASR baselines evaluated on full FLEURS bn test + full FLEURS en test (user-approved download) + smoke/mixed checks + Bengali robustness subset; cloud ASR adapters prepared, no live calls; real code-mixed speech, English robustness and phone-mic audio pending |
| `phase_6_text_to_speech.md` | 6 — Text-to-speech (Bengali + English + mixed) | 5 local CPU engines evaluated on 162 synthetic prompts (latency/RTF/RSS/audio sanity, streaming + barge-in probes, ASR round-trip proxy); cloud TTS adapters prepared, no live calls; no naturalness/MOS, no phone playback test |
| `phase_7_visual_memory.md` | 7 — Visual memory (save/search/delete observations, embeddings) | local SQLite + image store + CLIP ViT-B/32 (CPU) evaluated on existing COCO val2017 retrieval proxy (300 saved, 100 image queries, 79 English text queries); save/search/delete/prune/persistence verified; Bengali text queries measured as unsupported (mAP 0.0963); no REST/API or phone integration yet |

Related machine-readable/config docs:

- `configs/datasets.yaml` + `configs/README.md` — dataset registry and runtime config notes.
- `ai-research/preprocessing/README.md` — preprocessing scripts and workflows.
- `backend/README.md` — backend package layout and planned responsibilities.
- Dataset-level docs live on the data disk: `/mnt/supervision-ai/datasets/README.md`
  and each dataset's `manifests/ATTRIBUTION.md`.

Next: Phase 8 — Personal AI brain (local LLM, context manager, decision engine, tool router).
