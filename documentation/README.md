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

Related machine-readable/config docs:

- `configs/datasets.yaml` + `configs/README.md` — dataset registry and runtime config notes.
- `ai-research/preprocessing/README.md` — preprocessing scripts and workflows.
- `backend/README.md` — backend package layout and planned responsibilities.
- Dataset-level docs live on the data disk: `/mnt/supervision-ai/datasets/README.md`
  and each dataset's `manifests/ATTRIBUTION.md`.

Next: `phase_4_ocr.md` (Bengali + English OCR comparison and evaluation).
