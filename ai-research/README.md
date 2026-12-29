# ai-research

Research workspace for data preparation, experiments, training, and evaluation. Code
lives here in git; large data and weights stay on the NVMe disk under
`/mnt/supervision-ai` (symlinked as `ai-research/datasets` and `../models`).

| Folder | Purpose |
|---|---|
| `preprocessing/` | Manifest schema, hashing, audits, dataset builders/fetchers (see its README) |
| `training/` | Fine-tuning scripts and training configs (Phase 3+) |
| `evaluation/` | Benchmark scripts and saved metrics on eval splits (Phase 3+) |
| `experiments/` | Run logs and notes for individual experiments (not bulk checkpoints) |
| `notebooks/` | Exploratory notebooks only; reproducible code moves into scripts |
| `datasets/` | Symlink to `/mnt/supervision-ai/datasets` (git-ignored) |

Rules:

- Never commit datasets, model weights, experiment outputs, or private captures.
- Every result must come from an executed script with recorded metrics and environment.
- Only evaluation splits (COCO val, Open Images val subset, FLEURS test, BanglaWild)
  are present so far; do not train/fine-tune on them.
