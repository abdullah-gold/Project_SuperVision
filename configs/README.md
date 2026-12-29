# Configs

Runtime configuration is environment-based (12-factor style) and loaded by
`backend/core/config.py` using `pydantic-settings`.

- Copy `.env.example` to `.env` in the project root and edit values.
- All variables use the `SUPERVISION_` prefix.
- Model-specific configs and experiment configs will be added here in later phases.
