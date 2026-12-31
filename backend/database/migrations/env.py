"""Alembic environment for the Super Vision AI central SQLite database (Phase 10).

URL resolution order:
1. ``sqlalchemy.url`` set programmatically (``backend.database.migrations.upgrade``) or
   in ``alembic.ini``;
2. ``SUPERVISION_DATA_DIR`` / other ``Settings`` env values via ``Settings().database_url``.

Migrations run offline/embedded; they never import AI models or touch cloud services.
"""

from __future__ import annotations

import contextlib
import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import Settings
from backend.database.models import Base

config = context.config

if config.config_file_name is not None and config.get_section(config.config_ini_section):
    with contextlib.suppress(Exception):  # programmatic use may not configure logging
        fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    configured = (config.get_main_option("sqlalchemy.url") or "").strip()
    if configured:
        return configured
    return Settings().database_url


def _ensure_sqlite_parent(url: str) -> None:
    """Create the SQLite parent directory for standalone ``alembic upgrade`` runs."""
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite" or not parsed.database:
        return
    if parsed.database == ":memory:":
        return
    parent = Path(parsed.database).expanduser().parent
    parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(parent, 0o700)


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section) or {}
    url = _database_url()
    _ensure_sqlite_parent(url)
    section["sqlalchemy.url"] = url
    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
