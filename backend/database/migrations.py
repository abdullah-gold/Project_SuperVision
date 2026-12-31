"""Programmatic Alembic migration helpers (Phase 10)."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def make_alembic_config(url: str) -> Config:
    """Build an Alembic config bound to ``url`` without relying on a global .ini file."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("prepend_sys_path", str(PROJECT_ROOT))
    config.set_main_option("path_separator", "os")
    config.set_main_option("sqlalchemy.url", url)
    return config


def upgrade(url: str, revision: str = "head") -> None:
    command.upgrade(make_alembic_config(url), revision)


def downgrade(url: str, revision: str) -> None:
    command.downgrade(make_alembic_config(url), revision)


def stamp(url: str, revision: str = "head") -> None:
    command.stamp(make_alembic_config(url), revision)


def current_revision(url: str) -> str | None:
    engine = create_engine(url, pool_pre_ping=False)
    try:
        with engine.connect() as connection:
            return MigrationContext.configure(connection).get_current_revision()
    finally:
        engine.dispose()


def head_revision() -> str | None:
    script = ScriptDirectory.from_config(make_alembic_config("sqlite://"))
    return script.get_current_head()


def revisions() -> list[str]:
    script = ScriptDirectory.from_config(make_alembic_config("sqlite://"))
    return [revision.revision for revision in script.walk_revisions()]


__all__ = [
    "MIGRATIONS_DIR",
    "PROJECT_ROOT",
    "current_revision",
    "downgrade",
    "head_revision",
    "make_alembic_config",
    "revisions",
    "stamp",
    "upgrade",
]
