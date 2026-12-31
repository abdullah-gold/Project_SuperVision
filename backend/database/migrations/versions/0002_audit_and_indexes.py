"""Add audit_events and retention-oriented indexes.

Revision ID: 0002_audit
Revises: 0001_initial
Create Date: 2026-12-30
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_audit"
down_revision: str | None = "0001_initial"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "audit_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=64), nullable=True),
        sa.Column("subject", sa.String(length=128), nullable=True),
        sa.Column("detail", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=False), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_audit_events"),
    )
    op.create_index("ix_audit_events_created_at", "audit_events", ["created_at"], unique=False)
    op.create_index("ix_audit_events_event_type", "audit_events", ["event_type"], unique=False)

    # Composite indexes used by chat history reads and retention scans.
    op.create_index(
        "ix_chat_messages_created_session",
        "chat_messages",
        ["created_at", "session_id"],
        unique=False,
    )
    op.create_index(
        "ix_jobs_created_status",
        "jobs",
        ["created_at", "status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_jobs_created_status", table_name="jobs")
    op.drop_index("ix_chat_messages_created_session", table_name="chat_messages")
    op.drop_index("ix_audit_events_event_type", table_name="audit_events")
    op.drop_index("ix_audit_events_created_at", table_name="audit_events")
    op.drop_table("audit_events")
