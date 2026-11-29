"""add sessions; scope documents to a session

Revision ID: 7c1e5a9d2b40
Revises: 26e17a363399
Create Date: 2026-11-29 12:00:00

Every document now belongs to one browser session (X-Session-ID).

Existing documents are moved into one "legacy" session. Its last_seen_at is
the migration time, so idle cleanup removes them 60 minutes later, the same
as any other idle session. No document is deleted by the migration itself.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "7c1e5a9d2b40"
down_revision: str | Sequence[str] | None = "26e17a363399"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

LEGACY_SESSION_ID = "00000000-0000-0000-0000-000000000000"


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_sessions_last_seen_at"), "sessions", ["last_seen_at"], unique=False
    )

    # 1. Add the column as nullable, 2. fill it, 3. make it NOT NULL.
    op.add_column("documents", sa.Column("session_id", sa.Uuid(), nullable=True))
    op.execute(
        "INSERT INTO sessions (id) "
        f"SELECT '{LEGACY_SESSION_ID}' WHERE EXISTS (SELECT 1 FROM documents)"
    )
    op.execute(f"UPDATE documents SET session_id = '{LEGACY_SESSION_ID}'")
    op.alter_column("documents", "session_id", nullable=False)

    op.create_foreign_key(
        "documents_session_id_fkey",
        "documents",
        "sessions",
        ["session_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index(
        op.f("ix_documents_session_id"), "documents", ["session_id"], unique=False
    )

    # Duplicate check moves from "whole database" to "per session".
    op.drop_constraint("documents_content_hash_key", "documents", type_="unique")
    op.create_unique_constraint(
        "uq_documents_session_content_hash",
        "documents",
        ["session_id", "content_hash"],
    )


def downgrade() -> None:
    """Downgrade schema.

    Fails if two sessions hold the same file, because the old global UNIQUE
    constraint cannot be restored then. Delete the extra copies first.
    """
    op.drop_constraint("uq_documents_session_content_hash", "documents", type_="unique")
    op.create_unique_constraint(
        "documents_content_hash_key", "documents", ["content_hash"]
    )
    op.drop_index(op.f("ix_documents_session_id"), table_name="documents")
    op.drop_constraint("documents_session_id_fkey", "documents", type_="foreignkey")
    op.drop_column("documents", "session_id")
    op.drop_index(op.f("ix_sessions_last_seen_at"), table_name="sessions")
    op.drop_table("sessions")
