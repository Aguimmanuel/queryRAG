"""add a separate 768-dimension Gemini embedding column

Revision ID: 9d3f7a1c6b42
Revises: 91a4f2c7d6b8
Create Date: 2026-09-09 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "9d3f7a1c6b42"
down_revision: str | Sequence[str] | None = "91a4f2c7d6b8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the new vector column without destroying the existing 384-vectors."""
    op.add_column(
        "document_chunks",
        sa.Column("embedding_768", Vector(768), nullable=True),
    )
    # New application versions write embedding_768. Keep the old column for
    # rollback, but allow rows created by the new version to omit it.
    op.alter_column(
        "document_chunks",
        "embedding",
        existing_type=Vector(384),
        nullable=True,
    )


def downgrade() -> None:
    """Remove the Gemini vectors; the legacy column remains available."""
    op.drop_column("document_chunks", "embedding_768")
    # Deliberately leave the legacy column nullable. New-version rows may not
    # have a 384-vector, and restoring NOT NULL would make downgrade fail.
