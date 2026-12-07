"""store document ingestion progress and chunk/page counts

Revision ID: 91a4f2c7d6b8
Revises: 7c1e5a9d2b40
Create Date: 2026-09-09 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "91a4f2c7d6b8"
down_revision: str | Sequence[str] | None = "7c1e5a9d2b40"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("progress", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "documents",
        sa.Column(
            "progress_stage",
            sa.String(length=50),
            server_default="queued",
            nullable=False,
        ),
    )
    op.add_column(
        "documents",
        sa.Column("page_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "documents",
        sa.Column("chunk_count", sa.Integer(), server_default="0", nullable=False),
    )

    op.execute(
        "UPDATE documents SET progress = 100, progress_stage = 'complete' "
        "WHERE status = 'indexed'"
    )
    op.execute(
        "UPDATE documents SET progress_stage = 'failed' WHERE status = 'failed'"
    )
    op.execute(
        "UPDATE documents SET progress_stage = 'parsing' "
        "WHERE status = 'uploaded'"
    )


def downgrade() -> None:
    op.drop_column("documents", "chunk_count")
    op.drop_column("documents", "page_count")
    op.drop_column("documents", "progress_stage")
    op.drop_column("documents", "progress")
