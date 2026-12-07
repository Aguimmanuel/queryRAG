"""Backfill Gemini 768-vectors for existing document chunks.

Run after the ``embedding_768`` Alembic migration and before relying on the
Gemini embedding column for search. This job is idempotent: committed batches
are skipped on the next run if a later batch hits a quota or network error.
"""

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from queryrag.database import get_session_factory
from queryrag.embeddings import EMBEDDING_BATCH_SIZE, embed_texts
from queryrag.models import DocumentChunk


def backfill_missing_embeddings(
    database: Session,
    *,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> int:
    """Generate and save vectors for rows whose Gemini column is still NULL."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    updated_total = 0
    while True:
        rows = database.execute(
            select(DocumentChunk.id, DocumentChunk.text)
            .where(DocumentChunk.embedding.is_(None))
            .order_by(DocumentChunk.id)
            .limit(batch_size)
        ).all()
        if not rows:
            return updated_total

        try:
            vectors = embed_texts([row.text for row in rows])
            if len(vectors) != len(rows):
                raise RuntimeError("Embedding count did not match the chunk count")

            for row, vector in zip(rows, vectors, strict=True):
                database.execute(
                    update(DocumentChunk)
                    .where(
                        DocumentChunk.id == row.id,
                        DocumentChunk.embedding.is_(None),
                    )
                    .values(embedding=vector)
                )

            database.commit()
            updated_total += len(rows)
        except Exception:
            database.rollback()
            raise


def main() -> None:
    """Run the backfill using the configured DATABASE_URL and GEMINI_API_KEY."""
    with get_session_factory()() as database:
        updated = backfill_missing_embeddings(database)

    print(f"Backfilled {updated} document chunks with Gemini embeddings.")


if __name__ == "__main__":
    main()
