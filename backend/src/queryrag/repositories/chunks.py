from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from queryrag.ingestion.chunking import TextChunk
from queryrag.models import Document, DocumentChunk


def create_document_chunks(
    database: Session,
    document_id: UUID,
    chunks: list[TextChunk],
    embeddings: list[list[float]],
) -> list[DocumentChunk]:
    if len(chunks) != len(embeddings):
        raise ValueError("The number of chunks must match the number of embeddings")

    records = [
        DocumentChunk(
            document_id=document_id,
            chunk_id=chunk.chunk_id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            embedding=embedding,
        )
        for chunk, embedding in zip(
            chunks,
            embeddings,
            strict=True,
        )
    ]

    database.add_all(records)
    database.flush()  # send the INSERTs, but let the caller commit

    return records


def search_document_chunks(
    database: Session,
    query_embedding: list[float],
    *,
    session_id: UUID,
    limit: int = 5,
) -> list[tuple[DocumentChunk, float]]:
    """Return this session's closest chunks, nearest first."""
    if limit <= 0:
        raise ValueError("limit must be greater than zero")

    distance = DocumentChunk.embedding.cosine_distance(query_embedding).label(
        "distance"
    )

    statement = (
        select(DocumentChunk, distance)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.session_id == session_id)  # only this visitor's files
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance)
        .limit(limit)
    )

    rows = database.execute(statement).all()

    return [(chunk, float(distance_value)) for chunk, distance_value in rows]
