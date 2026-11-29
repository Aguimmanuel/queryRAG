from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from queryrag.models import Document
from queryrag.schemas import DocumentCreate


def create_document(
    database: Session,
    payload: DocumentCreate,
    *,
    session_id: UUID,
) -> Document:
    document = Document(
        session_id=session_id,
        filename=payload.filename,
        content_type=payload.content_type,
        content_hash=payload.content_hash,
    )

    database.add(document)
    database.flush()  # send the INSERT, but let the caller commit
    database.refresh(document)

    return document


# Every read takes the session_id, so one visitor can never see another's files.


def list_documents(database: Session, session_id: UUID) -> list[Document]:
    statement = (
        select(Document)
        .where(Document.session_id == session_id)
        .order_by(Document.created_at.desc())
    )

    return list(database.scalars(statement).all())


def get_document(
    database: Session,
    session_id: UUID,
    document_id: UUID,
) -> Document | None:
    """Return the document only if it belongs to this session.

    Another session's document comes back as None, so the API answers 404,
    exactly as if it did not exist. A 403 would confirm that the ID is real.
    """
    document = database.get(Document, document_id)

    if document is None or document.session_id != session_id:
        return None

    return document


def get_document_by_hash(
    database: Session,
    session_id: UUID,
    content_hash: str,
) -> Document | None:
    statement = select(Document).where(
        Document.session_id == session_id,
        Document.content_hash == content_hash,
    )

    return database.scalars(statement).first()


def delete_document(
    database: Session,
    document: Document,
) -> None:
    database.delete(document)
    # Send the DELETE; PostgreSQL's ON DELETE CASCADE removes the chunks.
    database.flush()
