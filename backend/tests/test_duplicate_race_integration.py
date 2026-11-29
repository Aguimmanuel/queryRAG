"""Two uploads of the same PDF at the same moment (a "race").

The API checks for an existing hash first, but two requests can both pass that
check before either one saves. The UNIQUE (session_id, content_hash) constraint
then rejects the second INSERT. These tests skip the API check on purpose and
call the service directly, which is exactly the losing request's situation.
"""

from hashlib import sha256
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, func, select

from queryrag.database import get_session_factory
from queryrag.ingestion import service as ingestion_service
from queryrag.ingestion.service import DuplicateDocumentError
from queryrag.models import Document

pytestmark = pytest.mark.integration


@pytest.fixture
def database(db_session_id):
    session = get_session_factory()()

    yield session

    session.close()


@pytest.fixture
def pdf_bytes():
    content = f"%PDF-race-{uuid4().hex}".encode()

    yield content

    cleanup = get_session_factory()()
    cleanup.execute(
        delete(Document).where(Document.content_hash == sha256(content).hexdigest())
    )
    cleanup.commit()
    cleanup.close()


def save_winner(pdf_bytes: bytes, session_id: UUID) -> Document:
    """The request that won the race: its row is already committed."""
    session = get_session_factory()()

    try:
        winner = Document(
            session_id=session_id,
            filename="winner.pdf",
            content_type="application/pdf",
            content_hash=sha256(pdf_bytes).hexdigest(),
            status="indexed",
        )
        session.add(winner)
        session.commit()
        session.refresh(winner)
        session.expunge(winner)

        return winner

    finally:
        session.close()


def count_rows(pdf_bytes: bytes) -> int:
    fresh = get_session_factory()()

    try:
        count = fresh.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.content_hash == sha256(pdf_bytes).hexdigest())
        )
        return count or 0  # COUNT(*) is never NULL; this tells mypy so

    finally:
        fresh.close()


def test_losing_upload_raises_duplicate_with_winner_id(
    database, db_session_id, pdf_bytes
) -> None:
    winner = save_winner(pdf_bytes, db_session_id)

    with pytest.raises(DuplicateDocumentError) as error:
        ingestion_service.ingest_pdf(
            database,
            session_id=db_session_id,
            filename="loser.pdf",
            pdf_bytes=pdf_bytes,
        )

    assert error.value.document_id == winner.id
    assert error.value.status == "indexed"
    assert count_rows(pdf_bytes) == 1  # the database kept exactly one copy


def test_session_is_still_usable_after_duplicate(
    database, db_session_id, pdf_bytes
) -> None:
    save_winner(pdf_bytes, db_session_id)

    with pytest.raises(DuplicateDocumentError):
        ingestion_service.ingest_pdf(
            database,
            session_id=db_session_id,
            filename="loser.pdf",
            pdf_bytes=pdf_bytes,
        )

    # No PendingRollbackError: the service rolled the session back.
    assert database.scalar(select(func.count()).select_from(Document)) >= 1
