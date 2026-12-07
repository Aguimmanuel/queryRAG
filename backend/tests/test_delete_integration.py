"""DELETE /api/documents/{id} against the real database.

Deleting a document must also delete its chunks (ON DELETE CASCADE) and free
its fingerprint, so the same PDF can be uploaded again in that session.
"""

from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from queryrag.database import get_session_factory
from queryrag.ingestion import service as ingestion_service
from queryrag.ingestion.parser import ParsedPage
from queryrag.main import app
from queryrag.models import Document, DocumentChunk

pytestmark = pytest.mark.integration


@pytest.fixture
def pdf_bytes(monkeypatch, db_session_id):
    # Skip real PDF parsing and embedding; keep the real database work.
    pages = [
        ParsedPage(page_number=1, text="First page text.", metadata={}),
        ParsedPage(page_number=2, text="Second page text.", metadata={}),
    ]
    monkeypatch.setattr(ingestion_service, "parse_pdf_bytes", lambda b, n: pages)
    monkeypatch.setattr(
        ingestion_service,
        "embed_texts",
        lambda texts, **kwargs: [[0.1] * 768 for _ in texts],
    )

    # No cleanup needed: db_session_id deletes the session, which cascades.
    return f"%PDF-delete-{uuid4().hex}".encode()


@pytest.fixture
def client(db_session_id) -> TestClient:
    return TestClient(app, headers={"X-Session-ID": str(db_session_id)})


def ingest(pdf_bytes: bytes, session_id: UUID):
    session = get_session_factory()()

    try:
        return ingestion_service.ingest_pdf(
            session,
            session_id=session_id,
            filename="to-delete.pdf",
            pdf_bytes=pdf_bytes,
        )

    finally:
        session.close()


def count(model, document_id) -> int:
    """Count rows from a NEW session, like another request would."""
    fresh = get_session_factory()()
    column = model.id if model is Document else model.document_id

    try:
        rows = fresh.scalar(
            select(func.count()).select_from(model).where(column == document_id)
        )
        return rows or 0  # COUNT(*) is never NULL; this tells mypy so

    finally:
        fresh.close()


def test_delete_removes_document_and_its_chunks(
    pdf_bytes, db_session_id, client
) -> None:
    result = ingest(pdf_bytes, db_session_id)
    assert count(Document, result.document_id) == 1
    assert count(DocumentChunk, result.document_id) == result.chunk_count > 0

    response = client.delete(f"/api/documents/{result.document_id}")

    assert response.status_code == 204
    assert count(Document, result.document_id) == 0
    assert count(DocumentChunk, result.document_id) == 0  # cascade worked


def test_same_pdf_can_be_uploaded_again_after_delete(
    pdf_bytes, db_session_id, client
) -> None:
    first = ingest(pdf_bytes, db_session_id)
    client.delete(f"/api/documents/{first.document_id}")

    second = ingest(pdf_bytes, db_session_id)  # no DuplicateDocumentError

    assert second.document_id != first.document_id
    assert count(Document, second.document_id) == 1


def test_delete_twice_returns_404_the_second_time(
    pdf_bytes, db_session_id, client
) -> None:
    result = ingest(pdf_bytes, db_session_id)

    assert client.delete(f"/api/documents/{result.document_id}").status_code == 204
    assert client.delete(f"/api/documents/{result.document_id}").status_code == 404
