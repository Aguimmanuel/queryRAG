from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from queryrag.api import documents as documents_api
from queryrag.api.dependencies import current_session_id
from queryrag.config import Settings
from queryrag.database import get_db
from queryrag.ingestion.service import DocumentLimitError, DuplicateDocumentError
from queryrag.main import app

FAKE_PDF = b"%PDF-1.4 fake pdf content for tests"
SESSION_ID = uuid4()


@pytest.fixture
def client(monkeypatch):
    def override_get_db():
        yield None

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[current_session_id] = lambda: SESSION_ID
    monkeypatch.setattr(
        documents_api, "get_document_by_hash", lambda db, session_id, h: None
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def upload(client, content: bytes, filename: str = "report.pdf"):
    return client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "application/pdf")},
    )


def fake_document(document_id=None):
    return SimpleNamespace(
        id=document_id or uuid4(),
        status="processing",
        progress=0,
        progress_stage="parsing",
    )


def test_upload_queues_pdf_and_returns_zero_indexing_progress(
    client, monkeypatch
) -> None:
    calls = []
    jobs = []
    document = fake_document()

    def fake_create(database, *, session_id, filename, pdf_bytes):
        calls.append((session_id, filename, pdf_bytes))
        return document

    monkeypatch.setattr(documents_api, "create_ingestion_document", fake_create)
    monkeypatch.setattr(
        documents_api,
        "run_ingestion_job",
        lambda document_id, pdf_bytes: jobs.append((document_id, pdf_bytes)),
    )

    response = upload(client, FAKE_PDF)

    assert response.status_code == 202
    assert response.json() == {
        "document_id": str(document.id),
        "filename": "report.pdf",
        "status": "processing",
        "progress": 0,
        "progress_stage": "parsing",
    }
    assert calls == [(SESSION_ID, "report.pdf", FAKE_PDF)]
    assert jobs == [(document.id, FAKE_PDF)]


def test_upload_rejects_non_pdf(client, monkeypatch) -> None:
    monkeypatch.setattr(documents_api, "create_ingestion_document", pytest.fail)

    response = upload(client, b"hello, not a pdf", filename="notes.txt")

    assert response.status_code == 415


def test_upload_rejects_empty_file(client) -> None:
    response = upload(client, b"")

    assert response.status_code == 400


def test_upload_rejects_file_over_size_limit(client, monkeypatch) -> None:
    monkeypatch.setattr(
        documents_api, "get_settings", lambda: Settings(max_upload_mb=1)
    )

    response = upload(client, b"%PDF-" + b"0" * (1024 * 1024))

    assert response.status_code == 413


def test_upload_rejects_duplicate(client, monkeypatch) -> None:
    existing = SimpleNamespace(id=uuid4(), status="indexed")
    monkeypatch.setattr(
        documents_api, "get_document_by_hash", lambda db, session_id, h: existing
    )
    monkeypatch.setattr(documents_api, "create_ingestion_document", pytest.fail)

    response = upload(client, FAKE_PDF)

    assert response.status_code == 409
    assert response.json()["detail"]["document_id"] == str(existing.id)


def test_upload_returns_409_when_database_catches_duplicate(
    client, monkeypatch
) -> None:
    """Check 1 found nothing, but another upload of the same file won the race."""
    winner_id = uuid4()

    def lost_the_race(database, *, session_id, filename, pdf_bytes):
        raise DuplicateDocumentError(winner_id, "processing")

    monkeypatch.setattr(documents_api, "create_ingestion_document", lost_the_race)

    response = upload(client, FAKE_PDF)

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "duplicate_document",
        "message": "This file has already been uploaded",
        "document_id": str(winner_id),
        "status": "processing",
    }


def test_upload_returns_409_when_session_is_full(client, monkeypatch) -> None:
    def session_full(database, *, session_id, filename, pdf_bytes):
        raise DocumentLimitError(3)

    monkeypatch.setattr(documents_api, "create_ingestion_document", session_full)

    response = upload(client, FAKE_PDF)

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "document_limit_reached",
        "message": (
            "You can have up to 3 documents at a time. Delete one to upload another."
        ),
        "limit": 3,
    }


def test_document_status_endpoint_exposes_committed_indexing_progress(
    client, monkeypatch
) -> None:
    document_id = uuid4()
    now = datetime.now(UTC)
    document = SimpleNamespace(
        id=document_id,
        filename="report.pdf",
        content_type="application/pdf",
        status="processing",
        progress=62,
        progress_stage="embedding",
        page_count=3,
        chunk_count=8,
        content_hash="abc123",
        error_message=None,
        created_at=now,
        updated_at=now,
    )
    monkeypatch.setattr(documents_api, "get_document", lambda *args: document)

    response = client.get(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["progress"] == 62
    assert response.json()["progress_stage"] == "embedding"
    assert response.json()["page_count"] == 3
    assert response.json()["chunk_count"] == 8


def test_upload_without_session_header_returns_422(monkeypatch) -> None:
    """No session override: the real header validation runs without a database."""

    def override_get_db():
        yield None

    monkeypatch.setattr(documents_api, "create_ingestion_document", pytest.fail)
    app.dependency_overrides[get_db] = override_get_db
    try:
        response = TestClient(app).post(
            "/api/documents/upload",
            files={"file": ("report.pdf", FAKE_PDF, "application/pdf")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["header", "x-session-id"]
