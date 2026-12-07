"""Session scoping against the real database, through the real API.

Each test uses two visitors, Alice and Bob, with their own X-Session-ID.
Only PDF parsing and embedding are faked; the database work is real.
"""

from collections.abc import Iterator
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, update

from queryrag.api import search as search_api
from queryrag.database import get_session_factory
from queryrag.ingestion import service as ingestion_service
from queryrag.ingestion.parser import ParsedPage
from queryrag.main import app
from queryrag.models import Document, DocumentChunk, UserSession

pytestmark = pytest.mark.integration

# Every fake chunk and the fake query share one vector, so search finds them all.
VECTOR = [1.0] + [0.0] * 383


@pytest.fixture(autouse=True)
def fake_parsing(monkeypatch) -> None:
    pages = [ParsedPage(page_number=1, text="Some page text.", metadata={})]
    monkeypatch.setattr(ingestion_service, "parse_pdf_bytes", lambda b, n: pages)
    monkeypatch.setattr(
        ingestion_service,
        "embed_texts",
        lambda texts, **kwargs: [VECTOR for _ in texts],
    )
    monkeypatch.setattr(search_api, "embed_query", lambda query: VECTOR)


@pytest.fixture
def bob_session_id(db_session_id) -> Iterator[UUID]:
    """A second visitor. (db_session_id is Alice; it also skips without a DB.)"""
    session_id = uuid4()

    yield session_id

    with get_session_factory()() as database:
        database.execute(delete(UserSession).where(UserSession.id == session_id))
        database.commit()


def visitor(session_id: UUID) -> TestClient:
    return TestClient(app, headers={"X-Session-ID": str(session_id)})


def new_pdf() -> bytes:
    return f"%PDF-session-test-{uuid4().hex}".encode()


def upload(client: TestClient, content: bytes, filename: str = "notes.pdf"):
    return client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "application/pdf")},
    )


def session_exists(session_id: UUID) -> bool:
    with get_session_factory()() as database:
        return database.get(UserSession, session_id) is not None


def test_visitors_cannot_see_or_delete_each_others_documents(
    db_session_id, bob_session_id
) -> None:
    alice, bob = visitor(db_session_id), visitor(bob_session_id)
    document_id = upload(alice, new_pdf()).json()["document_id"]

    assert bob.get(f"/api/documents/{document_id}").status_code == 404
    assert bob.delete(f"/api/documents/{document_id}").status_code == 404
    assert bob.get("/api/documents").json() == []

    # Still there for Alice: Bob's DELETE did nothing.
    assert alice.get(f"/api/documents/{document_id}").status_code == 200
    assert [d["id"] for d in alice.get("/api/documents").json()] == [document_id]


def test_same_file_can_be_uploaded_by_two_visitors(
    db_session_id, bob_session_id
) -> None:
    content = new_pdf()

    assert upload(visitor(db_session_id), content).status_code == 202
    assert upload(visitor(bob_session_id), content).status_code == 202
    # ...but still only once per visitor.
    response = upload(visitor(db_session_id), content)
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "duplicate_document"


def test_fourth_document_is_rejected(db_session_id) -> None:
    alice = visitor(db_session_id)

    for number in range(3):
        assert upload(alice, new_pdf(), f"doc{number}.pdf").status_code == 202

    response = upload(alice, new_pdf(), "doc4.pdf")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "document_limit_reached"
    assert len(alice.get("/api/documents").json()) == 3


def test_deleting_a_document_frees_a_slot(db_session_id) -> None:
    alice = visitor(db_session_id)
    ids = [upload(alice, new_pdf()).json()["document_id"] for _ in range(3)]

    alice.delete(f"/api/documents/{ids[0]}")

    assert upload(alice, new_pdf()).status_code == 202


def test_search_only_returns_the_visitors_own_chunks(
    db_session_id, bob_session_id
) -> None:
    upload(visitor(db_session_id), new_pdf(), "alice.pdf")
    upload(visitor(bob_session_id), new_pdf(), "bob.pdf")

    response = visitor(bob_session_id).post(
        "/api/search", json={"query": "anything", "limit": 20}
    )

    assert {r["filename"] for r in response.json()["results"]} == {"bob.pdf"}


def test_new_visitor_starts_empty(bob_session_id) -> None:
    bob = visitor(bob_session_id)

    assert bob.get("/api/documents").json() == []
    assert bob.post("/api/search", json={"query": "anything"}).json()["results"] == []


def test_idle_session_is_deleted_with_its_documents_and_chunks(
    db_session_id, bob_session_id
) -> None:
    document_id = upload(visitor(db_session_id), new_pdf()).json()["document_id"]

    # Pretend Alice's last request was 61 minutes ago.
    with get_session_factory()() as database:
        database.execute(
            update(UserSession)
            .where(UserSession.id == db_session_id)
            .values(last_seen_at=func.now() - timedelta(minutes=61))
        )
        database.commit()

    # Any request from anyone triggers cleanup.
    visitor(bob_session_id).get("/api/documents")

    assert not session_exists(db_session_id)
    with get_session_factory()() as database:
        assert database.get(Document, UUID(document_id)) is None
        chunks = database.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == UUID(document_id))
        )
        assert chunks == 0


def test_active_session_is_kept(db_session_id, bob_session_id) -> None:
    upload(visitor(db_session_id), new_pdf())

    # 59 minutes idle: not yet.
    with get_session_factory()() as database:
        database.execute(
            update(UserSession)
            .where(UserSession.id == db_session_id)
            .values(last_seen_at=func.now() - timedelta(minutes=59))
        )
        database.commit()

    visitor(bob_session_id).get("/api/documents")

    assert session_exists(db_session_id)
    assert len(visitor(db_session_id).get("/api/documents").json()) == 1


def test_invalid_session_header_returns_422(db_session_id) -> None:
    response = TestClient(app).get(
        "/api/documents", headers={"X-Session-ID": "not-a-uuid"}
    )

    assert response.status_code == 422
