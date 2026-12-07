from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event, Lock
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from queryrag.ingestion import service
from queryrag.ingestion.parser import ParsedPage
from queryrag.models import Document


class FakeSession:
    def __init__(self, document: SimpleNamespace) -> None:
        self.document = document
        self.commits = 0
        self.rollbacks = 0

    def get(self, model: type[Document], document_id):
        assert model is Document
        return self.document if document_id == self.document.id else None

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


def make_document() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        filename="report.pdf",
        status="processing",
        progress=0,
        progress_stage="parsing",
        page_count=0,
        chunk_count=0,
        error_message=None,
    )


def test_ingestion_progress_tracks_chunking_and_embeddings(monkeypatch) -> None:
    document = make_document()
    database = FakeSession(document)
    pages = [
        ParsedPage(
            page_number=1,
            text="policy information " * 180,
            metadata={"filename": document.filename},
        )
    ]
    monkeypatch.setattr(service, "parse_pdf_bytes", lambda content, filename: pages)
    saved: list[tuple[object, object]] = []

    def fake_embed_texts(
        texts: list[str],
        *,
        progress_callback=None,
        model_ready_callback=None,
    ) -> list[list[float]]:
        if model_ready_callback is not None:
            model_ready_callback()
        vectors = []
        for completed, _ in enumerate(texts, start=1):
            vectors.append([0.1] * 768)
            if progress_callback is not None:
                progress_callback(completed, len(texts))
        return vectors

    monkeypatch.setattr(service, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(
        service,
        "create_document_chunks",
        lambda _db, _id, chunks, vectors: saved.append((chunks, vectors)),
    )
    events: list[tuple[int, str]] = []

    result = service.process_ingestion_document(
        cast(Session, database),
        document.id,
        b"%PDF-test",
        progress_callback=lambda progress, stage: events.append((progress, stage)),
    )

    assert result is not None
    assert result.page_count == 1
    assert result.chunk_count > 1
    assert any(stage == "chunking" for _, stage in events)
    assert any(stage == "embedding" for _, stage in events)
    assert events[-1] == (100, "complete")
    assert [progress for progress, _ in events] == sorted(
        progress for progress, _ in events
    )
    assert document.status == "indexed"
    assert document.progress == 100
    assert document.progress_stage == "complete"
    assert document.page_count == 1
    assert document.chunk_count == result.chunk_count
    assert len(saved) == 1


def test_ingestion_failure_never_reports_100_percent(monkeypatch) -> None:
    document = make_document()
    database = FakeSession(document)
    pages = [
        ParsedPage(
            page_number=1,
            text="readable document text",
            metadata={"filename": document.filename},
        )
    ]
    monkeypatch.setattr(service, "parse_pdf_bytes", lambda content, filename: pages)

    def fail_embedding(texts: list[str], **kwargs):
        model_ready = kwargs.get("model_ready_callback")
        if model_ready is not None:
            model_ready()
        raise RuntimeError("embedding failed")

    monkeypatch.setattr(service, "embed_texts", fail_embedding)
    events: list[tuple[int, str]] = []

    with pytest.raises(RuntimeError, match="embedding failed"):
        service.process_ingestion_document(
            cast(Session, database),
            document.id,
            b"%PDF-test",
            progress_callback=lambda progress, stage: events.append((progress, stage)),
        )

    assert document.status == "failed"
    assert document.progress < 100
    assert document.progress_stage == "failed"
    assert events[-1][1] == "failed"
    assert all(progress < 100 for progress, _ in events)
    assert database.rollbacks == 1


def test_background_ingestion_jobs_are_serialized(monkeypatch) -> None:
    first_started = Event()
    second_started = Event()
    release_first = Event()
    state_lock = Lock()
    active = 0
    peak_active = 0
    database = object()

    monkeypatch.setattr(
        service,
        "get_session_factory",
        lambda: lambda: nullcontext(database),
    )

    def fake_process(database, document_id, pdf_bytes) -> None:
        nonlocal active, peak_active
        with state_lock:
            active += 1
            peak_active = max(peak_active, active)

        try:
            if pdf_bytes == b"first":
                first_started.set()
                release_first.wait(timeout=2)
            else:
                second_started.set()
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(service, "process_ingestion_document", fake_process)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(service.run_ingestion_job, uuid4(), b"first")
        try:
            assert first_started.wait(timeout=1)
            second = workers.submit(service.run_ingestion_job, uuid4(), b"second")
            assert not second_started.wait(timeout=0.1)
        finally:
            release_first.set()

        first.result(timeout=2)
        second.result(timeout=2)

    assert peak_active == 1
