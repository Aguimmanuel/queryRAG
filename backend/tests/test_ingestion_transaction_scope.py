from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from queryrag.ingestion import service as ingestion_service
from queryrag.ingestion.chunking import TextChunk
from queryrag.ingestion.parser import ParsedPage
from queryrag.models import Base, Document, DocumentChunk, UserSession


def test_pdf_parsing_and_embedding_run_outside_database_transactions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(engine)
    session_id = uuid4()
    document_id = uuid4()
    filename = "transaction-scope-test.pdf"
    pages = [
        ParsedPage(page_number=1, text="First page text.", metadata={}),
        ParsedPage(page_number=2, text="Second page text.", metadata={}),
    ]
    parser_transactions: list[bool] = []
    embedding_transactions: list[bool] = []

    with session_factory() as database:
        database.add(UserSession(id=session_id))
        database.commit()
        database.add(
            Document(
                id=document_id,
                session_id=session_id,
                filename=filename,
                content_type="application/pdf",
                status="processing",
            )
        )
        database.commit()

        def fake_parse(content: bytes, name: str) -> list[ParsedPage]:
            parser_transactions.append(database.in_transaction())
            return pages

        def fake_embed_texts(texts: list[str], **kwargs: object) -> list[list[float]]:
            embedding_transactions.append(database.in_transaction())
            return [[0.1] * 768 for _ in texts]

        def fake_create_document_chunks(
            database: Session,
            document_id: UUID,
            chunks: list[TextChunk],
            embeddings: list[list[float]],
        ) -> list[DocumentChunk]:
            assert not database.in_transaction()
            return []

        monkeypatch.setattr(ingestion_service, "parse_pdf_bytes", fake_parse)
        monkeypatch.setattr(ingestion_service, "embed_texts", fake_embed_texts)
        monkeypatch.setattr(
            ingestion_service,
            "create_document_chunks",
            fake_create_document_chunks,
        )

        result = ingestion_service.process_ingestion_document(
            database,
            document_id,
            b"%PDF-test",
        )

        assert result is not None
        assert result.page_count == 2
        assert parser_transactions == [False]
        assert embedding_transactions == [False]
        indexed_document = database.get(Document, document_id)
        assert indexed_document is not None
        assert indexed_document.status == "indexed"

    engine.dispose()
