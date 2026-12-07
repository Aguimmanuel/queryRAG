from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from queryrag.api import query as query_api
from queryrag.api.dependencies import current_session_id
from queryrag.database import get_db
from queryrag.generation import Evidence
from queryrag.main import app
from queryrag.providers.gemini_embeddings import (
    GeminiEmbeddingError,
    GeminiEmbeddingRateLimitError,
)


class FakeGenerator:
    def generate(self, prompt: str) -> str:
        return "The answer is in the document."


@pytest.mark.parametrize(
    ("embedding_error", "expected_status"),
    [
        (GeminiEmbeddingRateLimitError("HTTP 429"), 429),
        (GeminiEmbeddingError("HTTP 503"), 502),
    ],
)
def test_query_maps_embedding_provider_errors(
    monkeypatch,
    embedding_error: GeminiEmbeddingError,
    expected_status: int,
) -> None:
    session_id = uuid4()
    evidence = [
        Evidence(
            document_id=str(uuid4()),
            filename="sample.pdf",
            page_number=1,
            chunk_index=0,
            text="The source passage contains the answer.",
            distance=0.1,
        )
    ]

    def override_get_db():
        yield None

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[current_session_id] = lambda: session_id
    app.dependency_overrides[query_api.get_text_generator] = lambda: FakeGenerator()
    monkeypatch.setattr(
        query_api,
        "retrieve_evidence",
        lambda *args, **kwargs: evidence,
    )

    def fail_embedding(texts: list[str]) -> list[list[float]]:
        raise embedding_error

    monkeypatch.setattr(query_api, "embed_queries", fail_embedding)

    try:
        response = TestClient(app).post(
            "/api/query",
            headers={"X-Session-ID": str(session_id)},
            json={"query": "What is the answer?"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == expected_status
