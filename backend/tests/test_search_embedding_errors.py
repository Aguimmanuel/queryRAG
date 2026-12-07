from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from queryrag.api import search as search_api
from queryrag.api.dependencies import current_session_id
from queryrag.database import get_db
from queryrag.main import app
from queryrag.providers.gemini_embeddings import (
    GeminiEmbeddingError,
    GeminiEmbeddingRateLimitError,
)


@pytest.mark.parametrize(
    ("embedding_error", "expected_status"),
    [
        (GeminiEmbeddingRateLimitError("HTTP 429"), 429),
        (GeminiEmbeddingError("HTTP 503"), 502),
    ],
)
def test_search_maps_embedding_provider_errors(
    monkeypatch,
    embedding_error: GeminiEmbeddingError,
    expected_status: int,
) -> None:
    session_id = uuid4()

    def override_get_db():
        yield None

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[current_session_id] = lambda: session_id

    def fail_embedding(query: str) -> list[float]:
        raise embedding_error

    monkeypatch.setattr(search_api, "embed_query", fail_embedding)

    try:
        response = TestClient(app).post(
            "/api/search",
            headers={"X-Session-ID": str(session_id)},
            json={"query": "search text"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == expected_status
