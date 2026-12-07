import json
import math

import httpx
import pytest

from queryrag.providers.gemini_embeddings import (
    GEMINI_BASE_URL,
    GeminiEmbeddingClient,
    GeminiEmbeddingError,
    GeminiEmbeddingRateLimitError,
)

OUTPUT_DIMENSION = 768
RAW_VECTOR = [3.0, 4.0] + [0.0] * (OUTPUT_DIMENSION - 2)


def make_client(
    handler,
    *,
    backoff_seconds: tuple[float, ...] = (),
    sleep=lambda _seconds: None,
) -> tuple[GeminiEmbeddingClient, httpx.Client]:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    embedding_client = GeminiEmbeddingClient(
        api_key="test-key",
        model="gemini-embedding-001",
        output_dimension=OUTPUT_DIMENSION,
        client=http_client,
        backoff_seconds=backoff_seconds,
        sleep=sleep,
    )
    return embedding_client, http_client


def test_batch_request_uses_retrieval_task_dimension_and_normalizes() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"embeddings": [{"values": RAW_VECTOR}]})

    client, http_client = make_client(handler)
    try:
        vectors = client.embed_batch(
            ["document text"],
            task_type="RETRIEVAL_DOCUMENT",
        )
    finally:
        http_client.close()

    assert len(seen) == 1
    assert str(seen[0].url) == (
        f"{GEMINI_BASE_URL}/models/gemini-embedding-001:batchEmbedContents"
    )
    assert seen[0].headers["x-goog-api-key"] == "test-key"
    payload = json.loads(seen[0].content)
    request = payload["requests"][0]
    assert request["model"] == "models/gemini-embedding-001"
    assert request["taskType"] == "RETRIEVAL_DOCUMENT"
    assert request["outputDimensionality"] == OUTPUT_DIMENSION
    assert request["content"]["parts"][0]["text"] == "document text"
    assert vectors[0][:2] == [0.6, 0.8]
    assert math.isclose(math.sqrt(sum(value * value for value in vectors[0])), 1.0)


def test_batch_retries_a_rate_limit_then_succeeds() -> None:
    statuses = iter((429, 200))
    delays: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status == 429:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json={"embeddings": [{"values": RAW_VECTOR}]})

    client, http_client = make_client(
        handler,
        backoff_seconds=(0.25,),
        sleep=delays.append,
    )
    try:
        vectors = client.embed_batch(["text"], task_type="RETRIEVAL_QUERY")
    finally:
        http_client.close()

    assert len(vectors) == 1
    assert delays == [0.25]


def test_persistent_rate_limit_raises_typed_error() -> None:
    client, http_client = make_client(
        lambda _request: httpx.Response(429, json={"error": {"message": "quota"}})
    )
    try:
        with pytest.raises(GeminiEmbeddingRateLimitError, match="HTTP 429"):
            client.embed_batch(["text"], task_type="RETRIEVAL_QUERY")
    finally:
        http_client.close()


def test_wrong_embedding_dimension_is_rejected() -> None:
    client, http_client = make_client(
        lambda _request: httpx.Response(200, json={"embeddings": [{"values": [1.0]}]})
    )
    try:
        with pytest.raises(GeminiEmbeddingError, match="wrong dimension"):
            client.embed_batch(["text"], task_type="RETRIEVAL_DOCUMENT")
    finally:
        http_client.close()


def test_missing_api_key_fails_before_network_call() -> None:
    with pytest.raises(GeminiEmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbeddingClient(
            api_key="",
            model="gemini-embedding-001",
            output_dimension=OUTPUT_DIMENSION,
        )
