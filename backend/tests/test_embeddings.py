import math
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from queryrag.embeddings import (
    EMBEDDING_BATCH_SIZE,
    MODEL_ID,
    VECTOR_DIMENSION,
    embed_queries,
    embed_query,
    embed_texts,
)


class FakeEmbeddingClient:
    calls: list[tuple[list[str], str]] = []
    first_entered: Event | None = None
    release_first: Event | None = None
    second_entered: Event | None = None

    def __init__(self, *, api_key: str, model: str, output_dimension: int) -> None:
        assert api_key == "test-key"
        assert model == MODEL_ID
        assert output_dimension == VECTOR_DIMENSION

    def embed_batch(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        self.calls.append((texts, task_type))
        if self.first_entered is not None and texts == ["first"]:
            self.first_entered.set()
            assert self.release_first is not None
            self.release_first.wait(timeout=2)
        elif self.second_entered is not None and texts == ["second"]:
            self.second_entered.set()

        return [[1.0] + [0.0] * (VECTOR_DIMENSION - 1) for _ in texts]

    def close(self) -> None:
        pass


def use_fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeEmbeddingClient.calls = []
    FakeEmbeddingClient.first_entered = None
    FakeEmbeddingClient.release_first = None
    FakeEmbeddingClient.second_entered = None
    monkeypatch.setattr(
        "queryrag.embeddings.get_settings",
        lambda: SimpleNamespace(
            gemini_api_key="test-key",
            gemini_embedding_model=MODEL_ID,
        ),
    )
    monkeypatch.setattr(
        "queryrag.embeddings.GeminiEmbeddingClient", FakeEmbeddingClient
    )


def test_embed_texts_batches_and_reports_progress(monkeypatch) -> None:
    use_fake_client(monkeypatch)
    texts = [f"chunk {index}" for index in range(19)]
    progress: list[tuple[int, int]] = []
    ready: list[bool] = []

    vectors = embed_texts(
        texts,
        progress_callback=lambda completed, total: progress.append((completed, total)),
        model_ready_callback=lambda: ready.append(True),
    )

    assert len(vectors) == len(texts)
    assert all(len(vector) == VECTOR_DIMENSION for vector in vectors)
    assert [len(batch) for batch, _ in FakeEmbeddingClient.calls] == [16, 3]
    assert all(task == "RETRIEVAL_DOCUMENT" for _, task in FakeEmbeddingClient.calls)
    assert progress == [(completed, 19) for completed in range(1, 20)]
    assert ready == [True]
    assert EMBEDDING_BATCH_SIZE == 16


def test_query_embeddings_use_retrieval_query_task(monkeypatch) -> None:
    use_fake_client(monkeypatch)

    vector = embed_query("search question")
    vectors = embed_queries(["answer sentence", "another sentence"])

    assert len(vector) == VECTOR_DIMENSION
    assert len(vectors) == 2
    assert [task for _, task in FakeEmbeddingClient.calls] == [
        "RETRIEVAL_QUERY",
        "RETRIEVAL_QUERY",
    ]


def test_embedding_calls_are_serialized(monkeypatch) -> None:
    use_fake_client(monkeypatch)
    FakeEmbeddingClient.first_entered = Event()
    FakeEmbeddingClient.release_first = Event()
    FakeEmbeddingClient.second_entered = Event()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(embed_texts, ["first"])
        try:
            assert FakeEmbeddingClient.first_entered.wait(timeout=1)
            second = workers.submit(embed_texts, ["second"])
            assert not FakeEmbeddingClient.second_entered.wait(timeout=0.1)
        finally:
            FakeEmbeddingClient.release_first.set()

        assert len(first.result(timeout=2)[0]) == VECTOR_DIMENSION
        assert len(second.result(timeout=2)[0]) == VECTOR_DIMENSION

    assert FakeEmbeddingClient.second_entered.is_set()


@pytest.mark.embedding
@pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_TESTS") != "1",
    reason="Set RUN_EMBEDDING_TESTS=1 and GEMINI_API_KEY to call Gemini",
)
def test_gemini_embedding_api_profile() -> None:
    vector = embed_query("QueryRAG embedding test")

    assert MODEL_ID == "gemini-embedding-001"
    assert len(vector) == VECTOR_DIMENSION == 768
    assert all(isinstance(value, float) for value in vector)
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0)
