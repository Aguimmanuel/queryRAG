import os

import pytest

from queryrag.embeddings import (
    MODEL_ID,
    VECTOR_DIMENSION,
    embed_query,
    embed_texts,
)


def test_embed_texts_reports_each_generated_vector(monkeypatch) -> None:
    class Vector:
        def __init__(self, values: list[float]) -> None:
            self.values = values

        def tolist(self) -> list[float]:
            return self.values

    class Model:
        def embed(self, texts: list[str]):
            for index, _ in enumerate(texts):
                yield Vector([float(index)])

    monkeypatch.setattr("queryrag.embeddings.get_embedding_model", lambda: Model())
    progress: list[tuple[int, int]] = []
    ready: list[bool] = []

    vectors = embed_texts(
        ["first", "second"],
        progress_callback=lambda completed, total: progress.append((completed, total)),
        model_ready_callback=lambda: ready.append(True),
    )

    assert vectors == [[0.0], [1.0]]
    assert progress == [(1, 2), (2, 2)]
    assert ready == [True]


@pytest.mark.embedding
@pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_TESTS") != "1",
    reason="Set RUN_EMBEDDING_TESTS=1 to run model tests",
)
def test_embedding_model_profile() -> None:
    vector = embed_query("QueryRAG embedding test")

    assert MODEL_ID == "BAAI/bge-small-en-v1.5"
    assert len(vector) == VECTOR_DIMENSION
    assert all(isinstance(value, float) for value in vector)
