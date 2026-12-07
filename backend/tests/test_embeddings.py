import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest

from queryrag.embeddings import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_THREADS,
    MODEL_ID,
    VECTOR_DIMENSION,
    embed_query,
    embed_texts,
    get_embedding_model,
)


class Vector:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return self.values


def test_embed_texts_reports_progress_and_uses_small_batch(monkeypatch) -> None:
    embed_options: list[tuple[int, int | None]] = []

    class Model:
        def embed(
            self,
            texts: list[str],
            *,
            batch_size: int,
            parallel: int | None,
        ):
            embed_options.append((batch_size, parallel))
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
    assert embed_options == [(EMBEDDING_BATCH_SIZE, None)]
    assert EMBEDDING_BATCH_SIZE == 16


def test_embedding_model_uses_one_onnx_thread(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    class FakeTextEmbedding:
        def __init__(self, *, model_name: str, threads: int) -> None:
            calls.append((model_name, threads))

    monkeypatch.setattr("queryrag.embeddings.TextEmbedding", FakeTextEmbedding)
    get_embedding_model.cache_clear()
    try:
        get_embedding_model()
    finally:
        get_embedding_model.cache_clear()

    assert calls == [(MODEL_ID, EMBEDDING_THREADS)]
    assert EMBEDDING_THREADS == 1


def test_embedding_calls_are_serialized(monkeypatch) -> None:
    first_entered = Event()
    second_entered = Event()
    release_first = Event()
    state_lock = Lock()
    active = 0
    peak_active = 0

    class Model:
        def embed(
            self,
            texts: list[str],
            *,
            batch_size: int,
            parallel: int | None,
        ):
            nonlocal active, peak_active
            with state_lock:
                active += 1
                peak_active = max(peak_active, active)

            try:
                if texts[0] == "first":
                    first_entered.set()
                    release_first.wait(timeout=2)
                else:
                    second_entered.set()
                yield Vector([1.0])
            finally:
                with state_lock:
                    active -= 1

    monkeypatch.setattr("queryrag.embeddings.get_embedding_model", lambda: Model())
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(embed_texts, ["first"])
        try:
            assert first_entered.wait(timeout=1)
            second = workers.submit(embed_texts, ["second"])
            assert not second_entered.wait(timeout=0.1)
        finally:
            release_first.set()

        assert first.result(timeout=2) == [[1.0]]
        assert second.result(timeout=2) == [[1.0]]

    assert peak_active == 1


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
