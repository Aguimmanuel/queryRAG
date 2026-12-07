from collections.abc import Callable
from functools import lru_cache
from threading import Lock

from fastembed import TextEmbedding

MODEL_ID = "BAAI/bge-small-en-v1.5"
VECTOR_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 16
EMBEDDING_THREADS = 1
_embedding_lock = Lock()


@lru_cache
def get_embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_ID, threads=EMBEDDING_THREADS)


def embed_texts(
    texts: list[str],
    *,
    progress_callback: Callable[[int, int], None] | None = None,
    model_ready_callback: Callable[[], None] | None = None,
) -> list[list[float]]:
    if not texts:
        return []

    # A single ONNX session, small batches, and one inference at a time keep
    # memory bounded on the Render Free instance. Queries wait briefly while a
    # document is being embedded instead of multiplying the model's peak RAM.
    with _embedding_lock:
        model = get_embedding_model()
        if model_ready_callback is not None:
            model_ready_callback()

        vectors: list[list[float]] = []
        for completed, vector in enumerate(
            model.embed(
                texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                parallel=None,
            ),
            start=1,
        ):
            vectors.append(vector.tolist())
            if progress_callback is not None:
                progress_callback(completed, len(texts))

    return vectors


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
