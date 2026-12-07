from collections.abc import Callable
from functools import lru_cache

from fastembed import TextEmbedding

MODEL_ID = "BAAI/bge-small-en-v1.5"
VECTOR_DIMENSION = 384


@lru_cache
def get_embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_ID)


def embed_texts(
    texts: list[str],
    *,
    progress_callback: Callable[[int, int], None] | None = None,
    model_ready_callback: Callable[[], None] | None = None,
) -> list[list[float]]:
    if not texts:
        return []

    model = get_embedding_model()
    if model_ready_callback is not None:
        model_ready_callback()

    vectors: list[list[float]] = []
    for completed, vector in enumerate(model.embed(texts), start=1):
        vectors.append(vector.tolist())
        if progress_callback is not None:
            progress_callback(completed, len(texts))

    return vectors


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
