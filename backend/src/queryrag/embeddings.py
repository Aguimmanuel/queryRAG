from collections.abc import Callable
from threading import Lock

from queryrag.config import get_settings
from queryrag.providers.gemini_embeddings import (
    EmbeddingTask,
    GeminiEmbeddingClient,
)

MODEL_ID = "gemini-embedding-001"
VECTOR_DIMENSION = 768
EMBEDDING_BATCH_SIZE = 16
_embedding_lock = Lock()


def _embed_texts(
    texts: list[str],
    *,
    task_type: EmbeddingTask,
    progress_callback: Callable[[int, int], None] | None = None,
    model_ready_callback: Callable[[], None] | None = None,
) -> list[list[float]]:
    if not texts:
        return []

    settings = get_settings()
    with _embedding_lock:
        client = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key or "",
            model=settings.gemini_embedding_model,
            output_dimension=VECTOR_DIMENSION,
        )
        try:
            # Retained for the ingestion progress hook: there is no local model
            # to load, so progress begins as soon as the remote call is ready.
            if model_ready_callback is not None:
                model_ready_callback()

            vectors: list[list[float]] = []
            for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
                batch = texts[start : start + EMBEDDING_BATCH_SIZE]
                vectors.extend(client.embed_batch(batch, task_type=task_type))

                if progress_callback is not None:
                    for completed in range(start + 1, start + len(batch) + 1):
                        progress_callback(completed, len(texts))

            return vectors
        finally:
            client.close()


def embed_texts(
    texts: list[str],
    *,
    progress_callback: Callable[[int, int], None] | None = None,
    model_ready_callback: Callable[[], None] | None = None,
) -> list[list[float]]:
    """Embed document chunks using Gemini's retrieval-document task type."""
    return _embed_texts(
        texts,
        task_type="RETRIEVAL_DOCUMENT",
        progress_callback=progress_callback,
        model_ready_callback=model_ready_callback,
    )


def embed_queries(texts: list[str]) -> list[list[float]]:
    """Embed search questions and answer sentences as retrieval queries."""
    return _embed_texts(texts, task_type="RETRIEVAL_QUERY")


def embed_query(query: str) -> list[float]:
    return embed_queries([query])[0]
