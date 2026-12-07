"""Gemini API adapter for text embeddings.

The adapter uses the REST batch-embedding endpoint so the application can
reuse its existing httpx dependency without installing a second SDK.
"""

import logging
import math
import time
from collections.abc import Callable, Mapping
from typing import Literal, cast

import httpx

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0)

EmbeddingTask = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]

logger = logging.getLogger("queryrag.providers.gemini_embeddings")


class GeminiEmbeddingError(RuntimeError):
    """A Gemini embedding request failed or returned an invalid response."""


class GeminiEmbeddingRateLimitError(GeminiEmbeddingError):
    """Gemini continued rate-limiting an embedding request after retries."""


class GeminiEmbeddingClient:
    """Synchronous Gemini embedding client with bounded retries."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        output_dimension: int,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
        backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise GeminiEmbeddingError(
                "GEMINI_API_KEY is required for Gemini embeddings"
            )
        if output_dimension <= 0:
            raise ValueError("output_dimension must be greater than zero")

        self.api_key = api_key
        self.model = model
        self.output_dimension = output_dimension
        self.timeout_seconds = timeout_seconds
        self.client = client or httpx.Client()
        self._owns_client = client is None
        self.backoff_seconds = backoff_seconds
        self.sleep = sleep

    def close(self) -> None:
        """Close the HTTP client when this adapter created it."""
        if self._owns_client:
            self.client.close()

    def embed_batch(
        self,
        texts: list[str],
        *,
        task_type: EmbeddingTask,
    ) -> list[list[float]]:
        """Embed a small batch and return unit-normalized vectors."""
        if not texts:
            return []

        url = f"{GEMINI_BASE_URL}/models/{self.model}:batchEmbedContents"
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": self.output_dimension,
                }
                for text in texts
            ]
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        response = self._post_with_retries(url, headers=headers, body=body)
        return self._parse_embeddings(response, expected_count=len(texts))

    def _post_with_retries(
        self,
        url: str,
        *,
        headers: dict[str, str],
        body: Mapping[str, object],
    ) -> httpx.Response:
        attempts = len(self.backoff_seconds) + 1

        for attempt in range(1, attempts + 1):
            try:
                response = self.client.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=self.timeout_seconds,
                )
            except httpx.HTTPError as error:
                if attempt == attempts:
                    raise GeminiEmbeddingError(
                        f"Gemini embedding request failed after {attempts} attempts"
                    ) from error

                delay = self.backoff_seconds[attempt - 1]
                logger.warning(
                    "Gemini embedding request attempt %d/%d failed; retrying in %.1fs",
                    attempt,
                    attempts,
                    delay,
                )
                self.sleep(delay)
                continue

            if response.status_code < 400:
                return response

            message = (
                f"Gemini returned HTTP {response.status_code}: "
                f"{_error_message(response)}"
            )
            if response.status_code not in RETRYABLE_STATUS_CODES:
                raise GeminiEmbeddingError(message)

            if attempt == attempts:
                error_type = (
                    GeminiEmbeddingRateLimitError
                    if response.status_code == 429
                    else GeminiEmbeddingError
                )
                raise error_type(
                    f"{message} (after {attempts} attempts)"
                )

            delay = self.backoff_seconds[attempt - 1]
            logger.warning(
                "Gemini embedding attempt %d/%d failed: %s. Retrying in %.1fs",
                attempt,
                attempts,
                message,
                delay,
            )
            self.sleep(delay)

        raise GeminiEmbeddingError("Gemini embedding retry loop ended unexpectedly")

    def _parse_embeddings(
        self,
        response: httpx.Response,
        *,
        expected_count: int,
    ) -> list[list[float]]:
        try:
            payload_value: object = response.json()
        except ValueError as error:
            raise GeminiEmbeddingError(
                "Gemini returned an invalid embedding response"
            ) from error

        if not isinstance(payload_value, dict):
            raise GeminiEmbeddingError("Gemini returned an invalid embedding response")

        payload = cast(dict[str, object], payload_value)
        raw_embeddings = payload.get("embeddings")
        if (
            not isinstance(raw_embeddings, list)
            or len(raw_embeddings) != expected_count
        ):
            raise GeminiEmbeddingError(
                "Gemini returned an unexpected number of embeddings"
            )

        vectors: list[list[float]] = []
        for raw_embedding in raw_embeddings:
            if not isinstance(raw_embedding, dict):
                raise GeminiEmbeddingError("Gemini returned an invalid embedding")

            embedding = cast(dict[str, object], raw_embedding)
            raw_values = embedding.get("values")
            if not isinstance(raw_values, list):
                raise GeminiEmbeddingError(
                    "Gemini returned an invalid embedding vector"
                )
            if len(raw_values) != self.output_dimension:
                raise GeminiEmbeddingError(
                    "Gemini returned an embedding with the wrong dimension"
                )

            values: list[float] = []
            for value in raw_values:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise GeminiEmbeddingError(
                        "Gemini returned a non-numeric embedding value"
                    )
                numeric_value = float(value)
                if not math.isfinite(numeric_value):
                    raise GeminiEmbeddingError(
                        "Gemini returned a non-finite embedding value"
                    )
                values.append(numeric_value)

            norm = math.sqrt(math.fsum(value * value for value in values))
            if norm == 0.0:
                raise GeminiEmbeddingError("Gemini returned a zero-length embedding")

            # gemini-embedding-001 requires manual normalization when requesting
            # a truncated vector such as 768 dimensions.
            vectors.append([value / norm for value in values])

        return vectors


def _error_message(response: httpx.Response) -> str:
    """Extract a bounded provider error message without logging request text."""
    try:
        payload_value: object = response.json()
    except ValueError:
        return "no error message"

    if not isinstance(payload_value, dict):
        return "no error message"

    payload = cast(dict[str, object], payload_value)
    raw_error = payload.get("error")
    if not isinstance(raw_error, dict):
        return "no error message"

    error = cast(dict[str, object], raw_error)
    message = error.get("message")
    return str(message)[:300] if message is not None else "no error message"
