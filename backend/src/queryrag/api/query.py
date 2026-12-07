import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from queryrag.api.dependencies import CurrentSessionID, DatabaseSession
from queryrag.config import get_settings
from queryrag.embeddings import embed_queries, embed_query
from queryrag.generation import (
    Evidence,
    GenerationProviderError,
    ProviderRateLimitError,
    TextGenerator,
    filter_relevant_evidence,
    generate_grounded_answer,
)
from queryrag.models import Document
from queryrag.providers.gemini import create_gemini_generator
from queryrag.providers.gemini_embeddings import (
    GeminiEmbeddingError,
    GeminiEmbeddingRateLimitError,
)
from queryrag.repositories.chunks import search_document_chunks
from queryrag.schemas import AnswerRequest, AnswerResponse, ErrorResponse

logger = logging.getLogger("queryrag.query")

RATE_LIMIT_RETRY_AFTER_SECONDS = 60
RATE_LIMIT_MESSAGE = (
    "The AI model is busy right now (free-tier rate limit). "
    "Please wait about a minute and try again."
)

router = APIRouter(
    prefix="/query",
    tags=["query"],
)


def get_text_generator() -> TextGenerator:
    try:
        return create_gemini_generator()
    except GenerationProviderError as error:
        logger.warning("Answer provider not configured: %s", error)
        raise HTTPException(
            status_code=503,
            detail="Answer generation is not configured",
        ) from error


def retrieve_evidence(
    database: Session,
    query: str,
    limit: int,
    *,
    session_id: UUID,
) -> list[Evidence]:
    query_embedding = embed_query(query)

    matches = search_document_chunks(
        database,
        query_embedding,
        session_id=session_id,
        limit=limit,
    )

    evidence = []

    for chunk, distance in matches:
        document = database.get(Document, chunk.document_id)

        if document is None:
            continue

        evidence.append(
            Evidence(
                document_id=str(chunk.document_id),
                filename=document.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                distance=distance,
                embedding=(
                    tuple(float(x) for x in chunk.embedding)
                    if chunk.embedding is not None
                    else None
                ),
            )
        )

    return evidence


@router.post(
    "",
    response_model=AnswerResponse,
    responses={
        429: {
            "model": ErrorResponse,
            "description": (
                "An AI provider is rate limited; retry after the number of "
                "seconds in the Retry-After header"
            ),
        },
        502: {
            "model": ErrorResponse,
            "description": "An AI provider failed after retries",
        },
        503: {
            "model": ErrorResponse,
            "description": "Answer generation is not configured (no API key)",
        },
    },
)
def query_endpoint(
    payload: AnswerRequest,
    database: DatabaseSession,
    session_id: CurrentSessionID,
    generator: Annotated[TextGenerator, Depends(get_text_generator)],
) -> AnswerResponse:
    try:
        evidence = filter_relevant_evidence(
            retrieve_evidence(
                database, payload.query, payload.limit, session_id=session_id
            ),
            get_settings().max_evidence_distance,
        )
        return generate_grounded_answer(
            payload.query,
            evidence,
            generator,
            embed_queries,
        )
    except GeminiEmbeddingRateLimitError as error:
        logger.warning("Gemini embeddings rate limited: %s", error)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMIT_MESSAGE,
            headers={"Retry-After": str(RATE_LIMIT_RETRY_AFTER_SECONDS)},
        ) from error
    except ProviderRateLimitError as error:
        # Subclass of GenerationProviderError, so it must be caught first.
        logger.warning("Answer provider rate limited: %s", error)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMIT_MESSAGE,
            headers={"Retry-After": str(RATE_LIMIT_RETRY_AFTER_SECONDS)},
        ) from error
    except GeminiEmbeddingError as error:
        logger.warning("Gemini embeddings failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail="The embedding service failed. Please try again.",
        ) from error
    except GenerationProviderError as error:
        logger.warning("Answer provider failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail="The answer provider failed. Please try again.",
        ) from error
