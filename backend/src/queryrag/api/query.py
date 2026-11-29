import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from queryrag.api.dependencies import CurrentSessionID, DatabaseSession
from queryrag.config import get_settings
from queryrag.embeddings import embed_query
from queryrag.generation import (
    Evidence,
    GenerationProviderError,
    TextGenerator,
    filter_relevant_evidence,
    generate_grounded_answer,
)
from queryrag.models import Document
from queryrag.providers.gemini import create_gemini_generator
from queryrag.repositories.chunks import search_document_chunks
from queryrag.schemas import AnswerRequest, AnswerResponse, ErrorResponse

logger = logging.getLogger("queryrag.query")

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
            )
        )

    return evidence


@router.post(
    "",
    response_model=AnswerResponse,
    responses={
        502: {
            "model": ErrorResponse,
            "description": "The answer provider failed after retries",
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
    evidence = filter_relevant_evidence(
        retrieve_evidence(
            database, payload.query, payload.limit, session_id=session_id
        ),
        get_settings().max_evidence_distance,
    )

    try:
        return generate_grounded_answer(payload.query, evidence, generator)
    except GenerationProviderError as error:
        logger.warning("Answer provider failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail="The answer provider failed. Please try again.",
        ) from error
