from fastapi import APIRouter, HTTPException, status

from queryrag.api.dependencies import CurrentSessionID, DatabaseSession
from queryrag.embeddings import embed_query
from queryrag.models import Document
from queryrag.providers.gemini_embeddings import (
    GeminiEmbeddingError,
    GeminiEmbeddingRateLimitError,
)
from queryrag.repositories.chunks import search_document_chunks
from queryrag.schemas import ErrorResponse, SearchRequest, SearchResponse, SearchResult

router = APIRouter(
    prefix="/search",
    tags=["search"],
)


@router.post(
    "",
    response_model=SearchResponse,
    responses={
        429: {"model": ErrorResponse, "description": "Gemini embeddings rate limited"},
        502: {"model": ErrorResponse, "description": "Gemini embeddings failed"},
    },
)
def search_endpoint(
    payload: SearchRequest,
    database: DatabaseSession,
    session_id: CurrentSessionID,
) -> SearchResponse:
    try:
        query_embedding = embed_query(payload.query)
    except GeminiEmbeddingRateLimitError as error:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="The embedding service is busy. Please try again shortly.",
            headers={"Retry-After": "60"},
        ) from error
    except GeminiEmbeddingError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The embedding service failed. Please try again.",
        ) from error

    matches = search_document_chunks(
        database,
        query_embedding,
        session_id=session_id,
        limit=payload.limit,
    )

    results = []

    for chunk, distance in matches:
        document = database.get(Document, chunk.document_id)

        if document is None:
            continue

        results.append(
            SearchResult(
                document_id=chunk.document_id,
                filename=document.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                distance=distance,
            )
        )

    return SearchResponse(
        query=payload.query,
        results=results,
    )
