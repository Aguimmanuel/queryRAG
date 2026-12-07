from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentCreate(BaseModel):
    filename: str
    content_type: str
    content_hash: str | None = None


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    content_type: str
    status: str = Field(description="uploaded, processing, indexed or failed")
    progress: int = Field(
        ge=0,
        le=100,
        description="Indexing progress; 100 only when indexed",
    )
    progress_stage: str = Field(
        description=(
            "queued, parsing, chunking, loading_model, embedding, storing, "
            "complete or failed"
        )
    )
    page_count: int
    chunk_count: int
    content_hash: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class UploadResponse(BaseModel):
    document_id: UUID
    filename: str
    status: str = Field(
        description="processing; poll the document endpoint until indexed or failed"
    )
    progress: int = Field(
        ge=0,
        le=100,
        description="Starts at 0; updated by GET /documents/{document_id}",
    )
    progress_stage: str = Field(
        description=(
            "queued, parsing, chunking, loading_model, embedding, storing, "
            "complete or failed"
        )
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)


class SearchResult(BaseModel):
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    text: str
    distance: float = Field(description="Cosine distance to the query; lower is closer")


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    number: int = Field(
        ge=1, description="The n in the answer's [n] markers that point at this source"
    )
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    distance: float = Field(description="Cosine distance to the query; lower is closer")
    text: str


class AnswerResponse(BaseModel):
    query: str
    answer: str = Field(
        description=(
            "The answer, with [n] markers added by QueryRAG that match "
            "citations[].number"
        )
    )
    citations: list[Citation] = Field(
        description=(
            "Sources the answer cites, numbered in the order they first appear "
            "(empty when abstaining). If no sentence matched a source closely, "
            "the top search result."
        )
    )
    grounded: bool
    insufficient_evidence: bool = Field(
        description="True when the API declined to answer for lack of evidence"
    )


# --- Operational responses (/health, /ready) ---


class HealthResponse(BaseModel):
    status: str
    service: str


class ReadinessResponse(BaseModel):
    status: str = Field(description="ready or not_ready")
    database: str = Field(description="ok, missing_configuration or unavailable")


# --- Error responses (documented in the OpenAPI contract) ---


class ErrorResponse(BaseModel):
    detail: str


# Two different 409s on upload. "code" tells the frontend which one it got.


class DuplicateDocumentDetail(BaseModel):
    code: Literal["duplicate_document"] = "duplicate_document"
    message: str
    document_id: UUID
    status: str


class DuplicateDocumentResponse(BaseModel):
    detail: DuplicateDocumentDetail


class DocumentLimitDetail(BaseModel):
    code: Literal["document_limit_reached"] = "document_limit_reached"
    message: str
    limit: int


class DocumentLimitResponse(BaseModel):
    detail: DocumentLimitDetail
