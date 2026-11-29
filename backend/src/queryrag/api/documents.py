import logging
from hashlib import sha256
from typing import Annotated, Any
from uuid import UUID

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)

from queryrag.api.dependencies import CurrentSessionID, DatabaseSession
from queryrag.config import get_settings
from queryrag.ingestion.service import (
    DocumentLimitError,
    DuplicateDocumentError,
    ingest_pdf,
)
from queryrag.models import Document
from queryrag.repositories.documents import (
    delete_document,
    get_document,
    get_document_by_hash,
    list_documents,
)
from queryrag.schemas import (
    DocumentLimitResponse,
    DocumentRead,
    DuplicateDocumentResponse,
    ErrorResponse,
    UploadResponse,
)

logger = logging.getLogger("queryrag.documents")


def duplicate_conflict(document_id: UUID, document_status: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "duplicate_document",
            "message": "This file has already been uploaded",
            "document_id": str(document_id),
            "status": document_status,
        },
    )


def limit_conflict(limit: int) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "document_limit_reached",
            "message": (
                f"You can have up to {limit} documents at a time. "
                "Delete one to upload another."
            ),
            "limit": limit,
        },
    )


router = APIRouter(
    prefix="/documents",
    tags=["documents"],
)

# Error responses, so the OpenAPI contract lists every status a client can get.
NOT_FOUND_RESPONSE: dict[int | str, dict[str, Any]] = {
    404: {
        "model": ErrorResponse,
        "description": "No document with this ID in this session",
    },
}

UPLOAD_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "The uploaded file is empty"},
    409: {
        # Either body; the frontend tells them apart by detail.code.
        "model": DuplicateDocumentResponse | DocumentLimitResponse,
        "description": (
            "This exact file is already in this session "
            '(code "duplicate_document"), or the session already has the '
            'maximum number of documents (code "document_limit_reached")'
        ),
    },
    413: {
        "model": ErrorResponse,
        "description": "The file is larger than MAX_UPLOAD_MB",
    },
    415: {"model": ErrorResponse, "description": "The file is not a PDF"},
    422: {
        "description": (
            "The PDF could not be processed (detail is a string), "
            "or the request is invalid, e.g. no file sent (detail is a list)"
        ),
        "content": {
            "application/json": {
                "schema": {
                    "anyOf": [
                        {"$ref": "#/components/schemas/ErrorResponse"},
                        {"$ref": "#/components/schemas/HTTPValidationError"},
                    ]
                }
            }
        },
    },
}


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses=UPLOAD_ERROR_RESPONSES,
)
def upload_document_endpoint(
    file: Annotated[UploadFile, File()],
    database: DatabaseSession,
    session_id: CurrentSessionID,
) -> UploadResponse:
    filename = file.filename or "upload.pdf"
    max_bytes = get_settings().max_upload_mb * 1024 * 1024

    pdf_bytes = file.file.read(max_bytes + 1)

    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty",
        )

    if len(pdf_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"The file is larger than {get_settings().max_upload_mb} MB",
        )

    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported",
        )

    # Check 1 (fast): is this fingerprint already stored in this session?
    existing = get_document_by_hash(database, session_id, sha256(pdf_bytes).hexdigest())

    if existing is not None:
        raise duplicate_conflict(existing.id, existing.status)

    try:
        result = ingest_pdf(
            database,
            session_id=session_id,
            filename=filename,
            pdf_bytes=pdf_bytes,
        )
    except DocumentLimitError as full:
        raise limit_conflict(full.limit) from full
    except DuplicateDocumentError as duplicate:
        # Check 2 (guaranteed): the database's UNIQUE constraint caught a race.
        raise duplicate_conflict(duplicate.document_id, duplicate.status) from duplicate
    except Exception as error:
        logger.warning("Ingestion failed for %s: %s", filename, error)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The PDF could not be processed",
        ) from error

    return UploadResponse(
        document_id=result.document_id,
        filename=filename,
        status="indexed",
        page_count=result.page_count,
        chunk_count=result.chunk_count,
    )


@router.get(
    "",
    response_model=list[DocumentRead],
)
def list_documents_endpoint(
    database: DatabaseSession,
    session_id: CurrentSessionID,
) -> list[Document]:
    return list_documents(database, session_id)


@router.get(
    "/{document_id}",
    response_model=DocumentRead,
    responses=NOT_FOUND_RESPONSE,
)
def get_document_endpoint(
    document_id: UUID,
    database: DatabaseSession,
    session_id: CurrentSessionID,
) -> Document:
    document = get_document(database, session_id, document_id)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    return document


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=NOT_FOUND_RESPONSE,
)
def delete_document_endpoint(
    document_id: UUID,
    database: DatabaseSession,
    session_id: CurrentSessionID,
) -> Response:
    document = get_document(database, session_id, document_id)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    filename = document.filename
    delete_document(database, document)
    database.commit()  # one-step operation, so the endpoint finishes it
    logger.info("Deleted document %s (%s)", document_id, filename)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
