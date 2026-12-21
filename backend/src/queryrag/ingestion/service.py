import logging
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from queryrag.config import get_settings
from queryrag.database import get_session_factory
from queryrag.embeddings import embed_texts
from queryrag.ingestion.chunking import chunk_pages
from queryrag.ingestion.parser import parse_pdf_bytes
from queryrag.models import Document
from queryrag.repositories.chunks import create_document_chunks
from queryrag.repositories.documents import create_document, get_document_by_hash
from queryrag.repositories.sessions import count_session_documents, touch_session
from queryrag.schemas import DocumentCreate

logger = logging.getLogger("queryrag.ingestion")
MAX_ERROR_MESSAGE_LENGTH = 500
ProgressCallback = Callable[[int, str], None]
_ingestion_job_lock = Lock()


class DuplicateDocumentError(Exception):
    """The same file (same SHA-256 hash) is already stored in this session.

    Raised when the UNIQUE (session_id, content_hash) constraint rejects the
    INSERT, e.g. when two uploads of one file arrive at the same moment.
    """

    def __init__(self, document_id: UUID, status: str) -> None:
        super().__init__(f"Document {document_id} already has this content")
        self.document_id = document_id
        self.status = status


class DocumentLimitError(Exception):
    """This session already holds the maximum number of documents."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"Session already has {limit} documents")
        self.limit = limit


@dataclass(frozen=True)
class IngestionResult:
    document_id: UUID
    page_count: int
    chunk_count: int


class _ProgressReporter:
    """Persist monotonic document progress for other API requests to read."""

    def __init__(
        self,
        database: Session,
        document: Document,
        callback: ProgressCallback | None,
    ) -> None:
        self.database = database
        self.document = document
        self.document_id = document.id
        self.callback = callback

    def _notify(self, progress: int, stage: str) -> None:
        if self.callback is None:
            return
        try:
            self.callback(progress, stage)
        except Exception:
            # Observability must not roll back a successfully indexed document.
            logger.exception(
                "Document progress callback failed for %s", self.document_id
            )

    def update(
        self,
        stage: str,
        progress: int,
        *,
        page_count: int | None = None,
        chunk_count: int | None = None,
    ) -> None:
        # Reserve 100 for the transaction that commits all chunks and the
        # indexed status together. Never report success before that commit.
        progress = min(99, max(self.document.progress, progress))
        changed = (
            progress != self.document.progress
            or stage != self.document.progress_stage
            or (page_count is not None and page_count != self.document.page_count)
            or (chunk_count is not None and chunk_count != self.document.chunk_count)
        )
        if not changed:
            return

        self.document.progress = progress
        self.document.progress_stage = stage
        if page_count is not None:
            self.document.page_count = page_count
        if chunk_count is not None:
            self.document.chunk_count = chunk_count
        self.database.commit()
        self._notify(progress, stage)

    def complete(self, *, page_count: int, chunk_count: int) -> None:
        self.document.status = "indexed"
        self.document.progress = 100
        self.document.progress_stage = "complete"
        self.document.page_count = page_count
        self.document.chunk_count = chunk_count
        self.document.error_message = None
        self.database.commit()
        self._notify(100, "complete")


def create_ingestion_document(
    database: Session,
    *,
    session_id: UUID,
    filename: str,
    pdf_bytes: bytes,
    content_type: str = "application/pdf",
) -> Document:
    """Reserve the document row and return it at 0% before processing starts."""
    content_hash = sha256(pdf_bytes).hexdigest()
    limit = get_settings().max_documents_per_session

    try:
        # The upsert locks this session's row until commit. A second upload in
        # the same session waits here, then counts AFTER the first one saved,
        # so two uploads at once can't both squeeze in as the last document.
        touch_session(database, session_id)

        if count_session_documents(database, session_id) >= limit:
            database.rollback()  # release the lock
            raise DocumentLimitError(limit)

        document = create_document(
            database,
            DocumentCreate(
                filename=filename,
                content_type=content_type,
                content_hash=content_hash,
            ),
            session_id=session_id,
        )
        document.status = "processing"
        document.progress = 0
        document.progress_stage = "parsing"
        document.page_count = 0
        document.chunk_count = 0
        database.commit()
        database.refresh(document)
        return document

    except IntegrityError:
        # The UNIQUE constraint said no. Reset the session, then find the winner.
        database.rollback()
        existing = get_document_by_hash(database, session_id, content_hash)

        if existing is None:
            raise  # some other constraint failed: not a duplicate

        raise DuplicateDocumentError(existing.id, existing.status) from None


def process_ingestion_document(
    database: Session,
    document_id: UUID,
    pdf_bytes: bytes,
    *,
    progress_callback: ProgressCallback | None = None,
) -> IngestionResult | None:
    """Parse, chunk, embed and commit one reserved document.

    The progress field is updated from the real chunking and embedding loops.
    The final 100% update shares the transaction that stores every chunk and
    marks the document indexed.
    """
    document = database.get(Document, document_id)
    if document is None:
        # The user may delete an upload while its background task is queued.
        return None

    reporter = _ProgressReporter(database, document, progress_callback)

    try:
        # The lookup above starts a transaction. Release it before the
        # potentially long CPU-bound PDF parse so PostgreSQL does not time it out.
        filename = document.filename
        database.commit()
        pages = parse_pdf_bytes(pdf_bytes, filename)
        if not pages:
            raise ValueError("The PDF contains no readable pages")

        reporter.update("chunking", 5, page_count=len(pages), chunk_count=0)

        def report_chunking(completed: int, total: int) -> None:
            percentage = 5 + int(20 * completed / max(total, 1))
            reporter.update(
                "chunking",
                percentage,
                page_count=len(pages),
            )

        chunks = chunk_pages(pages, progress_callback=report_chunking)
        if not chunks:
            raise ValueError("The PDF contains no readable text")

        reporter.update(
            "embedding",
            30,
            page_count=len(pages),
            chunk_count=len(chunks),
        )

        def report_embeddings(completed: int, total: int) -> None:
            percentage = 30 + int(60 * completed / max(total, 1))
            reporter.update(
                "embedding",
                percentage,
                page_count=len(pages),
                chunk_count=len(chunks),
            )

        embeddings = embed_texts(
            [chunk.text for chunk in chunks],
            progress_callback=report_embeddings,
            model_ready_callback=lambda: reporter.update(
                "embedding",
                30,
                page_count=len(pages),
                chunk_count=len(chunks),
            ),
        )

        reporter.update(
            "storing",
            95,
            page_count=len(pages),
            chunk_count=len(chunks),
        )

        create_document_chunks(
            database,
            document_id,
            chunks,
            embeddings,
        )

        result = IngestionResult(
            document_id=document_id,
            page_count=len(pages),
            chunk_count=len(chunks),
        )
        reporter.complete(page_count=len(pages), chunk_count=len(chunks))
        return result

    except Exception as error:
        database.rollback()  # undo half-saved chunks and any uncommitted state
        failed_document = database.get(Document, document_id)
        if failed_document is not None:
            failed_document.status = "failed"
            failed_document.progress_stage = "failed"
            failed_document.error_message = str(error)[:MAX_ERROR_MESSAGE_LENGTH]
            failed_progress = failed_document.progress
            database.commit()
            reporter._notify(failed_progress, "failed")
        raise


def run_ingestion_job(document_id: UUID, pdf_bytes: bytes) -> None:
    """Run one memory-heavy PDF job at a time; each job owns its DB session."""
    with _ingestion_job_lock:
        with get_session_factory()() as database:
            try:
                process_ingestion_document(database, document_id, pdf_bytes)
            except Exception as error:
                logger.warning(
                    "Ingestion failed for document %s: %s", document_id, error
                )


def ingest_pdf(
    database: Session,
    *,
    session_id: UUID,
    filename: str,
    pdf_bytes: bytes,
    content_type: str = "application/pdf",
    progress_callback: ProgressCallback | None = None,
) -> IngestionResult:
    """Synchronous service helper retained for internal callers and tests."""
    document = create_ingestion_document(
        database,
        session_id=session_id,
        filename=filename,
        pdf_bytes=pdf_bytes,
        content_type=content_type,
    )
    result = process_ingestion_document(
        database,
        document.id,
        pdf_bytes,
        progress_callback=progress_callback,
    )
    if result is None:
        raise RuntimeError("The document was removed before indexing completed")
    return result
