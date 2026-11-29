"""Ingest a PDF straight into the database, without the HTTP API.

Usage (from ~/queryRAG):
    uv run --project backend --env-file "$HOME/queryRAG/.env" \\
        python scripts/ingest_sample.py [--pdf samples/sample.pdf] [--session-id UUID]

Every document belongs to a session. Paste the printed session ID into the
X-Session-ID box in /docs to see this document. Like any session, it is
deleted after 60 minutes without requests.
"""

import argparse
from pathlib import Path
from uuid import UUID

from queryrag.database import get_session_factory
from queryrag.ingestion.service import ingest_pdf

# Fixed and easy to recognise, so you can reuse it in /docs and curl.
DEV_SESSION_ID = UUID("11111111-1111-4111-8111-111111111111")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, default=Path("samples/sample.pdf"))
    parser.add_argument("--session-id", type=UUID, default=DEV_SESSION_ID)
    args = parser.parse_args()

    database = get_session_factory()()

    try:
        result = ingest_pdf(
            database,
            session_id=args.session_id,
            filename=args.pdf.name,
            pdf_bytes=args.pdf.read_bytes(),
        )

        print(f"Session ID: {args.session_id}")
        print(f"Document ID: {result.document_id}")
        print(f"Pages indexed: {result.page_count}")
        print(f"Chunks indexed: {result.chunk_count}")

    finally:
        database.close()


if __name__ == "__main__":
    main()
