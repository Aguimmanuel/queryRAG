"""Browser sessions: keep them alive, and delete the ones left idle.

Render's free tier sleeps when nobody is using it, so a background timer
would not run. Cleanup is triggered by requests instead: every API request
first removes sessions idle for too long, then marks its own session as seen.
"""

from datetime import timedelta
from uuid import UUID

from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from queryrag.models import Document, UserSession


def touch_session(database: Session, session_id: UUID) -> None:
    """Create the session if it is new, otherwise set last_seen_at to now.

    One statement (an "upsert"), so two first requests arriving together can't
    both try to create the row. PostgreSQL also locks the row until commit,
    which the upload code relies on to enforce the document cap.
    """
    statement = (
        insert(UserSession)
        .values(id=session_id)
        .on_conflict_do_update(
            index_elements=[UserSession.id],
            set_={"last_seen_at": func.now()},
        )
    )
    database.execute(statement)


def delete_idle_sessions(database: Session, idle_for: timedelta) -> int:
    """Delete sessions not seen for ``idle_for``; return how many were deleted.

    ON DELETE CASCADE removes their documents, and those documents' chunks.
    """
    statement = delete(UserSession).where(
        UserSession.last_seen_at < func.now() - idle_for
    )
    result = database.execute(statement)
    assert isinstance(result, CursorResult)  # DELETE returns a CursorResult

    return result.rowcount


def count_session_documents(database: Session, session_id: UUID) -> int:
    statement = (
        select(func.count())
        .select_from(Document)
        .where(Document.session_id == session_id)
    )

    return database.scalar(statement) or 0  # COUNT(*) is never NULL
