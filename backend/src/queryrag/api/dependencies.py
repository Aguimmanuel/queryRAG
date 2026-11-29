"""Shared FastAPI dependencies, written in the Annotated style.

``database: DatabaseSession`` in an endpoint means: "FastAPI, call get_db()
and give me the Session it yields". The type checker sees a plain Session.

``session_id: CurrentSessionID`` means: "read the X-Session-ID header, run
idle cleanup, mark this session as seen, and give me its UUID".
"""

import logging
from datetime import timedelta
from typing import Annotated
from uuid import UUID

from fastapi import Depends, Header
from sqlalchemy.orm import Session

from queryrag.config import get_settings
from queryrag.database import get_db
from queryrag.repositories.sessions import delete_idle_sessions, touch_session

logger = logging.getLogger("queryrag.sessions")

DatabaseSession = Annotated[Session, Depends(get_db)]


def current_session_id(
    x_session_id: Annotated[
        UUID,
        Header(
            description=(
                "Random UUID made by the browser once per visit. "
                "Scopes every document, search and answer to that visit."
            ),
        ),
    ],
    database: DatabaseSession,
) -> UUID:
    """Run idle cleanup, then keep this session alive.

    A missing or non-UUID header is rejected by FastAPI with 422 before this
    code runs. Cleanup goes first: if THIS session had already expired, its old
    documents are deleted and it starts again empty.
    """
    idle_for = timedelta(minutes=get_settings().session_idle_minutes)
    removed = delete_idle_sessions(database, idle_for)
    touch_session(database, x_session_id)
    database.commit()

    if removed:
        logger.info("Deleted %d idle session(s) and their documents", removed)

    return x_session_id


CurrentSessionID = Annotated[UUID, Depends(current_session_id)]
